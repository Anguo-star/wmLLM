"""Dependency-free RFC 6455 binary/text WebSocket client & server over stdlib sockets.

Wire-compatible with `websockets` (compression=None) used by OpenPI, starVLA, LaWAM,
and XPolicyLab, while requiring zero third-party WebSocket packages in isolated envs.
"""

from __future__ import annotations

import base64
import hashlib
import os
import socket
import socketserver
import struct
import threading
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import numpy as np

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

_OP_CONTINUATION = 0x0
_OP_TEXT = 0x1
_OP_BINARY = 0x2
_OP_CLOSE = 0x8
_OP_PING = 0x9
_OP_PONG = 0xA


class WebSocketError(RuntimeError):
    """Raised on WebSocket handshake or framing protocol errors."""


class WebSocketClosed(ConnectionError):
    """Raised when the remote peer closes the WebSocket connection."""


def _compute_accept_key(sec_key: str) -> str:
    digest = hashlib.sha1((sec_key.strip() + _WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def _xor_mask(payload: bytes, mask_key: bytes) -> bytes:
    if not payload:
        return b""
    arr = np.frombuffer(payload, dtype=np.uint8)
    mask = np.frombuffer(mask_key, dtype=np.uint8)
    # Vectorized XOR across arbitrary multi-megabyte camera payloads in <0.2ms
    tiled = np.resize(mask, arr.shape)
    return np.bitwise_xor(arr, tiled).tobytes()


class WsConnection:
    """Synchronous full-duplex RFC 6455 WebSocket connection wrapper."""

    def __init__(
        self,
        sock: socket.socket,
        *,
        is_client: bool,
        initial_buffer: bytes = b"",
    ) -> None:
        self._sock = sock
        self._is_client = is_client
        self._buf = bytearray(initial_buffer)
        self._send_lock = threading.Lock()
        self._closed = False

    @property
    def remote_address(self) -> Any:
        try:
            return self._sock.getpeername()
        except OSError:
            return None

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self._sock.recv(max(65536, n - len(self._buf)))
            if not chunk:
                self._closed = True
                raise WebSocketClosed("WebSocket connection closed by peer")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        header = bytearray()
        header.append(0x80 | (opcode & 0x0F))
        mask_bit = 0x80 if self._is_client else 0x00
        length = len(payload)
        if length < 126:
            header.append(mask_bit | length)
        elif length < 65536:
            header.append(mask_bit | 126)
            header.extend(struct.pack(">H", length))
        else:
            header.append(mask_bit | 127)
            header.extend(struct.pack(">Q", length))

        if self._is_client:
            mask_key = os.urandom(4)
            header.extend(mask_key)
            body = _xor_mask(payload, mask_key)
        else:
            body = payload

        with self._send_lock:
            if self._closed:
                raise WebSocketClosed("Cannot send on closed WebSocket")
            self._sock.sendall(header + body)

    def send(self, data: bytes | bytearray | memoryview | str) -> None:
        if isinstance(data, str):
            self._send_frame(_OP_TEXT, data.encode("utf-8"))
        else:
            self._send_frame(_OP_BINARY, bytes(data))

    def ping(self, payload: bytes = b"") -> None:
        self._send_frame(_OP_PING, payload[:125])

    def recv(self) -> bytes | str:
        msg_opcode: int | None = None
        fragments: list[bytes] = []

        while True:
            b0, b1 = self._read_exact(2)
            fin = (b0 & 0x80) != 0
            opcode = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            length = b1 & 0x7F

            if length == 126:
                (length,) = struct.unpack(">H", self._read_exact(2))
            elif length == 127:
                (length,) = struct.unpack(">Q", self._read_exact(8))

            mask_key = self._read_exact(4) if masked else b""
            payload = self._read_exact(length) if length > 0 else b""
            if masked and payload:
                payload = _xor_mask(payload, mask_key)

            if opcode == _OP_PING:
                try:
                    self._send_frame(_OP_PONG, payload[:125])
                except OSError:
                    pass
                continue
            if opcode == _OP_PONG:
                continue
            if opcode == _OP_CLOSE:
                if not self._closed:
                    try:
                        self._send_frame(_OP_CLOSE, b"")
                    except OSError:
                        pass
                    self._closed = True
                raise WebSocketClosed("Received WebSocket CLOSE frame")

            if opcode == _OP_CONTINUATION:
                if msg_opcode is None:
                    raise WebSocketError("Unexpected continuation frame")
                fragments.append(payload)
            elif opcode in (_OP_TEXT, _OP_BINARY):
                if msg_opcode is not None:
                    raise WebSocketError("Unfinished fragmented frame interrupted")
                msg_opcode = opcode
                fragments = [payload]
            else:
                raise WebSocketError(f"Unsupported WebSocket opcode: {opcode:#x}")

            if fin:
                raw = b"".join(fragments)
                if msg_opcode == _OP_TEXT:
                    return raw.decode("utf-8", errors="replace")
                return raw

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._send_frame(_OP_CLOSE, struct.pack(">H", 1000))
        except OSError:
            pass
        self._closed = True
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass


def _read_http_headers(sock: socket.socket) -> tuple[str, dict[str, str], bytes]:
    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            raise WebSocketClosed("Connection closed during HTTP handshake")
        buf.extend(chunk)
        if len(buf) > 65536:
            raise WebSocketError("HTTP handshake headers exceeded 64 KiB")
    head_bytes, rest = bytes(buf).split(b"\r\n\r\n", 1)
    lines = head_bytes.decode("latin-1").split("\r\n")
    start_line = lines[0]
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return start_line, headers, rest


def ws_connect(
    uri: str,
    *,
    headers: dict[str, str] | None = None,
    open_timeout: float = 30.0,
    recv_timeout: float | None = 180.0,
) -> WsConnection:
    """Open a client WebSocket connection to `ws://host:port[/path]`."""
    parsed = urlparse(uri if "://" in uri else f"ws://{uri}")
    if parsed.scheme not in ("ws", "http"):
        raise ValueError(f"Unsupported WebSocket scheme in {uri!r} (expected ws://)")
    host = parsed.hostname or "127.0.0.1"
    if host == "0.0.0.0":
        host = "127.0.0.1"
    port = parsed.port or 80
    resource = parsed.path or "/"
    if parsed.query:
        resource = f"{resource}?{parsed.query}"

    sock = socket.create_connection((host, port), timeout=open_timeout)
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass

    sec_key = base64.b64encode(os.urandom(16)).decode("ascii")
    req_lines = [
        f"GET {resource} HTTP/1.1",
        f"Host: {host}:{port}",
        "Upgrade: websocket",
        "Connection: Upgrade",
        f"Sec-WebSocket-Key: {sec_key}",
        "Sec-WebSocket-Version: 13",
    ]
    for k, v in (headers or {}).items():
        req_lines.append(f"{k}: {v}")
    req_lines.append("\r\n")

    try:
        sock.sendall("\r\n".join(req_lines).encode("latin-1"))
        status_line, resp_headers, trailing = _read_http_headers(sock)
        parts = status_line.split(" ", 2)
        if len(parts) < 2 or parts[1] != "101":
            raise WebSocketError(f"WebSocket upgrade rejected: {status_line}")
        expected_accept = _compute_accept_key(sec_key)
        actual_accept = resp_headers.get("sec-websocket-accept", "")
        if actual_accept != expected_accept:
            raise WebSocketError("Invalid Sec-WebSocket-Accept in server handshake")
        sock.settimeout(recv_timeout)
        return WsConnection(sock, is_client=True, initial_buffer=trailing)
    except Exception:
        try:
            sock.close()
        except OSError:
            pass
        raise


class _ThreadingTcpServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


class WsServer:
    """Lightweight multi-threaded RFC 6455 WebSocket server."""

    def __init__(
        self,
        handler: Callable[[WsConnection], None],
        *,
        host: str = "0.0.0.0",
        port: int = 10093,
    ) -> None:
        self._user_handler = handler
        self._host = host
        self._requested_port = port
        server_ref = self

        class _RequestHandler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                sock: socket.socket = self.request
                try:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
                try:
                    start_line, req_headers, trailing = _read_http_headers(sock)
                except Exception:
                    return
                # Support lightweight HTTP /healthz probe on the same port!
                if start_line.startswith("GET /health") and req_headers.get("upgrade", "").lower() != "websocket":
                    body = b'{"status":"ok"}'
                    resp = (
                        b"HTTP/1.1 200 OK\r\n"
                        b"Content-Type: application/json\r\n"
                        + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
                        + body
                    )
                    try:
                        sock.sendall(resp)
                    except OSError:
                        pass
                    return

                sec_key = req_headers.get("sec-websocket-key")
                if not sec_key:
                    try:
                        sock.sendall(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n")
                    except OSError:
                        pass
                    return
                accept = _compute_accept_key(sec_key)
                handshake = (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                ).encode("ascii")
                sock.sendall(handshake)
                conn = WsConnection(sock, is_client=False, initial_buffer=trailing)
                try:
                    server_ref._user_handler(conn)
                finally:
                    conn.close()

        self._tcp_server = _ThreadingTcpServer((host, port), _RequestHandler)
        self._thread: threading.Thread | None = None

    @property
    def host(self) -> str:
        return str(self._tcp_server.server_address[0])

    @property
    def port(self) -> int:
        return int(self._tcp_server.server_address[1])

    @property
    def uri(self) -> str:
        connect_host = "127.0.0.1" if self.host in ("0.0.0.0", "") else self.host
        return f"ws://{connect_host}:{self.port}"

    def serve_forever(self) -> None:
        self._tcp_server.serve_forever()

    def start_background(self) -> str:
        if self._thread is not None and self._thread.is_alive():
            return self.uri
        self._thread = threading.Thread(
            target=self._tcp_server.serve_forever,
            name=f"wmllm-ws-{self.port}",
            daemon=True,
        )
        self._thread.start()
        return self.uri

    def shutdown(self) -> None:
        try:
            self._tcp_server.shutdown()
        except Exception:
            pass
        try:
            self._tcp_server.server_close()
        except Exception:
            pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)
