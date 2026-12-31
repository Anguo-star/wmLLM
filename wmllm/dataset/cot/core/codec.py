"""Strict text and JSON handling, path containment and file digests."""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from wmllm.dataset.cot.core.contracts import MissingVisualEvidenceError


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def sha256_hex(data: bytes | str) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sha256sums(directory: Path) -> Path:
    entries: list[str] = []
    for p in sorted(directory.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            rel = p.relative_to(directory).as_posix()
            entries.append(f"{file_sha256(p)}  {rel}")
    out = directory / "SHA256SUMS"
    out.write_text("\n".join(entries) + ("\n" if entries else ""), encoding="utf-8")
    return out


def iter_jsonl(path: str | Path):
    """Stream object records without retaining the full source index."""
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError(f"Expected an object at JSONL line {number}")
                yield item


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    with path.open("x", encoding="utf-8") as stream:
        for r in rows:
            stream.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    return len(rows)


def strict_nonneg_int(val: Any, label: str) -> int:
    """Validate `val` as a non-bool non-negative 62-bit integer, raising `MissingVisualEvidenceError` otherwise."""
    if isinstance(val, bool) or not isinstance(val, int) or val < 0 or val >= (1 << 62):
        raise MissingVisualEvidenceError(
            f"Invalid {label}={val!r}: expected non-negative integer"
        )
    return int(val)


def resolve_within_roots(
    candidate: str | Path,
    allowed_roots: Sequence[Path],
    *,
    default_base: Path | None = None,
) -> Path:
    """Resolve `candidate` and reject any relative/absolute path escaping `allowed_roots`."""
    raw = str(candidate).strip()
    if not raw or "\x00" in raw:
        raise ValueError(f"Invalid empty or null-byte path: {candidate!r}")
    roots = tuple(Path(r).resolve() for r in allowed_roots if r is not None)
    if not roots:
        raise ValueError("No allowed root directories configured")
    p = Path(raw)
    base = (default_base or roots[0]).resolve()
    resolved = p.resolve() if p.is_absolute() else (base / p).resolve()
    if not any(resolved == r or resolved.is_relative_to(r) for r in roots):
        raise ValueError(
            f"Path {candidate!r} resolves outside allowed data roots {[str(r) for r in roots]}"
        )
    return resolved


def utf8_safe_text(text: str) -> str:
    """Escape any unpaired UTF-16 surrogates so JSONL/SHA-256 serialization never raises `UnicodeEncodeError`."""
    return text.encode("utf-8", errors="backslashreplace").decode("utf-8")


def contains_nonfinite_number(node: Any) -> bool:
    if isinstance(node, float) and not math.isfinite(node):
        return True
    if isinstance(node, dict):
        return any(
            contains_nonfinite_number(k) or contains_nonfinite_number(v)
            for k, v in node.items()
        )
    if isinstance(node, (list, tuple)):
        return any(contains_nonfinite_number(x) for x in node)
    return False


def deep_utf8_safe(node: Any) -> Any:
    """Recursively sanitize strings and non-finite floats inside audit/quarantine rows for guaranteed valid strict-JSONL output."""
    if isinstance(node, float) and not math.isfinite(node):
        return "NaN" if math.isnan(node) else ("Infinity" if node > 0 else "-Infinity")
    if isinstance(node, str):
        try:
            node.encode("utf-8")
            return node
        except UnicodeEncodeError:
            return utf8_safe_text(node)
    if isinstance(node, dict):
        return {deep_utf8_safe(k): deep_utf8_safe(v) for k, v in node.items()}
    if isinstance(node, list):
        return [deep_utf8_safe(x) for x in node]
    if isinstance(node, tuple):
        return [deep_utf8_safe(x) for x in node]
    return node


def contains_unpaired_surrogate(node: Any) -> bool:
    if isinstance(node, str):
        try:
            node.encode("utf-8")
            return False
        except UnicodeEncodeError:
            return True
    if isinstance(node, dict):
        return any(
            contains_unpaired_surrogate(k) or contains_unpaired_surrogate(v)
            for k, v in node.items()
        )
    if isinstance(node, (list, tuple)):
        return any(contains_unpaired_surrogate(x) for x in node)
    return False


_JSONL_UNSAFE_LINEBREAK_TRANS = str.maketrans(
    {
        "\u0085": r"\u0085",
        "\u2028": r"\u2028",
        "\u2029": r"\u2029",
    }
)


def dump_jsonl_line(row: Any) -> str:
    """Serialize a JSONL row ensuring unpaired surrogates and Unicode NEL/LS/PS line separators never break `.splitlines()`."""
    return (
        json.dumps(deep_utf8_safe(row), ensure_ascii=False, allow_nan=False).translate(
            _JSONL_UNSAFE_LINEBREAK_TRANS
        )
        + "\n"
    )


def validate_clean_utf8_text(
    raw_val: Any,
    *,
    field_name: str,
    max_len: int = 256,
    forbid_format_chars: bool = True,
    allow_newlines_tabs: bool = False,
) -> str:
    """Validate `raw_val` BEFORE stripping so leading/trailing C0/C1 control chars (`\\u001c`, `\\u0085`, `\\u2028`, `\\u007f`) never slip past `.strip()`."""
    if not isinstance(raw_val, str):
        raise MissingVisualEvidenceError(
            f"Invalid packet {field_name}={raw_val!r}: expected string"
        )
    try:
        raw_val.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise MissingVisualEvidenceError(
            f"Invalid packet {field_name}={utf8_safe_text(raw_val)!r}: contains unpaired UTF-16 surrogate"
        ) from exc
    forbidden_cats = (
        {"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"}
        if forbid_format_chars
        else {"Cc", "Cs", "Co", "Cn", "Zl", "Zp"}
    )
    for ch in raw_val:
        if allow_newlines_tabs and ch in "\n\r\t":
            continue
        if not ch.isprintable() or unicodedata.category(ch) in forbidden_cats:
            raise MissingVisualEvidenceError(
                f"Invalid packet {field_name}={utf8_safe_text(raw_val)!r}: contains non-printable or invisible control/format character U+{ord(ch):04X}"
            )
    cleaned = raw_val.strip(" \t\r\n" if allow_newlines_tabs else " ")
    if not cleaned or len(cleaned) > max_len:
        raise MissingVisualEvidenceError(
            f"Invalid packet {field_name}={utf8_safe_text(raw_val)!r}: expected non-empty string <= {max_len} chars"
        )
    return cleaned
