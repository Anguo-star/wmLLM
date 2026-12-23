"""Sample each SFT host independently of training ranks and SwanLab."""

import csv
import json
import socket
import subprocess
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Thread


GPU_FIELDS = (
    "index,uuid,name,pci.bus_id,driver_version,power.draw,power.limit,utilization.gpu,"
    "utilization.memory,memory.used,memory.total,temperature.gpu,clocks.sm,"
    "clocks_throttle_reasons.active,pcie.link.gen.current,pcie.link.width.current,"
    "ecc.errors.uncorrected.volatile.total"
)
RDMA_COUNTERS = (
    "counters/port_xmit_data", "counters/port_rcv_data", "counters/port_xmit_wait",
    "counters/port_xmit_discards", "counters/port_rcv_errors",
    "hw_counters/np_ecn_marked_roce_packets", "hw_counters/rp_cnp_handled",
    "hw_counters/roce_adp_retrans",
)


def _gpus():
    result = subprocess.run(
        ["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=5,
    )
    return list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))


def _local_address(env):
    """Match the route used by evaluation workers without sending any traffic."""
    if env.get("MASTER_ADDR") and env.get("MASTER_PORT"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect((env["MASTER_ADDR"], int(env["MASTER_PORT"])))
                return sock.getsockname()[0]
        except OSError:
            return None


def _counters():
    paths = []
    for port in Path("/sys/class/infiniband").glob("*/ports/*"):
        paths.extend(port / name for name in RDMA_COUNTERS)
    for stats in Path("/sys/class/net").glob("*/statistics"):
        if stats.parent.name != "lo":
            paths.extend(stats / name for name in (
                "rx_bytes", "tx_bytes", "rx_dropped", "tx_dropped", "rx_errors", "tx_errors"
            ))
    paths.extend(Path("/sys/fs/cgroup") / name for name in (
        "cpu.stat", "cpu/cpu.stat", "cpuacct/cpuacct.usage", "memory.current", "memory.events",
        "memory/memory.usage_in_bytes", "memory/memory.failcnt", "cpu.pressure", "io.pressure",
    ))
    return [p for p in paths if p.is_file()]


def _sample(paths):
    row = {"utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds")}
    try:
        row["gpu"] = _gpus()
    except (OSError, subprocess.SubprocessError) as exc:
        row["gpu_error"] = type(exc).__name__
        if isinstance(exc, subprocess.CalledProcessError):
            row["gpu_detail"] = (exc.stderr or exc.stdout or "")[:200]
    for path in paths:
        try:
            row[str(path)] = path.read_text().strip()
        except OSError as exc:
            row.setdefault("read_errors", {})[str(path)] = exc.errno
    return row


@contextmanager
def monitor_node(console_path, env):
    """Write one sidecar per launcher. Never block a training step on diagnostics."""
    if int(env.get("NNODES", 1)) == 1:
        yield
        return
    path = Path(console_path).with_suffix(".jsonl")
    stop = Event()

    def record():
        try:
            paths = _counters()
            header = {
                "host": socket.gethostname(), "node": int(env.get("NODE_RANK", 0)),
                "local_address": _local_address(env),
                "master": env.get("MASTER_ADDR"), "nproc": env.get("NPROC_PER_NODE"),
                "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
                "nccl": {k: env[k] for k in (
                    "NCCL_SOCKET_IFNAME", "NCCL_IB_HCA", "NCCL_IB_DISABLE", "NCCL_IB_GID_INDEX",
                    "NCCL_IB_TC", "NCCL_DEBUG", "NCCL_DEBUG_SUBSYS",
                ) if k in env},
                "rdma_counters": any("infiniband" in p.parts for p in paths),
                "gpu_fields": GPU_FIELDS.split(","),
            }
            with path.open("x", encoding="utf-8", buffering=1) as stream:
                print(json.dumps(header), file=stream)
                while not stop.is_set():
                    print(json.dumps(_sample(paths)), file=stream)
                    stop.wait(15)
        except Exception as exc:
            print(f"[wm-node] Monitoring unavailable: {exc}", flush=True)

    print(f"[wm-node] Samples: {path}", flush=True)
    worker = Thread(target=record, daemon=True)
    try:
        worker.start()
    except RuntimeError as exc:
        print(f"[wm-node] Monitoring unavailable: {exc}", flush=True)
        yield
        return
    try:
        yield
    finally:
        stop.set()
        worker.join(timeout=1)
