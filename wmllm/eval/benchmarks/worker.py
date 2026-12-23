"""Private child entry point. Never resolve executable names from user input."""

import signal
import sys
import traceback
from pathlib import Path

from .registry import adapter, protocol
from .results import RunFiles, atomic, read
from .types import BenchmarkError, RunRequest, WorkUnit, require


def _cancel(signum, frame):
    # Unwind the adapter's ExitStack before the supervisor's forced kill.
    raise SystemExit(128 + signum)


def main(base):
    try:
        data = read(base / "input.json")
        req = RunRequest(**data["request"])
        if req.benchmark == "track-b":
            signal.signal(signal.SIGTERM, _cancel)
        spec = protocol(req.benchmark, req.protocol)
        require(req.execution_mode in spec.execution_modes, "worker 不支持该执行模式")
        module = adapter(req.benchmark)
        operation = data["operation"]
        if operation == "check":
            result = module.inspect(req, data["level"])
        elif operation == "preview":
            result = module.preview(req)
        else:
            if module.fingerprint(req) != data["fingerprint"]:
                raise BenchmarkError("数据或协议已变化", "PLAN_CHANGED", 409)
            sink = RunFiles(data["directory"])
            if "unit" in data and hasattr(module, "run_unit"):
                fields = data["unit"]
                for key in ("selection", "indices", "episodes"):
                    fields[key] = tuple(fields[key])
                unit = WorkUnit(**fields)
                module.run_unit(req, unit.selection, sink, unit)
            else:
                module.run(req, data["selection"], sink)
            result = None
        atomic(base / "output.json", {"value": result})
    except Exception as exc:  # noqa: BLE001 - marshal third-party failures to the supervisor
        traceback.print_exc()
        error = (
            exc
            if isinstance(exc, BenchmarkError)
            else BenchmarkError(str(exc), "WORKER_ERROR", 500)
        )
        atomic(base / "output.json", {**error.response(), "http_status": error.status})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
