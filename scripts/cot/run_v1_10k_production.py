"""Run verified Sim-CoT shards sequentially. Use --max-shards 0 for offline status."""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wmllm.dataset.cot import generate
from wmllm.dataset.cot.core.codec import file_sha256
from wmllm.dataset.cot.problem_bank import DEFAULT_OUT, MANIFEST, MODEL
from wmllm.paths import ROOT

QUOTA_POLL_SECONDS = 300
QUOTA_RETRIES = 3
QUOTA_MARGIN = 3


def weekly_used(sample):
    if not isinstance(sample, dict) or sample.get("window_minutes") != 10080:
        return None
    used = sample.get("used_percent")
    return used if type(used) in (int, float) and 0 <= used <= 100 else None


def quota():
    for attempt in range(QUOTA_RETRIES + 1):
        if attempt:
            time.sleep(2)
        sample = None
        try:
            with closing(
                generate.create_invoker(MODEL, mode="single_call", effort="medium")
            ) as client:
                sample = generate._read_quota(client)
        except (OSError, RuntimeError, subprocess.SubprocessError):
            # A teardown timeout must not discard a valid limit reading.
            pass
        if weekly_used(sample) is not None:
            return sample
    return None


def completed(dest, shard):
    try:
        summary = json.loads((dest / "summary.json").read_bytes())
        dist = summary["distribution_summary"]
        n, accepted = dist["trajectories"], dist["accepted"]
        tokens = summary["billing"]["all"]["total_tokens"]
        batch = summary["batch"]
        if (
            batch.get("stage") != "collect"
            or batch.get("stop_reason")
            or any(type(x) is not int for x in (n, accepted, tokens))
            or n != shard["count"]
            or not 0 <= accepted <= n
            or tokens < 0
        ):
            return None
        return {
            "episodes": n,
            "accepted": accepted,
            "tokens": tokens,
            "quota": summary.get("quota_telemetry") or {},
        }
    except (FileNotFoundError, ValueError, KeyError, TypeError, AttributeError):
        return None


def save(root, state):
    records = state["completed_shards"].values()
    for key in ("episodes", "accepted", "tokens"):
        state[key] = sum(r[key] for r in records)
    samples = [r["quota"].get("used_percent_delta") for r in records]
    state["used_percent_delta"] = (
        sum(samples) if samples and None not in samples else None
    )
    tmp = root / ".production_status.tmp"
    tmp.write_text(
        json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    tmp.replace(root / "production_status.json")


def collect(root, shard, state, threshold):
    dest = root / "runs" / shard["id"]
    dest.parent.mkdir(exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "wmllm.dataset.cot.generate",
        "collect",
        "--recipe",
        str(root / shard["recipe"]),
        "--out",
        str(dest),
        "--allow-models",
        "--allow-transport-reconnects",
    ]
    # generate.execute requires a fresh destination. Preserve interrupted
    # attempts even if a second interruption happens during preflight.
    previous = root / "attempts" / shard["id"]
    if dest.exists():
        previous.mkdir(parents=True, exist_ok=True)
        dest.rename(previous / str(time.time_ns()))
    for attempt in sorted(previous.glob("*"), reverse=True):
        if (attempt / "responses").is_dir():
            command.extend(["--resume-from", str(attempt)])
            break
    proc = subprocess.Popen(command, cwd=ROOT, start_new_session=True)
    check_at = time.monotonic() + QUOTA_POLL_SECONDS
    try:
        while proc.poll() is None:
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                progress = dest / "progress.json"
                if progress.is_file():
                    state["progress"] = json.loads(progress.read_bytes())
                if time.monotonic() >= check_at:
                    if not within_budget(state, threshold):
                        return
                    check_at = time.monotonic() + QUOTA_POLL_SECONDS
                save(root, state)
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, command)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def within_budget(state, threshold):
    used = weekly_used(quota())
    if used is None:
        last = state.get("used_percent")
        if last is not None and last < threshold - QUOTA_MARGIN:
            state["quota_warning"] = "weekly_quota_unavailable"
            return True
        state["stop_reason"] = "weekly_quota_unavailable"
        return False
    state.pop("quota_warning", None)
    state["used_percent"] = used
    if used >= threshold:
        state["stop_reason"] = "quota_limit"
        return False
    return True


def record_completed(state, name, result):
    state["completed_shards"][name] = result
    after = result["quota"].get("after") or {}
    # Older summaries stored only the percentage. Never cache a different window.
    used = weekly_used({"window_minutes": 10080, **after})
    if used is not None:
        state["used_percent"] = used


def run(root, max_shards=None, stop_at_used_percent=85):
    if (
        max_shards is not None and max_shards < 0
    ) or not 0 < stop_at_used_percent <= 100:
        raise ValueError("Invalid shard or quota limit")
    root = root.resolve()
    manifest = json.loads(MANIFEST.read_bytes())
    if file_sha256(root / manifest["bank"]) != manifest["sha256"]:
        raise ValueError("Bank digest mismatch")
    state = {
        "bank_sha256": manifest["sha256"],
        "completed_shards": {},
        "current_shard": None,
        "stop_reason": None,
        "used_percent": None,
        "stop_at_used_percent": stop_at_used_percent,
    }
    done = state["completed_shards"]
    for shard in manifest["shards"]:
        path = root / shard["recipe"]
        if file_sha256(path) != shard["sha256"]:
            raise ValueError(f"Recipe digest mismatch: {shard['id']}")
        dest = root / "runs" / shard["id"]
        # Same-size shards are common. Reject a stale run before resuming it
        # or counting its summary against a different recipe.
        saved = dest / "manifest.json"
        if saved.is_file():
            settings = json.loads(saved.read_bytes())["settings"]
            (expected,) = json.loads(path.read_bytes())["steps"]
            if any(
                settings.get(k) != v
                for k, v in expected.items()
                if k not in ("id", "op")
            ):
                raise ValueError(f"Run settings mismatch: {shard['id']}")
        result = completed(dest, shard)
        if result:
            record_completed(state, shard["id"], result)
    save(root, state)
    started = 0
    for shard in manifest["shards"]:
        name = shard["id"]
        if name in done:
            continue
        if started == max_shards:
            state["stop_reason"] = "max_shards"
            break
        if not within_budget(state, stop_at_used_percent):
            break
        state.update(current_shard=name, progress={})
        save(root, state)
        try:
            collect(root, shard, state, stop_at_used_percent)
            if state["stop_reason"]:
                break
            result = completed(root / "runs" / name, shard)
            if not result:
                raise RuntimeError(f"Incomplete shard: {name}")
            record_completed(state, name, result)
            started += 1
            state.pop("progress", None)
            if state["used_percent"] >= stop_at_used_percent:
                state["stop_reason"] = "quota_limit"
                break
        except BaseException:
            state.update(stop_reason="interrupted", failed_shard=name)
            raise
        finally:
            state["current_shard"] = None
            save(root, state)
    save(root, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-shards", type=int)
    parser.add_argument("--stop-at-used-percent", type=float, default=85)
    args = parser.parse_args()
    with (args.out / ".production.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = run(args.out, args.max_shards, args.stop_at_used_percent)
    print(json.dumps(state, ensure_ascii=False))


if __name__ == "__main__":
    main()
