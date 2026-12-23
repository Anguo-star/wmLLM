"""Bounded process scheduling and content-verified resumable production."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .contract import DataError, ROOT, digest, encode, file_digest, inside, loads, read_rows
from .store import Ledger, atomic_json, exclusive, seal, verify


def code_files():
    paths = list((ROOT / "wmllm").rglob("*.py"))
    paths += [p for p in (ROOT / "configs/protocols").rglob("*") if p.suffix in (".json", ".yaml", ".yml", ".txt", ".py")]
    paths += [ROOT / "configs/real2sim/profiles.json", ROOT / "tools/sim/sample_real2sim.py", ROOT / "tools/data/produce_dataset.py"]
    return sorted(set(p for p in paths if p.is_file() and "__pycache__" not in p.parts))


def code_revision():
    return digest([(str(p.relative_to(ROOT)), file_digest(p)) for p in code_files()])


def frozen_run(config_path, root):
    """Run from a content snapshot, preserving uncommitted changes without Git mutations."""
    import hashlib

    cfg = configuration(config_path)
    root = Path(root).resolve()
    with exclusive(root):
        state_path = root / "run.json"
        old = loads(state_path.read_text()) if state_path.is_file() else None
        if old:
            if old["config"] != cfg or not old.get("code_snapshot"):
                raise DataError("configuration_changed_or_legacy_run:use_a_new_output_directory")
            snapshot = Path(old["code_snapshot"])
            if not snapshot.resolve().is_relative_to(root / "code"):
                raise DataError("snapshot_reference_escapes_batch")
            manifest = loads((snapshot / "source_manifest.json").read_text())
            for name, checksum in manifest["files"].items():
                if file_digest(inside(snapshot, name)) != checksum:
                    raise DataError("frozen_source_snapshot_changed")
        else:
            # Reading bytes once prevents another editor's changes from silently replacing
            # one file between hashing and copying it. Each batch has its own immutable bundle.
            payloads = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in code_files()}
            hashes = {name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()}
            revision = digest(sorted(hashes.items()))
            if code_revision() != revision:
                raise DataError("source_changed_during_snapshot:retry_after_editor_write_completes")
            snapshot = root / "code" / revision
            snapshot.mkdir(parents=True, exist_ok=True)
            for name, data in payloads.items():
                target = snapshot / name
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and file_digest(target) != hashes[name]:
                    raise DataError("existing_snapshot_conflict")
                if not target.exists():
                    target.write_bytes(data)
            atomic_json(snapshot / "source_manifest.json", {"revision": revision, "source_root": str(ROOT), "files": hashes})
        resolved_config = root / "config.resolved.json"
        if resolved_config.exists() and loads(resolved_config.read_text()) != cfg:
            raise DataError("resolved_configuration_changed")
        if not resolved_config.exists():
            atomic_json(resolved_config, cfg)
    base = Path(os.environ.get("WM_AG_DATA", ROOT.parents[1]))
    runtime = Path(os.environ.get("WM_RUNTIME", base / "wm_runtime"))
    env = dict(os.environ, WM_PRODUCTION_SNAPSHOT=str(snapshot), WM_ROOT=str(snapshot), PYTHONPATH=str(snapshot),
               WM_AG_DATA=str(base), WM_RUNTIME=str(runtime), DATA_DIR=str(base / "data"), PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([cfg["worker_python"], "-m", "wmllm.dataset.production.pipeline", "--config", str(resolved_config), "--out", str(root)],
                          cwd=snapshot, env=env).returncode


def stat_identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def configuration(path):
    import yaml
    from wmllm._yaml import UniqueKeyLoader

    raw = yaml.load(Path(path).read_text(), Loader=UniqueKeyLoader)
    from string import Template

    base = ROOT.parents[1]
    variables = {"WM_AG_DATA": str(base), "DATA_DIR": str(base / "data"), "WM_RUNTIME": str(base / "wm_runtime"),
                 "RUNTIME_DIR": str(base / "wm_runtime"), "CODE_DIR": str(ROOT), **os.environ}
    def expand(value):
        if isinstance(value, dict):
            return {k: expand(v) for k, v in value.items()}
        if isinstance(value, list):
            return [expand(v) for v in value]
        if isinstance(value, str) and "${" in value:
            try:
                return Template(value).substitute(variables)
            except (KeyError, ValueError) as exc:
                raise DataError("unresolved_configuration_variable:" + str(exc)) from exc
        return value
    raw = expand(raw)
    allowed = {"version", "worker_python", "workers", "max_attempts", "timeout_s", "sources", "reserved_layouts"}
    if not isinstance(raw, dict) or raw.keys() - allowed or raw.get("version") != 1:
        raise DataError("invalid_production_configuration")
    for key, default, low, high in (("workers", 2, 1, 16), ("max_attempts", 2, 1, 5), ("timeout_s", 300, 10, 3600)):
        raw.setdefault(key, default)
        if type(raw[key]) is not int or not low <= raw[key] <= high:
            raise DataError("invalid_configuration:" + key)
    raw.setdefault("worker_python", sys.executable)
    if not Path(raw["worker_python"]).is_file() or not isinstance(raw.get("sources"), list) or not raw["sources"]:
        raise DataError("missing_worker_or_sources")
    return raw


def _partition(index, counts):
    if not isinstance(counts, dict) or not counts or set(counts) - {"train", "validation", "test", "sealed"}:
        raise DataError("invalid_split_counts")
    for split, number in counts.items():
        if type(number) is not int or number < 0:
            raise DataError("invalid_split_count")
        if index < number:
            return split
        index -= number
    raise DataError("split_counts_do_not_cover_sources")


def plan(cfg, revision):
    import pyarrow.parquet as pq

    for source in cfg["sources"]:
        kind = source.get("type")
        common = {"type", "dataset_id", "split_counts", "limit"}
        fields = {
            "robot_window": {"root", "profile_source", "candidates", "windows_per_episode", "window_frames", "encoding", "exclude_episodes"},
            "simulated": {"scenario", "seed_start"},
            "normalized": {"manifest", "asset_root", "records_per_job"},
        }
        if kind not in fields or source.keys() - common - fields[kind]:
            raise DataError("unsupported_source_or_unknown_options:" + str(kind))
        if kind != "normalized":
            limit = source.get("limit")
            counts = source.get("split_counts", {})
            if not isinstance(counts, dict) or any(type(v) is not int or v < 0 for v in counts.values()):
                raise DataError("invalid_split_counts")
            if type(limit) is not int or limit < 1 or sum(counts.values()) != limit:
                raise DataError("limit_must_equal_split_counts")
        if kind == "robot_window":
            root = Path(source["root"]).resolve()
            info_path = root / "meta/info.json"
            info = loads(info_path.read_text())
            fields = ["episode_index", "length", "tasks", "data/chunk_index", "data/file_index"]
            fields += ["videos/" + v + "/" + k for v, feature in info["features"].items() if feature["dtype"] == "video"
                       for k in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")]
            # Per-feature statistics are large nested arrays and are irrelevant to job planning.
            available = pq.read_schema(next((root / "meta/episodes").rglob("*.parquet"))).names
            index = {r["episode_index"]: r for r in pq.read_table(root / "meta/episodes", columns=[k for k in fields if k in available]).to_pylist()}
            exclude = set()
            for path in source.get("exclude_episodes", []):
                exclude.update(r["episode"] for r in read_rows(path))
            selected, used = 0, set()
            per_episode = source.get("windows_per_episode", 1)
            horizon = source.get("window_frames", 15)
            if type(per_episode) is not int or not 1 <= per_episode <= 64 or type(horizon) is not int or not 1 <= horizon <= 120:
                raise DataError("invalid_window_sampling")
            def reject(reason, location):
                return {"type": "invalid_input", "reason": reason, "location": location,
                        "dataset_id": source["dataset_id"], "code_revision": revision}
            def candidates():
                with Path(source["candidates"]).open("rb") as stream:
                    line_no = 0
                    while True:
                        line = stream.readline(16 * 1024 * 1024 + 1)
                        if not line:
                            break
                        line_no += 1
                        if len(line) > 16 * 1024 * 1024:
                            # Drain the oversized row without retaining it in memory.
                            while line and not line.endswith(b"\n"):
                                line = stream.readline(64 * 1024)
                            yield {"_error": "oversized_candidate", "_line": line_no}
                            continue
                        if not line.strip():
                            continue
                        try:
                            row = loads(line)
                            if not isinstance(row, dict):
                                raise DataError("candidate_is_not_object")
                            yield row
                        except (ValueError, UnicodeDecodeError) as exc:
                            yield {"_error": "invalid_candidate_json:" + str(exc)[:200], "_line": line_no}
            for candidate in candidates():
                if selected >= source["limit"]:
                    break
                if "_error" in candidate:
                    yield reject(candidate["_error"], str(source["candidates"]) + ":" + str(candidate["_line"]))
                    continue
                episode = candidate.get("episode_id")
                if type(episode) is not int or episode not in index:
                    yield reject("candidate_episode_not_in_source", digest(candidate))
                    continue
                if episode in used or episode in exclude:
                    continue
                meta = index[episode]
                try:
                    files = [stat_identity(info_path)]
                    if "data/chunk_index" in meta:
                        files.append(stat_identity(inside(root, info["data_path"].format(chunk_index=meta["data/chunk_index"], file_index=meta["data/file_index"]))))
                    for view, feature in info["features"].items():
                        if feature["dtype"] == "video":
                            prefix = "videos/" + view + "/"
                            files.append(stat_identity(inside(root, info["video_path"].format(video_key=view, chunk_index=meta[prefix + "chunk_index"], file_index=meta[prefix + "file_index"]))))
                except (OSError, ValueError, KeyError) as exc:
                    yield reject("missing_source_asset:" + str(exc), str(episode))
                    continue
                start = candidate.get("frame")
                end = candidate.get("end_frame")
                if any(type(v) is not int for v in (start, end)) or not 0 <= start < end < meta["length"] or end - start < horizon:
                    yield reject("invalid_candidate_bounds", digest(candidate))
                    continue
                starts = [start + i * (end - start - horizon) // max(1, per_episode - 1) for i in range(per_episode)]
                if len(set(starts)) != per_episode:
                    yield reject("duplicate_decision_windows", digest(candidate))
                    continue
                used.add(episode)
                for frame in starts:
                    yield {"type": kind, "dataset_id": source["dataset_id"], "root": str(root), "profile_source": source["profile_source"],
                           "window": dict(candidate, frame=frame), "window_frames": horizon, "encoding": source.get("encoding", {}),
                           "split": _partition(selected, source["split_counts"]), "code_revision": revision,
                           "source_fingerprint": digest([file_digest(info_path), meta, files]), "source_files": files}
                selected += 1
            if selected != source["limit"]:
                yield reject(f"insufficient_independent_candidates:{selected}/{source['limit']}", str(source["candidates"]))
        elif kind == "simulated":
            from wmllm.env.bimanual_code import ALL_SCENARIO_NAMES

            if source["scenario"] not in ALL_SCENARIO_NAMES or type(source["seed_start"]) is not int or not 0 <= source["seed_start"] <= 2**32 - source["limit"]:
                raise DataError("invalid_simulation_seed_or_scenario")
            for i in range(source["limit"]):
                yield {"type": kind, "scenario": source["scenario"], "seed": source["seed_start"] + i,
                       "split": _partition(i, source["split_counts"]), "code_revision": revision}
        else:
            manifest = Path(source["manifest"]).resolve()
            manifest_fingerprint = file_digest(manifest)
            size = source.get("records_per_job", 256)
            if type(size) is not int or not 1 <= size <= 4096:
                raise DataError("invalid_import_shard_size")
            # Byte offsets make resume linear rather than rescanning the file for every job.
            with manifest.open("rb") as stream:
                offset, count, shard = 0, 0, 0
                while True:
                    line = stream.readline(16 * 1024 * 1024 + 1)
                    if len(line) > 16 * 1024 * 1024:
                        raise DataError("oversized_import_row")
                    if line and not line.strip():
                        continue
                    if not line or count == size:
                        if count:
                            yield {"type": kind, "manifest": str(manifest), "asset_root": str(Path(source["asset_root"]).resolve()),
                                   "byte_offset": offset, "count": count, "source_fingerprint": manifest_fingerprint,
                                   "split": _partition(shard, source["split_counts"]), "code_revision": revision}
                            shard += 1
                        if not line:
                            break
                        offset, count = stream.tell() - len(line), 0
                    count += 1


def worker(spec_path, out):
    from .adapters import ADAPTERS

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    spec = loads(Path(spec_path).read_text())
    try:
        if code_revision() != spec["code_revision"]:
            raise DataError("code_changed_after_job_planning")
        if spec.get("source_files") and [stat_identity(item[0]) for item in spec["source_files"]] != spec["source_files"]:
            raise DataError("source_changed_after_planning")
        result = ADAPTERS[spec["type"]](spec, out)
        if spec.get("source_files") and [stat_identity(item[0]) for item in spec["source_files"]] != spec["source_files"]:
            raise DataError("source_changed_while_reading")
        atomic_json(out / "result.json", {"status": "completed", **result})
        seal(out)
        return 0
    except (DataError, ValueError, KeyError, FileNotFoundError) as exc:
        atomic_json(out / "error.json", {"status": "quarantined", "reason": str(exc)})
        return 2
    except Exception as exc:
        import traceback

        atomic_json(out / "error.json", {"status": "failed", "reason": type(exc).__name__ + ":" + str(exc), "traceback": traceback.format_exc()})
        return 1


def _launch(root, key, spec, attempt, cfg):
    temporary = root / "attempts" / f"{key}.{attempt}.{time.time_ns()}"
    spec_path = root / "specs" / (key + ".json")
    log_path = root / "logs" / f"{key}.{attempt}.log"
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1", MUJOCO_GL="osmesa",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with log_path.open("w") as log:
        process = subprocess.Popen([cfg["worker_python"], "-m", "wmllm.dataset.production.pipeline", "--worker", str(spec_path), "--out", str(temporary)],
                                   cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=cfg["timeout_s"])
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            return "pending", "worker_timeout", None
    if code == 0:
        try:
            verify(temporary)
            manifest_hash = file_digest(temporary / "files.json")
            atomic_json(root / "jobs" / (key + ".json"),
                        {"path": str(temporary.relative_to(root)), "manifest_hash": manifest_hash})
            return "completed", None, manifest_hash
        except (OSError, ValueError, KeyError) as exc:
            return "pending", "output_publication_failed:" + str(exc), None
    reason = str(log_path)
    if (temporary / "error.json").is_file():
        reason = loads((temporary / "error.json").read_text())["reason"]
    return "quarantined" if code == 2 else "pending", reason, None


def run(config_path, root, *, preview=False):
    cfg = configuration(config_path)
    revision = code_revision()
    reserved = [(str(Path(p).resolve()), file_digest(p)) for p in cfg.get("reserved_layouts", [])]
    environment = subprocess.run([cfg["worker_python"], "-c", "import json,numpy,pyarrow,av,scipy,jsonschema,msgpack;print(json.dumps({m.__name__:getattr(m,'__version__','unknown') for m in [numpy,pyarrow,av,scipy,msgpack]}))"],
                                 capture_output=True, text=True, timeout=30)
    if environment.returncode:
        raise DataError("worker_environment_preflight_failed:" + environment.stderr[-2000:])
    environment_versions = loads(environment.stdout)
    signature = digest([cfg, revision, reserved, environment_versions])
    root = Path(root).resolve()
    if preview:
        count = 0
        for _ in plan(cfg, revision):
            count += 1
        return {"planned_jobs": count, "workers": cfg["workers"], "signature": signature}
    with exclusive(root):
        for name in ("jobs", "attempts", "specs", "logs", "quarantine", "releases"):
            (root / name).mkdir(exist_ok=True)
        ledger = Ledger(root, signature)
        try:
            count = 0
            import hashlib

            inputs = hashlib.sha256()
            staged_plan = root / (".plan." + str(time.time_ns()) + ".jsonl")
            with staged_plan.open("x") as stream:
                for spec in plan(cfg, revision):
                    inputs.update((digest(spec) + "\n").encode())
                    stream.write(encode(spec) + "\n")
                    count += 1
            inputs_id = inputs.hexdigest()
            old = ledger.db.execute("SELECT value FROM metadata WHERE key='planned_inputs'").fetchone()
            if old and old[0] != inputs_id:
                raise DataError("source_files_or_candidate_manifest_changed:use_a_new_output_directory")
            for spec in read_rows(staged_plan):
                key = ledger.add(spec)
                spec_path = root / "specs" / (key + ".json")
                if not spec_path.exists():
                    atomic_json(spec_path, spec)
                elif loads(spec_path.read_text()) != spec:
                    raise DataError("stored_job_spec_changed")
            staged_plan.unlink()
            ledger.db.execute("INSERT OR IGNORE INTO metadata VALUES('planned_inputs',?)", (inputs_id,))
            ledger.db.commit()
            atomic_json(root / "run.json", {"status": "running", "signature": signature, "code_revision": revision,
                                           "config": cfg, "planned_jobs": count, "planned_inputs": inputs_id, "environment": environment_versions,
                                           "code_snapshot": str(ROOT) if os.environ.get("WM_PRODUCTION_SNAPSHOT") else None})
            ledger.recover_completed()
            pending = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
                while True:
                    while len(pending) < cfg["workers"]:
                        job = ledger.claim(cfg["max_attempts"])
                        if job is None:
                            break
                        key, spec, attempt = job
                        pending[pool.submit(_launch, root, key, spec, attempt, cfg)] = key
                    if not pending:
                        break
                    done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                    for future in done:
                        key = pending.pop(future)
                        try:
                            status, detail, manifest_hash = future.result()
                        except Exception as exc:
                            status, detail, manifest_hash = "pending", "scheduler:" + str(exc), None
                        ledger.set(key, status, detail, manifest_hash)
                        print(encode({"job": key[:12], "status": status, "detail": detail, "counts": ledger.summary()}), flush=True)
            from .publish import publish

            report = publish(root, ledger, reserved=cfg.get("reserved_layouts", []))
            result = {"status": "completed" if ledger.summary().get("completed", 0) == count else "completed_with_quarantine",
                      "signature": signature, "jobs": ledger.summary(), "release": report}
            atomic_json(root / "run.json", {**loads((root / "run.json").read_text()), **result})
            return result
        finally:
            ledger.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--publish-only", action="store_true")
    parser.add_argument("--reviews", type=Path, action="append", default=[])
    args = parser.parse_args(argv)
    if args.worker:
        return worker(args.worker, args.out)
    if args.publish_only:
        from .publish import publish

        with exclusive(args.out):
            state = loads((args.out / "run.json").read_text())
            ledger = Ledger(args.out, state["signature"])
            try:
                ledger.recover_completed()
                print(encode(publish(args.out, ledger, reserved=state["config"].get("reserved_layouts", []), reviews=args.reviews)))
            finally:
                ledger.close()
        return 0
    if args.config is None:
        parser.error("--config is required")
    if not args.plan and os.environ.get("WM_PRODUCTION_SNAPSHOT") != str(ROOT):
        try:
            return frozen_run(args.config, args.out)
        except (DataError, OSError, ValueError) as exc:
            parser.exit(2, str(exc) + "\n")
    try:
        result = run(args.config, args.out, preview=args.plan)
        print(encode(result), flush=True)
    except (DataError, OSError, ValueError) as exc:
        parser.exit(2, str(exc) + "\n")
    # Keep valid partial output, but let batch schedulers detect quarantined jobs.
    return 3 if result.get("status") == "completed_with_quarantine" else 0


if __name__ == "__main__":
    raise SystemExit(main())
