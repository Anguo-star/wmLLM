"""Assemble offline B1/B2 captures and publish a validated, immutable Track B version.

B1 reads the three public JSONL indexes plus images/ and snapshots/ from
<output-root>/sources/<version> (or --source). B2 accepts combined captures
or adds postgrasp.jsonl and evidence to a B1-only stage. Freeze publishes
a validated stage. No stage starts a worker.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wmllm.eval.benchmarks.track_b.replay import (
    CONFIG,
    QUOTAS,
    SCHEMA,
    FrozenBundle,
    canonical,
    digest,
    identifier,
    inventory,
    postgrasp_roster,
    safe_root,
)
from wmllm.protocols.robot_system_prompt import prompt_revision


def _publish(path, destination, *, exchange=False):
    """Atomic create on Linux, including when another publisher races us."""
    import ctypes

    rename = ctypes.CDLL(None, use_errno=True).renameat2
    # RENAME_EXCHANGE for a validated staging upgrade, RENAME_NOREPLACE for publication.
    if rename(-100, os.fsencode(path), -100, os.fsencode(destination), 2 if exchange else 1):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(destination))


def prepare(args):
    version = identifier(args.version)
    root = safe_root(args.output_root)
    freeze = args.stage == "freeze"
    b2 = args.stage == "b2"
    source = safe_root(args.source or root / ("staging" if freeze else "sources") / version)
    dest = root / version if freeze else root / "staging" / version
    safe_root(dest)
    if dest == source or dest.is_relative_to(source) or source.is_relative_to(dest):
        raise ValueError("source and destination overlap")
    upgrade = b2 and dest.is_dir()
    quotas = {k: n for k, n in QUOTAS.items() if freeze or b2 or k != "postgrasp"}
    if upgrade:
        quotas = {"postgrasp": QUOTAS["postgrasp"]}
    counts = {}
    for name in quotas:
        index = source / (name + ".jsonl")
        if index.is_symlink():
            raise ValueError("symlink in source")
        if index.is_file():
            with index.open("rb") as f:
                counts[name] = sum(1 for _ in f)
    plan = {
        "stage": args.stage,
        "version": version,
        "dry_run": args.dry_run,
        "source": str(source),
        "destination": str(dest),
        "source_exists": source.is_dir(),
        "destination_exists": dest.exists(),
        "quotas": quotas,
        "postgrasp_roster": "44 适用抓持任务 / 88 局",
        "found": counts,
        "ready": counts == quotas and (not dest.exists() or upgrade),
    }
    if args.dry_run:
        return plan
    if b2 and counts != quotas:
        raise ValueError(f"B2 需要完整抓后证据（44 适用抓持任务 / 88 局）及 B1 数据，配额 {QUOTAS}")
    if dest.exists() and not upgrade:
        raise FileExistsError(dest)
    files = inventory(source)
    if (source / "audit.json").exists():
        raise ValueError("expected unaudited staging directory")
    if not freeze and (source / "manifest.json").exists():
        raise ValueError("expected raw captures")
    if freeze:
        FrozenBundle(source, version=version, staged=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".track-b-") as tmp:
        package = Path(tmp) / "package"
        if upgrade:
            base = FrozenBundle(dest, version=version, staged=True)
            if base.has_postgrasp:
                raise FileExistsError("B2 already staged")
            base.audit()
            shutil.copytree(dest, package, symlinks=True)
            for name, checksum in files.items():
                if name in base.files and name != "postgrasp.jsonl":
                    if base.files[name] != checksum:
                        raise ValueError("B2 cannot overwrite B1 evidence")
                    continue
                shutil.copyfile(source / name, package / name, follow_symlinks=False)
            files = {**base.files, **files}
        else:
            shutil.copytree(source, package, symlinks=True)
        if inventory(package) != files:
            raise ValueError("source changed during copy")
        if not freeze:
            if "postgrasp.jsonl" not in files:
                roster = b"".join(canonical(row) + b"\n" for row in postgrasp_roster())
                (package / "postgrasp.jsonl").write_bytes(roster)
                files["postgrasp.jsonl"] = digest(roster)
            manifest = {
                "schema_version": SCHEMA,
                "version": version,
                "prompt_revision": prompt_revision(),
                "robots_sha256": digest(CONFIG.read_bytes()),
                "files": files,
                "thresholds": {"position_mm": 5, "rotation_deg": 5, "opening": 0.05},
                "shuffle_seed": base.shuffle_seed if upgrade else args.shuffle_seed,
            }
            if upgrade:
                manifest["thresholds"] = base.thresholds
            (package / "manifest.json").write_bytes(canonical(manifest))
        bundle = FrozenBundle(
            package,
            version=version,
            staged=True,
        )
        report = bundle.audit()
        if b2 and not bundle.has_postgrasp:
            raise ValueError("missing postgrasp evidence")
        if freeze:
            (package / "audit.json").write_bytes(canonical(report))
            FrozenBundle(package, version=version)
        if upgrade and digest((dest / "manifest.json").read_bytes()) != base.manifest_sha256:
            raise ValueError("staging changed during B2 assembly")
        _publish(package, dest, exchange=upgrade)
    return {
        **plan,
        "manifest_sha256": report["manifest_sha256"],
        "gate": report["blind_gate"]["status"],
        **report.get("postgrasp", {}),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--stage", choices=("b1", "b2", "freeze"), default="b1")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-root", type=Path, default=Path("work/track_b"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--shuffle-seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(prepare(args), ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
