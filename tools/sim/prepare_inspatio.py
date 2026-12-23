"""Prepare balanced PiPER layouts, audit reference/negative replays and publish TaskSpec files."""

import argparse
import json
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from wmllm.env.inspatio import DEFAULT_SCENE, case_tasks, scene_config
from wmllm.env.inspatio.judges import PLACE
from wmllm.env.inspatio.layouts import batch_path, digest, encode, layouts

VARIANTS = ("reference", "dt0.5", "mass80", "mass120", "open")


def check_group(cfg, path, key, cases):
    import numpy as np
    from r2s2r.code_policy.evaluate import load_backend

    from wmllm.env.inspatio.audit import trial
    from wmllm.env.inspatio.physics import package, reset_case

    root, contract, _ = package(cfg, path, key)
    env = load_backend(root, contract)
    try:
        for case in cases:
            actions = []
            rows = [trial(root, contract, env, case, v, actions) for v in VARIANTS]
            reset_case(env, case)
            idle = env.grade()
            sides = contract["robot"]["sides"]
            q = [
                [x for s in sides for x in (*a.joint_targets[s], 1000 * a.gripper_targets[s])]
                for a in actions
            ]
            trace = path.parent / "traces" / f"{case['seed']}.npz"
            np.savez_compressed(
                trace, commands=q, done=[a.done for a in actions], hold=[a.hold for a in actions]
            )
            record = {
                "case": case,
                "idle_success": idle.success,
                "trials": rows,
            }
            (path.parent / "checks" / f"{case['seed']}.json").write_bytes(encode(record))
            print(case["case_id"], [int(r["completed"]) for r in rows], flush=True)
    finally:
        env.close()


def check_bounds(manifest, contract):
    roi = contract["task"]["workspace_roi"]
    for case in manifest["cases"]:
        x, y = case["item_xy_m"]
        if not (roi["x_m"][0] < x < roi["x_m"][1] and roi["y_m"][0] < y < roi["y_m"][1]):
            raise ValueError("Candidate outside workspace")
        if (x < manifest["bin_xy_m"][0]) != (case["side"] == "left"):
            raise ValueError("Product starts on the wrong side")


def prepare(cfg, out, workers, plan=None):
    from wmllm.env.inspatio.physics import STEP_MS, package

    if cfg["task"]["judge_ref"] != PLACE:
        raise ValueError("Prepare placement layouts first, then derive hold tasks with lift_task")
    if "batch" not in cfg:
        raise ValueError("Add the batch parameters to the PiPER scene YAML before preparing layouts")
    root, contract, public = package(cfg)
    policy = root / "policies/qwen_pickbin.py"
    if sha256(policy.read_bytes()).hexdigest() != cfg["policy_sha256"]:
        raise ValueError("Unverified reference controller")
    catalog = layouts(public, {**cfg["batch"], **(plan or {})})
    if plan:
        catalog["plan"] = plan
    catalog.update(scene=digest(cfg), step_ms=STEP_MS)
    check_bounds(catalog, contract)
    cases = catalog["cases"]
    path = out / "candidates.json"
    out.mkdir(parents=True, exist_ok=False)
    (out / "traces").mkdir()
    (out / "checks").mkdir()
    path.write_bytes(encode(catalog))
    key = digest(catalog)
    if not cases:
        raise ValueError("No public products to sample")
    n = min(len(cases), workers)
    with ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(check_group, cfg, path, key, cases[i::n]) for i in range(n)]
        for job in jobs:
            job.result()
    return catalog


def failures(record):
    reasons = []
    if record["idle_success"]:
        reasons.append("idle_reward")
    if tuple(r["variant"] for r in record["trials"]) != VARIANTS:
        raise ValueError("Incomplete trial set")
    for r in record["trials"]:
        v = r["variant"]
        if r["start_xy_mm"] > 2 or abs(r["start_gap_mm"]) > 1:
            reasons.append(f"{v}:initial_pose")
        if v == "open":
            if r["success"] or r["lift"] or r["settled"]["inside"] or r["extra_second"]["inside"]:
                reasons.append("open_reward")
        elif not r["completed"]:
            reasons.append(f"{v}:failed_or_unstable")
        if min(r["contact_mm"].values()) < -2:
            reasons.append(f"{v}:penetration")
    return reasons


def balanced(cases, accepted):
    """Keep object, side and displacement marginals comparable after physical QA."""

    def block(c):
        x, y = c["offset_mm"]
        return (c["partition"], abs(x) if c["partition"] == "shift" else x, y)

    expected = Counter(map(block, cases))
    actual = Counter(map(block, accepted))
    kept = [c for c in accepted if actual[block(c)] == expected[block(c)]]
    for axis in (0, 1):

        def histogram(split, axis=axis):
            return Counter(c["offset_mm"][axis] for c in kept if c["partition"] == split)

        val = histogram("validation")
        if not val or val != histogram("test") or val + val != histogram("train"):
            raise ValueError("Unbalanced in-distribution positions after QA. Revise the grid.")
    return kept


def publish(cfg, catalog, out):
    accepted = []
    counts = Counter()
    with (out / "audit.jsonl").open("w") as log:
        for case in catalog["cases"]:
            record = json.loads((out / "checks" / f"{case['seed']}.json").read_bytes())
            if record["case"] != case:
                raise ValueError("Trial does not match candidate")
            errors = failures(record)
            counts.update(errors)
            if not errors:
                accepted.append(case)
            print(json.dumps({**record, "rejected_by": errors}), file=log)
    passed = len(accepted)
    if "plan" in catalog:
        accepted = balanced(catalog["cases"], accepted)
    partitions = Counter(c["partition"] for c in accepted)
    coverage = Counter((c["partition"], c["product"], c["side"]) for c in accepted)
    groups = sorted({(c["partition"], c["product"], c["side"]) for c in catalog["cases"]})
    summary = {
        "coverage": {"/".join(k): coverage[k] for k in groups},
        "candidates": len(catalog["cases"]),
        "accepted": len(accepted),
        "passed_physics": passed,
        "withheld_for_balance": passed - len(accepted),
        "by_split": dict(partitions),
        "failures": dict(counts),
    }
    print(json.dumps(summary), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not partitions["train"] or not partitions["validation"] or any(not coverage[k] for k in groups):
        raise RuntimeError(
            "No release: missing split/product/arm coverage. See summary.json and audit.jsonl"
        )
    manifest = {**catalog, "cases": accepted}
    key = digest(manifest)
    path = batch_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = encode(manifest)
    (out / path.name).write_bytes(data)
    if not path.exists():
        path.write_bytes(data)
    if path.read_bytes() != data:
        raise ValueError("Installed manifest does not match its checksum")
    tasks = case_tasks(cfg, accepted, batch=key)
    for split in partitions:
        with (out / f"{split}.jsonl").open("w") as stream:
            for task in tasks:
                if task.init_kwargs["split"] == split:
                    print(json.dumps(task.to_dict(), ensure_ascii=False), file=stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--out-dir", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--plan", type=Path, help="Optional balanced grid with held-out test and shift sets"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Need at least one worker")
    cfg = scene_config(args.scene)
    out = args.out_dir.resolve()
    plan = None
    if args.plan:
        import yaml

        plan = yaml.safe_load(args.plan.read_text())
        if not isinstance(plan, dict) or set(plan) != {
            "seed",
            "first_seed",
            "x_mm",
            "y_mm",
            "shift_x_mm",
        }:
            parser.error("Expected seed, first_seed, x_mm, y_mm and shift_x_mm")
    catalog = prepare(cfg, out, args.workers, plan)
    publish(cfg, catalog, out)


if __name__ == "__main__":
    main()
