"""Objective single-step (`DESCRIBE` / `COMPARE` / `PREDICT`) and multi-step bimanual causal evaluation.

Zero PyTorch dependency and zero `wmllm.reward` coupling (`wmllm.eval` reports strictly objective,
weight-free physical & classification metrics).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from wmllm.api import (
    OUTCOME_CATEGORIES,
    ArmState,
    BimanualSkill,
    CameraFrame,
    FineARTEeDeltaProtocol,
    ParseError,
    SimProbe,
    TaskSpec,
    ThinkMode,
    WorldState,
    compile_skill_chain_to_ee_delta_payload,
    format_sim_probe,
    parse_causal_response,
    render_causal_response,
    split_think_and_body,
)
from wmllm.env import create_env
from wmllm.env.bimanual_code import SCENARIO_NAMES
from wmllm.env.offline_fineart import discover_fineart_robot_prompt

from .client import OpenAICompatiblePolicyClient, PolicyClient
from .physical_metrics import PhysicalMetrics


def _extract_json_dict(raw_text: str) -> dict[str, Any]:
    _, body = split_think_and_body(raw_text)
    cleaned = body.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            cleaned = "\n".join(lines[1:-1]).strip()
    obj = json.loads(cleaned)
    if not isinstance(obj, dict):
        raise ParseError("Expected JSON object")
    return obj


def _try_json_dict(raw_text: str) -> dict[str, Any] | None:
    try:
        return _extract_json_dict(raw_text)
    except (TypeError, ValueError, RecursionError):
        return None


def _macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    if not labels:
        return 0.0
    f1s: list[float] = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return round(sum(f1s) / len(f1s), 4)


def _eval_state_snapshot_metrics(pred_ws: WorldState, gt_ws: WorldState) -> dict[str, Any]:
    gt_objs = {o.name: o for o in gt_ws.objects}
    pred_objs = {o.name: o for o in pred_ws.objects}

    held_hits: list[float] = []
    zone_hits: list[float] = []
    pos_errors_cm: list[float] = []
    null_gt_total = 0
    null_honest_hits = 0

    for name, g_obj in gt_objs.items():
        p_obj = pred_objs.get(name)
        if g_obj.pos_cm is None:
            null_gt_total += 1
            if p_obj is None or p_obj.pos_cm is None:
                null_honest_hits += 1
        if p_obj is None:
            held_hits.append(0.0)
            zone_hits.append(0.0)
            continue
        held_hits.append(1.0 if p_obj.held_by == g_obj.held_by else 0.0)
        if g_obj.zone is not None:
            zone_hits.append(1.0 if p_obj.zone == g_obj.zone else 0.0)
        if g_obj.pos_cm is not None and p_obj.pos_cm is not None:
            dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(p_obj.pos_cm, g_obj.pos_cm)))
            pos_errors_cm.append(dist)

    g_rels = set(gt_ws.relations)
    p_rels = set(pred_ws.relations)
    if not g_rels and not p_rels:
        rel_f1 = 1.0
    elif not g_rels or not p_rels:
        rel_f1 = 0.0
    else:
        inter = len(g_rels & p_rels)
        rel_f1 = (2.0 * inter) / (len(g_rels) + len(p_rels))

    return {
        "held_by_acc": sum(held_hits) / len(held_hits) if held_hits else 1.0,
        "zone_acc": sum(zone_hits) / len(zone_hits) if zone_hits else 1.0,
        "pos_l2_cm": statistics.fmean(pos_errors_cm) if pos_errors_cm else None,
        "relation_f1": rel_f1,
        "null_gt_total": null_gt_total,
        "null_honest_hits": null_honest_hits,
    }


def _extract_predict_template_key(user_content: str) -> str | None:
    from .blind_shortcut import extract_predict_template_key

    return extract_predict_template_key(user_content)


def _build_blind_template_lookup(train_jsonl: Path) -> dict[str, str]:
    from .blind_shortcut import build_template_lookup

    return build_template_lookup(train_jsonl)


def _build_blind_first_action_lookup(train_jsonl: Path) -> dict[str, dict[str, Any]]:
    first_actions: dict[str, dict[str, Any]] = {}
    for line in train_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sc = row.get("scenario_name")
        if row.get("sample_type") != "slow_start_plan" or not sc or sc in first_actions:
            continue
        msgs = row.get("messages") or []
        if len(msgs) < 3:
            continue
        action = _try_json_dict(str(msgs[-1]["content"]))
        if action is not None:
            first_actions[str(sc)] = action
    return first_actions


def _extract_predict_task_text(user_content: str) -> str:
    raw = user_content
    while raw.startswith("<image>"):
        raw = raw.removeprefix("<image>").lstrip("\n")
    try:
        obj = json.loads(raw)
        return str(obj.get("task", ""))
    except (ValueError, AttributeError, RecursionError):
        return ""


def _build_stateful_mod4_lookup(train_jsonl: Path) -> dict[tuple[str, int], str]:
    buckets: dict[tuple[str, int], Counter[str]] = defaultdict(Counter)
    exemplar_reply: dict[tuple[str, int, str], str] = {}
    req_idx = 0
    for line in train_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if (row.get("task_type") or row.get("sample_type")) not in {"predict", "counterfactual_predict"}:
            continue
        msgs = row.get("messages") or []
        if len(msgs) < 3:
            continue
        task_txt = _extract_predict_task_text(str(msgs[1]["content"]))
        slot = req_idx % 4
        req_idx += 1
        gt_raw = str(msgs[-1]["content"])
        gt_obj = _try_json_dict(gt_raw)
        if gt_obj is None:
            continue
        lbl = f"{gt_obj.get('outcome_category')}|{gt_obj.get('failure_code')}"
        buckets[(task_txt, slot)][lbl] += 1
        if (task_txt, slot, lbl) not in exemplar_reply:
            exemplar_reply[(task_txt, slot, lbl)] = gt_raw
    out: dict[tuple[str, int], str] = {}
    for key, cnt in buckets.items():
        best_lbl, _ = cnt.most_common(1)[0]
        out[key] = exemplar_reply[(key[0], key[1], best_lbl)]
    return out


def evaluate_world_state_tasks(
    dataset_path: str | Path,
    policy: PolicyClient | str = "oracle",
    *,
    train_reference_path: str | Path | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate compiled `DESCRIBE`, `COMPARE`, and `PREDICT` rows from `sft_chat.jsonl` / `val_sft.jsonl`."""
    src = Path(dataset_path).resolve()
    blind_lookup: dict[str, str] = {}
    mod4_lookup: dict[tuple[str, int], str] = {}
    if isinstance(policy, str) and policy in {"blind_template", "stateful_mod4"}:
        ref_p = (
            Path(train_reference_path).resolve()
            if train_reference_path is not None
            else (src.parent.parent / "train" / src.name)
        )
        if not ref_p.is_file():
            raise FileNotFoundError(
                f"--policy {policy} requires --train-reference <train/sft_chat.jsonl> (checked {ref_p})"
            )
        if policy == "blind_template":
            blind_lookup = _build_blind_template_lookup(ref_p)
        else:
            mod4_lookup = _build_stateful_mod4_lookup(ref_p)
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    eval_rows = [
        r
        for r in rows
        if (r.get("task_type") or r.get("sample_type")) in {"describe", "compare", "predict", "counterfactual_predict"}
    ]
    if not eval_rows:
        raise ValueError(f"No describe/compare/predict evaluation rows found in {src}")

    desc_stats: list[dict[str, Any]] = []
    cmp_true: list[str] = []
    cmp_pred: list[str] = []
    cmp_switch_hits: list[float] = []
    cmp_parse_ok = 0
    cmp_total = 0

    pred_true: list[str] = []
    pred_pred: list[str] = []
    pred_fail_hits: list[float] = []
    pred_state_f1s: list[float] = []
    pred_parse_ok = 0
    pred_total = 0
    physical = PhysicalMetrics()
    fork_groups: dict[str, list[bool]] = defaultdict(list)

    predictions_log: list[dict[str, Any]] = []

    # Query `policy` in a fresh cryptographically unpredictable (`os.urandom`) cross-scene, cross-branch
    # scrambled order on every evaluation call so even white-box stateful request-counter policies cannot
    # invert file row position or synthesis fork-branch ordering!
    query_order = list(range(len(eval_rows)))
    random.SystemRandom().shuffle(query_order)
    raw_replies_by_idx: dict[int, str] = {}

    for req_counter, orig_idx in enumerate(query_order):
        row = eval_rows[orig_idx]
        kind = str(row.get("task_type") or row.get("sample_type"))
        if kind == "counterfactual_predict":
            kind = "predict"
        msgs = row["messages"]
        gt_raw = str(msgs[-1]["content"])
        frames = tuple(
            CameraFrame(
                camera=f"cam_{i}",
                path=str(Path(p).resolve() if Path(p).is_absolute() else (src.parent / p).resolve()),
            )
            for i, p in enumerate(row.get("images") or ())
        )

        if isinstance(policy, str) and policy == "oracle":
            raw_reply = gt_raw
        elif isinstance(policy, str) and policy == "blind_template":
            t_key = _extract_predict_template_key(str(msgs[1]["content"])) if len(msgs) >= 2 else None
            raw_reply = blind_lookup.get(
                t_key or "",
                json.dumps({"outcome_category": "progressed", "failure_code": None, "after_state": {"objects": [], "relations": []}}),
            )
        elif isinstance(policy, str) and policy == "stateful_mod4":
            task_txt = _extract_predict_task_text(str(msgs[1]["content"])) if len(msgs) >= 2 else ""
            raw_reply = mod4_lookup.get(
                (task_txt, req_counter % 4),
                json.dumps({"outcome_category": "progressed", "failure_code": None, "after_state": {"objects": [], "relations": []}}),
            )
        elif isinstance(policy, str) and policy == "majority_progressed":
            if kind == "describe":
                raw_reply = json.dumps({"subtask": None, "objects": [], "relations": [], "held_by": {"left": None, "right": None}})
            else:
                raw_reply = json.dumps(
                    {
                        "outcome_category": "progressed",
                        "failure_code": None,
                        "intent_achieved": True,
                        "after_state": {"objects": [], "relations": []},
                        "phase_transition": {"is_meaningful_decision_point": True, "should_switch_action": False},
                    }
                )
        else:
            assert not isinstance(policy, str)
            raw_reply = policy.generate(msgs[:-1], frames, 1).text
        raw_replies_by_idx[orig_idx] = raw_reply

    for orig_idx, row in enumerate(eval_rows):
        kind = str(row.get("task_type") or row.get("sample_type"))
        if kind == "counterfactual_predict":
            kind = "predict"
        msgs = row["messages"]
        gt_raw = str(msgs[-1]["content"])
        gt_obj = _extract_json_dict(gt_raw)
        raw_reply = raw_replies_by_idx[orig_idx]

        parsed = _try_json_dict(raw_reply)
        parse_ok = parsed is not None
        pred_obj = parsed or {}

        predictions_log.append(
            {
                "sample_id": row.get("sample_id"),
                "task_type": kind,
                "fork_group_id": row.get("fork_group_id"),
                "parse_ok": parse_ok,
                "raw_response": raw_reply,
            }
        )

        if kind == "describe":
            gt_ws = WorldState.from_dict(gt_obj)
            if parse_ok:
                p_ws = WorldState.from_dict(pred_obj)
                m = _eval_state_snapshot_metrics(p_ws, gt_ws)
                m["parse_ok"] = 1.0
            else:
                m = {
                    "parse_ok": 0.0,
                    "held_by_acc": 0.0,
                    "zone_acc": 0.0,
                    "pos_l2_cm": None,
                    "relation_f1": 0.0,
                    "null_gt_total": 0,
                    "null_honest_hits": 0,
                }
            desc_stats.append(m)

        elif kind == "compare":
            cmp_total += 1
            g_out = str(gt_obj.get("outcome_category") or "uncertain")
            cmp_true.append(g_out)
            if parse_ok:
                cmp_parse_ok += 1
                p_out = str(pred_obj.get("outcome_category") or "uncertain")
                if p_out not in OUTCOME_CATEGORIES:
                    p_out = "uncertain"
                cmp_pred.append(p_out)
                g_sw = bool((gt_obj.get("phase_transition") or {}).get("should_switch_action", False))
                p_sw = bool((pred_obj.get("phase_transition") or {}).get("should_switch_action", False))
                cmp_switch_hits.append(1.0 if g_sw == p_sw else 0.0)
            else:
                cmp_pred.append("__parse_error__")
                cmp_switch_hits.append(0.0)

        elif kind == "predict":
            pred_total += 1
            physical.add(gt_obj, pred_obj if parse_ok else None, stage=row.get("stage_id"))
            g_out = str(gt_obj.get("outcome_category") or "uncertain")
            g_fail = gt_obj.get("failure_code")
            pred_true.append(g_out)
            exact_hit = False
            if parse_ok:
                pred_parse_ok += 1
                p_out = str(pred_obj.get("outcome_category") or "uncertain")
                if p_out not in OUTCOME_CATEGORIES:
                    p_out = "uncertain"
                p_fail = pred_obj.get("failure_code")
                pred_pred.append(p_out)
                fail_ok = (p_fail == g_fail)
                pred_fail_hits.append(1.0 if fail_ok else 0.0)
                exact_hit = (p_out == g_out) and fail_ok
                if isinstance(gt_obj.get("after_state"), dict) and isinstance(pred_obj.get("after_state"), dict):
                    gt_state = WorldState.from_dict(gt_obj["after_state"])
                    try:
                        st_m = _eval_state_snapshot_metrics(WorldState.from_dict(pred_obj["after_state"]), gt_state)
                    except (ValueError, TypeError, OverflowError):
                        pred_state_f1s.append(0.0)
                    else:
                        pred_state_f1s.append(0.5 * st_m["held_by_acc"] + 0.5 * st_m["zone_acc"])
            else:
                pred_pred.append("__parse_error__")
                pred_fail_hits.append(0.0)
                pred_state_f1s.append(0.0)

            if f_gid := row.get("fork_group_id"):
                fork_groups[str(f_gid)].append(exact_hit)

    summary: dict[str, Any] = {
        "suite": "state_predict",
        "dataset": str(src),
        "total_samples": len(eval_rows),
    }

    if desc_stats:
        pos_vals = [x["pos_l2_cm"] for x in desc_stats if x["pos_l2_cm"] is not None]
        null_tot = sum(int(x["null_gt_total"]) for x in desc_stats)
        null_hits = sum(int(x["null_honest_hits"]) for x in desc_stats)
        summary["describe"] = {
            "count": len(desc_stats),
            "parse_success_rate": round(statistics.fmean(x["parse_ok"] for x in desc_stats), 4),
            "held_by_accuracy": round(statistics.fmean(x["held_by_acc"] for x in desc_stats), 4),
            "zone_accuracy": round(statistics.fmean(x["zone_acc"] for x in desc_stats), 4),
            "pos_l2_cm_mean": round(statistics.fmean(pos_vals), 3) if pos_vals else None,
            "relation_f1": round(statistics.fmean(x["relation_f1"] for x in desc_stats), 4),
            "null_honesty_rate": round(null_hits / null_tot, 4) if null_tot > 0 else None,
        }

    if cmp_total > 0:
        conf: Counter[str] = Counter(f"{t}->{p}" for t, p in zip(cmp_true, cmp_pred))
        summary["compare"] = {
            "count": cmp_total,
            "parse_success_rate": round(cmp_parse_ok / cmp_total, 4),
            "outcome_accuracy": round(sum(1 for t, p in zip(cmp_true, cmp_pred) if t == p) / cmp_total, 4),
            "outcome_macro_f1": _macro_f1(cmp_true, cmp_pred),
            "phase_switch_accuracy": round(statistics.fmean(cmp_switch_hits), 4) if cmp_switch_hits else 0.0,
            "confusion_pairs": dict(conf),
        }

    if pred_total > 0:
        fork_consistent = [all(hits) and len(hits) >= 2 for hits in fork_groups.values() if len(hits) >= 2]
        summary["predict"] = {
            "count": pred_total,
            "physical_facts": physical.summary(),
            "parse_success_rate": round(pred_parse_ok / pred_total, 4),
            "outcome_accuracy": round(sum(1 for t, p in zip(pred_true, pred_pred) if t == p) / pred_total, 4),
            "outcome_macro_f1": _macro_f1(pred_true, pred_pred),
            "failure_code_accuracy": round(statistics.fmean(pred_fail_hits), 4) if pred_fail_hits else 0.0,
            "after_state_fidelity": round(statistics.fmean(pred_state_f1s), 4) if pred_state_f1s else 0.0,
            "num_contrastive_fork_groups": len(fork_consistent),
            "pairwise_fork_contrast_accuracy": (
                round(sum(1.0 for ok in fork_consistent if ok) / len(fork_consistent), 4)
                if fork_consistent
                else None
            ),
        }

    if out_dir is not None:
        dst = Path(out_dir).resolve()
        dst.mkdir(parents=True, exist_ok=True)
        summary_txt = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
        preds_txt = "\n".join(json.dumps(p, ensure_ascii=False) for p in predictions_log) + "\n"
        (dst / "summary.json").write_text(summary_txt, encoding="utf-8")
        (dst / "state_predict_summary.json").write_text(summary_txt, encoding="utf-8")
        (dst / "predictions.jsonl").write_text(preds_txt, encoding="utf-8")
        (dst / "state_predict_predictions.jsonl").write_text(preds_txt, encoding="utf-8")
    return summary


def _reference_action(info):
    arms = {name: ArmState.from_dict(value) for name, value in info["arms_0"].items()}
    skills = [BimanualSkill.from_dict(step["skill"]) for step in info["nominal"]["steps"]]
    return skills, compile_skill_chain_to_ee_delta_payload(skills, arms, position_unit="cm")


def _benchmark_cases(path, scenarios, count, offset, *, train=False):
    if path is None:
        return {name: [(offset + i * 1000 + j, None) for j in range(count)] for i, name in enumerate(scenarios)}

    groups = defaultdict(list)
    seen = set()
    splits = set()
    for spec in TaskSpec.iter_manifest(path):
        kw = spec.init_kwargs
        name = kw.get("scenario_name")
        if spec.env_name != "bimanual_code" or not name or kw.get("seed") != spec.seed:
            raise ValueError("Expected a bimanual task with a consistent seed")
        if (name, spec.seed) in seen:
            raise ValueError("Repeated evaluation layout")
        seen.add((name, spec.seed))
        splits.add(spec.metadata.get("split"))
        groups[name].append((spec.seed, spec))
    allowed = {"train"} if train else {"validation", "test"}
    if len(splits) != 1 or not splits <= allowed:
        raise ValueError("Expected training references" if train else "Evaluate one held-out split at a time")
    return groups


def evaluate_bimanual_causal_benchmark(
    policy: PolicyClient | str = "oracle_sim",
    *,
    episodes_per_scenario: int = 2,
    task_manifest: str | Path | None = None,
    scenarios: tuple[str, ...] = SCENARIO_NAMES,
    think_mode: str = "slow",
    seed_offset: int = 500,
    robot_prompt_file: str | Path | None = None,
    train_reference_path: str | Path | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate single-turn `I_0`-only long-chain execution & world-model probe fidelity on fixed manifests or generated seeds."""
    robot_prompt = discover_fineart_robot_prompt(
        explicit_prompt_file=robot_prompt_file,
        fallback_canonical=True,
    )
    proto = FineARTEeDeltaProtocol(position_unit="cm", robot_prompt=robot_prompt)
    t_mode = ThinkMode(think_mode)
    sys_prompt = proto.render_system(think_mode=t_mode)

    cases = _benchmark_cases(task_manifest, scenarios, episodes_per_scenario, seed_offset)
    env = create_env("bimanual_code")
    records: list[dict[str, Any]] = []
    per_sc: dict[str, list[dict[str, Any]]] = defaultdict(list)

    try:
        if isinstance(policy, str) and policy == "blind_first_action":
            if train_reference_path is None:
                raise ValueError("blind_first_action requires --train-reference")
            if task_manifest:
                train = _benchmark_cases(train_reference_path, (), 0, 0, train=True)
                blind_actions = {}
                for name, layouts in train.items():
                    if {s for s, _ in layouts} & {s for s, _ in cases.get(name, [])}:
                        raise ValueError("Train reference overlaps the benchmark")
                    info = env.inspect_scenario(name, seed=layouts[0][0], render_init=False)
                    _, blind_actions[name] = _reference_action(info)
                if not cases.keys() <= blind_actions.keys():
                    raise ValueError("Missing training reference for a benchmark task")
            else:
                blind_actions = _build_blind_first_action_lookup(Path(train_reference_path).resolve())
        for sc_name, layouts in cases.items():
            for seed, spec in layouts:
                oracle = isinstance(policy, str) and policy in {"oracle_sim", "oracle_free", "oracle_fast"}
                if spec is None or oracle:
                    info = env.inspect_scenario(sc_name, seed=seed, render_init=False)
                    if spec is not None and info["instruction"] != spec.instruction:
                        raise ValueError("Evaluation goal does not match the simulator")
                if spec is None:
                    spec = TaskSpec(
                        task_id=f"{sc_name}_s{seed}",
                        instruction=info["instruction"],
                        env_name="bimanual_code",
                        seed=seed,
                        init_kwargs={"scenario_name": sc_name, "seed": seed},
                    )
                if not isinstance(policy, str):
                    obs0 = env.reset(spec)

                if oracle:
                    nom_skills, act_payload = _reference_action(info)
                    if policy == "oracle_sim":
                        cf0 = next(
                            (c for c in info["counterfactuals"] if c["steps"] and c["steps"][0].get("failure_code")),
                            info["counterfactuals"][0],
                        )
                        cf_fail = cf0["steps"][0]
                        probes_txt = [
                            format_sim_probe(
                                SimProbe(
                                    skill=BimanualSkill.from_dict(cf_fail["skill"]),
                                    pred_outcome=str(cf_fail["outcome_category"]),
                                    pred_failure=str(cf_fail["failure_code"]),
                                    verdict="reject",
                                    from_step=0,
                                )
                            )
                        ]
                        for k_i, sk in enumerate(nom_skills):
                            probes_txt.append(
                                format_sim_probe(
                                    SimProbe(skill=sk, pred_outcome="progressed", pred_failure=None, verdict="commit", from_step=k_i)
                                )
                            )
                        raw_resp = render_causal_response("Reasoning rollout:\n" + "\n".join(probes_txt), act_payload)
                    elif policy == "oracle_fast":
                        raw_resp = render_causal_response(None, act_payload)
                    else:
                        raw_resp = render_causal_response("Natural causal rollout verified across all stages.", act_payload)
                elif isinstance(policy, str) and policy == "blind_first_action":
                    mem_payload = blind_actions.get(
                        sc_name,
                        {"progress": "missing", "steps": [{"left": ["wait"], "right": ["wait"]}]},
                    )
                    raw_resp = render_causal_response(
                        "Replaying memorized training action." if t_mode != ThinkMode.FAST else None,
                        mem_payload,
                    )
                elif isinstance(policy, str) and policy == "all_wait":
                    raw_resp = render_causal_response(
                        "Wait in place." if t_mode != ThinkMode.FAST else None,
                        {"progress": "wait", "steps": [{"left": ["wait"], "right": ["wait"]}]},
                    )
                elif isinstance(policy, str):
                    raise ValueError(
                        f"Unsupported string policy {policy!r}; expected 'oracle_sim', 'oracle_free', 'oracle_fast', 'blind_first_action', 'all_wait', or --base-url"
                    )
                else:
                    user_txt = proto.render_user(spec, obs0, turn=1)
                    if not obs0.frames:
                        while user_txt.startswith("<image>"):
                            user_txt = user_txt.removeprefix("<image>").lstrip("\n")
                    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_txt}]
                    raw_resp = policy.generate(msgs, obs0.frames, 1).text

                parse_ok = True
                exec_ok = False
                exec_prog = 0.0
                collision = False
                probe_acc: float | None = None
                emitted_steps = 0

                try:
                    # Enforce exact `think_mode` contract (`fast` rejects `<think>`, `slow*` requires `<think>`).
                    strict_action = proto.parse_response(raw_resp, think_mode=t_mode)
                    parsed = parse_causal_response(
                        raw_resp,
                        protocol=proto,
                        require_reasoning=(t_mode in {ThinkMode.SLOW_FREE, ThinkMode.SLOW}),
                    )
                    emitted_steps = len(strict_action.steps)
                    act_dict = parsed.action.to_dict()
                    act_dict["__kind__"] = "ActionBatch"
                    act_dict["raw_text"] = parsed.action.raw_text
                    sim_res = env.eval_response(
                        sc_name,
                        act_dict,
                        seed=seed,
                        probes=[p.to_dict() for p in parsed.sim_probes],
                    )
                    exec_ok = bool(sim_res["exec"]["task_success"])
                    exec_prog = float(sim_res["exec"]["final_progress"])
                    collision = bool(sim_res["exec"]["any_collision"])
                    if parsed.sim_probes and sim_res.get("probe_results"):
                        hits = [
                            1.0
                            if (
                                sp.pred_outcome == tr["true_outcome"]
                                and (sp.pred_failure or None) == (tr.get("true_failure") or None)
                            )
                            else 0.0
                            for sp, tr in zip(parsed.sim_probes, sim_res["probe_results"])
                        ]
                        probe_acc = sum(hits) / len(hits)
                except ParseError:
                    parse_ok = False

                rec = {
                    "task_id": spec.task_id,
                    "scenario_name": sc_name,
                    "seed": seed,
                    "parse_ok": parse_ok,
                    "one_shot_success": exec_ok,
                    "stage_progress": exec_prog,
                    "collision": collision,
                    "probe_outcome_accuracy": probe_acc,
                    "emitted_steps": emitted_steps,
                }
                records.append(rec)
                per_sc[sc_name].append(rec)
    finally:
        env.close()

    probe_vals = [r["probe_outcome_accuracy"] for r in records if r["probe_outcome_accuracy"] is not None]
    summary = {
        "suite": "bimanual_causal_benchmark",
        "policy": policy if isinstance(policy, str) else "model",
        "task_manifest": str(task_manifest) if task_manifest else None,
        "episodes": len(records),
        "think_mode": think_mode,
        "overall": {
            "parse_success_rate": round(statistics.fmean(1.0 if r["parse_ok"] else 0.0 for r in records), 4),
            "one_shot_success_rate": round(statistics.fmean(1.0 if r["one_shot_success"] else 0.0 for r in records), 4),
            "mean_stage_progress": round(statistics.fmean(r["stage_progress"] for r in records), 4),
            "collision_rate": round(statistics.fmean(1.0 if r["collision"] else 0.0 for r in records), 4),
            "probe_outcome_accuracy": round(statistics.fmean(probe_vals), 4) if probe_vals else None,
            "mean_emitted_steps": round(statistics.fmean(r["emitted_steps"] for r in records), 2),
        },
        "per_scenario": {
            sc: {
                "episodes": len(items),
                "one_shot_success_rate": round(statistics.fmean(1.0 if x["one_shot_success"] else 0.0 for x in items), 4),
                "mean_stage_progress": round(statistics.fmean(x["stage_progress"] for x in items), 4),
            }
            for sc, items in per_sc.items()
        },
    }
    if out_dir is not None:
        dst = Path(out_dir).resolve()
        dst.mkdir(parents=True, exist_ok=True)
        summary_txt = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
        preds_txt = "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n"
        (dst / "summary.json").write_text(summary_txt, encoding="utf-8")
        (dst / "bimanual_benchmark_summary.json").write_text(summary_txt, encoding="utf-8")
        (dst / "predictions.jsonl").write_text(preds_txt, encoding="utf-8")
        (dst / "bimanual_benchmark_predictions.jsonl").write_text(preds_txt, encoding="utf-8")
    return summary


def main(argv: list[str] | None = None, *, prog: str | None = None) -> int:
    ap = argparse.ArgumentParser(prog=prog, description=__doc__)
    ap.add_argument("--dataset", type=Path, default=None, help="Compiled DESCRIBE/COMPARE/PREDICT JSONL")
    ap.add_argument("--bimanual-benchmark", action="store_true", help="Run headless bimanual one-shot benchmark")
    ap.add_argument("--task-manifest", type=Path, help="Fixed validation or test layouts for --bimanual-benchmark")
    ap.add_argument("--episodes-per-scenario", type=int, default=2)
    ap.add_argument("--seed-offset", type=int, default=500)
    ap.add_argument("--think-mode", default="slow", choices=("fast", "slow_short", "slow_free", "slow"))
    ap.add_argument(
        "--policy",
        default=None,
        help="oracle | oracle_sim | oracle_free | oracle_fast | majority_progressed | blind_template | blind_first_action | all_wait | openai",
    )
    ap.add_argument("--train-reference", type=Path, default=None, help="For blind controls use train.jsonl with --task-manifest or sft_chat.jsonl otherwise")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", "--model-name", dest="model", default="Qwen3.5-9B")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--robot-prompt-file", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.task_manifest and not (args.policy or args.base_url):
        ap.error("Specify --base-url for a model or --policy for a named control")
    client: PolicyClient | str = args.policy or "oracle"
    if args.base_url:
        client = OpenAICompatiblePolicyClient(
            base_url=args.base_url,
            model_name=args.model,
            api_key=args.api_key,
            think_mode=ThinkMode(args.think_mode),
            max_tokens=args.max_tokens,
        )

    if args.task_manifest and not args.bimanual_benchmark:
        ap.error("--task-manifest requires --bimanual-benchmark")
    if args.dataset is None and not args.bimanual_benchmark:
        ap.error("Specify --dataset <jsonl>, --bimanual-benchmark, or both")
        return 2

    if args.dataset is not None and args.bimanual_benchmark:
        st_dir = (args.out_dir / "state_predict") if args.out_dir is not None else None
        bm_dir = (args.out_dir / "bimanual_benchmark") if args.out_dir is not None else None
        s_pol: PolicyClient | str = client
        if isinstance(client, str):
            if client == "blind_first_action":
                s_pol = "blind_template"
            elif client == "all_wait":
                s_pol = "majority_progressed"
        st_res = evaluate_world_state_tasks(
            args.dataset,
            s_pol,
            train_reference_path=args.train_reference,
            out_dir=st_dir,
        )
        b_pol: PolicyClient | str = client
        if isinstance(client, str):
            if client == "oracle":
                b_pol = "oracle_fast" if args.think_mode == "fast" else "oracle_sim"
            elif client == "blind_template":
                b_pol = "blind_first_action"
            elif client == "majority_progressed":
                b_pol = "all_wait"
        bm_res = evaluate_bimanual_causal_benchmark(
            b_pol,
            episodes_per_scenario=args.episodes_per_scenario,
            task_manifest=args.task_manifest,
            think_mode=args.think_mode,
            seed_offset=args.seed_offset,
            robot_prompt_file=args.robot_prompt_file,
            train_reference_path=args.train_reference,
            out_dir=bm_dir,
        )
        res: dict[str, Any] = {"state_predict": st_res, "bimanual_causal_benchmark": bm_res}
        if args.out_dir is not None:
            root_dst = args.out_dir.resolve()
            root_dst.mkdir(parents=True, exist_ok=True)
            (root_dst / "state_predict_summary.json").write_text(
                json.dumps(st_res, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (root_dst / "bimanual_benchmark_summary.json").write_text(
                json.dumps(bm_res, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (root_dst / "combined_summary.json").write_text(
                json.dumps(res, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
    elif args.bimanual_benchmark:
        b_pol = (
            ("oracle_fast" if args.think_mode == "fast" else "oracle_sim")
            if (isinstance(client, str) and client == "oracle")
            else client
        )
        res = evaluate_bimanual_causal_benchmark(
            b_pol,
            episodes_per_scenario=args.episodes_per_scenario,
            task_manifest=args.task_manifest,
            think_mode=args.think_mode,
            seed_offset=args.seed_offset,
            robot_prompt_file=args.robot_prompt_file,
            train_reference_path=args.train_reference,
            out_dir=args.out_dir,
        )
    else:
        assert args.dataset is not None
        res = evaluate_world_state_tasks(
            args.dataset,
            client,
            train_reference_path=args.train_reference,
            out_dir=args.out_dir,
        )

    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
