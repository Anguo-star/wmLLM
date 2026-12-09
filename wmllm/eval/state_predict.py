"""Objective single-step (`DESCRIBE` / `COMPARE` / `PREDICT`) and multi-step bimanual causal evaluation.

Zero PyTorch dependency and zero `wmllm.reward` coupling (`wmllm.eval` reports strictly objective,
weight-free physical & classification metrics).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from wmllm.api import (
    ArmState,
    BimanualSkill,
    CameraFrame,
    FineARTEeDeltaProtocol,
    OUTCOME_CATEGORIES,
    Observation,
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

from .client import OpenAICompatiblePolicyClient, PolicyClient


def _extract_json_dict(raw_text: str) -> dict[str, Any]:
    _, body = split_think_and_body(raw_text)
    cleaned = body.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            cleaned = "\n".join(lines[1:-1]).strip()
    obj = json.loads(cleaned)
    if not isinstance(obj, dict):
        raise ValueError("Expected JSON object")
    return obj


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


def evaluate_world_state_tasks(
    dataset_path: str | Path,
    policy: PolicyClient | str = "oracle",
    *,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate compiled `DESCRIBE`, `COMPARE`, and `PREDICT` rows from `sft_chat.jsonl` / `val_sft.jsonl`."""
    src = Path(dataset_path).resolve()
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
    fork_groups: dict[str, list[bool]] = defaultdict(list)

    predictions_log: list[dict[str, Any]] = []

    for row in eval_rows:
        kind = str(row.get("task_type") or row.get("sample_type"))
        if kind == "counterfactual_predict":
            kind = "predict"
        msgs = row["messages"]
        gt_raw = str(msgs[-1]["content"])
        gt_obj = _extract_json_dict(gt_raw)
        frames = tuple(CameraFrame(camera=f"cam_{i}", path=str(p)) for i, p in enumerate(row.get("images") or ()))

        if policy == "oracle":
            raw_reply = gt_raw
        elif policy == "majority_progressed":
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

        parse_ok = True
        pred_obj: dict[str, Any] = {}
        try:
            pred_obj = _extract_json_dict(raw_reply)
        except Exception:
            parse_ok = False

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
                    st_m = _eval_state_snapshot_metrics(
                        WorldState.from_dict(pred_obj["after_state"]),
                        WorldState.from_dict(gt_obj["after_state"]),
                    )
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
        (dst / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (dst / "predictions.jsonl").write_text(
            "\n".join(json.dumps(p, ensure_ascii=False) for p in predictions_log) + "\n",
            encoding="utf-8",
        )
    return summary


def evaluate_bimanual_causal_benchmark(
    policy: PolicyClient | str = "oracle_sim",
    *,
    episodes_per_scenario: int = 2,
    scenarios: tuple[str, ...] = SCENARIO_NAMES,
    think_mode: str = "slow",
    seed_offset: int = 500,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate single-turn `I_0`-only long-chain execution & world-model probe fidelity on the 4 bimanual scenarios."""
    proto = FineARTEeDeltaProtocol(position_unit="cm")
    t_mode = ThinkMode(think_mode)
    sys_prompt = proto.render_system(think_mode=t_mode)

    env = create_env("bimanual_code")
    records: list[dict[str, Any]] = []
    per_sc: dict[str, list[dict[str, Any]]] = defaultdict(list)

    try:
        for sc_idx, sc_name in enumerate(scenarios):
            for ep_i in range(episodes_per_scenario):
                seed = seed_offset + sc_idx * 1000 + ep_i
                info = env.inspect_scenario(sc_name, seed=seed, render_init=not isinstance(policy, str))
                arms_0 = {k: ArmState.from_dict(v) for k, v in info["arms_0"].items()}
                frames = tuple(
                    CameraFrame(
                        camera=str(f["camera"]),
                        image_base64=str(f["data_b64"]),
                        mime_type=str(f.get("mime_type", "image/jpeg")),
                    )
                    for f in info.get("frames_0", ())
                    if f.get("data_b64")
                )
                obs0 = Observation(
                    step_index=0,
                    frames=frames,
                    arms=arms_0,
                    control={"source_fps": 30, "step_ticks": [2, 2, 2]},
                )
                spec = TaskSpec(task_id=f"{sc_name}_s{seed}", instruction=str(info["instruction"]), env_name="bimanual_code", seed=seed)

                if policy in {"oracle_sim", "oracle_free"}:
                    nom_skills = [BimanualSkill.from_dict(s["skill"]) for s in info["nominal"]["steps"]]
                    act_payload = compile_skill_chain_to_ee_delta_payload(nom_skills, arms_0, position_unit="cm")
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
                    else:
                        raw_resp = render_causal_response("Natural causal rollout verified across all stages.", act_payload)
                elif policy == "all_wait":
                    raw_resp = render_causal_response(
                        "Wait in place." if t_mode != ThinkMode.FAST else None,
                        {"progress": "wait", "steps": [{"left": ["wait"], "right": ["wait"]}]},
                    )
                else:
                    assert not isinstance(policy, str)
                    user_txt = proto.render_user(spec, obs0, turn=1)
                    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_txt}]
                    raw_resp = policy.generate(msgs, obs0.frames, 1).text

                parse_ok = True
                exec_ok = False
                exec_prog = 0.0
                collision = False
                probe_acc: float | None = None
                emitted_steps = 0

                try:
                    parsed = parse_causal_response(raw_resp, protocol=proto)
                    emitted_steps = len(parsed.action.steps)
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
        (dst / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (dst / "predictions.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )
    return summary


def main(argv: list[str] | None = None, *, prog: str | None = None) -> int:
    ap = argparse.ArgumentParser(prog=prog, description=__doc__)
    ap.add_argument("--dataset", type=Path, default=None, help="Compiled DESCRIBE/COMPARE/PREDICT JSONL")
    ap.add_argument("--bimanual-benchmark", action="store_true", help="Run 4-scenario headless bimanual one-shot benchmark")
    ap.add_argument("--episodes-per-scenario", type=int, default=2)
    ap.add_argument("--think-mode", default="slow", choices=("fast", "slow_short", "slow_free", "slow"))
    ap.add_argument("--policy", default="oracle", help="oracle | oracle_sim | oracle_free | majority_progressed | all_wait | openai")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default="Qwen3.5-9B")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    client: PolicyClient | str = args.policy
    if args.base_url:
        client = OpenAICompatiblePolicyClient(base_url=args.base_url, model_name=args.model, api_key=args.api_key)

    if args.dataset is None and not args.bimanual_benchmark:
        ap.error("Specify --dataset <jsonl>, --bimanual-benchmark, or both")
        return 2

    if args.dataset is not None and args.bimanual_benchmark:
        st_dir = (args.out_dir / "state_predict") if args.out_dir is not None else None
        bm_dir = (args.out_dir / "bimanual_benchmark") if args.out_dir is not None else None
        st_res = evaluate_world_state_tasks(args.dataset, client, out_dir=st_dir)
        b_pol = "oracle_sim" if client == "oracle" else client
        bm_res = evaluate_bimanual_causal_benchmark(
            b_pol,
            episodes_per_scenario=args.episodes_per_scenario,
            think_mode=args.think_mode,
            out_dir=bm_dir,
        )
        res: dict[str, Any] = {"state_predict": st_res, "bimanual_causal_benchmark": bm_res}
        if args.out_dir is not None:
            args.out_dir.resolve().mkdir(parents=True, exist_ok=True)
            (args.out_dir.resolve() / "combined_summary.json").write_text(
                json.dumps(res, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
    elif args.bimanual_benchmark:
        b_pol = "oracle_sim" if client == "oracle" else client
        res = evaluate_bimanual_causal_benchmark(
            b_pol,
            episodes_per_scenario=args.episodes_per_scenario,
            think_mode=args.think_mode,
            out_dir=args.out_dir,
        )
    else:
        assert args.dataset is not None
        res = evaluate_world_state_tasks(args.dataset, client, out_dir=args.out_dir)

    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
