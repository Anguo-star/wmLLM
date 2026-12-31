"""Annotate FineART real-robot before/action/after evidence into `world_state_v1` records.

Line 2 (Real-Data State & Primitive Labeling):
- Consumes evidence JSONL produced by `export_fineart_annotation_evidence.py` (each row containing
  `sample_id`, `episode_index`, `task`, `subtask`, and `steps[{step_index, action, before, after}]`).
- Supports two annotators:
  1. `vlm` (alias `openai`): Queries a strong multimodal VLM (`--base-url`, `--model`) on `(before 4 views,
                    executed action, after 4 views)` to label `before_state`, `after_state`,
                    `primitive_summary`, and `transition` (including pseudo-decision-point audit),
                    while NEVER modifying the ground-truth numerical `action` commands!
  2. `kinematics` : Deterministic offline proprioceptive & command-delta annotator (zero API calls)
                    that audits genuine motion vs. stationary pseudo-decision points (`no_visible_change`),
                    gripper open/close events, and active-arm workspace zones.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_WM_ROOT = Path(__file__).resolve().parents[2]
if str(_WM_ROOT) not in sys.path:
    sys.path.insert(0, str(_WM_ROOT))

from wmllm.api import OUTCOME_CATEGORIES, workspace_zone_from_pos_cm

ANNOTATION_SYSTEM_PROMPT = (
    "You are an embodied manipulation state annotator for the `world_state_v1` contract.\n"
    "Given 4 BEFORE camera views, the executed dual-arm `ee_delta` action, 4 AFTER camera views, "
    "and proprioceptive states (Trossen frame: right base [0,0,0] cm, left base [0,91.5,0] cm, gripper [0,44] mm), "
    "return ONE strict JSON object with keys:\n"
    "- \"before_state\": {\"subtask\": str|null, \"objects\": [{\"name\": str, \"zone\": str|null, \"pos_cm\": [x,y,z]|null, "
    "\"major_axis\": str|null, \"held_by\": \"none|left|right|both\", \"grasp_part\": str|null, \"stabilized_by\": \"none|left|right|fixture\"}], "
    "\"relations\": [[subj, pred, obj], ...], \"held_by\": {\"left\": str|null, \"right\": str|null}}\n"
    "- \"after_state\": same schema after the action\n"
    "- \"primitive_summary\": concise grounded bimanual action summary (never invent simulator IDs)\n"
    "- \"transition\": {\"outcome_category\": \"progressed|no_visible_change|missed_grasp|slipped_or_dropped|collision_or_knocked|misaligned|wrong_target|out_of_bounds|uncertain\", "
    "\"intent_achieved\": bool, \"object_changes\": [{\"object\": str, \"change_type\": str, \"summary\": str}], "
    "\"phase_transition\": {\"is_meaningful_decision_point\": bool, \"should_switch_action\": bool, \"next_focus\": str}}"
)


def _resolve_image_path(img_entry: Any, dataset_root: Path | None, evidence_dir: Path) -> str:
    if isinstance(img_entry, str):
        p = Path(img_entry)
        return str(p if p.is_absolute() else (evidence_dir / p).resolve())
    if isinstance(img_entry, dict):
        rel = Path(str(img_entry.get("path") or ""))
        if rel.is_absolute():
            return str(rel)
        root_kind = img_entry.get("root")
        if root_kind == "dataset" and dataset_root is not None:
            return str((dataset_root / rel).resolve())
        return str((evidence_dir / rel).resolve())
    raise TypeError(f"Unsupported image entry: {img_entry!r}")


def _arm_pos_cm(robot_state: dict[str, Any] | None, side: str) -> tuple[float, float, float] | None:
    if not isinstance(robot_state, dict) or side not in robot_state:
        return None
    st = robot_state[side]
    if "position_cm" in st:
        vals = st["position_cm"]
        return (round(float(vals[0]), 1), round(float(vals[1]), 1), round(float(vals[2]), 1))
    if "position_mm" in st:
        vals = st["position_mm"]
        return (round(float(vals[0]) / 10.0, 1), round(float(vals[1]) / 10.0, 1), round(float(vals[2]) / 10.0, 1))
    return None


def _arm_grip_mm(robot_state: dict[str, Any] | None, side: str) -> float:
    arm = robot_state.get(side) if isinstance(robot_state, dict) else None
    value = arm.get("carriage_mm") if isinstance(arm, dict) else None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Missing or invalid measured carriage_mm for {side}")
    return float(value)


def _blind_before_state(task: str, subtask: str | None) -> dict[str, Any]:
    # Proprioception gives the two wrist poses (exported in arms_before).
    # Neither identifies the target's position or which arm will act.
    label = str(subtask or task).lower()
    targets = ("block", "cup", "bowl", "rod", "drawer", "tool", "plate", "holder", "lid", "box")
    target = next((name for name in targets if name in label), "target_object")
    return {
        "subtask": subtask,
        "objects": [{
            "name": target,
            "zone": None,
            "pos_cm": None,
            "major_axis": None,
            "held_by": "none",
            "grasp_part": None,
            "stabilized_by": "none",
        }],
        "relations": [],
        "held_by": {"left": None, "right": None},
    }


def _kinematic_annotate_step(
    row: dict[str, Any],
    step: dict[str, Any],
    *,
    min_move_cm: float = 0.6,
    min_grip_delta_mm: float = 1.5,
) -> dict[str, Any]:
    """Deterministic proprioceptive + command kinematic state & boundary audit."""
    task = str(row.get("task") or "manipulation task")
    subtask = row.get("subtask")
    before_rs = (step.get("before") or {}).get("robot_state")
    before_state = _blind_before_state(task, subtask)
    target_short = before_state["objects"][0]["name"]

    action = step.get("action") or {"left": ["wait"], "right": ["wait"]}
    after_rs = (step.get("after") or {}).get("robot_state")

    active_arms: list[str] = []
    max_disp_cm = 0.0
    max_grip_delta = 0.0
    grip_events: dict[str, str] = {}

    for side in ("left", "right"):
        cmds = action.get(side) or ["wait"]
        if cmds != ["wait"]:
            active_arms.append(side)
        p_bef = _arm_pos_cm(before_rs, side)
        p_aft = _arm_pos_cm(after_rs, side)
        if p_bef is not None and p_aft is not None:
            disp = math.sqrt(sum((a - b) ** 2 for a, b in zip(p_aft, p_bef)))
            max_disp_cm = max(max_disp_cm, disp)
        else:
            for cmd in cmds:
                if isinstance(cmd, str) and cmd.startswith("move "):
                    val = abs(float(cmd.rsplit(" ", 1)[-1]))
                    max_disp_cm = max(max_disp_cm, val)
        g_bef = _arm_grip_mm(before_rs, side)
        g_aft = _arm_grip_mm(after_rs, side)
        dg = g_aft - g_bef
        if abs(dg) < 1e-4:
            for cmd in cmds:
                if isinstance(cmd, str) and cmd.startswith("grip "):
                    dg += float(cmd.rsplit(" ", 1)[-1])
        max_grip_delta = max(max_grip_delta, abs(dg))
        if dg <= -min_grip_delta_mm:
            grip_events[side] = "closing"
        elif dg >= min_grip_delta_mm:
            grip_events[side] = "opening"

    meaningful = bool(active_arms) and (max_disp_cm >= min_move_cm or max_grip_delta >= min_grip_delta_mm)
    outcome = "progressed" if meaningful else "no_visible_change"

    prim_arm = active_arms[0] if len(active_arms) == 1 else ("both" if len(active_arms) == 2 else "none")
    p_aft_active = _arm_pos_cm(after_rs, active_arms[0]) if active_arms else None

    held_after = "none"
    for side, ev in grip_events.items():
        if ev == "closing":
            held_after = side if held_after == "none" else "both"

    after_obj = {
        "name": target_short,
        "zone": None if p_aft_active is None else workspace_zone_from_pos_cm(p_aft_active),
        "pos_cm": None if p_aft_active is None else list(p_aft_active),
        "major_axis": None,
        "held_by": held_after,
        "grasp_part": "center" if held_after != "none" else None,
        "stabilized_by": "none",
    }
    rels_after = []
    if held_after in {"left", "right"}:
        rels_after.append([f"{held_after}_gripper", "grasping", target_short])
    elif prim_arm in {"left", "right"} and meaningful:
        rels_after.append([f"{prim_arm}_gripper", "approaching", target_short])

    if not meaningful:
        prim_summary = "stationary_hold (pseudo decision boundary filtered)"
    elif len(active_arms) == 2:
        prim_summary = f"simultaneous dual-arm maneuver ({', '.join(f'{k}:{v}' for k, v in grip_events.items()) or 'coordinated move'})"
    elif grip_events:
        side = active_arms[0]
        prim_summary = f"{side}_arm {grip_events[side]} gripper on {target_short} (disp={max_disp_cm:.1f} cm)"
    else:
        prim_summary = f"{active_arms[0]}_arm transport/align toward {target_short} (disp={max_disp_cm:.1f} cm)"

    return {
        "before_state": before_state,
        "after_state": {
            "subtask": subtask,
            "objects": [after_obj],
            "relations": rels_after,
            "held_by": {
                "left": target_short if held_after in {"left", "both"} else None,
                "right": target_short if held_after in {"right", "both"} else None,
            },
        },
        "primitive_summary": prim_summary,
        "transition": {
            "outcome_category": outcome,
            "failure_code": None,
            "intent_achieved": meaningful,
            "object_changes": [
                {
                    "object": target_short,
                    "change_type": "moved_or_grasped" if meaningful else "unchanged",
                    "summary": prim_summary,
                }
            ],
            "phase_transition": {
                "is_meaningful_decision_point": meaningful,
                "should_switch_action": bool(grip_events),
                "next_focus": str(subtask or task),
            },
        },
    }


def _encode_image_data_url(path_str: str) -> str:
    raw = Path(path_str).read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    mime = "image/png" if path_str.lower().endswith(".png") else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def _vlm_annotate_step(
    row: dict[str, Any],
    step: dict[str, Any],
    before_imgs: list[str],
    after_imgs: list[str],
    *,
    base_url: str,
    model: str,
    api_key: str,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = [
        {"type": "text", "text": f"TASK: {row.get('task')}\nSUBTASK: {row.get('subtask')}\nBEFORE 4 VIEWS:"},
    ]
    for p in before_imgs:
        content.append({"type": "image_url", "image_url": {"url": _encode_image_data_url(p)}})
    content.append(
        {
            "type": "text",
            "text": (
                f"BEFORE ROBOT STATE: {json.dumps((step.get('before') or {}).get('robot_state'))}\n"
                f"EXECUTED ACTION: {json.dumps(step.get('action'))}\n"
                f"AFTER ROBOT STATE: {json.dumps((step.get('after') or {}).get('robot_state'))}\n"
                "AFTER 4 VIEWS:"
            ),
        }
    )
    for p in after_imgs:
        content.append({"type": "image_url", "image_url": {"url": _encode_image_data_url(p)}})

    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 1024,
        "messages": [
            {"role": "system", "content": ANNOTATION_SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
    }
    norm_base = base_url.rstrip("/")
    if norm_base.endswith("/chat/completions"):
        url = norm_base
    elif norm_base.endswith("/v1"):
        url = f"{norm_base}/chat/completions"
    else:
        url = f"{norm_base}/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    raw_txt = str(body["choices"][0]["message"]["content"]).strip()
    if "</think>" in raw_txt:
        raw_txt = raw_txt.split("</think>", 1)[1].strip()
    if raw_txt.startswith("```"):
        lines = raw_txt.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            raw_txt = "\n".join(lines[1:-1]).strip()
    parsed = json.loads(raw_txt)
    out_cat = str((parsed.get("transition") or {}).get("outcome_category") or "uncertain")
    if out_cat not in OUTCOME_CATEGORIES:
        parsed.setdefault("transition", {})["outcome_category"] = "uncertain"
    return parsed


def annotate_evidence_files(
    inputs: list[Path],
    out_dir: Path,
    *,
    dataset_root: Path | None = None,
    annotator: str = "kinematics",
    base_url: str | None = None,
    model: str = "gpt-4o",
    api_key: str = "EMPTY",
    concurrency: int = 8,
    limit: int | None = None,
) -> dict[str, Any]:
    if annotator not in {"kinematics", "vlm", "openai"}:
        raise ValueError(f"Unknown annotator: {annotator!r}")
    blind = annotator == "kinematics"
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "world_state_records.jsonl"

    existing_ids: set[str] = set()
    if out_jsonl.is_file():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing_ids.add(str(json.loads(line)["sample_id"]))

    jobs: list[tuple[dict[str, Any], dict[str, Any], Path]] = []
    for src in inputs:
        files = sorted(src.rglob("*.jsonl")) if src.is_dir() else [src]
        for fpath in files:
            for line in fpath.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                steps = row.get("steps") or []
                for st in steps:
                    sid = f"{row['sample_id']}_s{st.get('step_index', 0)}"
                    if sid in existing_ids:
                        continue
                    jobs.append((row, st, fpath.parent))
                    if limit is not None and len(jobs) >= limit:
                        break
                if limit is not None and len(jobs) >= limit:
                    break

    def _run_one(item: tuple[dict[str, Any], dict[str, Any], Path]) -> dict[str, Any]:
        row, st, ev_dir = item
        sid = f"{row['sample_id']}_s{st.get('step_index', 0)}"
        bef_imgs = [_resolve_image_path(x, dataset_root, ev_dir) for x in ((st.get("before") or {}).get("images") or [])]
        aft_imgs = [_resolve_image_path(x, dataset_root, ev_dir) for x in ((st.get("after") or {}).get("images") or [])]

        if not blind:
            if not base_url:
                raise ValueError("--base-url is required for VLM annotation")
            ann = _vlm_annotate_step(row, st, bef_imgs, aft_imgs, base_url=base_url, model=model, api_key=api_key)
            label_src = "vlm_pseudo"
        else:
            ann = _kinematic_annotate_step(row, st)
            label_src = "kinematics_deterministic"

        ep_idx = row.get("episode_index")
        scene_id = str(row.get("scene_id") or (f"fineart_ep{int(ep_idx):05d}" if ep_idx is not None else row["sample_id"]))
        act_dict = st.get("action") or {"left": ["wait"], "right": ["wait"]}
        act_steps = act_dict.get("steps", [act_dict])
        return {
            "schema_version": "world_state_v1",
            "sample_id": sid,
            "episode_index": ep_idx,
            "scene_id": scene_id,
            "visual_domain": "real",
            "fork_group_id": None,
            "branch_id": "nominal",
            "branch_type": "nominal",
            "perturbation": None,
            "label_source": label_src,
            "provenance": {
                "pre_state_mode": "blind_pre_state" if blind else "posthoc_2A",
                "forward_safe_pre_state": blind,
                "annotator": "kinematics" if blind else "vlm",
            },
            "task": str(row.get("task") or ""),
            "subtask": row.get("subtask"),
            "primitive_summary": ann.get("primitive_summary"),
            "images_before": bef_imgs,
            "images_after": aft_imgs,
            "arms_before": (st.get("before") or {}).get("robot_state"),
            "arms_after": (st.get("after") or {}).get("robot_state"),
            "action_payload": {
                "progress": row.get("subtask") or ann.get("primitive_summary"),
                "steps": act_steps,
            },
            "before_state": ann["before_state"],
            "after_state": ann["after_state"],
            "transition": ann["transition"],
        }

    new_records: list[dict[str, Any]] = []
    if not blind and concurrency > 1:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_run_one, j) for j in jobs]
            for fut in as_completed(futs):
                new_records.append(fut.result())
        new_records.sort(key=lambda r: r["sample_id"])
    else:
        for j in jobs:
            new_records.append(_run_one(j))

    if new_records:
        with out_jsonl.open("a", encoding="utf-8") as out_f:
            for rec in new_records:
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    all_rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    outcomes = Counter(str((r.get("transition") or {}).get("outcome_category")) for r in all_rows)
    meaningful_cnt = sum(
        1 for r in all_rows if bool(((r.get("transition") or {}).get("phase_transition") or {}).get("is_meaningful_decision_point", True))
    )
    summary = {
        "annotator": annotator,
        "total_records": len(all_rows),
        "newly_annotated": len(new_records),
        "meaningful_decision_points": meaningful_cnt,
        "filtered_pseudo_decision_points": len(all_rows) - meaningful_cnt,
        "outcome_counts": dict(outcomes),
    }
    (out_dir / "annotation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", "--evidence", dest="inputs", nargs="+", type=Path, required=True, help="Evidence JSONL file(s) or directories")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dataset-root", type=Path, default=None)
    ap.add_argument("--annotator", choices=("kinematics", "vlm", "openai"), default="kinematics")
    ap.add_argument("--base-url", default=os.environ.get("WM_ANNOTATOR_BASE_URL"))
    ap.add_argument("--model", default=os.environ.get("WM_ANNOTATOR_MODEL", "gpt-4o"))
    ap.add_argument("--api-key", default=os.environ.get("WM_ANNOTATOR_API_KEY", "EMPTY"))
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    summary = annotate_evidence_files(
        args.inputs,
        args.out_dir,
        dataset_root=args.dataset_root,
        annotator=args.annotator,
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        concurrency=args.concurrency,
        limit=args.limit,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
