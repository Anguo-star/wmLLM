"""Read-only, per-parent projections of native logs, predictions and fork sidecars.

The source directory is the trust boundary. Review paths are provenance only.
Open images exclusively in get_frame, never while scanning episode metadata.
"""

from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import re
from collections import Counter
from pathlib import Path

ROLES = {"nominal": "A", "failure": "F", "continue": "B", "recovery": "R", "recovered_continue": "C"}
LEVELS = ("unverified", "observed", "physical")
RAW = ("online", "trajectory", "world_state_records")
SENSITIVE = re.compile(
    r"token|secret|password|credential|api[_-]?key|authorization|endpoint|base_url|path", re.IGNORECASE
)
PRIVATE_TEXT = re.compile(
    r"(?:\w+://|(?<![\w/])(?:[a-z]:)?[/\\]|\b(?:localhost|\d+\.\d+\.\d+\.\d+):)\S+"
    r"|(?:bearer\s+|\bsk-|(?:token|password|api[_-]?key|endpoint)\s*[:=]\s*)\S+",
    re.IGNORECASE,
)
AUDIT_KEYS = (
    "stage_id",
    "physical_facts",
    "failure_code",
    "stage_goal_met",
    "task_success",
    "outcome_category",
    "verification_level",
    "start_state_hash",
    "end_state_hash",
    "recovery_from_hash",
    "state_hash_profile",
    "recovery_budget",
    "budget_used",
    "continuation_success",
    "remaining_plan_id",
    "termination_reason",
    "execution_source",
    "intervention",
    "feedback",
    "error",
    "executed",
    "executed_steps",
    "requested_steps",
    "result",
    "diagnostic",
    "actual_after",
    "after_state",
    "measured_state",
    "recovery_result",
    "receipt",
)


def _pick(row, fields):
    return {k: row[k] for k in fields if k in row}


def _clean(value):
    if isinstance(value, dict):
        return {PRIVATE_TEXT.sub("[隐藏]", k): _clean(v) for k, v in value.items() if not SENSITIVE.search(k)}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, str):
        return PRIVATE_TEXT.sub("[隐藏]", value)
    return value


def _public(value):
    """Drop embedded annotations, including those on nested skills or arm readings."""
    from wmllm.eval.blind_shortcut import FUTURE

    if isinstance(value, dict):
        return {
            k: _public(v)
            for k, v in value.items()
            if not FUTURE.search(json.dumps({k: None}))
            and k not in ("evidence", "review", "verdict", "result")
        }
    if isinstance(value, list):
        return [_public(v) for v in value]
    return None if isinstance(value, str) and FUTURE.search(value) else value


def _digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _safe(root, relative):
    if (
        not isinstance(relative, str)
        or not relative
        or "\\" in relative
        or ":" in relative
        or Path(relative).is_absolute()
        or ".." in Path(relative).parts
    ):
        raise ValueError("需要批次内相对路径")
    path = root / relative
    if path.resolve() != path or root not in path.parents:
        raise ValueError("拒绝越界路径或符号链接")
    return path


def _json(path):
    if not path.is_file():
        return {}
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict):
        raise TypeError("批次摘要格式错误")
    return data


class _Pack:
    def __init__(self, source):
        self.root = Path(source).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("请选择批次目录")
        manifest = _safe(self.root, "run.json")
        self.folders = []
        if manifest.exists():
            for step in _json(manifest)["steps"]:
                if step.get("status") != "completed":
                    continue
                if not re.fullmatch(r"[\w-]+", step["id"]):
                    raise ValueError("步骤目录无效")
                folder = _safe(self.root, step["id"])
                if folder.is_dir():
                    self.folders.append(folder)
            if not self.folders:
                raise ValueError("没有已完成的步骤")
        else:
            self.folders.append(self.root)

    def rows(self, kind):
        for folder in self.folders:
            path = _safe(folder, kind + ".jsonl")
            if path.is_file():
                with path.open(encoding="utf-8") as stream:
                    for line in stream:
                        if line.strip():
                            yield folder, json.loads(line)

    def gate(self):
        for folder in reversed(self.folders):
            report = _json(_safe(folder, "blind_gate.json"))
            if report:
                return _clean(
                    _pick(
                        report,
                        (
                            "status",
                            "policy_version",
                            "sample_count",
                            "independent_parent_count",
                            "warnings",
                            "blocking_reasons",
                            "input_digest",
                            "reference_digest",
                        ),
                    )
                )
        return {"status": "not_applicable"}

    def frames(self, folder, names):
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
        ids = []
        for name in names or []:
            path = _safe(folder, name)
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                raise ValueError("无效的图片后缀")
            ids.append(path.relative_to(self.root).as_posix())
        return ids


def get_frame(source, frame_id, *, thumbnail=True):
    pack = _Pack(source)
    path = _safe(pack.root, frame_id)
    if not any(folder in path.parents for folder in pack.folders) or not path.is_file():
        raise ValueError("图片不在已完成的步骤内")
    formats = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}
    fmt = formats.get(path.suffix.lower())
    if not fmt:
        raise ValueError("无效的图片后缀")
    from PIL import Image

    # Re-encode to discard EXIF, comments and trailing data.
    data = io.BytesIO()
    with Image.open(path, formats=[fmt]) as im:
        if im.width * im.height > 32_000_000 or getattr(im, "n_frames", 1) != 1:
            raise ValueError("图片过大或包含多帧")
        if thumbnail:
            im.thumbnail((480, 320))
        image = im.convert("RGB")
        image.info.clear()
        image.save(data, format=fmt)
    mime = "image/" + fmt.lower()
    url = "data:" + mime + ";base64," + base64.b64encode(data.getvalue()).decode("ascii")
    return {"frame_id": frame_id, "mime_type": mime, "data_url": url}


def _parent(row):
    scene = next((key[6:] for key in row.get("aliases", []) if key.startswith("scene:")), None)
    return str(
        row.get("parent_episode_id")
        or row.get("parent_id")
        or row.get("episode_id")
        or row.get("scene_id")
        or scene
        or row.get("fork_group_id")
        or row.get("record_id")
        or ""
    )


def _page(items, cursor, limit):
    start = int(cursor or 0)
    if start < 0 or not 1 <= limit <= 500:
        raise ValueError("分页范围无效")
    end = start + limit
    return items[start:end], str(end) if end < len(items) else None


def list_episodes(source, *, cursor=None, limit=50):
    pack = _Pack(source)
    index = {}
    for kind in (*RAW, "fork_segments", "episodes", "review"):
        for _, row in pack.rows(kind):
            parent = _parent(row)
            if parent:
                item = index.setdefault(parent, {"parent_id": parent, "task": "", "sources": []})
                if kind not in item["sources"]:
                    item["sources"].append(kind)
                if not item["task"]:
                    item["task"] = row.get("task", "")
    episodes, next_cursor = _page(list(index.values()), cursor, limit)
    return {"episodes": _clean(episodes), "next_cursor": next_cursor, "blind_gate": pack.gate()}


def _review_data(pack, parent, source_keys):
    reviews = {}
    for folder, r in pack.rows("review"):
        if _parent(r) == parent or r.get("row_sha256") in source_keys:
            reviews[r.get("row_sha256") or _digest(r)] = (folder, r)
    ids = {v for _, r in reviews.values() for v in r.get("inputs", {}).values()}
    evidence = {}
    keys = reviews.keys() | source_keys
    for _, item in pack.rows("evidence"):
        if item.get("row_sha256") in keys or item.get("input_id") in ids or _parent(item) == parent:
            for ref in ("row_sha256", "input_id"):
                if item.get(ref):
                    evidence[item[ref]] = item
    exported = set()
    if ids:
        for name in ("sft_chat", "sft_posthoc"):
            for folder, row in pack.rows(name):
                messages = row.get("messages", [])
                if messages and messages[-1]["role"] == "assistant":
                    key = _digest({"images": row["images"], "messages": messages[:-1]})
                    if key in ids:
                        exported.add((folder, key, messages[-1]["content"]))
    return reviews, evidence, exported


def _targets(row, folder, record, exported):
    proposals, notes = [], []
    for p in record.get("proposals", []):
        key = record.get("inputs", {}).get(p["kind"])
        approved = p.get("verdict") == "approved"
        emitted = approved and (folder, key, p["answer"]) in exported
        status = (
            "exported"
            if emitted
            else {"approved": "approved", "rejected": "rejected", "pending": "pending_review"}.get(
                p.get("verdict"), "candidate"
            )
        )
        proposals.append(
            dict(
                _pick(p, ("kind", "answer", "proposal_id")),
                input_id=key,
                status=status,
                approved=approved,
                exported=emitted,
            )
        )
        notes.append(_pick(p, ("proposal_id", "reviewer", "verdict", "evidence")))
    reply = _pick(
        row.get("decision") or {}, ("observation", "expectation", "previous_check", "basis", "action")
    )
    reply = reply or record.get("reply")
    status = "raw_model_reply" if reply else "evidence_only"
    if record.get("action_candidate"):
        status = "candidate"
    for state in ("rejected", "pending_review", "approved", "exported"):
        if any(p["status"] == state for p in proposals):
            status = state
    return {
        "status": status,
        "raw_model_reply": reply,
        "proposals": proposals,
        "approved": any(p["approved"] for p in proposals),
        "exported": any(p["exported"] for p in proposals),
    }, notes


def _visible(pack, folder, row, kind, previous, *, skill_prediction=False):
    before = row.get("before") or {}
    paths = row.get("images_before") or before.get("images")
    visible = {
        "task": row.get("task", ""),
        "images_before": pack.frames(folder, paths),
        "readings": _pick(before, ("step", "actual", "grip")),
    }
    if kind == "PREDICT":
        arms = row.get("arms_before") or {}
        visible["readings"] = {
            k: _pick(v, ("position_mm", "quaternion_xyzw", "carriage_mm"))
            for k, v in arms.items()
            if k in ("left", "right") and isinstance(v, dict)
        }
        execution = row.get("ee_delta_execution") or {}
        requested = execution.get("requested_action") or {}
        if "steps" in requested and not skill_prediction:
            visible["command"] = {
                "steps": requested["steps"],
                "move_unit": execution.get("position_unit"),
                "rotate_unit": "deg",
                "grip_delta_unit": "mm",
            }
        else:
            visible.update(_pick(row, ("candidate_skills", "candidate_action", "command")))
            if row.get("action_payload") and "candidate_skills" not in visible:
                visible["candidate_action"] = row["action_payload"]
    elif kind == "POSTHOC":
        visible["recorded_action"] = row.get("action")
        visible = _public(visible)
        visible["images_after"] = pack.frames(
            folder, row.get("after", {}).get("images") or row.get("images_after")
        )
        return _clean(visible)
    elif kind == "DECIDE":
        if "grip_mm" in before:
            visible["readings"]["grip"] = before["grip_mm"]
        visible.update(_pick(row, ("opening_mm", "gripper_measurement")))
        if previous:
            feedback = _pick(
                previous.get("feedback", {}), ("ticks", "error", "warning", "diagnosis", "preview")
            )
            visible["previous"] = dict(feedback, action=previous.get("decision", {}).get("action"))
            prior = list(previous.get("before", {}).get("images", {}).values())
            current = list(before.get("images", {}).values())
            captured = (row.get("model_input") or {}).get("images")
            if prior and previous.get("executed") and captured == prior + current:
                visible["history_images"] = pack.frames(folder, prior)
    return _clean(_public(visible))


def _branch_map(segments):
    # Branch IDs in fork_v1 are local to a comparison, e.g. several independent 'F's.
    counts = Counter(s["branch_id"] for s in segments)
    names = {}
    for s in segments:
        key = s.get("comparison_id", ""), s["branch_id"]
        names[key] = ":".join(key) if counts[key[1]] > 1 else key[1]
    branches = {}
    for s in segments:
        cid = s.get("comparison_id", "")
        branch = names[cid, s["branch_id"]]
        parent = names.get((cid, s.get("parent_branch_id")))
        branches[branch] = {
            **s,
            "branch_id": branch,
            "parent_branch_id": parent,
            "lane": ROLES.get(s.get("branch_role"), s["branch_id"]),
        }
    return branches


def _branch_for(row, branches):
    """Split replayed native trajectories into the actual F/B and R/C windows."""
    episode = row.get("episode_id")
    turn = row.get("turn", 1)
    change = (row.get("change") or {}).get("turn")
    if episode and change:
        if turn < change:
            return "prefix" if episode == row.get("parent_episode_id") else None
        if episode + ":F" in branches:
            return episode + (":F" if turn == change or episode + ":B" not in branches else ":B")
        repair = branches.get(episode + ":R")
        if repair:
            if turn == change:
                return None
            return episode + (":R" if turn <= change + repair["budget_used"] else ":C")
    branch = str(row.get("branch_id") or row.get("branch") or episode or row.get("record_id") or "A")
    qualified = f"{row.get('comparison_id')}:{branch}"
    return qualified if qualified in branches else branch


def _prepared(pack, reviews):
    """Question packs can be inspected without accessing their original absolute paths."""
    wanted = {}
    for key, (folder, record) in reviews.items():
        for task in ("predict", "decide", "posthoc", "describe"):
            qid = record.get("inputs", {}).get(task)
            if qid:
                wanted.setdefault((folder, task, qid), []).append(key)
                break
    for task in sorted({k[1] for k in wanted}):
        for folder, q in pack.rows(task):
            for key in wanted.get((folder, task, q["input_id"]), []):
                r = reviews[key][1]
                prompt = q["messages"][-1]["content"].replace("<image>", "").strip()
                try:
                    state = json.loads(prompt)
                except ValueError:
                    state = {}
                if not isinstance(state, dict):
                    state = {}
                count = state.get("before_count", len(q["images"])) if task == "posthoc" else len(q["images"])
                row = {
                    **_pick(
                        r,
                        (
                            "branch",
                            "episode_id",
                            "parent_episode_id",
                            "change",
                            "turn",
                            "images_after",
                            "record_id",
                        ),
                    ),
                    "task": state.get("task", prompt if task == "decide" else ""),
                    "images_before": q["images"][:count],
                    "before": _pick(state, ("step", "actual", "grip_mm")),
                    "action": state.get("recorded_action"),
                    "arms_before": state.get("arms", {}),
                    **_pick(state, ("command", "candidate_action", "candidate_skills")),
                }
                yield folder, row, task.upper(), key


def _turns(pack, parent, branches):
    episodes = {r["episode_id"]: r for _, r in pack.rows("episodes") if _parent(r) == parent}
    for folder in pack.folders:
        summary = _json(_safe(folder, "summary.json"))
        entries = summary.get("episodes")
        for entry in entries if isinstance(entries, list) else []:
            if isinstance(entry, dict) and _parent(entry) == parent and "episode_id" in entry:
                episodes.setdefault(entry["episode_id"], entry)
    sources = []
    seen = set()
    for name, task in zip(RAW, ("DECIDE", "POSTHOC", "PREDICT")):
        for folder, row in pack.rows(name):
            if _parent(row) == parent:
                key = _digest(row)
                sources.append((folder, row, task, key))
                seen.add(key)
    reviews, evidence, exported = _review_data(pack, parent, seen)
    sources.extend(_prepared(pack, {k: reviews[k] for k in reviews if k not in seen}))
    # Legacy simulate emits skill PREDICT targets directly, without a human verdict.
    synthetic = {}
    if any(task == "PREDICT" for _, _, task, _ in sources):
        for folder, sample in pack.rows("sft_chat"):
            if sample.get("sample_type") == "counterfactual_predict" and _parent(sample) == parent:
                synthetic[folder, sample["sample_id"]] = sample["messages"][-1]["content"]
    previous = {}
    shown = set()
    for folder, row, task, key in sources:
        episode, turn = row.get("episode_id"), row.get("turn", 1)
        branch = _branch_for(row, branches)
        if branch is None:
            continue
        shown.add(branch)
        segment = branches.get(branch, {})
        reviewed_at, record = reviews.get(key, (folder, {}))
        synthetic_id = f"{row.get('scene_id')}_predict_{branch}"
        answer = synthetic.get((folder, synthetic_id)) if task == "PREDICT" else None
        visible = _visible(
            pack, folder, row, task, previous.get((episode, turn - 1)), skill_prediction=answer is not None
        )
        if task == "DECIDE":
            previous[episode, turn] = row
        target, notes = _targets(row, reviewed_at, record, exported)
        if answer is not None:
            target.update(status="exported", exported=True)
            target["proposals"].append(
                {
                    "kind": "predict",
                    "status": "exported",
                    "approved": False,
                    "exported": True,
                    "answer": answer,
                }
            )
        execution = row.get("ee_delta_execution") or {}
        after = row.get("images_after") or execution.get("images_after") or row.get("after", {}).get("images")
        if after:
            frames = pack.frames(folder, after)
        else:
            frames = pack.frames(reviewed_at, record.get("images_after"))
        audit = {}
        for item in (row, row.get("transition") or {}, execution, record, segment):
            audit.update(_pick(item, AUDIT_KEYS))
        if "stage_goal_met" not in audit and audit.get("physical_facts"):
            audit["stage_goal_met"] = audit["physical_facts"].get("stage_goal_met")
        audit.setdefault("verification_level", "unverified")
        audit.update(images_after=frames, reviews=notes)
        proof = evidence.get(key) or evidence.get(record.get("inputs", {}).get("posthoc"))
        if proof:
            audit["evidence"] = _pick(proof, ("status", "facts", "reasons", "source_annotation", "evidence"))
        if episode in episodes:
            audit["episode"] = _pick(
                episodes[episode],
                (
                    "category",
                    "simulator_success",
                    "task_success",
                    "mode",
                    "turns",
                    "execution_errors",
                    "rejections",
                    "handoffs",
                ),
            )
        yield _projection(branch, turn, task, visible, target, audit, segment)
    for branch, segment in branches.items():
        if branch not in shown:
            # A summary segment does not prove any model was invoked.
            yield _projection(
                branch,
                segment.get("turn", 1),
                "EVIDENCE",
                {},
                {"status": "evidence_only", "approved": False, "exported": False},
                _pick(segment, AUDIT_KEYS),
                segment,
            )


def _projection(branch, turn, task, visible, target, audit, segment):
    return _clean(
        {
            "branch_id": branch,
            "turn": turn,
            "task_type": task,
            "lane": segment.get("lane", branch),
            "parent_branch_id": segment.get("parent_branch_id"),
            "comparison_id": segment.get("comparison_id"),
            "input_id": _digest([task, visible]) if visible else None,
            "model_visible": visible,
            "supervision_target": target,
            "audit_evidence": audit,
        }
    )


def get_timeline(source, parent_id, *, cursor=None, limit=100):
    pack = _Pack(source)
    parent = str(parent_id)
    branches = _branch_map([r for _, r in pack.rows("fork_segments") if _parent(r) == parent])
    turns = list(_turns(pack, parent, branches))
    if not turns:
        raise ValueError("找不到对应的父 Episode")
    levels = [item.get("verification_level", "unverified") for item in branches.values()]
    if not levels:
        levels = [
            t["audit_evidence"]["verification_level"]
            for t in turns
            if t["audit_evidence"].get("verification_level") in ("physical", "observed")
        ]
    for folder in pack.folders:
        summary = _json(_safe(folder, "summary.json"))
        if summary.get("parent_episode_id") == parent and summary.get("verification_level") in LEVELS:
            levels.append(summary["verification_level"])
    for item in turns:
        branch = item["branch_id"]
        if branch not in branches:
            branches[branch] = _pick(item, ("branch_id", "lane", "parent_branch_id"))
    page, next_cursor = _page(turns, cursor, limit)
    results = {}
    for segment in branches.values():
        if segment.get("lane") in ("A", "B", "C") and segment.get("continuation_success") is not None:
            outcomes = results.setdefault(segment.get("comparison_id"), {})
            outcomes[segment["lane"]] = segment["continuation_success"]
    for item in page:
        if item["comparison_id"] in results:
            item["audit_evidence"]["continuations"] = results[item["comparison_id"]]
    return {
        "parent_id": _clean(parent),
        "turns": page,
        "next_cursor": next_cursor,
        "branches": [
            _clean(
                _pick(
                    s,
                    (
                        "branch_id",
                        "lane",
                        "parent_branch_id",
                        "branch_role",
                        "comparison_id",
                        "stage_id",
                        "verification_level",
                        "continuation_success",
                    ),
                )
            )
            for s in branches.values()
        ],
        "verification_level": min(levels, key=LEVELS.index, default="unverified"),
        "blind_gate": pack.gate(),
    }


def get_turn(source, parent_id, branch_id, turn):
    cursor = None
    while True:
        data = get_timeline(source, parent_id, cursor=cursor, limit=500)
        for item in data["turns"]:
            if item["branch_id"] == branch_id and item["turn"] == int(turn):
                return item
        cursor = data["next_cursor"]
        if cursor is None:
            raise ValueError("找不到对应的分支或轮次")


def frame_ids(partition):
    return [
        name for key in ("history_images", "images_before", "images_after") for name in partition.get(key, [])
    ]


def render_static_html(timeline, *, frames=None):
    """Inert, self-contained single-episode view. No remote images or executable payloads."""

    def text(value):
        return html.escape(json.dumps(value, ensure_ascii=False, indent=2))

    output = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        (
            "<title>轨迹审核</title><style>body{max-width:1200px;margin:auto;padding:1em;font:15px system-ui}"
            "article{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(min(310px,100%),1fr))}"
            "section,details{padding:1em;border-top:4px solid #3583cb;background:#eef6ff;min-width:0}"
            "section+section{background:#ecfaf2;border-color:#1e9154}details{background:#fff4e4;border-color:#cc741d}"
            "pre{white-space:pre-wrap;overflow-wrap:anywhere}img{max-width:100%}</style>"
        ),
        f"<h1>轨迹审核 · {html.escape(timeline['parent_id'])}</h1>",
        f"<p>{html.escape(timeline['verification_level'])} · 盲猜门禁 {html.escape(timeline['blind_gate']['status'])}</p>",
    ]
    for turn in timeline["turns"]:
        output.append(
            f"<h2>{html.escape(turn['lane'])} · 第 {int(turn['turn'])} 轮 · {html.escape(turn['task_type'])}</h2><article>"
        )
        for key, label in (
            ("model_visible", "模型当轮可见"),
            ("supervision_target", "模型监督目标"),
            ("audit_evidence", "仅供审核的未来证据"),
        ):
            tag = "details" if key == "audit_evidence" else "section"
            title = "summary" if tag == "details" else "strong"
            output.append(f"<{tag}><{title}>{label}</{title}>")
            if key == "supervision_target":
                approved = "是" if turn[key].get("approved") else "否"
                exported = "是" if turn[key].get("exported") else "否"
                output.append(f"<p>已批准 {approved} · 本次实际导出 {exported}</p>")
            for frame in frame_ids(turn[key]):
                url = (frames or {}).get(frame, {})
                if isinstance(url, dict):
                    url = url.get("data_url", "")
                if re.fullmatch(r"data:image/(?:jpeg|png|webp);base64,[a-zA-Z0-9+/=]+", url):
                    output.append(f'<img alt="画面" loading="lazy" src="{url}">')
            output.append(f"<pre>{text(turn[key])}</pre></{tag}>")
        output.append("</article>")
    return "".join(output) + "</html>"
