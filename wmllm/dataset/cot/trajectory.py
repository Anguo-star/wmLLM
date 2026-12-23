"""Record or import action windows. Nothing in this module executes a command.

Each JSONL row has environment (sim/real), task, action, before and after.
Both frames carry a nonnegative step and a camera-to-relative-image mapping.
An optional receipt describes what ran. Elapsed steps alone do not establish
execution, a task result or an operator's intent.
"""

import io
import json
from hashlib import sha256
from pathlib import Path

from PIL import Image

from .evidence import complete_views, number, retrospective
from .forks import read_fork_segments, write_fork_segments
from .records import public


def aliases(row):
    env = row.get("environment")
    if env not in ("sim", "real"):
        raise ValueError("轨迹须标明 environment 为 sim 或 real")
    keys = []
    for field in ("episode_id", "parent_episode_id"):
        if field in row:
            keys.append(f"trajectory:{env}:" + public(row[field]))
    if env == "sim" and str(row.get("layout_id")).startswith("trossen:"):
        keys.append(public(row["layout_id"]))
    for field, prefix in (
        ("layout_id", "layout:"),
        ("source_layout_id", "layout:"),
        ("source_scene_id", "scene:"),
    ):
        if row.get(field) is not None:
            keys.append(prefix + public(row[field]))
    if row.get("source_episode_index") is not None:
        keys.append("fineart:" + str(int(row["source_episode_index"])))
    return keys


def save_frame(root, data, *, png=None):
    """Verify a single encoded frame and store its original bytes by content."""
    if not isinstance(data, bytes):
        raise TypeError("采集图片须为 JPEG 或 PNG 字节")
    if png is None:
        png = data.startswith(b"\x89PNG\r\n\x1a\n")
    name = "images/" + sha256(data).hexdigest() + (".png" if png else ".jpg")
    path = root / name
    if not path.exists():
        with Image.open(io.BytesIO(data), formats=["PNG" if png else "JPEG"]) as im:
            if getattr(im, "n_frames", 1) != 1:
                raise ValueError("轨迹图片须为单帧")
            im.load()
        with path.open("xb") as stream:
            stream.write(data)
    return name


def image_path(source, name):
    """Keep imported frames inside the selected recording, including after symlinks."""
    if not isinstance(name, str) or "\\" in name:
        raise ValueError("轨迹图片须使用相对路径")
    relative = Path(name)
    if (
        relative.anchor
        or ".." in relative.parts
        or relative.suffix.lower() not in (".jpg", ".jpeg", ".png")
    ):
        raise ValueError("轨迹图片须使用包内 JPEG 或 PNG 相对路径")
    path = source.parent.resolve() / relative
    if path.resolve() != path or not path.is_file():
        raise ValueError("轨迹图片缺失或使用了链接")
    return path


def _action(value):
    """Accept controller text, vectors and structured commands as inert data."""
    if isinstance(value, str):
        return public(value)
    if not isinstance(value, (dict, list)) or not value:
        raise ValueError("轨迹缺少动作")
    entries = value.items() if isinstance(value, dict) else enumerate(value)
    for key, item in entries:
        if isinstance(key, str) and public(key).casefold() in {
            "answer",
            "analysis",
            "cot",
            "reasoning",
            "retrospective",
            "observation",
            "decision",
            "expectation",
            "feedback",
            "result",
            "messages",
            "task_success",
            "success",
            "outcome",
        }:
            raise ValueError("动作中不能混入推理或结果")
        if item is not None and not isinstance(item, (int, float)):
            _action(item)
    return value


def _state(row):
    before, after = row["before"], row["after"]
    start, end = before["step"], after["step"]
    if type(start) is not int or type(end) is not int or not 0 <= start <= end:
        raise ValueError("轨迹前后步号无效")
    if "turn" in row and (type(row["turn"]) is not int or row["turn"] < 1):
        raise ValueError("轨迹轮次须为正整数")
    t0, t1 = before.get("time"), after.get("time")
    if (t0 is not None or t1 is not None) and not (
        number(t0) and number(t1) and t0 <= t1
    ):
        raise ValueError("轨迹前后时间无效")
    first, last = before["images"], after["images"]
    if (
        not isinstance(first, dict)
        or not first
        or not isinstance(last, dict)
        or first.keys() != last.keys()
        or "expected_views" in row
        and not complete_views(row)
    ):
        raise ValueError("轨迹前后视角不完整或不一致")
    views = sorted(first)
    if any(public(view) != view for view in views):
        raise ValueError("轨迹相机名无效")

    action = _action(row["action"])
    feedback = row.get("feedback", {})
    if not isinstance(feedback, dict):
        raise TypeError("轨迹回执须为对象")
    ticks = feedback.get("ticks")
    if "ticks" in feedback and (type(ticks) is not int or ticks != end - start):
        raise ValueError("轨迹回执与前后步号不一致")
    if "executed" in row and row["executed"] is not (end > start):
        raise ValueError("轨迹执行标记与前后步号不一致")
    if end == start and row.get("executed") is not False and ticks != 0:
        raise ValueError("轨迹需要递增的步号或明确的未执行回执")
    if end > start and (
        feedback.get("preview")
        or isinstance(action, str)
        and (action == "stop" or action.startswith(("check ", "plan ")))
    ):
        raise ValueError("预演或停止不能作为已执行的动作")

    state = {"environment": row["environment"], "start_step": start, "end_step": end}
    state.update(views=views, before_count=len(views), recorded_action=action)
    if "executed" in row:
        state["executed"] = row["executed"]
    if ticks is not None:
        state["ticks"] = ticks
    if feedback.get("error"):
        state["error"] = public(feedback["error"])
    return state


def window(row, images, record):
    """Build the public question fields independently of the review-only metadata."""
    state = _state(row)
    record.update(
        mode="action_only",
        environment=state["environment"],
        start_step=state["start_step"],
        end_step=state["end_step"],
    )
    for key in (
        "episode_id",
        "parent_episode_id",
        "offset",
        "change",
        "layout_id",
        "turn",
        "question_id",
        "feedback",
        "executed",
    ):
        if key in row:
            record[key] = row[key]
    for phase in ("before", "after"):
        for key in ("time", "actual", "grip"):
            if row[phase].get(key) is not None:
                record[f"{key}_{phase}"] = row[phase][key]
    text = retrospective(row.get("retrospective"))
    if text:
        record["retrospective"] = text

    prior = images([row["before"]["images"][k] for k in state["views"]])
    record["images_after"] = images([row["after"]["images"][k] for k in state["views"]])
    return prior + record["images_after"], state


def trajectory_forks(source):
    """Optional checked lineage, separate from the observation and episode identity."""
    path = Path(source).with_name("fork_segments.jsonl")
    return read_fork_segments(path) if path.exists() else []


def write_trajectory(directory, rows, *, fork_segments=None):
    """Stream windows with camera -> JPEG/PNG bytes to a new directory.

    Return the published JSONL path. An interrupted writer leaves its images
    and partial manifest outside the catalog for inspection.
    """
    root = Path(directory)
    root.mkdir(parents=True)
    (root / "images").mkdir()
    pending = root / ".trajectory.partial"
    with pending.open("x", encoding="utf-8") as stream:
        for line, row in enumerate(rows, 1):
            try:
                item = dict(row)
                aliases(item)
                public(item["task"])
                _state(item)
                for phase in ("before", "after"):
                    frame = item[phase]
                    names = {
                        view: save_frame(root, data)
                        for view, data in frame["images"].items()
                    }
                    item[phase] = dict(frame, images=names)
                stream.write(
                    json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n"
                )
            except (KeyError, ValueError, TypeError, OSError) as exc:
                raise ValueError(f"第 {line} 行轨迹无效，{exc}") from exc
        if not stream.tell():
            raise ValueError("没有可采集的动作轨迹")
    if fork_segments is not None:
        write_fork_segments(root / "fork_segments.jsonl", fork_segments)
    return pending.rename(root / "trajectory.jsonl")
