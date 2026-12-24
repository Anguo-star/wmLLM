"""Refresh the visible SPAR samples and interactive review data. Edit the report directly in docs/sft.html."""

import argparse
import base64
import copy
import json
import math
import re
from collections import Counter
from html import escape
from pathlib import Path

from scipy.spatial.transform import Rotation

from tools.data.check_spar_template import checked_spans, load_train_template
from wmllm.dataset.spar import compact, read_image, sample, windows
from wmllm.protocols.robot_profile import ARMS
from wmllm.protocols.robot_system_prompt import prompt_revision

ROOT = Path(__file__).resolve().parents[2]
RECIPE = "configs/training/sft/spar/local_test_debug.yaml"
PROMPT_FILES = {
    "模板": "configs/protocols/action/eef_primitives_v1/system.template.txt",
    "本体": "configs/protocols/robots/agibot.yaml",
    "全本体": "configs/protocols/robots/spar.yaml",
    "原语": "configs/protocols/action/eef_primitives_v1/actions.yaml",
    "任务": "configs/protocols/action/eef_primitives_v1/tasks.yaml",
}

CASES = (
    ("control", 17, 2, "右手收笔"),
    ("control", 21, 1, "擀面团"),
    ("control", 79, 0, "双手折短裤"),
    ("control", 33, 2, "转动钥匙"),
    ("rotation", 1, 0, "转轴增强"),
    ("idm", 10, 0, "原生 IDM"),
)


def locate(shard, kind, row, doc_id):
    with (shard / f"{kind}.jsonl").open(encoding="utf-8") as source:
        for line in source:
            doc = json.loads(line)
            if (doc["row"], doc["doc"]) == (row, doc_id):
                return doc
    raise ValueError(f"Missing {kind} {row}/{doc_id}")


def encode(template, messages, refs, images, store):
    media = [read_image(images, ref) for ref in refs]
    for item, (_, _, digest) in zip(media, refs, strict=True):
        if digest not in store:
            store[digest] = base64.b64encode(item["bytes"]).decode("ascii")
    length, spans = checked_spans(template, {"messages": copy.deepcopy(messages), "images": media})
    return {"messages": messages, "images": [r[2] for r in refs], "spans": spans, "tokens": length}


def roundtrip(t, side):
    current = Rotation.from_euler("xyz", t["state"][side]["rpy_deg"], degrees=True)
    axes = ("roll", "pitch", "yaw")
    delta = [t["delta"][side + "_arm"][a] for a in axes]
    start = t["state"][side]["rpy_deg"]
    target = Rotation.from_euler("xyz", [math.radians(v) + d for v, d in zip(start, delta)])
    actual = current
    for cmd in t["step"][side]:
        if cmd.startswith("rotate"):
            _, axis, v = cmd.split()
            actual = Rotation.from_euler("xyz"[axes.index(axis)], float(v), degrees=True) * actual
    return round(math.degrees((actual * target.inv()).magnitude()), 5)


def export(args):
    template = load_train_template(args.model.resolve(), model_type=args.model_type, template_type=args.template)
    shard = next(args.data.glob("chunk_0000_*"))
    totals = Counter()
    reports = []
    for f in args.reports:
        report = json.loads(f.read_text())
        if report["total_rows"] != report["stats"]["rows"]:
            raise ValueError("Incomplete shard")
        reports.append(report)
        totals.update(report["views_at_4_turns_horizon_3"])
    result = {"shard": shard.name, "reports": reports, "counts": totals, "cases": [], "jpeg": {},
                  "protocol_revision": prompt_revision()}
    with (args.shards_root / shard.name / "part-0000_frames.bin").open("rb") as images:
        for kind, row, index, title in CASES:
            doc = locate(shard, kind, row, index)
            doc["turns"] = doc["turns"][:4]
            doc["title"] = title
            doc["samples"] = {}
            for turn in doc["turns"]:
                turn["error_deg"] = {side: roundtrip(turn, side) for side in ARMS}
            views = ["idm"] if kind == "idm" else ["control", "future_action", "next_state", "transition_idm"]
            for view in views:
                result_rows = []
                for chunk in windows(doc, view, 4, 3):
                    messages, refs = sample(doc, view, chunk)
                    result_rows.append(encode(template, messages, refs, images, result["jpeg"]))
                if not result_rows:
                    raise ValueError(f"Missing {view} at {row}")
                doc["samples"][view] = result_rows
            result["cases"].append(doc)
    return result


VIEWS = {
    "control": ("多轮控制", "每轮重新看三张图和双臂状态，再给一条命令。下面展示前两轮。"),
    "future_action": ("未来动作", "只看 t0 三张图、任务和状态，一次给出三步。"),
    "next_state": ("下一状态", "给定 t0 图像、任务、实测状态和命令，预测 t1 实测值。"),
    "transition_idm": ("同窗 IDM", "看 t0、t1 共六张图和 t0 状态，反推命令。输入不含任务和 t1 状态。"),
    "idm": ("原生 IDM", "前后三视角图像和起点状态 → 记录中的命令。独立文档。"),
}
CAMERAS = {"head": "头部相机", "left_wrist": "左腕相机", "right_wrist": "右腕相机"}


def raw_sample(row, start):
    """Show actual template inputs and labels even in a script-free preview."""
    parts = [f'<div class="raw-sample"><h3>起点 t{start}　·　{row["tokens"]} tokens</h3>']
    for message in row["messages"]:
        role = message["role"]
        color = "green" if role == "assistant" else "blue"
        parts.append(f'<b class="{color}">{escape(role)}</b>'
                     f'<pre>{escape(message["content"], quote=False)}</pre>')
    parts.append('<b>Swift 监督区间　[start, stop)</b>')
    for span in row["spans"]:
        parts.append(f'<pre>[{span["start"]}, {span["stop"]})　{escape(span["text"], quote=False)}</pre>')
    return "".join(parts) + "</div>"


def static_case(case, index, jpeg):
    title = f'真实样本 {index:02d}　{escape(case["title"])}'
    source = f'分片 0000　/　行 {case["row"]}　/　文档 {case["doc"]}'
    body = [f'<div class="row"><h2>{title}</h2><small>{source}</small></div>']
    if case["task"]:
        body.append(f'<p class="task">{escape(case["task"])}</p>')
    galleries = []
    for turn in case["turns"]:
        for name, (_, _, digest) in zip(turn["names"], turn["frames"], strict=True):
            if not galleries or len(galleries[-1]) == 3:
                galleries.append([])
            t = len(galleries) - 1
            label = f't{t} · {CAMERAS[name.split(":")[-1]]}'
            galleries[-1].append(
                f'<figure><img alt="{label}" data-frame="{digest}" src="data:image/jpeg;base64,{jpeg[digest]}">'
                f'<figcaption>{label}</figcaption></figure>')
    frames = ['<div class="gallery">' + "".join(group) + "</div>" for group in galleries]
    body.append(frames[0])
    start = case["turns"][0]["state"]
    arms = "　·　".join(f'{title} {compact(start[key]["position_cm"])} cm，开度 {start[key]["measured_opening"]:g}'
                       for title, key in (("左手", "left"), ("右手", "right")))
    body.append(f'<p class="note"><b class="blue">t0 实测</b>　{escape(arms)}</p>')
    for key, name in (("left", "左爪"), ("right", "右爪")):
        delta = case["turns"][0]["delta"][key + "_gripper"]["width"]
        if not delta:
            continue
        widths = [t["state"][key]["measured_opening"] * case["width_cm"] for t in case["turns"]]
        readings = "　".join(f"t{n} 实测 {w:g} cm" for n, w in enumerate(widths))
        body.append(f'<p class="inset">{name}　t0 源命令 {delta:+g} cm，目标 {widths[0]+delta:g} cm。'
                    f'　{readings}</p>')
    if case["kind"] == "idm":
        body.extend(frames[1:])
    else:
        body.append('<details><summary>查看后续三轮画面　t1 至 t3</summary><div class="body">'
                    + "".join(frames[1:]) + '</div></details>')
    body.append('<details><summary>核对 SPAR 原始增量与转换后的动作</summary><div class="body">'
                '<p class="note">源平移和开度增量用 cm，源姿态增量用弧度。转换后绕固定轴旋转，单位为度。</p>')
    for n, turn in enumerate(case["turns"]):
        body.append(f'<h3>t{n}</h3><div class="pair"><section><b>SPAR</b>'
                    f'<pre>{escape(compact(turn["delta"]), quote=False)}</pre></section>'
                    f'<section class="answer"><b>wmLLM</b>'
                    f'<pre>{escape(compact(turn["step"]), quote=False)}</pre></section></div>')
    body.append('</div></details>')
    body.append('<div class="sample-grid">')
    for view, rows in case["samples"].items():
        name, hint = VIEWS[view]
        messages = rows[0]["messages"]
        body.append(f'<section class="sample-view" id="sample-{index:02d}-{view}"><h3>{name}</h3><p class="note">{hint}</p>')
        if view == "next_state":
            command = messages[1]["content"].split("COMMAND: ", 1)[1]
            body.append(f'<small>指定命令</small><pre>{escape(command, quote=False)}</pre>')
        for n, msg in enumerate(messages[2:6:2]):
            label = f't{n} 回答' if view == 'control' else '监督答案'
            body.append(f'<strong class="green">{label}</strong>'
                        f'<pre>{escape(msg["content"], quote=False)}</pre>')
        body.append(f'<details><summary>训练原文 · {len(rows)} 条　System / User / Assistant</summary>'
                    '<div class="body">' + "".join(raw_sample(row, start) for start, row in enumerate(rows))
                    + '</div></details></section>')
    body.append("</div>")
    inner = "\n".join(body)
    if index == 1:
        return f'<article id="sample-{index:02d}" class="panel static-case">{inner}</article>'
    expanded = ' open' if case["kind"] == "idm" else ''
    return f'<details id="sample-{index:02d}" class="static-case"{expanded}><summary>{title}　<small>{source}</small></summary><div class="body">{inner}</div></details>'


def overview_frames(data):
    """The illustrated example in sft.html follows the first four pen-control turns."""
    case = data["cases"][0]
    counts = {key: len(rows) for key, rows in case["samples"].items()}
    if ((case["row"], case["doc"]) != (17, 2) or len(case["turns"]) != 4
            or counts != {"control": 1, "future_action": 2, "next_state": 3, "transition_idm": 3}):
        raise ValueError("Update the illustrated four-turn example in docs/sft.html for this snapshot")
    result = []
    for n, turn in enumerate(case["turns"]):
        width = turn["state"]["right"]["measured_opening"] * case["width_cm"]
        commands = turn["step"]["right"]
        if commands == ["gripper close"]:
            movement = "合爪，目标 0 cm"
        else:
            dz = float(next(cmd.split()[2] for cmd in commands if cmd.startswith("move z ")))
            movement = f'转腕并{"上" if dz > 0 else "下"}移 {abs(dz):g} cm'
        images = []
        for name, (_, _, digest) in zip(turn["names"], turn["frames"], strict=True):
            images.append(f'<img class="cam-{name}" alt="t{n} {CAMERAS[name]}" '
                          f'src="data:image/jpeg;base64,{data["jpeg"][digest]}">')
        result.append(
            f'<li><div class="trace-pics">{"".join(images)}</div>'
            f'<div class="trace-measure"><b>t{n}</b>右爪 {width:g} cm</div>'
            f'<div class="trace-command">{movement}</div></li>')
    return "\n".join(result)


def overview_masks(data):
    """Render one window per view, using the same assistant spans as the training examples."""
    samples = data["cases"][0]["samples"]
    captions = {
        "control": [label for i in range(4) for label in (f"t{i} 观测", f"t{i} 动作")],
        "future_action": ["t0 观测", "t0–t2 三步动作"],
        "next_state": ["t0 观测 ＋ 合爪命令", "t1 实测状态"],
        "transition_idm": ["t0 观测 ＋ t1 三张图", "t0 合爪命令"],
    }

    def toggle(normal, masked):
        return f'<span class="mask-on">{normal}</span><span class="mask-off">{masked}</span>'

    rows = []
    for view, labels in captions.items():
        sample = samples[view][0]
        messages = sample["messages"]
        counts = [s["stop"] - s["start"] for s in sample["spans"]]
        if ([m["role"] for m in messages] != ["system"] + ["user", "assistant"] * len(counts)
                or len(messages) != len(labels) + 1 or any(m.get("loss") is False for m in messages)):
            raise ValueError(f"Unexpected supervision in the illustrated {view} window")
        total = sum(counts)
        title = VIEWS[view][0]
        strip = "mask-strip"
        if view == "control":
            strip += " mask-control"
            removed = counts[1]
            total = toggle(total, total - removed)
        cells = []
        for i, (message, label) in enumerate(zip(messages, ["System", *labels], strict=True)):
            role = message["role"]
            bit = int(role == "assistant")
            if i == 4:  # t1 response in the four-turn control window
                role += " mask-t1"
                bit = toggle(1, 0)
            cells.append(f'<span class="mask-cell {role}"><span>{label}</span><b>{bit}</b></span>')
        rows.append(
            f'<a class="mask-row" href="#sample-01-{view}">'
            f'<span class="mask-name">{title}<small>{total} / {sample["tokens"]:,}</small></span>'
            f'<span class="{strip}">{"".join(cells)}</span></a>')
    rows.append('<p class="mask-note" aria-live="polite">' + toggle(
        '多轮控制的四个回答都算 loss。预测 t0 到 t3 的动作时，依次能看到 0、1、2、3 轮历史。',
        f'已模拟屏蔽 t1 回答，少监督 {removed} 个 token。'
        't2 和 t3 仍能看到 t1 的动作，其他三种拼法不变。') + '</p>')
    rows.append(f'<p class="mask-source">每行标注监督 token 数 / 总 token 数，取自本页 {escape(data["model"])} '
                '样本。色块按消息排列，宽度不代表 token 数。</p>')
    return "\n".join(rows)


def system_prompts(data):
    """Show actual system messages, including the per-document camera projection."""
    first = data["cases"][0]
    blocks = []
    for case, view in [(first, view) for view in first["samples"]] + [(data["cases"][4], "control")]:
        row = case["samples"][view][0]
        message = row["messages"][0]
        if message["role"] != "system":
            raise ValueError("Missing system message in review snapshot")
        title = VIEWS[view][0] if case is first else "转轴增强 · 多轮控制"
        source = f'行 {case["row"]} · 文档 {case["doc"]}'
        expanded = " open" if not blocks else ""
        blocks.append(f'<details{expanded}><summary>{title}　<small>{source}</small></summary>'
                      f'<div class="body"><pre>{escape(message["content"], quote=False)}</pre></div></details>')
    return "\n".join(blocks)


def static_samples(data):
    return "\n".join(static_case(case, i, data["jpeg"]) for i, case in enumerate(data["cases"], 1))


def config_text(path):
    return escape((ROOT / path).read_text(encoding="utf-8"), quote=False)


def prompt_files():
    return "\n".join(
        f'<details><summary>{title}　<code>{path}</code></summary>'
        f'<div class="body"><pre>{config_text(path)}</pre></div></details>'
        for title, path in PROMPT_FILES.items()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--shards-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-type")
    parser.add_argument("--template")
    parser.add_argument("--output", type=Path, default=Path("docs/sft.html"))
    parser.add_argument("--chunks", type=int, nargs="+", help="Restrict report counts to these compiled shards")
    parser.add_argument("--standalone", action="store_true", help="Use page-local navigation for a detached copy")
    parser.add_argument("--cache", type=Path, help="Save or reuse a local snapshot for layout work")
    args = parser.parse_args()
    args.reports = sorted(args.data.glob("chunk_*/summary.json"))
    if args.chunks:
        args.reports = [p for p in args.reports if int(p.parent.name.split("_")[1]) in args.chunks]
        if len(args.reports) != len(set(args.chunks)) or 0 not in args.chunks:
            parser.error("Review requires chunk 0 and all requested compiled chunks")
    data = None
    # The optional layout cache is model-specific. Training never reads it.
    if args.cache:
        target = [str(args.model.resolve()), args.model_type, args.template, str(args.data.resolve()),
                  str(args.shards_root.resolve()), prompt_revision()]
        target.extend([p.parent.name, p.stat().st_mtime_ns] for p in args.reports)
        for file in sorted(args.model.glob("*")):
            if file.suffix in {".json", ".jinja", ".txt", ".py"}:
                target.append([file.name, file.stat().st_size, file.stat().st_mtime_ns])
        if args.cache.exists():
            cached = json.loads(args.cache.read_text(encoding="utf-8"))
            if cached.get("target") == target:
                data = cached["data"]
    if data is None:
        data = export(args)
        if args.cache:
            args.cache.write_text(compact({"target": target, "data": data}), encoding="utf-8")
    data["model"] = args.model.resolve().name
    page = ROOT / "docs/sft.html"
    html = page.read_text(encoding="utf-8")
    for section, content in (("spar-timeline", overview_frames(data)), ("spar-masks", overview_masks(data)),
                             ("spar-systems", system_prompts(data)),
                             ("spar-samples", static_samples(data)), ("spar-prompts", prompt_files()),
                             ("spar-recipe", f'<pre id="recipe-yaml">{config_text(RECIPE)}</pre>')):
        begin, finish = f"<!-- {section} -->", f"<!-- /{section} -->"
        if html.count(begin) != 1 or html.count(finish) != 1:
            raise ValueError(f"Missing or duplicate {section} section")
        start = html.index(begin) + len(begin)
        end = html.index(finish, start)
        html = html[:start] + "\n" + content + "\n" + html[end:]
    # Each JPEG is already present in a visible <img>. Interactive review reuses its source.
    snapshot = compact({k: v for k, v in data.items() if k != "jpeg"})
    tag = '<script type="application/json" id="data">'
    if html.count(tag) != 1:
        raise ValueError("Missing or duplicate SFT snapshot")
    start = html.index(tag) + len(tag)
    end = html.index("</script>", start)
    html = html[:start] + snapshot.replace("<", "\\u003c") + html[end:]
    if args.standalone:
        if args.output.resolve() == page:
            parser.error("--standalone requires a separate --output path")
        start = html.index('<nav id="chapters"')
        end = html.index("</nav>", start)
        html = html[:start].replace('href="index.html"', 'href="#toc"') + (
            '<nav id="chapters" aria-label="本页导航"><a href="#toc">目录</a><a href="#examples">真实样本</a>'
            '<a href="#plan">训练方案</a><a href="#speed">八卡测速</a>'
        ) + html[end:]
        html = re.sub(r'<a\b[^>]*\bhref="(?!#|https?://)[^"]+"[^>]*>(.*?)</a>', r'\1', html, flags=re.DOTALL)
    args.output.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
