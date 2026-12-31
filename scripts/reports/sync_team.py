"""Sync the V1.0 manifest into Sheet 3, then refresh the team index, notebook and handbook."""

import argparse
import html
import json
import posixpath
import re
import sys
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from string import ascii_uppercase
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET
from zipfile import ZipFile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wmllm.dataset.cot.problem_bank import MANIFEST, MECHANISMS, MODES, TASKS
from wmllm.dataset.cot.sim_adapters import SIM_ENV_ADAPTERS, SIM_EXPANSION_CATALOG

DOCS = Path(__file__).resolve().parents[2] / "docs"
S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def column_name(number):
    name = ""
    while number:
        number, index = divmod(number - 1, 26)
        name = ascii_uppercase[index] + name
    return name


@dataclass(frozen=True)
class Sheet:
    name: str
    section: str
    prefix: str
    css: str
    width: int
    headers: range
    required: str
    anchor: str
    grouped: str

    @property
    def columns(self):
        return tuple(column_name(i) for i in range(1, self.width + 1))


SOURCE = Sheet("数据源", "sources", "src", "sources", 14, range(2, 3), "AB", "B", "A")
POST = Sheet("事后CoT打标", "data", "post", "index", 13, range(2, 3), "ABC", "C", "AB")
SIM = Sheet(
    "仿真CoT轨迹生成", "sim", "sim", "simulation", 33, range(2, 5), "ABCD", "C", ""
)
SFT = Sheet(
    "SFT实验记录", "runs", "run", "records", 19, range(1, 3), "ABE", "E", "ABCD"
)
LAYOUT = (SOURCE, POST, SIM, SFT)
TABS = {spec.name: spec for spec in LAYOUT}
METRICS = "JKLMNOPQ"
ALIASES = {"sim-5": 3, "sim-6": 4, "post-3": 5, "post-4": 6, "post-5": 7}


SIM_TASKS = SIM.columns[4:19]
SIM_MECHANISMS = SIM.columns[19:28]
SIM_COUNTS = SIM_TASKS + SIM_MECHANISMS
SIM_GROUPS = (
    ("EFG", "哪个参照物、距离或抓姿能唯一确定目标？"),
    ("HIJKLM", "如何对准容器、开关和工具，并按顺序施力？"),
    ("NOPQRS", "哪只手承重？何时可以松手，怎样避免干涉？"),
    ("TUVW", "在新环境中，如何用安全的小步试探确认尺度、夹持和接触？"),
    (("X", "Y", "Z", "AA", "AB"), "从当前进度继续时，什么证据支持重抓、补偿或安全停手？"),
)
SIM_PLAN = range(8, 12)
SIM_TOTAL = SIM_PLAN.stop
SIM_TARGET = 10000
SIM_ENVS = ("trossen_bimanual", "libero", "inspatio_mujoco", "robotwin")
SIM_STATUSES = {
    8: "待排产（四类起点）",
    9: "待排产（自主，90 个训练任务）",
    10: "待排产（自主，锁定 train 布局）",
    11: "待排产（自主，Aloha 已标定）",
    12: "待排产（26 个分片）",
}
SIM_SOURCES = {
    "四任务": "Trossen 四任务",
    "双箱": "Trossen 双箱",
    "五任务 Batch 2": "Trossen 五任务",
}
SIM_ASSETS = {
    source["scene_asset"]: key
    for key, source in SIM_EXPANSION_CATALOG.items()
    if source["runtime"] != "offline"
}


def sim_source(value):
    asset, _, subset = str(value).split("\n", 1)[0].partition(" · ")
    env = SIM_ASSETS.get(asset)
    if env:
        source = SIM_EXPANSION_CATALOG[env]
        if subset == source["source_kind"]:
            return env, "", "PiPER 入篮" if env == "inspatio_mujoco" else None
        if env == "trossen_bimanual" and subset in SIM_SOURCES:
            return env, subset, SIM_SOURCES[subset]
    raise ValueError(f"仿真来源未登记 {value}")


def coordinate(ref):
    match = re.fullmatch(r"([A-Z]{1,3})([1-9]\d{0,6})", ref)
    if (
        not match
        or int(match[2]) > 1048576
        or (len(match[1]) == 3 and match[1] > "XFD")
    ):
        raise ValueError(f"非法单元格 {ref}")
    return match[1], int(match[2])


def merge_map(root, spec):
    """Map each master to its dimensions, each covered address to its master."""
    spans = {}
    columns = spec.columns
    dimension = root.find(S + "dimension")
    last_row = (
        coordinate(dimension.get("ref").split(":")[-1])[1]
        if dimension is not None
        else 1048576
    )
    for merge in root.iter(S + "mergeCell"):
        ref = merge.get("ref", "")
        start, _, end = ref.partition(":")
        left, top = coordinate(start)
        right, bottom = coordinate(end)
        if (
            left not in columns
            or right not in columns
            or columns.index(left) > columns.index(right)
            or bottom > last_row
            or top > bottom
            or start == end
        ):
            raise ValueError(f"{spec.name} 合并范围越界 {ref}")
        if any(
            top < boundary <= bottom
            for boundary in (spec.headers.start, spec.headers.stop)
        ):
            raise ValueError(f"{spec.name} 合并跨越表头边界 {ref}")
        fields = columns[columns.index(left) : columns.index(right) + 1]
        for row in range(top, bottom + 1):
            for col in fields:
                address = f"{col}{row}"
                if address in spans:
                    raise ValueError(f"{spec.name} 合并范围重叠 {ref}")
                spans[address] = start
        spans[start] = (bottom - top + 1, len(fields))
    return spans


def text(node):
    return "".join(t.text or "" for t in node.iter(S + "t"))


def read_sheet(book, sheet, strings, formats, spec):
    """Read the saved values and ordinary Excel hyperlinks, never evaluate user formulas."""
    path = f"xl/worksheets/{sheet}"
    root = ET.fromstring(book.read(path))
    if spec == SIM:
        dimension = root.find(S + "dimension")
        if (
            dimension is not None
            and coordinate(dimension.get("ref").split(":")[-1])[0] != "AG"
        ):
            raise ValueError("仿真矩阵应为 A:AG 共 33 列")
        if any(
            int(c.get("max")) > spec.width or c.get("hidden") in {"1", "true"}
            for c in root.iter(S + "col")
        ):
            raise ValueError("仿真矩阵仅允许 A:AG 共 33 个可见列")
    rels = f"xl/worksheets/_rels/{sheet}.rels"
    urls = {}
    if rels in book.namelist():
        urls = {r.get("Id"): r.get("Target") for r in ET.fromstring(book.read(rels))}
    links = {}
    for link in root.iter(S + "hyperlink"):
        ref = link.get("ref").split(":")[0]
        location = link.get("location", "")
        _, row = coordinate(ref)
        if link.get(RID) in urls:
            target = urls[link.get(RID)].replace("\\", "/")
            links[ref] = target + ("#" + location if location else "")
        elif link.get(RID):
            raise ValueError(f"{spec.name} {ref} 链接关系不存在")
        elif location and row >= spec.headers.stop:
            match = re.fullmatch(r"'?([^'!]+)'?!\$?([A-Z]+)\$?(\d+)", location)
            if not match or match[1] not in TABS:
                raise ValueError(f"{sheet} {ref} 无法识别工作表链接 {location}")
            destination = TABS[match[1]]
            if destination == SOURCE and match[2] != destination.anchor:
                raise ValueError(f"{spec.name} {ref} 数据源链接列不一致")
            links[ref] = f"#{destination.prefix}-{match[3]}"

    cells = {}
    for c in root.iter(S + "c"):
        ref = c.get("r")
        col, _ = coordinate(ref)
        if spec == SIM and col not in spec.columns:
            raise ValueError(f"仿真矩阵仅允许 A:AG 列，发现 {ref}")
        v = c.findtext(S + "v", "")
        if c.find(S + "f") is not None and not v and c.get("t", "n") == "n":
            raise ValueError(
                f"{sheet} {ref} 公式缺少计算结果，请用 Excel 重新计算后保存"
            )
        if c.get("t") == "s":
            v = strings[int(v)]
        elif c.get("t") == "inlineStr":
            v = text(c)
        elif c.get("t") == "e":
            raise ValueError(f"{sheet} {ref} 包含公式错误 {v}")
        elif c.get("t", "n") == "n" and v:
            v = float(v)
        if v != "":
            cells[ref] = (v, formats[int(c.get("s", 0))], links.get(ref, ""))

    spans = merge_map(root, spec)
    for ref, owner in spans.items():
        if ref in cells and isinstance(owner, str):
            raise ValueError(f"{spec.name} {ref} 的值被合并区域覆盖")
    return cells, spans


def sim_comments(book, filename):
    """Follow the worksheet relationship, independent of tab and part numbering."""
    rels = ET.fromstring(book.read(f"xl/worksheets/_rels/{filename}.rels"))
    targets = [r.get("Target") for r in rels if r.get("Type", "").endswith("/comments")]
    if len(targets) != 1:
        raise ValueError("仿真表须有唯一的批注文件")
    path = posixpath.normpath(posixpath.join("xl/worksheets", targets[0])).lstrip("/")
    root = ET.fromstring(book.read(path))
    notes = {}
    required = {col + "4" for col in SIM_COUNTS}
    for comment in root.iter(S + "comment"):
        ref = comment.get("ref")
        if ref in required:
            if ref in notes or not (note := text(comment).strip()):
                raise ValueError(f"{ref} 表头批注重复或为空")
            notes[ref] = note
    if missing := required - notes.keys():
        raise ValueError("缺少表头批注 " + "、".join(sorted(missing)))
    return notes


def link_sources(sheets):
    """Resolve source names and reject links to missing records."""
    targets = set()
    names = {}
    for spec, (cells, _) in zip(LAYOUT, sheets, strict=True):
        for ref, (value, _, _) in cells.items():
            col, row = coordinate(ref)
            if col != spec.anchor or row < spec.headers.stop or not str(value).strip():
                continue
            target = f"#{spec.prefix}-{row}"
            targets.add(target)
            if spec == SOURCE:
                name = str(value).strip()
                if name in names:
                    raise ValueError(f"数据源名称重复 {name}")
                names[name] = target

    for spec, (cells, _) in zip(LAYOUT, sheets):
        for ref, (value, fmt, url) in cells.items():
            col, row = coordinate(ref)
            if row < spec.headers.stop:
                continue
            if (spec == POST and col == "B") or (spec == SIM and col == "C"):
                name = sim_source(value)[2] if spec == SIM else str(value).strip()
                if not name:
                    if url:
                        raise ValueError(f"{spec.name} {ref} 的链接与数据源不一致")
                    continue
                if name not in names:
                    raise ValueError(f"{spec.name} {ref} 的来源未登记 {name}")
                if url and url != names[name]:
                    raise ValueError(f"{spec.name} {ref} 的链接与数据源 {name} 不一致")
                cells[ref] = (value, fmt, names[name])
            if url.startswith("#") and url not in targets:
                raise ValueError(f"{spec.name} {ref} 的目标行不存在 {url}")


def display(column, v, fmt, runs, sources=False):
    if isinstance(v, str):
        return v
    literals = "".join(re.findall(r'"([^"]+)"', fmt))
    if not runs:
        if sources and column == "F":
            return f"{v:,.4f}" if 0 < v < 0.01 else f"{v:,.2f}"
        if sources and column == "G":
            return f"{v:.0%}" if v in (0, 1) else f"{v:.2%}"
        if column == "G" and "%" in fmt:
            return f"{v:.2%}{literals}"
        return f"{v:,.0f}{literals}" if column in "EF" else f"{v:g}"
    if column == "I":
        return f"{v:,.0f}"
    if column in METRICS:
        return f"{v:.2%}" if "%" in fmt else f"{v:g}"
    return f"{v:g}"


def anchor(docs, url, label, notebook, pages=None):
    target = urlsplit(url)
    if url.startswith("#"):
        return f'<a href="{html.escape(url)}">{label}</a>'
    if target.scheme:
        if target.scheme not in {"https", "http"}:
            raise ValueError("链接请用相对路径或 HTTPS")
    else:
        path = (docs / "team" / unquote(target.path)).resolve()
        root = docs.resolve()
        config = path.suffix == ".yaml" and path.is_relative_to(
            root.parent / "configs/training/sft"
        )
        if not path.is_file() or not (path.is_relative_to(root) or config):
            raise ValueError(f"链接文件不存在或超出文档与 SFT 配置目录 {url}")
        if target.fragment and path.suffix == ".html":
            if pages is None:
                pages = {}
            if path not in pages:
                pages[path] = path.read_text(encoding="utf-8")
            if f'id="{unquote(target.fragment)}"' not in pages[path]:
                raise ValueError(f"找不到章节 {url}")
        if not notebook:
            url = (
                posixpath.relpath("team/" + target.path, "assets")
                + url[len(target.path) :]
            )
    return f'<a href="{html.escape(url)}">{label}</a>'


def span_attrs(height, width):
    return (f' rowspan="{height}"' if height > 1 else "") + (
        f' colspan="{width}"' if width > 1 else ""
    )


def render_header(cells, spans, spec, comments=None, *, plan=False):
    parts = ["<thead>"]
    headings = {}
    # The handbook collapses A:D into one source with a contextual tooltip.
    columns = spec.columns[4:] if plan else spec.columns
    for row in spec.headers:
        parts.append("<tr>")
        if plan and row == spec.headers.start:
            parts.append('<th rowspan="3">来源</th>')
        for index, col in enumerate(columns):
            ref = f"{col}{row}"
            span = spans.get(ref, (1, 1))
            if isinstance(span, str):
                continue
            if ref not in cells:
                raise ValueError(f"{spec.name} 表头缺少 {ref}")
            label = str(cells[ref][0])
            attrs = span_attrs(*span)
            if row + span[0] == spec.headers.stop and span[1] == 1:
                headings[col] = label
                if not plan:
                    attrs += f' data-col="{index}"'
                if comments and ref in comments:
                    attrs += f' title="{html.escape(comments[ref])}"'
                if (
                    spec == SIM
                    and col in SIM_COUNTS
                    and not re.fullmatch(r"[\u4e00-\u9fff]{4}", label)
                ):
                    raise ValueError(f"{ref} 子能力表头须为四字短名")
            parts.append(f"<th{attrs}>{html.escape(label)}</th>")
        parts.append("</tr>")
    if len(headings) != len(columns):
        raise ValueError(f"{spec.name} 末级表头须为 {spec.width} 列")
    return "".join(parts) + "</thead>", headings


def bank_cells():
    """Project only the production rows. Historical evidence remains workbook-owned."""
    bank = json.loads(MANIFEST.read_bytes())
    if (bank["task_columns"] != TASKS or bank["mechanism_columns"] != MECHANISMS
            or set(bank["matrix"]) != set(SIM_ENVS) or bank["count"] != SIM_TARGET
            or len(bank["shards"]) != 26):
        raise ValueError("万题库摘要结构不一致")
    projected = {}
    for row, env in enumerate((*SIM_ENVS, None), 8):
        shards = [s for s in bank["shards"] if not env or s["env_id"] == env]
        total = sum(s["count"] for s in shards)
        modes = sum((Counter(s["modes"]) for s in shards), Counter())
        if (env and any(sum(bank["matrix"][env][k] for k in axis) != total
                        for axis in (TASKS, MECHANISMS))):
            raise ValueError("分片题数与双轴分布不一致")
        if sum(modes.values()) != total or any(
            set(s["starts"]) - SIM_ENV_ADAPTERS[s["env_id"]].supported_starts
            or sum(s["starts"].values()) != s["count"] for s in shards
        ):
            raise ValueError("分片模式或起点不一致")
        for col, label in zip(SIM_COUNTS, TASKS + MECHANISMS, strict=True):
            projected[f"{col}{row}"] = sum(
                counts[label] for key, counts in bank["matrix"].items() if not env or key == env
            )
        projected[f"AC{row}"] = f"预计 ~{round(total * 0.4):,} 条 / {total:,} 题"
        projected[f"AD{row}"] = "首轮请求" + "".join(
            f"\n{mode} {modes[mode]:,}" for mode in MODES if modes[mode])
        projected[f"AF{row}"] = f"{len(shards)} 片 · 待实测\n周额度达 85% 暂停"
    return projected


def sync_bank(book, filename, cells, check):
    for col, label in zip(SIM_COUNTS, TASKS + MECHANISMS, strict=True):
        if cells[col + "4"][0] != label:
            raise ValueError(f"{col}4 与题库能力列不一致")
    changes = {k: v for k, v in bank_cells().items() if cells[k][0] != v}
    if not changes:
        return None
    if check:
        raise ValueError(f"Excel 与题库摘要不一致：{', '.join(changes)}")
    path = "xl/worksheets/" + filename
    root = ET.fromstring(book.read(path))
    for ref, value in changes.items():
        node = root.find(f".//{S}c[@r='{ref}']")
        field = node.find(S + "v" if isinstance(value, int) else S + "is/" + S + "t")
        if node.find(S + "f") is not None or field is None:
            raise ValueError(f"{ref} 需要原生数值或内联文本")
        field.text = str(value)
        cells[ref] = (value, *cells[ref][1:])
    ET.register_namespace("", S[1:-1])
    ET.register_namespace("r", RID[1:].split("}")[0])
    return path, ET.tostring(root, encoding="utf-8")


def sim_vector(row, values):
    vector = {}
    for col in SIM_COUNTS:
        v = values[col]
        if type(v) not in (int, float) or not 0 <= v < float("inf") or int(v) != v:
            raise ValueError(f"{col}{row} 须填非负整数")
        vector[col] = int(v)
    total = sum(vector[c] for c in SIM_TASKS)
    if total != sum(vector[c] for c in SIM_MECHANISMS):
        raise ValueError(f"第 {row} 行空间与操作、试探标定与纠错两轴合计不一致")
    return vector, total


def validate_sim(rows, spans):
    """Check both independent partitions, including the non-record subtotal."""
    if [r["number"] for r in rows] != list(range(5, 15)) or spans.get("B12") != (1, 3):
        raise ValueError("仿真矩阵应为第 5–14 行，第 12 行为 B:D 合并规划汇总")
    versions = {5: "0.1", 6: "0.1", 7: "0.2", 13: "1.1", 14: "1.1"}
    counts = {}
    totals = {}
    for entry in rows:
        row = entry["number"]
        values = {col: entry[col][0] for col in SIM.columns}
        counts[row], totals[row] = sim_vector(row, values)
        total = totals[row]
        version = versions.get(row, "1.0")
        if not str(values["A"]).startswith(f"Sim-CoT V{version} "):
            raise ValueError(f"A{row} 版本与矩阵分区不一致")
        if row == SIM_TOTAL:
            if values["B"] != "V1.0 万题库合计 10,000 题":
                raise ValueError("B12 应为 V1.0 万题库合计 10,000 题")
            status = SIM_STATUSES[row]
        else:
            env, subset, _ = sim_source(values["C"])
            source = SIM_EXPANSION_CATALOG[env]
            if values["B"] != source["physics_engine"] or not values["C"].endswith(
                "\n" + source["framework"]
            ):
                raise ValueError(f"第 {row} 行物理引擎或框架与目录不一致")
            if bool(subset) != (row < SIM_PLAN.start) or (env in SIM_ENV_ADAPTERS) != (
                row < SIM_TOTAL
            ):
                raise ValueError(f"C{row} 来源与版本不一致")
            if row in SIM_PLAN:
                if env != SIM_ENVS[row - 8]:
                    raise ValueError(f"C{row} 与题库分片顺序不一致")
                status = SIM_STATUSES[row]
            else:
                status = "试产待核验" if subset else "二期储备"
        if values["AG"] != status:
            raise ValueError(f"AG{row} 试产、冒烟与规划不能登记正式产出，应为 {status}")
        scale = f"{total} 储备"
        if row < SIM_PLAN.start:
            match = re.search(r" / (\d[\d,]*) 局 · ", str(values["AC"]))
            planned = int(match[1].replace(",", "")) if match else 0
            if planned < total or not planned:
                raise ValueError(f"AC{row} 投入不足")
            scale = f"{total} 合格 / {planned} 局 · {total / planned:.2%}"
        elif row <= SIM_TOTAL:
            scale = f"预计 ~{round(total * 0.4):,} 条 / {total:,} 题"
        if str(values["AC"]).split("\n")[0] != scale:
            raise ValueError(f"AC{row} 与合格轨迹数或题量不一致，应为 {scale}")
    for col in SIM_COUNTS:
        if counts[SIM_TOTAL][col] != sum(counts[n][col] for n in SIM_PLAN):
            raise ValueError(f"{col}12 规划汇总与四源分项不一致")
    if totals[SIM_TOTAL] != SIM_TARGET:
        raise ValueError("V1.0 规划汇总应为 10,000 题")


def render(docs, sheet, spec, notebook, comments=None, *, pages=None):
    """Read merged values from the master even when individual rows are skipped."""
    cells, spans = sheet
    if pages is None:
        pages = {}
    columns = spec.columns
    runs, sources = spec == SFT, spec == SOURCE
    header, headings = render_header(cells, spans, spec, comments)
    table = [f'<table class="{spec.css}">', header, "<tbody>"]
    seen = set()
    groups = {}
    records = set()
    numbers = sorted(
        {
            row
            for col, row in map(coordinate, cells)
            if col in columns and row >= spec.headers.stop
        }
    )
    for row in numbers:
        current = {}
        for col in columns:
            ref = f"{col}{row}"
            owner = spans.get(ref)
            master = owner if isinstance(owner, str) else ref
            value, fmt, link = cells.get(master, ("", "", ""))
            if isinstance(value, str):
                value = value.strip()
                if runs and col == "I" and value.isdecimal():
                    value = int(value)
            current[col] = value, fmt, link
        if runs and not any(current[c][0] != "" for c in columns[1:]):
            # Reserved type, e.g. SLOW COT, with no experiment yet.
            continue
        missing = "、".join(headings[c] for c in spec.required if current[c][0] == "")
        if missing:
            raise ValueError(f"{spec.name}第 {row} 行缺少必填的{missing}")
        key = tuple(current[c][0] for c in spec.required)
        if spec == SIM and row != SIM_TOTAL:
            env, subset, _ = sim_source(current["C"][0])
            key = (current["A"][0], env, subset)
        if spec == POST:
            if current["A"][0] != "事后打标":
                raise ValueError(f"{spec.name}第 {row} 行仅允许事后打标")
            key = tuple(current[c][0] for c in "BC")
            if current["H"][0] != "" and current["K"][0] not in ("已核验", "已归档"):
                raise ValueError(f"{spec.name} H{row} 未核验，正式产出应留空")
        if sources:
            size, progress = current["F"][0], current["G"][0]
            if size != "" and (not isinstance(size, (int, float)) or size < 0):
                raise ValueError(f"F{row} 的本地占用须填非负 GB 数")
            if progress not in ("", "不适用") and (
                not isinstance(progress, (int, float)) or not 0 <= progress <= 1
            ):
                raise ValueError(f"G{row} 的下载进度须填百分比或不适用")
        if runs:
            step = current["I"][0]
            if step != "" and (
                not isinstance(step, (float, int)) or step < 0 or int(step) != step
            ):
                raise ValueError(f"第 {row} 行的 Iter 须为非负整数")
            if step == "" and any(current[c][0] != "" for c in METRICS):
                raise ValueError(f"第 {row} 行已有成绩，请填写对应的 checkpoint Iter")
            for column in METRICS:
                score = current[column][0]
                if score != "" and (
                    not isinstance(score, (float, int)) or not 0 <= score <= 1
                ):
                    raise ValueError(f"{column}{row} 的评测成绩须为 0% 至 100%")
            config, fmt, url = current["G"]
            if isinstance(config, str) and config.endswith(".yaml"):
                if (
                    not re.fullmatch(r"configs/training/sft/[\w./-]+\.yaml", config)
                    or ".." in config
                ):
                    raise ValueError(f"第 {row} 行请填写仓库内的 SFT 配置路径")
                expected = "../../" + config
                if url and url != expected:
                    raise ValueError(f"第 {row} 行配置路径与链接不一致")
                current["G"] = config, fmt, expected
            key += (config,)
            records.add(key)
            key += (step,)
        if spec != SIM or row != SIM_TOTAL:
            if key in seen:
                raise ValueError(f"{spec.name}第 {row} 行重复登记 {key}")
            seen.add(key)
        current["id"] = f"{spec.prefix}-{row}"
        current["number"] = row
        # Preserve the physical order and merge boundaries of simulation batches.
        group = row if spec == SIM else current["A"][0]
        subgroup = current["B"][0] if spec == POST else None
        groups.setdefault(group, {}).setdefault(subgroup, []).append(current)

    rows = [
        entry
        for group in groups.values()
        for items in group.values()
        for entry in items
    ]
    if sources:
        sizes = [entry["F"][0] for entry in rows if entry["F"][0] != ""]
        if sizes:
            heading = html.escape(str(cells.get("C1", ("来源与规模",))[0]))
            table.insert(
                1,
                f"<caption>{heading} · 全表本地占用 {sum(sizes) / 1000:,.2f} TB · 已统计 {len(sizes)} 个来源 · 下载进度按文件字节数计算</caption>",
            )
    if spec == SIM:
        if not notebook:
            table.insert(1, "<colgroup>" + "<col>" * len(columns) + "</colgroup>")
        validate_sim(rows, spans)
        versions = len({key[0] for key in seen})
        environments = len({key[1] for key in seen})
        summary = html.escape(str(cells.get("T1", ("",))[0]))
        table.insert(
            1,
            f"<caption>{versions} 个版本 · {environments} 个环境 · {len(seen)} 条来源登记 · 1 条规划汇总　{summary}</caption>",
        )
    merged = {}
    for col in spec.grouped:

        def identity(item, field=col):
            scope = "A" if field == "A" else "AB"
            return tuple(item[k][0] for k in scope), item[field]

        for _, group in groupby(enumerate(rows), lambda pair, fn=identity: fn(pair[1])):
            indices = [i for i, _ in group]
            merged[indices[0], col] = len(indices)
            for other in indices[1:]:
                merged[other, col] = 0
    for i, row_data in enumerate(rows):
        subtotal = (
            ' class="subtotal"'
            if spec == SIM and row_data["number"] == SIM_TOTAL
            else ""
        )
        table.append(f'<tr id="{row_data["id"]}"{subtotal}>')
        for index, col in enumerate(columns):
            span = merged.get((i, col), 1)
            width = 1
            if spec == SIM:
                shape = spans.get(f"{col}{row_data['number']}", (1, 1))
                if isinstance(shape, str):
                    continue
                span, width = shape
            if not span:
                continue
            v, fmt, url = row_data[col]
            label = html.escape(display(col, v, fmt, runs, sources))
            label = label.replace("\n", "<br>")
            if sources and col == "I":
                label = label.replace("/", "/<wbr>")
            if runs and col == "G" and isinstance(v, str) and v.endswith(".yaml"):
                label = label.replace("/", "/<wbr>").replace("_", "_<wbr>")
            if url:
                label = anchor(docs, url, label, notebook, pages)
            if col == "A":
                label = f"<strong>{label}</strong>"
            if col == spec.anchor and row_data["id"] in ALIASES:
                legacy = ALIASES[row_data["id"]]
                label = f'<span id="build-{legacy}"></span>' + label
            size = span_attrs(span, width)
            table.append(f'<td class="col{index}"{size}>{label}</td>')
        table.append("</tr>")
    table.append("</tbody></table>")
    return "".join(table), len(records if runs else seen)


def render_definitions(cells, comments):
    parts = ["<details><summary>展开 24 项子能力定义备注</summary>"]
    for columns, _ in SIM_GROUPS:
        group = html.escape(cells[columns[0] + "2"][0])
        parts.append(f"<h4>{group}</h4><ul>")
        for col in columns:
            ref = col + "4"
            name = html.escape(cells[ref][0])
            parts.append(f"<li><b>{name}</b>　{html.escape(comments[ref])}</li>")
        parts.append("</ul>")
    return "".join(parts) + "</details>"


def render_taxonomy(cells, comments):
    rows = []
    shares = []
    for columns, question in SIM_GROUPS:
        group = html.escape(cells[columns[0] + "2"][0])
        labels = []
        for col in columns:
            ref = col + "4"
            labels.append(
                f'<span title="{html.escape(comments[ref])}">{html.escape(cells[ref][0])}</span>'
            )
        total = sum(int(cells[f"{col}{SIM_TOTAL}"][0]) for col in columns)
        shares.append(f"{group} {total} 题（{total / SIM_TARGET:.1%}）")
        rows.append(
            f'<tr><th>{group}</th><td data-label="子能力">{"　".join(labels)}</td>'
            f'<td data-label="题库分布">{total} 题 · {total / SIM_TARGET:.1%}</td>'
            f'<td data-label="选题时要回答">{question}</td></tr>'
        )
    summary = (
        f'<p id="sim-v1-shares"><strong>空间与操作任务</strong>　{" · ".join(shares[:3])}<br>\n'
        f"<strong>试探标定与自纠错机制</strong>　{' · '.join(shares[3:])}</p>"
    )
    return summary, "\n".join(rows)


def render_cost(cells):
    rows = []
    for n in (*SIM_PLAN, SIM_TOTAL):
        _, goal, _, _, attempts, _ = cells[f"AC{n}"][0].replace(",", "").replace("~", "").split()
        source = (
            html.escape(cells[f"C{n}"][0].split(" · ")[0]) if n != SIM_TOTAL else "合计"
        )
        tag = '<tr class="sum">' if n == SIM_TOTAL else "<tr>"
        rows.append(
            f"{tag}<th>{source}</th><td>{int(goal):,}</td>"
            f"<td>{int(goal) / int(attempts):.2%}</td><td>{int(attempts):,}</td></tr>"
        )
    return "\n".join(rows)


def render_plan(cells, spans, comments):
    """Keep the handbook static, with Excel coordinates for cell-by-cell checks."""
    header, _ = render_header(cells, spans, SIM, comments, plan=True)
    parts = ['<table id="sim-v1-plan">', header, "<tbody>"]
    for n in (*SIM_PLAN, SIM_TOTAL):
        total = n == SIM_TOTAL
        ref = f"B{n}" if total else f"C{n}"
        name = cells[ref][0].split(" · ")[0]
        context = (
            cells["A8"][0] if total else " · ".join(cells[f"{c}{n}"][0] for c in "BCD")
        )
        title = html.escape(context.replace("\n", " / "))
        row = [
            '<tr class="sum">' if total else "<tr>",
            f'<th scope="row" data-cell="{ref}" title="{title}">{html.escape(name)}</th>',
        ]
        for col in SIM.columns[4:]:
            ref = f"{col}{n}"
            value, _, url = cells[ref]
            label = (
                str(int(value))
                if col in SIM_COUNTS
                else html.escape(value).replace("\n", "<br>")
            )
            if url and col == "AE":
                if not url.startswith("../cot.html#"):
                    raise ValueError(f"{ref} 规划样例须指向手册")
                label = f'<a href="{html.escape(url.removeprefix("../cot.html"))}">{label}</a>'
            row.append(f'<td data-cell="{ref}">{label}</td>')
        parts.append("".join(row) + "</tr>")
    return "\n".join([*parts, "</tbody></table>"])


def replace_block(page, pattern, value, label):
    updated, matches = re.subn(pattern, lambda _: value, page, flags=re.DOTALL)
    if matches != 1:
        raise ValueError(f"页面缺少唯一的{label}")
    return updated


def export(docs=DOCS, check=False):
    team = docs / "team"
    with ZipFile(team / "data_and_training.xlsx") as book:
        tabs = ET.fromstring(book.read("xl/workbook.xml")).find(S + "sheets")
        if tuple(s.get("name") for s in tabs) != tuple(TABS):
            raise ValueError("工作表须为" + "、".join(TABS))
        rels = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        paths = {r.get("Id"): posixpath.basename(r.get("Target")) for r in rels}
        styles = ET.fromstring(book.read("xl/styles.xml"))
        codes = {
            f.get("numFmtId"): f.get("formatCode") for f in styles.iter(S + "numFmt")
        }
        codes.update({"9": "0%", "10": "0.00%"})
        formats = [codes.get(x.get("numFmtId"), "") for x in styles.find(S + "cellXfs")]
        strings = []
        if "xl/sharedStrings.xml" in book.namelist():
            strings = [
                text(node) for node in ET.fromstring(book.read("xl/sharedStrings.xml"))
            ]
        sheets = [
            read_sheet(book, paths[t.get(RID)], strings, formats, spec)
            for t, spec in zip(tabs, LAYOUT)
        ]

        filename = paths[tabs[LAYOUT.index(SIM)].get(RID)]
        comments = sim_comments(book, filename)
        patch = sync_bank(book, filename, sheets[LAYOUT.index(SIM)][0], check)

    link_sources(sheets)
    cells, spans = sheets[LAYOUT.index(SIM)]
    details_pattern = (
        r"<details><summary>展开 24 项子能力定义备注</summary>.*?</details>"
    )
    page = docs / "assets/index.html"
    original = contents = page.read_text(encoding="utf-8")
    notebook = {"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    notes = {
        SOURCE: "按文件字节数计算下载进度。",
        POST: "[事后打标](../assets/data/cot_posthoc_pilot.html)　·　[早期演示](../assets/data/fineart_cot_demo.html)　·　演示不计入正式产出。",
        SIM: "具身慢思考合成总数据分布规划表。历史按合格轨迹、V1.0 按题卡统计。空间与操作（E:S）、试探标定与纠错（T:AB）各计一次。\n\n[V1.0 排产矩阵](../cot.html#sim-v1-plan)　·　[轨迹生成](../assets/data/cot_generate_pilot.html)　·　[Batch 2 实测](../cot.html#batch2)　·　[额度总账](../cot.html#ledger)　·　[环境接入](../cot.html#sim-matrix)　·　冒烟仅验证接入，规划与试产不计入正式产出。",
        SFT: "[8 项评测与 9B 基线](../assets/experiments/baseline_9b.html#steps)　·　空白表示暂无同口径成绩。点 Iter 查历史。",
    }
    pages = {}
    for spec, sheet in zip(LAYOUT, sheets):
        tips = comments if spec == SIM else None
        web, count = render(docs, sheet, spec, False, tips, pages=pages)
        view, _ = render(docs, sheet, spec, True, tips, pages=pages)
        if spec == SIM:
            definitions = render_definitions(cells, comments)
            view += "\n\n" + definitions
            contents = replace_block(
                contents, details_pattern, definitions, "子能力定义备注"
            )
        pattern = f'<table class="{spec.css}">.*?</table>'
        contents = replace_block(contents, pattern, web, "索引表")
        contents, matched = re.subn(
            rf'(<a href="#{spec.section}">{spec.name} · )\d+(?=</a>)',
            rf"\g<1>{count}",
            contents,
        )
        if matched != 1:
            raise ValueError(f"归档页缺少唯一的导航项 {spec.name}")
        tab = spec.section
        nav = "　·　".join(
            f"[{item.name}](#{item.section})"
            for item in (SFT, SOURCE, POST, SIM)
            if item != spec
        )
        body = (
            f'<a id="{tab}"></a>\n## {spec.name}\n\n{nav}　·　[Excel](data_and_training.xlsx)'
            f"　·　[网页筛选](../assets/index.html#{tab})\n\n{notes[spec]}\n\n{view}"
        )
        notebook["cells"].append(
            {
                "cell_type": "markdown",
                "metadata": {},
                "id": tab + "-index",
                "source": body.splitlines(keepends=True),
            }
        )
    # Lead with experiments in the read-only preview, as in the workbook.
    notebook["cells"].insert(0, notebook["cells"].pop())
    preview = team / "preview.ipynb"
    updates = {}
    handbook = docs / "cot.html"
    before = handbook.read_text(encoding="utf-8")
    summary, taxonomy = render_taxonomy(cells, comments)
    after = replace_block(
        before,
        r'<table id="sim-v1-plan">.*?</table>',
        render_plan(cells, spans, comments),
        "Sim-CoT V1.0 规划矩阵",
    )
    after = replace_block(after, details_pattern, definitions, "子能力定义备注")
    after = replace_block(after, r'<p id="sim-v1-shares">.*?</p>', summary, "双轴占比")
    for key, body in (
        ("problem-taxonomy", taxonomy),
        ("sim-v1-cost", render_cost(cells)),
    ):
        pattern = rf'(<table id="{key}">.*?<tbody>).*?(</tbody>)'
        after, matches = re.subn(
            pattern,
            lambda m, rows=body: f"{m[1]}\n{rows}\n{m[2]}",
            after,
            flags=re.DOTALL,
        )
        if matches != 1:
            raise ValueError(f"手册缺少唯一的 {key} 表格")
    if after != before:
        updates[handbook] = after
    if contents != original:
        updates[page] = contents
    previous = (
        json.loads(preview.read_text(encoding="utf-8")) if preview.exists() else {}
    )
    if previous.get("cells") != notebook["cells"]:
        updates[preview] = json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"
    if check and updates:
        raise ValueError(
            "预览与 Excel 不一致，请运行 python scripts/reports/sync_team.py"
        )
    if patch:
        path, data = patch
        xlsx = team / "data_and_training.xlsx"
        tmp = xlsx.with_suffix(".xlsx.tmp")
        with ZipFile(xlsx) as source, ZipFile(tmp, "w") as dest:
            for info in source.infolist():
                dest.writestr(info, data if info.filename == path else source.read(info))
        tmp.replace(xlsx)
    for path, body in updates.items():
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(body, encoding="utf-8")
        tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只核对，不更新页面")
    export(check=parser.parse_args().check)
