"""Refresh the team index and notebook from docs/team/data_and_training.xlsx using Python 3.10+."""

import argparse
import html
import json
import posixpath
import re
from itertools import groupby
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET
from zipfile import ZipFile

DOCS = Path(__file__).resolve().parents[2] / "docs"
S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
TABS = ("数据源", "CoT 数据构建", "SFT实验记录")
PREFIXES = ("src", "build", "run")
SOURCES = "ABCDEFGHIJKLMN"
DATA = "ABCDEFGHIJKLM"
METRICS = "JKLMNOPQ"
RUN = "ABCDEFGHI" + METRICS + "RS"


def text(node):
    return "".join(t.text or "" for t in node.iter(S + "t"))


def read_sheet(book, sheet, strings, formats):
    """Read the saved values and ordinary Excel hyperlinks, never evaluate user formulas."""
    path = f"xl/worksheets/{sheet}"
    root = ET.fromstring(book.read(path))
    rels = f"xl/worksheets/_rels/{sheet}.rels"
    urls = {}
    if rels in book.namelist():
        urls = {r.get("Id"): r.get("Target") for r in ET.fromstring(book.read(rels))}
    links = {}
    for link in root.iter(S + "hyperlink"):
        ref = link.get("ref").split(":")[0]
        location = link.get("location", "")
        if not ref[1:].isdigit():
            continue
        if link.get(RID) in urls:
            target = urls[link.get(RID)].replace("\\", "/")
            links[ref] = target + ("#" + location if location else "")
        elif location and int(ref[1:]) > 1:
            match = re.fullmatch(r"'?([^'!]+)'?!\$?[A-Z]+\$?(\d+)", location)
            if not match or match[1] not in TABS:
                raise ValueError(f"{sheet} {ref} 无法识别工作表链接 {location}")
            links[ref] = f"#{PREFIXES[TABS.index(match[1])]}-{match[2]}"

    cells = {}
    for c in root.iter(S + "c"):
        ref = c.get("r")
        if not ref[1:].isdigit():
            continue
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

    spans = {}
    for merge in root.iter(S + "mergeCell"):
        match = re.fullmatch(r"([A-Z])(\d+):\1(\d+)", merge.get("ref"))
        if match:
            col, start, end = match.groups()
            spans[col + start] = int(end) - int(start) + 1
            for i in range(int(start) + 1, int(end) + 1):
                spans[col + str(i)] = 0
    return cells, spans


def link_sources(sheets):
    """Use the unique source name for new rows and catch stale Excel links after edits."""
    sources, builds, _ = [sheet[0] for sheet in sheets]
    names = {}
    targets = set()
    for prefix, column, (cells, _) in zip(PREFIXES, "BCE", sheets):
        for ref in cells:
            if ref.startswith(column) and int(ref[1:]) >= 3:
                targets.add(f"#{prefix}-{ref[1:]}")
    for ref, (value, _, _) in sources.items():
        if ref[0] == "B" and int(ref[1:]) >= 3:
            name = str(value).strip()
            if name in names:
                raise ValueError(f"数据源名称重复 {name}")
            names[name] = "#src-" + ref[1:]
    for ref, (value, fmt, url) in builds.items():
        if not ref.startswith("B") or int(ref[1:]) < 3:
            continue
        name = str(value).strip()
        if name not in names:
            raise ValueError(f"CoT 数据构建 {ref} 的来源未登记 {name}")
        if url and url != names[name]:
            raise ValueError(f"CoT 数据构建 {ref} 的链接与数据源 {name} 不一致")
        builds[ref] = (name, fmt, names[name])
    for tab, (cells, _) in zip(TABS, sheets):
        for ref, (_, _, url) in cells.items():
            if url.startswith("#") and url not in targets:
                raise ValueError(f"{tab} {ref} 的目标行不存在 {url}")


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


def anchor(docs, url, label, notebook):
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
        if (
            target.fragment
            and path.suffix == ".html"
            and f'id="{unquote(target.fragment)}"'
            not in path.read_text(encoding="utf-8")
        ):
            raise ValueError(f"找不到章节 {url}")
        if not notebook:
            url = (
                posixpath.relpath("team/" + target.path, "assets")
                + url[len(target.path) :]
            )
    return f'<a href="{html.escape(url)}">{label}</a>'


def render(docs, sheet, runs, notebook, sources=False):
    """Preserve the workbook's task merges and explicitly selected comparison steps."""
    cells, spans = sheet
    columns = RUN if runs else SOURCES if sources else DATA
    title = "records" if runs else "sources" if sources else "index"
    tab = 2 if runs else 0 if sources else 1
    table = [f'<table class="{title}">', "<thead><tr>"]
    if runs:
        table.append(
            f'<th colspan="4">训练任务与数据</th><th colspan="5">训练设置与记录</th><th colspan="{len(METRICS)}">评测指标</th><th colspan="2">结果与跟进</th></tr><tr>'
        )
    for col in columns:
        table.append(f"<th>{html.escape(cells[col + '2'][0])}</th>")
    table.append("</tr></thead><tbody>")
    required = "ABE" if runs else "AB" if sources else "ABC"
    current = {}
    seen = set()
    groups = {}
    records = set()
    numbers = sorted(
        {int(ref[1:]) for ref in cells if ref[0] in columns and int(ref[1:]) >= 3}
    )
    for row in numbers:
        for col in columns:
            ref = f"{col}{row}"
            if spans.get(ref, 1):
                value, fmt, link = cells.get(ref, ("", "", ""))
                if isinstance(value, str):
                    value = value.strip()
                    if runs and col == "I" and value.isdecimal():
                        value = int(value)
                current[col] = value, fmt, link
        if runs and not any(current[c][0] != "" for c in columns[1:]):
            # Reserved type, e.g. SLOW COT, with no experiment yet.
            continue
        key = tuple(current[c][0] for c in required)
        if "" in key:
            missing = "、".join(cells[c + "2"][0] for c in required if not current[c][0])
            raise ValueError(f"{TABS[tab]}第 {row} 行缺少必填的{missing}")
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
        if key in seen:
            raise ValueError(f"{TABS[tab]}第 {row} 行重复登记 {key}")
        seen.add(key)
        current["id"] = f"{PREFIXES[tab]}-{row}"
        # Keep appended batches beside their source, within the same construction type.
        subgroup = key[1] if not runs and not sources else None
        groups.setdefault(key[0], {}).setdefault(subgroup, []).append(current.copy())

    rows = [entry for group in groups.values() for items in group.values() for entry in items]
    if sources:
        sizes = [entry["F"][0] for entry in rows if entry["F"][0] != ""]
        if sizes:
            heading = html.escape(str(cells.get("C1", ("来源与规模",))[0]))
            table.insert(
                1,
                f"<caption>{heading} · 全表本地占用 {sum(sizes) / 1000:,.2f} TB · 已统计 {len(sizes)} 个来源 · 下载进度按文件字节数计算</caption>",
            )
    merged = {}
    for col in "ABCD" if runs else "A" if sources else "AB":

        def identity(item, field=col):
            scope = "A" if field == "A" else "AB"
            return tuple(item[k][0] for k in scope), item[field]

        for _, group in groupby(enumerate(rows), lambda pair, fn=identity: fn(pair[1])):
            indices = [i for i, _ in group]
            merged[indices[0], col] = len(indices)
            for other in indices[1:]:
                merged[other, col] = 0
    for i, row_data in enumerate(rows):
        table.append(f'<tr id="{row_data["id"]}">')
        for index, col in enumerate(columns):
            span = merged.get((i, col), 1)
            if not span:
                continue
            v, fmt, url = row_data[col]
            label = html.escape(display(col, v, fmt, runs, sources))
            if sources and col == "I":
                label = label.replace("/", "/<wbr>")
            if runs and col == "G" and isinstance(v, str) and v.endswith(".yaml"):
                label = label.replace("/", "/<wbr>").replace("_", "_<wbr>")
            if url:
                label = anchor(docs, url, label, notebook)
            if col == "A":
                label = f"<strong>{label}</strong>"
            size = f' rowspan="{span}"' if span > 1 else ""
            table.append(f'<td class="col{index}"{size}>{label}</td>')
        table.append("</tr>")
    table.append("</tbody></table>")
    return "".join(table), len(records if runs else seen)


def export(docs=DOCS, check=False):
    team = docs / "team"
    with ZipFile(team / "data_and_training.xlsx") as book:
        tabs = ET.fromstring(book.read("xl/workbook.xml")).find(S + "sheets")
        if tuple(s.get("name") for s in tabs) != TABS:
            raise ValueError("工作表须为数据源、CoT 数据构建、SFT实验记录")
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
        sheets = [read_sheet(book, paths[t.get(RID)], strings, formats) for t in tabs]

    link_sources(sheets)
    page = docs / "assets/index.html"
    contents = page.read_text(encoding="utf-8")
    notebook = {"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    headings = [
        (
            "## 数据源\n\n[CoT 数据构建 ↓](#data)　·　[SFT实验记录 ↑](#runs)　·　[Excel](data_and_training.xlsx)"
            "　·　[按能力和负责人筛选](../assets/index.html#sources)"
        ),
        (
            "## CoT 数据构建\n\n[数据源 ↑](#sources)　·　[SFT实验记录 ↑](#runs)　·　[轨迹生成](../assets/data/cot_generate_pilot.html)"
            "　·　[事后打标](../assets/data/cot_posthoc_pilot.html)　·　[早期演示](../assets/data/fineart_cot_demo.html)"
            "　·　演示不计入正式产出。"
        ),
        (
            "## SFT实验记录\n\n[数据源 ↓](#sources)　·　[CoT 数据构建 ↓](#data)　·　[查看 SFT 实验](../assets/index.html#runs)"
            "　·　[8 项评测与 9B 基线](../assets/experiments/baseline_9b.html#steps)　·　空白表示暂无同口径成绩。点 Iter 查历史。"
        ),
    ]
    for i, (tab, css) in enumerate(
        (("sources", "sources"), ("data", "index"), ("runs", "records"))
    ):
        web, count = render(docs, sheets[i], i == 2, False, sources=i == 0)
        view, _ = render(docs, sheets[i], i == 2, True, sources=i == 0)
        pattern = f'<table class="{css}">.*?</table>'
        contents, num = re.subn(
            pattern, lambda _, value=web: value, contents, flags=re.DOTALL
        )
        if num != 1:
            raise ValueError("归档页缺少唯一的索引表")
        name = tabs[i].get("name")
        contents = re.sub(name + r" · \d+", f"{name} · {count}", contents)
        body = f'<a id="{tab}"></a>\n{headings[i]}\n\n{view}'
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
    if contents != page.read_text(encoding="utf-8"):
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
    for path, body in updates.items():
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(body, encoding="utf-8")
        tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只核对，不更新页面")
    export(check=parser.parse_args().check)
