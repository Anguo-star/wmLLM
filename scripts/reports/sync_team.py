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
TABS = ("数据源", "数据构建", "训练实验")
PREFIXES = ("src", "build", "run")
DATA = "ABCDEFGHIJK"
RUN = "ABCDEFGHIPQRST"  # The six secondary metrics remain expandable in Excel.
TAGS = {
    "自行处理": "derived",
    "自动标注": "label",
    "人工标注": "label",
}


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
    for prefix, (cells, _) in zip(PREFIXES, sheets):
        column, start = ("C", 4) if prefix == "run" else ("B", 3)
        for ref in cells:
            if ref.startswith(column) and int(ref[1:]) >= start:
                targets.add(f"#{prefix}-{ref[1:]}")
    for ref, (value, _, _) in sources.items():
        if ref[0] == "B" and int(ref[1:]) >= 3:
            name = str(value).strip()
            if name in names:
                raise ValueError(f"数据源名称重复 {name}")
            names[name] = "#src-" + ref[1:]
    reverse = {}
    family = ""
    for row in sorted(
        int(k[1:]) for k in builds if k.startswith("E") and int(k[1:]) >= 3
    ):
        ref = f"E{row}"
        value, fmt, url = builds[ref]
        name = str(value).strip()
        if name not in names:
            raise ValueError(f"数据构建 {ref} 的来源未登记 {name}")
        if url and url != names[name]:
            raise ValueError(
                f"数据构建 {ref} 的链接与数据源 {name} 不一致，请检查目标行"
            )
        builds[ref] = (name, fmt, names[name])
        if f"A{row}" in builds:
            family = builds[f"A{row}"][0]
        if f"B{row}" in builds:
            version = builds[f"B{row}"][0]
            reverse.setdefault(names[name], []).append(
                (f"{family} · {version}", f"#build-{row}")
            )
    for ref, (_, _, url) in sources.items():
        if ref.startswith("G") and url.startswith("#build-"):
            origin = builds.get("E" + url.removeprefix("#build-"))
            if not origin or origin[2] != "#src-" + ref[1:]:
                raise ValueError(f"数据源 {ref} 的关联构建未使用该来源，请检查目标行")
    for tab, (cells, _) in zip(TABS, sheets):
        for ref, (_, _, url) in cells.items():
            if url.startswith("#") and url not in targets:
                raise ValueError(f"{tab} {ref} 的目标行不存在 {url}")

    return reverse


def display(column, v, fmt, runs):
    if isinstance(v, str):
        return v
    literals = "".join(re.findall(r'"([^"]+)"', fmt))
    if not runs:
        if column == "G" and "%" in fmt:
            return f"{v:.2%}{literals}"
        return f"{v:,.0f}{literals}" if column in "EF" else f"{v:g}"
    if column == "C":
        return literals + f"{v:,.0f}"
    if column == "G":
        return f"{v:.2%}"
    if column == "H":
        return f"{v:+g}" if v else "0"
    if column == "I":
        if "%" in fmt:
            return literals + f"{v:.2%}"
        return f"{v:.2f}{literals}"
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
        if not path.is_relative_to(docs.resolve()) or not path.is_file():
            raise ValueError(f"找不到 docs 下的链接文件 {url}")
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


def expand_links(docs, summary, items, notebook):
    if summary == "采样配方":
        units = {str(value).rpartition("（按")[2] for value, _ in items}
        if len(units) == 1 and units <= {"包）", "样本）"}:
            summary += " · 按" + units.pop()[:-1]
            items = [(str(value).rpartition("（按")[0], url) for value, url in items]
    links = [
        anchor(docs, url, html.escape(str(text)), notebook)
        if url
        else html.escape(str(text))
        for text, url in items
    ]
    return f"<details><summary>{summary}</summary>" + "<br>".join(links) + "</details>"


def render(docs, sheet, runs, notebook, sources=False, reverse=None):
    cells, spans = sheet
    columns = RUN if runs else DATA
    start = 4 if runs else 3
    title = "records" if runs else "sources" if sources else "index"
    tab = 2 if runs else 0 if sources else 1
    headers = []
    metrics = []
    for col in columns:
        if runs and col in "GHI":
            label = cells[col + "3"][0]
            metrics.append(f"<th>{html.escape(label)}</th>")
            if col == "G":
                headers.append('<th colspan="3">评测指标</th>')
        else:
            label = html.escape(cells[col + "2"][0])
            headers.append(
                f'<th rowspan="2">{label}</th>' if runs else f"<th>{label}</th>"
            )
    if runs:
        headers += ["</tr><tr>", *metrics]
    table = [f'<table class="{title}"><thead><tr>', *headers, "</tr></thead><tbody>"]
    numbers = sorted(
        {int(ref[1:]) for ref in cells if ref[0] in columns and ref[1:].isdigit()}
    )
    groups = set()
    seen = set()
    current = {}
    families = {}
    for row in numbers:
        if row < start:
            continue
        for col in columns:
            ref = f"{col}{row}"
            if spans.get(ref, 1):
                value, fmt, link = cells.get(ref, ("", "", ""))
                if isinstance(value, str):
                    value = value.strip()
                    if runs and col == "C" and value.isdecimal():
                        value = int(value)
                current[col] = value, fmt, link
        current["id"] = f"{PREFIXES[tab]}-{row}"
        if runs and spans.get(f"D{row}", 1):
            current["recipe"] = [
                (cells[ref][0], cells[ref][2])
                for ref in (f"{col}{row}" for col in "UVW")
                if ref in cells
            ]
        key = tuple(
            current[c][0] for c in ("ABDC" if runs else "AB" if sources else "ABE")
        )
        if "" in key:
            raise ValueError(
                f"{TABS[tab]}第 {row} 行缺少必填项，请检查系列、名称、来源或步数"
            )
        if runs and (
            not isinstance(key[-1], (float, int))
            or key[-1] < 0
            or int(key[-1]) != key[-1]
        ):
            raise ValueError(f"训练实验第 {row} 行的 Step 须为非负整数")
        if key in seen:
            raise ValueError(f"{TABS[tab]}第 {row} 行重复登记 {key}")
        seen.add(key)
        groups.add(key[:-1] if runs else key)
        families.setdefault(key[0], {}).setdefault(key[1] if runs else "", []).append(
            current.copy()
        )

    # Group additions made at the end without reordering or modifying the editable workbook.
    rows = []
    for models in families.values():
        for entries in models.values():
            if runs:
                schemes = list(dict.fromkeys(item["D"][0] for item in entries))
                entries.sort(
                    key=lambda item: (schemes.index(item["D"][0]), -item["C"][0])
                )
            rows.extend(entries)
    merged = {}
    for col in "ABDEFQRST" if runs else "A":

        def identity(item, field=col):
            scope = "A" if field == "A" else "AB" if field == "B" else "ABD"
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
            label = html.escape(display(col, v, fmt, runs))
            if url:
                label = anchor(docs, url, label, notebook)
            if runs and col == "D" and row_data["recipe"]:
                label += expand_links(docs, "采样配方", row_data["recipe"], notebook)
            if sources and col == "G" and reverse:
                matches = reverse.get("#" + row_data["id"], [])
                if len(matches) > 1:
                    label = expand_links(
                        docs, f"{len(matches)} 条构建", matches, notebook
                    )
                elif matches:
                    label = anchor(
                        docs,
                        matches[0][1],
                        html.escape(str(v or matches[0][0])),
                        notebook,
                    )
            if not runs and not sources and col == "C" and not notebook:
                label = f'<span class="kind {TAGS.get(v, "other")}">{label}</span>'
            if col == "A":
                label = f"<strong>{label}</strong>"
            size = f' rowspan="{span}"' if span > 1 else ""
            table.append(f'<td class="col{index}"{size}>{label}</td>')
        table.append("</tr>")
    table.append("</tbody></table>")
    return "".join(table), len(groups)


def export(docs=DOCS, check=False):
    team = docs / "team"
    with ZipFile(team / "data_and_training.xlsx") as book:
        tabs = ET.fromstring(book.read("xl/workbook.xml")).find(S + "sheets")
        if tuple(s.get("name") for s in tabs) != TABS:
            raise ValueError("工作表须为数据源、数据构建、训练实验")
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

    reverse = link_sources(sheets)
    page = docs / "assets/index.html"
    contents = page.read_text(encoding="utf-8")
    notebook = {"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    headings = [
        (
            "## 数据源\n\n[数据构建 ↓](#data)　·　[训练实验 ↓](#runs)　·　[Excel](data_and_training.xlsx)"
            "　·　[按能力和负责人筛选](../assets/index.html#sources)"
        ),
        (
            "## 数据构建\n\n[数据源 ↑](#sources)　·　[训练实验 ↓](#runs)　·　[CoT 仅演示](../assets/data/fineart_cot_demo.html)"
            "　·　点来源回查原始包或场景，点占比看明细。训练权重见实验方案。"
        ),
        (
            "## 训练实验\n\n[数据构建 ↑](#data)　·　[按能力和负责人筛选](../assets/index.html#runs)"
            "　·　差值为 RT100 相对对照的百分点变化。空白表示暂无结果。"
        ),
    ]
    for i, (tab, css) in enumerate(
        (("sources", "sources"), ("data", "index"), ("runs", "records"))
    ):
        web, count = render(
            docs, sheets[i], i == 2, False, sources=i == 0, reverse=reverse
        )
        view, _ = render(docs, sheets[i], i == 2, True, sources=i == 0, reverse=reverse)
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
