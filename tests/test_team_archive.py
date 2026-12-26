"""Offline checks for the team workbook and its linked version snapshots."""

import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest

from scripts.reports.sync_team import export, link_sources, render

DOCS = Path(__file__).resolve().parents[1] / "docs"
TEAM = DOCS / "team"
ASSETS = DOCS / "assets"
DEMO = "fineart_cot_demo.html"
S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
SHEETS = ["数据源", "数据构建", "训练实验"]


@pytest.fixture(scope="module")
def workbook():
    with ZipFile(TEAM / "data_and_training.xlsx") as source:
        assert source.testzip() is None
        book = ET.fromstring(source.read("xl/workbook.xml"))
        assert [s.get("name") for s in book.iter(S + "sheet")] == SHEETS
        text = []
        if "xl/sharedStrings.xml" in source.namelist():
            strings = ET.fromstring(source.read("xl/sharedStrings.xml"))
            text = ["".join(t.itertext()) for t in strings]
        result = []
        for idx in range(1, len(SHEETS) + 1):
            sheet = ET.fromstring(source.read(f"xl/worksheets/sheet{idx}.xml"))
            cells = {}
            for c in sheet.iter(S + "c"):
                val = c.findtext(S + "v")
                if c.get("t") == "inlineStr":
                    cells[c.get("r")] = "".join(c.itertext())
                elif val is not None:
                    cells[c.get("r")] = text[int(val)] if c.get("t") == "s" else val
            rels = ET.fromstring(
                source.read(f"xl/worksheets/_rels/sheet{idx}.xml.rels")
            )
            urls = {r.get("Id"): r.get("Target").replace("\\", "/") for r in rels}
            targets = {}
            for link in sheet.iter(S + "hyperlink"):
                url = urls[link.get(RID)] if link.get(RID) else ""
                if link.get("location"):
                    url += "#" + link.get("location")
                targets[link.get("ref").split(":")[0]] = url
            result.append((sheet, cells, targets))
        return result


class Snapshot(HTMLParser):
    """Inspect the static content that is usable without a JS runtime."""

    def __init__(self, path):
        super().__init__()
        self.links = []
        self.sections = set()
        self.fallback = False
        self.title = ""
        self.samples = 0
        self.stages = 0
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag in {"main", "noscript", "figure", "h1"}:
            self.sections.add(tag)
        if tag == "a" and "href" in values:
            self.links.append(values["href"])
            if "noscript" in self.sections and values["href"].startswith("#"):
                self.fallback = True
        if tag == "script":
            assert "src" not in values
        if tag == "link":
            assert values.get("rel") != "stylesheet"
        if tag == "img":
            assert not values.get("src", "").startswith(("http", "//"))
            if {"main", "figure"} <= self.sections and values.get("src", "").startswith(
                "data:image/"
            ):
                self.samples += 1
        if "main" in self.sections and "stage" in values.get("class", "").split():
            self.stages += 1

    def handle_endtag(self, tag):
        self.sections.discard(tag)

    def handle_data(self, data):
        if {"main", "h1"} <= self.sections:
            self.title += data.strip()


def test_archive_destinations(workbook):
    targets = {}
    index = (ASSETS / "index.html").read_text(encoding="utf-8")
    for folder, (_, _, links) in zip(("data", "data", "experiments"), workbook):
        relative = {
            unquote(urlsplit(u).path)
            for u in links.values()
            if u.startswith(f"../assets/{folder}/")
        }
        assert relative
        for url in relative:
            page = (TEAM / url).resolve()
            assert page.parent == (ASSETS / folder).resolve()
            assert page.is_file() and f"{folder}/{page.name}" in index
            body = Snapshot(page)
            assert body.fallback and body.title
            if folder == "data":
                assert body.samples
                assert body.stages == 3
            for href in body.links:
                target = urlsplit(href)
                if target.scheme or not target.path:
                    continue
                path = (page.parent / unquote(target.path)).resolve()
                if not path.is_relative_to(DOCS.resolve()):
                    # The optional full video viewer belongs to the sibling CoT project.
                    assert page.name == DEMO and target.path.endswith(
                        "/ljx/cot-data/demo/index.html"
                    )
                else:
                    assert path.is_file(), (page.name, href)
                    if target.fragment and path.suffix == ".html":
                        if path not in targets:
                            markup = path.read_text(encoding="utf-8")
                            targets[path] = set(re.findall(r'\bid="([^"]+)"', markup))
                        assert unquote(target.fragment) in targets[path], (
                            page.name,
                            href,
                        )


def row_numbers(cells, column="B", start=3):
    """Ignore blank rows that an editor may add while applying formatting."""
    return sorted(
        int(ref[1:])
        for ref, value in cells.items()
        if ref.startswith(column)
        and ref[1:].isdigit()
        and int(ref[1:]) >= start
        and value
    )


def test_indexes_only(workbook):
    notebook = json.loads((TEAM / "preview.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4 and len(notebook["cells"]) == len(SHEETS)
    contents = ["".join(cell["source"]) for cell in notebook["cells"]]
    index = (ASSETS / "index.html").read_text(encoding="utf-8")
    for pos, prefix in enumerate(("src", "build", "run")):
        sheet, cells, _ = workbook[pos]
        cell = notebook["cells"][pos]
        assert cell["cell_type"] == "markdown" and not cell.get("attachments")
        source = contents[pos]
        assert SHEETS[pos] in source
        assert (
            source.count("<table") == 1
            and "<pre" not in source
            and "data:image/" not in source
        )
        assert not list(sheet.iter(S + "drawing"))
        numbers = row_numbers(cells, "C", 4) if prefix == "run" else row_numbers(cells)
        for view in (source, index):
            ids = re.findall(rf'<tr\b[^>]*\bid="{prefix}-(\d+)"', view)
            assert sorted(map(int, ids)) == numbers
        assert all(key in source for key in ("重点能力", "进度", "负责人", "下一步"))
        for href in re.findall(r'href="([^"]+)"', source):
            target = urlsplit(href)
            if target.scheme:
                continue
            if not target.path:
                assert any(f'id="{target.fragment}"' in view for view in contents), href
                continue
            path = TEAM / unquote(target.path)
            assert path.is_file()
            if target.fragment:
                assert f'id="{unquote(target.fragment)}"' in path.read_text(
                    encoding="utf-8"
                )


def test_source_links(workbook):
    (_, sources, links), (_, builds, build_links), _ = workbook
    assert sources["A2"] == "类别" and sources["B2"] == "数据源"
    assert sources["G2"] == "关联构建"
    names = {}
    reverse_links = {}
    scenes = set()
    for row in row_numbers(sources):
        if f"A{row}" in sources:
            category = sources[f"A{row}"]
        name = sources[f"B{row}"].strip()
        assert name and name not in names
        names[name] = row
        if category == "场景任务":
            scenes.add(name)
            assert sources[f"D{row}"] and links[f"D{row}"]
            assert sources[f"F{row}"] and links[f"B{row}"]
        reverse = links.get(f"G{row}", "")
        if reverse.startswith("#"):
            location = reverse.replace("'", "").replace("$", "")
            match = re.fullmatch(r"#数据构建![A-K](\d+)", location)
            assert match and builds["E" + match[1]].strip() == name, (name, reverse)
            reverse_links[str(row)] = match[1]

    # Plain text in E is valid for newly added rows. An existing link must agree
    # with the name, and both previews must resolve it to the same source row.
    expected = {}
    linked = set()
    for row in row_numbers(builds):
        name = builds[f"E{row}"].strip()
        assert name in names, (row, name)
        origin = names[name]
        expected[str(row)] = str(origin)
        target = build_links.get(f"E{row}")
        if target:
            assert target.replace("'", "").replace("$", "") == f"#数据源!B{origin}"
            linked.add(name)
    assert linked and reverse_links
    simulated = {
        builds[f"E{i}"]
        for i in row_numbers(builds)
        if builds.get(f"C{i}") == "仿真构建"
    }
    assert simulated and simulated <= scenes
    notebook = json.loads((TEAM / "preview.ipynb").read_text(encoding="utf-8"))
    for view in (
        "\n".join("".join(cell["source"]) for cell in notebook["cells"]),
        (ASSETS / "index.html").read_text(encoding="utf-8"),
    ):
        rows = dict(
            re.findall(r'<tr\b[^>]*\bid="([^"]+)"[^>]*>(.*?)</tr>', view, re.DOTALL)
        )
        for row, origin in expected.items():
            assert f'href="#src-{origin}"' in rows[f"build-{row}"], (row, origin)
        for origin, row in reverse_links.items():
            assert f'href="#build-{row}"' in rows[f"src-{origin}"], (origin, row)


def test_data_groups_and_demo(workbook):
    (_, sources, _), (sheet, data, links), (_, runs, _) = workbook
    assert data["A2"] == "数据系列" and data["C2"] == "构建方式"
    assert data["D2"] == "直接上游" and data["E2"] == "数据源"
    assert data["G2"] == "来源分布"
    assert any(
        "仅演示" in cells.get("F1", "") and refs.get("F1", "").endswith(DEMO)
        for _, cells, refs in workbook[:2]
    )
    assert "仅演示" in (ASSETS / "data" / DEMO).read_text(encoding="utf-8")
    assert not any("fineart-cot@" in v.lower() for v in runs.values())
    for cells in (sources, data):
        assert all("演示" not in cells[f"B{i}"] for i in row_numbers(cells))

    spans = {cell.get("ref") for cell in sheet.iter(S + "mergeCell")}
    series = {}
    methods = set()
    for row in row_numbers(data):
        if f"A{row}" in data:
            group = data[f"A{row}"]
            if group not in series and group in {"FineART", "SPAR"}:
                assert any(span.startswith(f"A{row}:A") for span in spans)
        series.setdefault(group, []).append(row)
        methods.add(data[f"C{row}"])
        if data.get(f"I{row}") not in {"计划中", "构建中", "标注中"}:
            assert data.get(f"F{row}") and data.get(f"G{row}")
        if links.get(f"B{row}"):
            assert links.get(f"G{row}"), row
    assert {"FineART", "SPAR", "HY-UMI", "双臂仿真", "历史起点"} <= series.keys()
    assert {"自行处理", "自动标注", "仿真构建"} <= methods
    # Compare output counts, not the sampling weights of the training recipe.
    for version in ("V8", "V9", "V10", "V11"):
        rows = series[f"Fast Action {version}"]
        names = {data[f"E{i}"] for i in rows}
        assert {"FineART", "HY-UMI"} <= names
        assert len(names) == len(rows)
        total = sum(int(data[f"F{i}"]) for i in rows)
        for i in rows:
            assert float(data[f"G{i}"]) == pytest.approx(int(data[f"F{i}"]) / total)


def test_training_hierarchy(workbook):
    sheet, cells, _ = workbook[2]
    assert cells["G2"] == "评测指标" and "评测状态" not in cells.values()
    ranges = {c.get("ref") for c in sheet.iter(S + "mergeCell")}
    assert "G2:O2" in ranges
    for col in ("A", "B"):
        assert any(re.fullmatch(rf"{col}[4-9]\d*:{col}\d+", r) for r in ranges)
    assert [r for r in ranges if r.startswith("C") and ":C" in r] == ["C2:C3"]
    seen = set()
    last = {}
    for row in row_numbers(cells, "C", 4):
        i = str(row)
        for col in ("A", "B", "D"):
            if col + i in cells:
                last[col] = cells[col + i]
        step = int(cells["C" + i])
        key = (last["A"], last["B"], last["D"], step)
        assert key not in seen
        seen.add(key)
    for name in ("SPAR 单步动作", "SPAR V3"):
        assert {
            s
            for v, m, recipe, s in seen
            if (v, m, recipe) == (name, "27B", "机器人 90%")
        } == {3000}
    assert ("SPAR V4", "27B", "混合测速", 8) not in seen


def test_preview_sync(workbook):
    export(check=True)
    _, values, _ = workbook[2]
    for row in row_numbers(values, "C", 4):
        i = str(row)
        if (
            values.get("A" + i) == "Fast Action V10"
            and values.get("P" + i) == "V9 · 3000"
        ):
            assert float(values["H" + i]) == -5
            break
    else:
        pytest.fail("Missing paired 3000-step result")


@pytest.mark.parametrize("kind", ["source", "build", "run"])
def test_add_record_and_reject_duplicate(kind):
    runs = kind == "run"
    sources = kind == "source"
    columns = "ABCDEFGHIPQRST" if runs else "ABCDEFGHIJK"
    sheet = {col + "2": (col, "", "") for col in columns}
    if runs:
        sheet.update({col + "3": (col, "", "") for col in "GHI"})
    row = 4 if runs else 3
    values = {
        "A": "Example",
        "B": "9B" if runs else "V1",
        "C": 100 if runs else "人工标注",
    }
    if runs:
        values.update({"D": "策略 A", "Q": "搬运放置", "S": "甲", "T": "复查 A<B"})
    else:
        values.update(
            {
                "E": "机器人原始轨迹",
                "F": "100 条轨迹",
                "H": "搬运放置",
                "J": "甲",
                "K": "复查 A<B",
            }
        )
    for i in range(2):
        sheet.update({c + str(row + i): (v, "", "") for c, v in values.items()})
        if not i:
            page, count = render(DOCS, (sheet, {}), runs, False, sources=sources)
            assert (
                count == 1
                and "搬运放置" in page
                and "甲" in page
                and "复查 A&lt;B" in page
            )
    with pytest.raises(ValueError, match="重复登记"):
        render(DOCS, (sheet, {}), runs, False, sources=sources)


def test_append_to_existing_group():
    cells = {col + "2": (col, "", "") for col in "ABCDEFGHIJK"}
    for row, source, version in [
        (3, "FineART", "V1"),
        (4, "SPAR", "V1"),
        (5, "FineART", "V2"),
    ]:
        cells[f"A{row}"] = (source, "", "")
        cells[f"B{row}"] = (version, "", "")
        cells[f"E{row}"] = (source + " 原始包", "", "")
    view, count = render(DOCS, (cells, {}), False, True)
    assert count == 3
    assert view.count(">FineART<") == 1
    assert view.index('id="build-5"') < view.index('id="build-4"')
    assert view.index("V2") < view.index("SPAR")


def test_new_build_resolves_each_source_by_name():
    origins = {"B3": ("轨迹甲", "", ""), "B4": ("轨迹乙", "", "")}
    builds = {col + "2": (col, "", "") for col in "ABCDEFGHIJK"}
    for row, name in [(3, "轨迹乙"), (4, "轨迹甲")]:
        builds[f"A{row}"] = ("动作", "", "")
        builds[f"B{row}"] = ("V1", "", "")
        builds[f"E{row}"] = (name, "", "")
    sheets = [(origins, {}), (builds, {}), ({}, {})]
    link_sources(sheets)
    assert builds["E3"][2] == "#src-4" and builds["E4"][2] == "#src-3"
    view, count = render(DOCS, sheets[1], False, False)
    assert count == 2 and 'rowspan="2"' in view


@pytest.mark.parametrize(
    ("name", "target", "error"),
    [
        ("未知来源", "", "未登记"),
        ("轨迹甲", "#src-4", "不一致"),
        ("轨迹甲", "", "重复"),
    ],
)
def test_reject_unresolved_source(name, target, error):
    origins = {"B3": ("轨迹甲", "", ""), "B4": ("轨迹乙", "", "")}
    if error == "重复":
        origins["B4"] = origins["B3"]
    with pytest.raises(ValueError, match=error):
        link_sources([(origins, {}), ({"E3": (name, "", target)}, {}), ({}, {})])


def test_recipe_links_and_sampling_units(workbook):
    _, sources, _ = workbook[0]
    _, builds, _ = workbook[1]
    _, runs, urls = workbook[2]
    view = (ASSETS / "index.html").read_text(encoding="utf-8")
    for group, expected in (
        (
            "Fast Action V10",
            [("FineART", "60%"), ("HY-UMI", "20%"), ("Honey V2", "20%")],
        ),
        (
            "Fast Action V7",
            [("FineART", "60%"), ("HY-UMI", "20%"), ("Honey V2", "20%")],
        ),
    ):
        row = next(
            ref[1:] for ref, name in runs.items() if ref[0] == "A" and name == group
        )
        markup = view.split(f'id="run-{row}"', 1)[1].split("</tr>", 1)[0]
        assert "采样配方" in markup
        for col, (name, weight) in zip("UVW", expected):
            key = col + row
            assert name in runs[key] and weight in runs[key]
            index = urls[key].split("!B")[1]
            if name == "Honey V2":
                assert sources["B" + index] == name
                assert f'href="#src-{index}"' in markup
            else:
                assert builds["E" + index] == name
                assert f'href="#build-{index}"' in markup
            if group.endswith("V7") and col == "U":
                assert builds["B" + index].startswith("V6")
    assert "按包" in next(
        value
        for ref, value in runs.items()
        if ref.startswith("U") and "SPAR V4" in value
    )


def test_source_previews_catch_missing_formula_value():
    from io import BytesIO

    from scripts.reports.sync_team import display, read_sheet

    buf = BytesIO()
    with ZipFile(buf, "w") as book:
        book.writestr(
            "xl/worksheets/sheet2.xml",
            f'<worksheet xmlns="{S[1:-1]}"><sheetData><row r="3"><c r="G3"><f>F3/SUM(F3:F4)</f><v/></c></row></sheetData></worksheet>',
        )
    with ZipFile(buf) as book, pytest.raises(ValueError, match="G3.*重新计算"):
        read_sheet(book, "sheet2.xml", [], [""])
    assert display("G", 0.7353, "0.00%", False) == "73.53%"
