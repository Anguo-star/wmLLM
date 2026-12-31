"""Offline checks for the team workbook and its linked version snapshots."""

import base64
import json
import os
import re
from html import unescape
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
SHEETS = ["数据源", "CoT 数据构建", "SFT实验记录"]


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
                if (
                    page.name == "baseline_9b.html"
                    and path
                    == (DOCS.parent / "configs/eval/base/qwen3_5_9b.yaml").resolve()
                ):
                    assert (
                        path.is_file()
                        and "run_key: qwen3.5-9b-base" in path.read_text()
                    )
                elif not path.is_relative_to(DOCS.resolve()):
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
    contents = contents[1:] + contents[:1]
    notebook["cells"] = notebook["cells"][1:] + notebook["cells"][:1]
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
        numbers = row_numbers(cells, ("B", "C", "E")[pos])
        for view in (source, index):
            ids = re.findall(rf'<tr\b[^>]*\bid="{prefix}-(\d+)"', view)
            assert sorted(map(int, ids)) == numbers
        fields = (
            ("训练任务", "起始模型", "Iter", "分析结论", "负责人")
            if prefix == "run"
            else (
                "重点能力",
                "下载进度" if prefix == "src" else "进度",
                "负责人",
                "下一步",
            )
        )
        assert all(key in source for key in fields)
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


def test_cot_demo_only(workbook):
    _, sources, source_links = workbook[0]
    _, cot, links = workbook[1]
    assert cot["B2"] == "数据源" and cot["H2"] == "正式产出"
    assert cot["C5"] == "EP34542 · 示例" and cot["D5"] == "插入 USB"
    assert cot["K5"] == "仅演示" and not cot.get("H5")
    assert cot["L5"] == "ljx" and cot["G5"] == "90 个动作"
    assert cot["B5"] == sources["B5"] == "FineART"
    assert links["B5"] == "#'数据源'!B5"
    assert source_links["K5"] == "#'CoT 数据构建'!C5"
    assert links["C5"].endswith(DEMO)
    assert links["F5"].endswith(DEMO + "#example")
    assert all(not x.endswith(DEMO) for x in workbook[2][2].values())
    assert not any("Fast Action" in v or "SPAR V" in v for v in cot.values())


def test_cot_pilot_rows(workbook):
    sheet, cot, links = workbook[1]
    assert [cot[c + "2"] for c in "ABCDEFGHIJKLM"] == (
        "构造类型 数据源 构建批次 任务 输出协议与内容 样例图解 演示规模 正式产出 "
        "单集额度与耗时 重点能力 进度 负责人 下一步"
    ).split()
    merges = {m.get("ref") for m in sheet.iter(S + "mergeCell")}
    assert {"A1:B1", "C1:H1", "I1:K1", "L1:M1", "A3:A4", "A5:A7"} <= merges
    assert cot["A3"] == "轨迹生成" and cot["A5"] == "事后打标"
    pane = sheet.find(".//" + S + "pane")
    assert pane.get("state") == "frozen" and pane.get("topLeftCell") == "C3"
    assert links["I1"] == "#'数据源'!A1" and links["L1"] == "#'SFT实验记录'!A2"
    for row, src, page, batch, example, scale in [
        (3, 13, "generate", "", "example", "30 合格 · 58 轮"),
        (4, 14, "generate", "#dual-bin", "recovery-example", "8 合格 · 15 轮"),
        (6, 5, "posthoc", "", "example", "20 完成 · 2,310 个动作"),
        (7, 3, "posthoc", "#short-sources", "robodojo-example", "140 完成集"),
    ]:
        path = f"../assets/data/cot_{page}_pilot.html"
        assert cot[f"B{row}"] == workbook[0][1][f"B{src}"]
        assert links[f"B{row}"] == f"#'数据源'!B{src}"
        assert links[f"C{row}"] == path + batch
        assert links[f"F{row}"] == path + "#" + example
        assert links[f"I{row}"] == path + "#cost"
        assert scale in cot[f"G{row}"] and not cot.get(f"H{row}")
        assert cot[f"K{row}"] == "试产待核验"
        assert cot.get(f"L{row}", "") == ("ljx" if row >= 6 else "")


@pytest.mark.parametrize("kind", ["generate", "posthoc"])
def test_cot_pilot_snapshots(kind):
    path = ASSETS / "data" / f"cot_{kind}_pilot.html"
    assert path.stat().st_size < 350 * 1024
    page = path.read_text(encoding="utf-8")
    snapshot = Snapshot(path)
    assert snapshot.stages == 3 and snapshot.fallback and snapshot.title
    assert all(href.startswith("#") and f'id="{href[1:]}"' in page for href in snapshot.links)
    assert not re.search(r"<(?:script|link)\b|@import|url\(", page, re.I)
    images = re.findall(r'<img src="data:image/jpeg;base64,([^"]+)"', page)
    assert len(set(images)) == snapshot.samples == (8 if kind == "generate" else 7)
    for data in images:
        jpeg = base64.b64decode(data, validate=True)
        assert jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9")
    assert "eef_delta_cm_rad_v4" in page and page.count("<pre>&lt;think&gt;") == 2
    controls = re.findall(r'<pre class="control">(.*?)</pre>', page, re.S)
    assert len(controls) == 2
    for raw in controls:
        assert {"action", "actions", "rollout"} & json.loads(unescape(raw)).keys()
    if kind == "generate":
        for term in ("hold_and_pull_s62162", "dual_bin_sort_s62107", "未松爪",
                     "1,019,406", "26,826", "303,219", "promax", "24% → 24%"):
            assert term in page
    else:
        from wmllm.dataset.cot.sft_assembly import posthoc_examples

        for term in ("W093", "W010", "state_before", "transition_reasoning",
                     "29,901,381", "63,514,629", "98,624,331", "128,525,712"):
            assert term in page
        examples = {name: sft for name, _, _, sft in posthoc_examples()}
        content = unescape(re.sub(r'</pre>\s*<pre class="control">', "\n\n", page))
        for name in ("FineART · 双臂分拣积木", "RoboDojo · 试抬验真"):
            for message in examples[name]["messages"]:
                assert message["content"] in content


def test_source_assets():
    for name, expected in (
        ("fineart_raw", "fineart_v11"),
        ("hyumi_raw", "hyumi_v10"),
        ("spar_raw", "spar_v3"),
    ):
        source = Snapshot(ASSETS / "data" / (name + ".html"))
        assert expected + ".html" in source.links


def test_template_and_checkpoints(workbook):
    sheet, values, links = workbook[2]
    merges = {m.get("ref") for m in sheet.iter(S + "mergeCell")}
    assert "J1:Q1" in merges and values["J1"] == "评测指标"
    assert values["I2"] == "Iter" and values["S2"] == "负责人"
    tasks = {v: int(c[1:]) for c, v in values.items() if c[0] == "B" and int(c[1:]) > 2}
    for version, following in [(4, "SPAR SFT V5"), (5, "SPAR SFT V6"), (6, "Fast Action V1")]:
        start = tasks[f"SPAR SFT V{version}"]
        rows = [i for i in row_numbers(values, "E") if start <= i < tasks[following]]
        assert rows == [start, start + 1]
        for column in "BCD":
            assert f"{column}{start}:{column}{start + 1}" in merges
        page = f"../assets/sft/spar_v{version}.html"
        assert links[f"D{start}"] == page + "#data"
        for row, model, family, size in zip(rows, ("Qwen3.5-9B", "Qwen3.8-27B"),
                                             ("3_5_9b", "3_8_27b"), (9, 27), strict=True):
            assert values[f"E{row}"] == model
            config = f"v{version}_qwen{family}_fsdp2_bf16_spar_only.yaml"
            assert values[f"G{row}"] == f"configs/training/sft/spar/{config}"
            assert links[f"R{row}"] == page + f"#spar_v{version}_{size}b_robot_only"
            assert f"I{row}" not in values or not values[f"R{row}"].startswith("计划")
    assert values["I" + str(tasks["SPAR SFT V1"])] == "2500"
    for row in (tasks["Fast Action V1"], tasks["Fast Action V1"] + 1):
        assert values["I" + str(row)] == "3000"
    assert "SLOW COT" in values.values()
    assert "FAST" in values.values()


def test_task_assets(workbook):
    _, values, links = workbook[2]
    for row in row_numbers(values, "E"):
        if "B" + str(row) in values:
            task = links.get(f"D{row}", "").split("#")[0]
        conclusion = urlsplit(links[f"R{row}"])
        assert not task or conclusion.path == task
        version = TEAM / conclusion.path
        doc = version.read_text(encoding="utf-8")
        assert f'id="{conclusion.fragment}"' in doc
        if task:
            assert 'id="data"' in doc and "data:image/" in doc
        for href in Snapshot(version).links:
            parsed = urlsplit(href)
            if parsed.scheme:
                continue
            dest = version.parent / parsed.path if parsed.path else version
            assert dest.is_file(), (version.name, href)
            if parsed.fragment:
                assert f'id="{parsed.fragment}"' in dest.read_text(encoding="utf-8")


def test_step_comparison_rows():
    # Two checkpoints for the same configuration must survive synchronization.
    sheet = {c + "2": (c, "", "") for c in "ABCDEFGHIJKLMNOPQRS"}
    sheet.update(
        {
            c + "3": (value, "", "")
            for c, value in zip(
                "ABCDEFGHI",
                ["FAST", "V1", "动作", "来源", "9B", "全参", "配置", "记录", 3000],
            )
        }
    )
    sheet["I4"] = (2000, "", "")
    spans = {c + "4": 0 for c in "ABCDEFGH"}
    for notebook in (True, False):
        page, count = render(DOCS, (sheet, spans), True, notebook)
        assert count == 1 and "3,000" in page and "2,000" in page
        assert 'rowspan="2"' in page
    sheet["I4"] = (3000, "", "")
    with pytest.raises(ValueError, match="重复"):
        render(DOCS, (sheet, spans), True, False)


def test_step_requires_checkpoint():
    sheet = {c + "2": (c, "", "") for c in "ABCDEFGHIJKLMNOPQRS"}
    sheet.update(
        {c + "3": (v, "", "") for c, v in zip("ABEJ", ["FAST", "V1", "9B", 0.0])}
    )
    with pytest.raises(ValueError, match="checkpoint"):
        render(DOCS, (sheet, {}), True, False)


def test_preview_sync():
    export(check=True)


@pytest.mark.parametrize("kind", ["source", "build", "run"])
def test_add_record_and_reject_duplicate(kind):
    runs = kind == "run"
    sources = kind == "source"
    columns = (
        "ABCDEFGHIJKLMNOPQRS"
        if runs
        else "ABCDEFGHIJKLMN"
        if sources
        else "ABCDEFGHIJKLM"
    )
    sheet = {col + "2": (col, "", "") for col in columns}
    row = 3
    values = {
        "A": "Example",
        "B": "9B" if runs else "V1",
        "C": 100 if runs else "人工标注",
    }
    if runs:
        values.update(
            {
                "D": "策略 A",
                "E": "9B",
                "C": "搬运放置",
                "S": "甲",
                "R": "复查 A<B",
                "I": 100,
            }
        )
    elif sources:
        values.update(
            {
                "E": "100 条轨迹",
                "F": 1.25,
                "G": 0.5,
                "L": "搬运放置",
                "M": "甲",
                "N": "复查 A<B",
            }
        )
    else:
        values.update(
            {
                "E": "机器人原始轨迹",
                "G": "100 条轨迹",
                "J": "搬运放置",
                "L": "甲",
                "M": "复查 A<B",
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
    cells = {col + "2": (col, "", "") for col in "ABCDEFGHIJKLM"}
    for row, source, version in [
        (3, "FineART", "V1"),
        (4, "SPAR", "V1"),
        (5, "FineART", "V2"),
    ]:
        cells[f"A{row}"] = ("事后打标", "", "")
        cells[f"B{row}"] = (source, "", "")
        cells[f"C{row}"] = (version, "", "")
        cells[f"E{row}"] = (source + " 原始包", "", "")
    view, count = render(DOCS, (cells, {}), False, True)
    assert count == 3
    assert view.count(">FineART<") == 1
    assert 'class="col0" rowspan="3"' in view and 'class="col1" rowspan="2"' in view
    assert view.index('id="build-5"') < view.index('id="build-4"')
    assert view.index("V2") < view.index("SPAR")


def test_cot_requires_batch_and_scopes_source_by_type():
    cells = {col + "2": (col, "", "") for col in "ABCDEFGHIJKLM"}
    for row, kind in enumerate(("轨迹生成", "事后打标"), 3):
        cells[f"A{row}"] = (kind, "", "")
        cells[f"B{row}"] = ("同源", "", "")
        cells[f"C{row}"] = ("试产", "", "")
    view, count = render(DOCS, (cells, {}), False, True)
    assert count == 2 and view.count(">同源<") == 2
    del cells["C4"]
    with pytest.raises(ValueError, match="缺少必填"):
        render(DOCS, (cells, {}), False, True)
    sources = {"B3": ("同源", "", ""), "K3": ("试产", "", "#build-4")}
    with pytest.raises(ValueError, match="目标行不存在"):
        link_sources([(sources, {}), (cells, {}), ({}, {})])


def test_cot_source_lookup():
    sources = {"B3": ("甲", "", ""), "B4": ("乙", "", "")}
    batches = {"B3": ("乙", "", ""), "B4": ("甲", "", "")}
    link_sources([(sources, {}), (batches, {}), ({}, {})])
    assert batches["B3"][2] == "#src-4" and batches["B4"][2] == "#src-3"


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
        link_sources([(origins, {}), ({"B3": (name, "", target)}, {}), ({}, {})])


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


def test_training_configuration_links(workbook):
    _, cells, links = workbook[2]
    assert [cells[c + "2"] for c in "FGHI"] == [
        "微调方式",
        "训练配置",
        "训练过程记录",
        "Iter",
    ]
    assert [cells[c + "2"] for c in "JKLMNOPQ"] == [
        "RoboTwin 500",
        "LIBERO Spatial",
        "LIBERO Object",
        "LIBERO Goal",
        "LIBERO 10",
        "ERQA",
        "CV-Bench",
        "MMMU",
    ]
    assert not {"验证 Loss", "数字 Loss"} & set(cells.values())
    for i in row_numbers(cells, "E"):
        if f"H{i}" in cells:
            assert cells[f"H{i}"] == "swanlab"
            assert urlsplit(links[f"H{i}"]).hostname == "swanlab.cn"
        if f"G{i}" not in cells:
            continue
        config = cells[f"G{i}"]
        if config.endswith("（历史快照）"):
            assert links[f"G{i}"].endswith(".html#config")
            continue
        assert links[f"G{i}"] == "../../" + config
        path = DOCS.parent / config
        assert path.resolve().is_relative_to(DOCS.parent / "configs/training/sft")
        assert path.is_file() and path.suffix == ".yaml"
        assert cells[f"F{i}"] in {"全参", "部分冻结", "LoRA"}


def test_config_link_and_plain_path_identify_one_run(tmp_path):
    config = "configs/training/sft/test.yaml"
    path = tmp_path / config
    path.parent.mkdir(parents=True)
    path.touch()
    cells = {c + "2": (c, "", "") for c in "ABCDEFGHIJKLMNOPQRS"}
    for row in ("3", "4"):
        for c, value in zip("ABEGI", ("FAST", "V1", "9B", config, 3000)):
            cells[c + row] = (value, "", "")
    cells["G4"] = (config, "", "../../" + config)
    with pytest.raises(ValueError, match="重复登记"):
        render(tmp_path / "docs", (cells, {}), True, False)
    cells["G4"] = (config, "", "../../configs/training/sft/other.yaml")
    with pytest.raises(ValueError, match="链接不一致"):
        render(tmp_path / "docs", (cells, {}), True, False)


def test_base_9b_full_evaluation(workbook):
    _, cells, links = workbook[2]
    row = next(
        str(i)
        for i in row_numbers(cells, "E")
        if cells[f"E{i}"] == "Qwen3.5-9B" and cells.get(f"I{i}") == "0"
    )
    scores = [float(cells[col + row]) for col in "JKLMNOPQ"]
    assert scores == pytest.approx(
        [
            22 / 500,
            0,
            0,
            0,
            0,
            183 / 400,
            (0.8229018869035354 + 0.9208333333333333) / 2,
            517 / 900,
        ]
    )
    assert links["I" + row].endswith("/baseline_9b.html#steps")
    report = (
        (ASSETS / "experiments/baseline_9b.html").read_text().split('id="history"')[0]
    )
    assert "qwen3-5-9b-base-1bf075555f77b930" in report
    for page in [
        report,
        (ASSETS / "index.html").read_text(),
        (TEAM / "preview.ipynb").read_text(),
    ]:
        assert "RT100</th>" not in page
        assert page.count(">0.00%<") >= 4
        for score in scores:
            assert f">{score:.2%}<" in page


def test_spar_v4_9b_iter800_evaluation(workbook):
    sheet, cells, links = workbook[2]
    assert (cells["B9"], cells["E9"]) == ("SPAR SFT V4", "Qwen3.5-9B")
    assert cells["H9"] == "swanlab"
    assert links["H9"] == "https://swanlab.cn/@ag666/wmLLM/runs/hcgpdhox"
    assert cells["I9"] == "800"
    assert links["I9"] == "../assets/experiments/spar_v4_9b_robot_only.html#steps"
    for col in "IJKLMNOPQ":
        assert sheet.find(f".//{S}c[@r='{col}9']").get("t", "n") == "n"
    scores = [float(cells[col + "9"]) for col in "JKLMNOPQ"]
    assert scores == [0.02, 0, 0, 0.002, 0, 0.3225, 0.8424395930842974, 0.5177777777777778]

    formatted = [f"{score:.2%}" for score in scores]
    report = (ASSETS / "experiments/spar_v4_9b_robot_only.html").read_text()
    steps = report.split('id="steps"', 1)[1].split("</section>", 1)[0]
    assert "iter-800/summary.json" in steps and "iter-400/summary.json" in steps
    assert "77.90%" in steps and "90.58%" in steps
    assert re.findall(r"<b>(\d+\.\d{2}%)</b>", steps) == formatted
    preview = json.loads((TEAM / "preview.ipynb").read_text())
    for page in [
        (ASSETS / "index.html").read_text(),
        "".join(preview["cells"][0]["source"]),
    ]:
        row = page.split('<tr id="run-9">', 1)[1].split("</tr>", 1)[0]
        assert 'spar_v4_9b_robot_only.html#steps">800</a>' in row
        assert re.findall(r">(\d+\.\d{2}%)<", row) == formatted


@pytest.mark.parametrize("score", [-0.01, 57.44, "n/a"])
def test_invalid_benchmark_score(score):
    cells = {c + "2": (c, "", "") for c in "ABCDEFGHIJKLMNOPQRS"}
    cells.update(
        {
            c + "3": (v, "", "")
            for c, v in zip("ABEIQ", ["FAST", "V1", "9B", 3000, score])
        }
    )
    with pytest.raises(ValueError, match="Q3"):
        render(DOCS, (cells, {}), True, False)


def test_source_storage_and_downloads(workbook):
    _, cells, links = workbook[0]
    assert [cells[c + "2"] for c in "FGHI"] == [
        "本地占用 (GB)",
        "下载进度",
        "下载链接",
        "本地路径",
    ]
    assert "核验进度" not in cells.values() and "进度" not in cells.values()
    for i in range(3, 13):
        assert links[f"H{i}"].startswith(links[f"D{i}"] + "/tree/")
        assert cells[f"I{i}"].startswith("dataset/ag_data/data/")
        assert float(cells[f"F{i}"]) > 0
        assert 0 <= float(cells[f"G{i}"]) <= 1
    for i in range(13, 17):
        assert cells[f"G{i}"] == "不适用" and f"H{i}" not in links
    total = sum(float(cells[f"F{i}"]) for i in row_numbers(cells) if f"F{i}" in cells)
    assert float(cells["F1"]) == pytest.approx(total / 1000)


def test_source_storage_render():
    cells = {c + "2": (c, "", "") for c in "ABCDEFGHIJKLMN"}
    cells.update(
        {
            "A3": ("下载", "", ""),
            "B3": ("来源", "", ""),
            "F3": (0.0044, "", ""),
            "G3": (0.1712, "", ""),
        }
    )
    page, _ = render(DOCS, (cells, {}), False, False, sources=True)
    assert "0.0044" in page and "17.12%" in page
    cells["G3"] = (74.43, "", "")
    with pytest.raises(ValueError, match="G3"):
        render(DOCS, (cells, {}), False, False, sources=True)


@pytest.fixture(scope="module")
def sample_payload():
    sample = (TEAM / "samples.html").read_text()
    return json.loads(sample.split('<script id="payload" type="application/json">')[1].split("</script>")[0])


@pytest.mark.parametrize("version", [4, 5])
def test_pure_spar_snapshots(version, sample_payload):
    from hashlib import sha256
    from html import unescape

    data = ASSETS / f"data/spar_v{version}.html"
    snapshot = Snapshot(data)
    assert snapshot.samples == 3 and snapshot.stages == 3 and snapshot.fallback
    assert "spar_v5.html" in snapshot.links
    # Both versions use the same camera frames. Only the dialogue rendering changes.
    images = r'data:image/[^"]+'
    assert re.findall(images, data.read_text()) == re.findall(images, (ASSETS / "data/spar_v4.html").read_text())
    for size in ["9B", "27B"]:
        conf = sample_payload["configs"][f"SP{version}-{size}"]
        config = DOCS.parent / conf["config_path"]
        assert conf["sha256"] == sha256(config.read_bytes()).hexdigest()
        assert conf["train"]["options"]["robot_percent"] == 100
        page = ASSETS / f"experiments/spar_v{version}_{size.lower()}_robot_only.html"
        assert Snapshot(page).fallback and conf["sha256"] in page.read_text()
        assert unescape(page.read_text().split("<pre>", 1)[1].split("</pre>", 1)[0]) == config.read_text()
    if version == 5:
        from wmllm.protocols.eef_delta.fast import (
            CONTROL_SUBTASK_REPLY,
            FUTURE_ACTION_REPLY,
            IDM_REPLY,
        )

        for name, example in sample_payload["samples"].items():
            for i, turn in enumerate(example["turns"]):
                answer = json.loads(turn["v5_answer"])
                if name in ("control", "rotation"):
                    assert CONTROL_SUBTASK_REPLY in turn["v5_user"]
                    assert list(answer) == ["subtask", "action"]
                    stage = example["instruction"].rstrip(".") if name == "control" else (
                        "Grab the blue toothbrush cup on the table with the right arm" if i < 3
                        else "Place the held blue toothbrush cup into white plastic bag"
                    )
                    assert answer == {"subtask": stage, "action": turn["sparse"]}
                elif name == "future":
                    assert FUTURE_ACTION_REPLY in turn["v5_user"]
                    assert answer == {"actions": turn["sparse"]} and len(answer["actions"]) == 4
                elif name == "idm":
                    assert IDM_REPLY in turn["v5_user"]
                    assert answer == {"action": turn["sparse"]}
                else:
                    assert name == "grounding" and turn["v5_user"] == turn["user"]
                    assert answer == turn["sparse"]
                assert "one json block" not in turn["v5_user"]
        assert sample_payload["samples"]["control"]["turns"][0]["v5_answer"] in data.read_text()


@pytest.fixture(scope="module")
def v5_cards():
    page = (DOCS / "sft.html").read_text()
    samples, archive = page.split('<details class="archive" id="v4-archive">')
    samples = samples.split('<section id="v5-samples"')[1]
    archive = archive.split('id="v3-archive"')[0]
    assert '<details id="v5-control" class="v4-case" open>' in samples
    parts = re.split(r'<details id="v5-([\w-]+)" class="v4-case"', samples)
    cases = dict(zip(parts[1::2], parts[2::2], strict=True))
    assert len(cases) == 6 and archive.count('class="v4-case"') == 5
    return cases, archive


def _card_text(card):
    from html import unescape

    system = unescape(card.split("<pre>", 1)[1].split("</pre>")[0])
    users = re.findall(r'输入 · User</b><pre>(.*?)</pre>', card, re.DOTALL)
    replies = re.findall(r'<pre class="v4-reply">(.*?)&lt;\|im_end\|&gt;</pre>', card)
    return system, list(map(unescape, users)), list(map(unescape, replies))


def test_v5_handbook_cards(sample_payload, v5_cards):
    from wmllm.protocols.eef_delta.fast import CONTROL_ACTION_REPLY

    cases, archive = v5_cards
    examples = sample_payload["samples"]
    images = r'src="(data:image/jpeg;base64,[^"]+)"'
    for name, turns, count in [("control", 4, 12), ("rotation", 7, 21), ("control-direct", 2, 6),
                               ("future", 1, 3), ("idm", 1, 6), ("grounding", 1, 1)]:
        card = cases[name]
        assert len(re.findall(images, card)) == count
        system, users, replies = _card_text(card)
        assert len(replies) == len(users) == turns
        if name == "control-direct":
            assert all(CONTROL_ACTION_REPLY in user for user in users)
            assert all(list(json.loads(reply)) == ["action"] for reply in replies)
        else:
            example = examples[name]
            assert system == example["v5_system"]
            assert users == [t["v5_user"] for t in example["turns"]]
            assert replies == [t["v5_answer"] for t in example["turns"]]
            assert re.findall(images, card) == [src for t in example["turns"] for src in t["cameras"].values()]
    assert re.findall(images, archive) == [src for key in examples for src in re.findall(images, cases[key])]


def test_v5_cards_match_restored_dialogues(v5_cards):
    from itertools import islice

    from wmllm.dataset.spar_v5 import v5_sample

    root = Path(os.getenv("DATA_DIR", "")) / "SPAR-SFT-RoboDesk/dialogues"
    if not root.is_dir():
        pytest.skip("Set DATA_DIR to the restored SPAR corpus")
    cases, _ = v5_cards
    for card in cases.values():
        shard, line = re.search(r"<code>(chunk_[\w-]+)</code>.*?还原文件第 (\d+) 行", card).groups()
        with (root / shard / "dialogues.jsonl").open("rb") as stream:
            doc = json.loads(next(islice(stream, int(line) - 1, None)))
        messages, _ = v5_sample(doc)
        system, users, replies = _card_text(card)
        assert system == messages[0]["content"]
        assert users == [m["content"] for m in messages[1::2]]
        assert replies == [m["content"] for m in messages[2::2]]


def test_v6_snapshots(sample_payload):
    from hashlib import sha256
    from html import unescape

    data = Snapshot(ASSETS / "data/spar_v6.html")
    assert data.stages == data.samples == 3 and data.fallback
    archive = Snapshot(ASSETS / "sft/spar_v6.html")
    assert archive.fallback
    assert "../assets/data/spar_v6.html" in Snapshot(TEAM / "samples.html").links
    for size, family in (("9B", "3_5_9b"), ("27B", "3_8_27b")):
        spec = sample_payload["configs"][f"SP6-{size}"]
        assert spec["config_path"] == f"configs/training/sft/spar/v6_qwen{family}_fsdp2_bf16_spar_only.yaml"
        config = DOCS.parent / spec["config_path"]
        assert spec["sha256"] == sha256(config.read_bytes()).hexdigest()
        assert spec["train"]["options"] == {
            "shards_root": "${DATA_DIR}/SPAR-CPT-RoboDesk/shards",
            "robot_percent": 100,
            "rollout_percent": 30,
        }
        page = ASSETS / f"experiments/spar_v6_{size.lower()}_robot_only.html"
        assert f"../experiments/{page.name}#config" in archive.links
        assert Snapshot(page).fallback and spec["sha256"] in page.read_text()
        training, evaluation = re.findall(r"<pre>(.*?)</pre>", page.read_text(), re.DOTALL)
        assert unescape(training) == config.read_text()
        path = DOCS.parent / "configs/eval/sft/spar" / config.name
        assert f"<code>{path.relative_to(DOCS.parent).as_posix()}</code>" in page.read_text()
        assert sha256(path.read_bytes()).hexdigest() in page.read_text()
        assert unescape(evaluation) == path.read_text()


@pytest.mark.parametrize("name,count", [("control", 3), ("direct", 2)])
def test_v6_cards(sample_payload, name, count):
    import base64
    import random

    from wmllm.dataset.spar_v6 import v6_sample

    section = (DOCS / "sft.html").read_text().split('<section id="v6-samples"')[1].split('<section id="v5-samples"')[0]
    card = section.split(f'<details id="v6-{name}"')[1].split('<details id="v6-')[0]
    system, users, replies = _card_text(card)
    sample = sample_payload["v6Samples"][name]
    assert sample["system"] == system
    assert users == [t["user"] for t in sample["turns"]]
    assert replies == [t["answer"] for t in sample["turns"]]
    assert len(users) == len(replies) == count
    for n, reply in enumerate(replies):
        obj = json.loads(reply)
        assert ("subtask" in obj) == (name == "control")
        assert ("rollout" in obj) == (n == count - 1)
    images = re.findall(r'src="(data:image/jpeg;base64,[^"]+)"', card)
    assert images == [v for t in sample["turns"] for v in t["cameras"].values()]
    assert len(images) == count * 3
    data = Path(os.getenv("DATA_DIR", ""))
    folder = data / "SPAR-SFT-RoboDesk/dialogues"
    if folder.is_dir():
        shard, line = re.search(r"<code>(chunk_[\w-]+)</code>.*?还原文件第 (\d+) 行", card).groups()
        i = int(shard.split("_")[1])
        j, k = divmod(int(line) - 1, 64)
        with (folder / shard / "dialogues.jsonl").open("rb") as stream:
            from itertools import islice

            doc = json.loads(next(islice(stream, int(line) - 1, None)))
        binary = data / "SPAR-CPT-RoboDesk/shards" / shard / "part-0000_frames.bin"
        messages, refs = v6_sample(doc, random.Random(f"42/0/{i}/{j}/{k}"), binary=binary)
        assert messages[0]["content"] == system
        assert users == [m["content"] for m in messages[1::2]]
        assert replies == [m["content"] for m in messages[2::2]]
        assert [r["bytes"] for r in refs] == [base64.b64decode(s.split(",")[1]) for s in images]
