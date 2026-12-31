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
                elif page.name == "spar_v6_9b_robot_only.html" and href in {
                    "../../../configs/training/sft/spar/v6_qwen3_5_9b_fsdp2_bf16_spar_only.yaml",
                    "../../../configs/eval/sft/spar/v6_qwen3_5_9b_fsdp2_bf16_spar_only.yaml",
                }:
                    assert path.is_relative_to(DOCS.parent / "configs") and path.is_file()
                    section = "config" if "/training/" in href else "eval"
                    section_html = page.read_text().split(f'<section id="{section}">')[1]
                    block = section_html.split("</section>")[0]
                    assert unescape(block.split("<pre>")[1].split("</pre>")[0]) == path.read_text()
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
    assert [cot[c + "2"] for c in "ABCDEFGHIJKLM"] == [
        "构造类型", "数据源", "构建批次", "任务", "输出协议与内容", "样例图解", "演示规模", "正式产出",
        "单集额度与耗时", "重点能力", "进度", "负责人", "下一步",
    ]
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
    assert not re.search(r"<(?:script|link)\b|@import|url\(", page, re.IGNORECASE)
    images = re.findall(r'<img src="data:image/jpeg;base64,([^"]+)"', page)
    assert len(set(images)) == snapshot.samples == (8 if kind == "generate" else 7)
    for data in images:
        jpeg = base64.b64decode(data, validate=True)
        assert jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9")
    assert "eef_delta_cm_rad_v4" in page and page.count("<pre>&lt;think&gt;") == 2
    controls = re.findall(r'<pre class="control">(.*?)</pre>', page, re.DOTALL)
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


def _spar_9b_record(workbook, version, row, run_id, step=None, scores=()):
    sheet, cells, links = workbook[2]
    assert (cells[f"B{row}"], cells[f"E{row}"]) == (f"SPAR SFT V{version}", "Qwen3.5-9B")
    assert cells[f"H{row}"] == "swanlab"
    swanlab = f"https://swanlab.cn/@ag666/wmLLM/runs/{run_id}"
    assert links[f"H{row}"] == swanlab
    assert not cells[f"R{row}"].startswith("计划")
    name = f"spar_v{version}_9b_robot_only.html"
    report = (ASSETS / "experiments" / name).read_text()
    steps = report.split('id="steps"', 1)[1].split("</section>", 1)[0]
    formatted = [f"{score:.2%}" for score in scores]
    if step is None:
        assert all(f"{col}{row}" not in cells for col in "IJKLMNOPQ")
        assert f"I{row}" not in links
    else:
        assert cells[f"I{row}"] == str(step)
        assert links[f"I{row}"] == f"../assets/experiments/{name}#steps"
        for col in "IJKLMNOPQ":
            cell = sheet.find(f".//{S}c[@r='{col}{row}']")
            assert cell.get("t", "n") == "n"
            expected_style = {"I": "117", "J": "118"}.get(col, "119")
            assert cell.get("s") == expected_style
        assert [float(cells[f"{col}{row}"]) for col in "JKLMNOPQ"] == scores
    assert re.findall(r"<b>(\d+\.\d{2}%)</b>", steps) == formatted

    preview = json.loads((TEAM / "preview.ipynb").read_text())
    for page in [
        (ASSETS / "index.html").read_text(),
        "".join(preview["cells"][0]["source"]),
    ]:
        record = page.split(f'<tr id="run-{row}">', 1)[1].split("</tr>", 1)[0]
        assert f'href="{swanlab}">swanlab</a>' in record
        assert cells[f"R{row}"] in record
        if step is None:
            assert all(f'<td class="col{i}"></td>' in record for i in range(8, 17))
        else:
            assert f'{name}#steps">{step:,}</a>' in record
        assert re.findall(r">(\d+\.\d{2}%)<", record) == formatted
    return steps


def test_spar_v4_9b_evaluation(workbook):
    steps = _spar_9b_record(
        workbook, 4, 9, "hcgpdhox", 2000,
        [0.048, 0, 0, 0, 0, 0.33, 0.8397733238154113, 0.5255555555555556],
    )
    for step in (2000, 800, 400):
        assert f"iter-{step}/summary.json" in steps
    for score in ("77.54%", "90.42%", "77.90%", "90.58%", "78.84%", "90.67%"):
        assert score in steps
    assert "_not_aligned" in steps and "press_stapler" in steps
    handbook = (DOCS / "experiments.html").read_text()
    assert "9B 第 400、800 与 2,000 步校准后评测" in handbook
    # The SFT handbook links to the original 400/800-step section.
    assert 'id="results-9b-第-400-步与第-800-步评测"' in handbook


def test_spar_v5_v6_9b_progress(workbook):
    pending = _spar_9b_record(workbook, 5, 11, "ritbmn57")
    assert "独立评测运行中" in pending and "v0-20261227-202602" in pending
    steps = _spar_9b_record(
        workbook, 6, 13, "esckm9f7", 1200,
        [0.026, 0, 0, 0, 0, 0.435, 0.8436932849587393, 0.5055555555555555],
    )
    for step in (1200, 800):
        assert f"benchmarks/step-{step}/periodic/summary.json" in steps
    for score in ("78.66%", "90.08%", "78.59%", "90.00%"):
        assert score in steps
    assert "481/500" in steps and "MODEL_UNAVAILABLE" in steps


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


def _fast_snapshot(page):
    snapshot = Snapshot(page)
    assert snapshot.fallback and snapshot.title
    for href in snapshot.links:
        url = urlsplit(href)
        assert not url.scheme and not url.netloc
        dest = page.parent / unquote(url.path) if url.path else page
        assert dest.is_file(), (page.name, href)
        if url.fragment:
            assert f'id="{unquote(url.fragment)}"' in dest.read_text(), (page.name, href)
    return snapshot


# Frozen scan, before the per-rank guards redirect any packs. Percentages use
# the updated decision and physical-step projections, not the earlier estimates.
FAST_DISTRIBUTION = (
    # Source, pool, pack share, packs, total tokens, epochs, decisions, steps, supervised tokens
    ("SPAR RoboDesk", "2,684,938", "40.5%", "1,679,618", "40.64%", "4.04", "51.11%", "31.27%", "32.02%"),
    ("FineART", "1,721,492", "29.0%", "1,202,688", "28.91%", "4.73", "16.36%", "32.45%", "29.26%"),
    ("HY-UMI", "1,936,079", "22.5%", "933,120", "22.67%", "4.86", "18.89%", "28.35%", "26.32%"),
    ("CALVIN", "7,216", "0.1%", "4,147", "0.10%", "5.25", "0.42%", "0.23%", "0.14%"),
    ("RoboCasa", "60,637", "2.0%", "82,942", "2.00%", "7.80", "5.53%", "3.33%", "2.17%"),
    ("LIBERO-90", "17,564", "0.5%", "20,737", "0.50%", "7.91", "1.61%", "0.93%", "0.60%"),
    ("RoboDojo", "65,598", "4.1%", "170,036", "3.85%", "7.90", "6.08%", "3.44%", "1.85%"),
    ("HoneyDataV2", "44,295,078", "1.3%", "53,912", "1.33%", "0.0164", "0.00%", "0.00%", "7.63%"),
)
FAST_STRATA = (
    ("SPAR RoboDesk", "head", "1,291,883", "2.25×"),
    ("SPAR RoboDesk", "mid", "962,970", "5.35×"),
    ("SPAR RoboDesk", "priority", "430,085", "6.50×"),
    ("FineART", "pick_place", "691,218", "2.25×"),
    ("FineART", "general", "729,455", "6.14×"),
    ("FineART", "priority", "300,819", "7.00×"),
    ("HY-UMI", "placement", "571,681", "2.25×"),
    ("HY-UMI", "general", "759,236", "5.31×"),
    ("HY-UMI", "priority", "605,162", "6.75×"),
)


def _fast_rows(markup):
    rows = set()
    for row in re.findall(r"<tr>(.*?)</tr>", markup, re.DOTALL):
        cells = re.findall(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", row, re.DOTALL)
        rows.add(tuple(unescape(cell).strip().split(" · ")[0] for cell in cells))
    return rows


def test_wm_fast_distribution():
    data = _fast_snapshot(ASSETS / "data/wm_fast_v1.html")
    assert data.stages == 3 and data.samples == 22 and data.title.startswith("wmLLM-Fast V1")
    assert "../assets/data/wm_fast_v1.html" in Snapshot(TEAM / "samples.html").links
    handbook = (DOCS / "sft.html").read_text().split('<section id="wm-fast-v1-samples"')[1]
    experiments = (DOCS / "experiments.html").read_text()
    assert 'href="#results-wmllm-fast-v1"' in experiments
    assert "results-spar-v7" not in experiments
    for text in (
        (ASSETS / "data/wm_fast_v1.html").read_text(),
        (ASSETS / "sft/wm_fast_v1.html").read_text(),
        handbook.split('<section id="v6-samples"')[0],
        experiments.split('id="results-wmllm-fast-v1"')[1].split('id="results-spar-v6"')[0],
    ):
        assert "SPAR SFT V6" in text and "wmLLM-Fast V1" in text
        assert "40.5 / 29.0 / 22.5 / 0.1 / 2.0 / 0.5 / 4.1 / 1.3" in text
        for value in (
            "6,342,509", "151,015", "4,147,200", "65.60B", "7.15B", "92.0%", "87.61%", "6.7%", "4.76%",
            "98.7%", "92.37%", "1.3%", "7.63%", "6.46%", "13.64%", "7.93%", "labels != -100",
            "306,202", "39,176", "39,174", "1,292,807", "36,276", "848", "597", "90 Hz",
            "226,080", "226,078", "1,438,802", "42,619", "4,835", "table_000..019", "table_006/014/019",
            "4,924", "9,278", "4,483", "2,999", "2,895", "90,556", "60,459", "645,501", "8.0",
            "33,633", "21,684", "21,580", "1,826,286", "1,946", "9,677", "326",
            "libero/libero_90/*", "robotwin2_clean", "robotwin2_rand", "0.085 mm",
            "IMAGE_MAX_TOKEN_NUM=512", "10,116", "9%", "10%",
        ):
            assert value in text
        rows = _fast_rows(text)
        assert set(FAST_DISTRIBUTION) <= rows
        assert set(FAST_STRATA) <= rows
    viewer = (TEAM / "samples.html").read_text()
    assert set(FAST_DISTRIBUTION) <= _fast_rows(viewer)
    assert "spar@v7" not in viewer and "ds=wm_fast@v1" in viewer


def test_wm_fast_workbook(workbook):
    sheet, cells, targets = workbook[2]
    merges = {m.get("ref") for m in sheet.iter(S + "mergeCell")}
    assert {"A6:A32", "B31:B32", "C31:C32", "D31:D32", "A33:A37"} <= merges
    assert cells["A33"] == "SLOW COT" and cells["B31"] == "wmLLM-Fast V1"
    assert sheet.find(f".//{S}c[@r='A33']").get("s") == "145"
    assert "B32" not in cells and "SPAR SFT V7" not in cells.values()
    with ZipFile(TEAM / "data_and_training.xlsx") as source:
        comments = ET.fromstring(source.read("xl/comments/comment2.xml"))
        note = comments.find(f".//{S}comment[@ref='A31']")
        assert note is not None and "预留给正式慢思考训练" in "".join(note.itertext())
    assert targets["D31"] == "../assets/sft/wm_fast_v1.html#data"
    assert cells["D31"] == "wmLLM-Fast V1 · 真机、仿真与问答"
    for term in ("eef_delta_cm_rad_v4", "SPAR-CoSFT-Sim", "HoneyDataV2", "6,342,509", "151,015", "92.37%", "7.63%"):
        assert term in cells["C31"]
    for row in (31, 32):
        assert cells[f"R{row}"] == (
            "待训练 · 真机 92.0%、仿真 6.7%、问答 1.3%。计划 3,200 步，每 400 步保存，共评测 8 个断点。"
        )
        assert all(f"{column}{row}" not in cells for column in "IJKLMNOPQ")


@pytest.mark.parametrize(
    "row, size, model, family, tp",
    [(31, "9B", "Qwen3.5-9B", "3_5_9b", 1), (32, "27B", "Qwen3.8-27B", "3_8_27b", 4)],
)
def test_wm_fast_config_snapshots(sample_payload, workbook, row, size, model, family, tp):
    from hashlib import sha256

    import yaml

    archive = _fast_snapshot(ASSETS / "sft/wm_fast_v1.html")
    assert archive.title == "wmLLM-Fast V1" and archive.samples >= 1
    _, cells, targets = workbook[2]
    run = f"wm_fast_v1_{size.lower()}_multisource"
    filename = f"v1_qwen{family}_fsdp2_bf16_multisource.yaml"
    train = f"configs/training/sft/wm_fast/{filename}"
    evaluation = f"configs/eval/sft/wm_fast/{filename}"
    assert cells[f"E{row}"] == model and cells[f"F{row}"] == "全参"
    assert cells[f"G{row}"] == train and targets[f"G{row}"] == "../../" + train
    assert targets[f"R{row}"] == "../assets/sft/wm_fast_v1.html#" + run
    config = DOCS.parent / train
    recipe = yaml.safe_load(config.read_text())
    spec = sample_payload["configs"][f"WMF1-{size}"]
    assert spec["config_path"] == train and spec["model"] == model
    hashes = {
        "9B": "e2871158f3a519a920804fd0b0cac115d55b82d31e96d6bf256f00626d7ecd30",
        "27B": "f3d5078a89aa3a61a436b043b5c73b4ef6670083ce4eed4060b8525c433fe800",
    }
    assert spec["sha256"] == sha256(config.read_bytes()).hexdigest() == hashes[size]
    assert spec["model_protocol"] == "eef_delta_cm_rad_v4"
    for key in (
        "loss_type", "max_length", "max_global_batch_size", "max_steps", "save_interval", "save_total_limit",
        "seed", "enable_thinking", "add_non_thinking_prefix", "run_name", "output_dir", "swanlab_exp_name",
    ):
        assert spec[key] == recipe[key]
    assert recipe["datasets"]["train"] == [spec["train"]]
    assert recipe["model"] == "${MODELS_DIR}/Qwen/" + model
    assert recipe["loss_type"] == "flash_ce" and recipe["ENV"]["IMAGE_MAX_TOKEN_NUM"] == 512
    assert recipe["max_length"] == 16384 and recipe["max_global_batch_size"] == 1296
    assert recipe["max_steps"] == 3200 and recipe["dataloader_num_workers"] == 1
    assert recipe["save_interval"] == 400 and recipe["save_total_limit"] == 9
    assert recipe["run_name"] == recipe["swanlab_exp_name"] == "wm_fast_" + config.stem
    assert recipe["output_dir"] == "${RUNTIME_DIR}/outputs/" + recipe["run_name"]
    assert spec["train"]["name"] == "wm_fast" and spec["train"]["type"] == "wm_fast_v1"
    assert spec["train"]["path"] == "${DATA_DIR}/SPAR-SFT-RoboDesk/v6"
    opts = spec["train"]["options"]
    assert [opts[f"{k}_percent"] for k in ("spar", "fineart", "hy_umi", "honey")] == [40.5, 29, 22.5, 1.3]
    assert opts["spar_sim_percent"] == {"calvin": 0.1, "robocasa": 2.0, "libero": 0.5, "robodojo": 4.1}
    assert opts["spar_sim_root"] == "${DATA_DIR}/SPAR-CoSFT-Sim/data"
    assert opts["honey_root"] == "${DATA_DIR}/HoneyDataV2/Honey-Data-V2"
    assert opts["shards_root"] == "${DATA_DIR}/SPAR-CPT-RoboDesk/shards"
    assert opts["sim_window_turns"] == 8 and opts["sim_offset_windows"] is True
    assert opts["sim_libero_image_size"] == [256, 256]
    assert opts["sim_robodojo_image_size"] == [480, 360]
    assert opts["stratified_after_cycles"] == 2 and opts["use_strata_index"] is True
    assert opts["spar_embodiment_weights"] == {"head": 0.25, "mid": 3.35, "priority": 4.5}
    assert opts["sim_max_epochs"] == 8.0 and opts["honey_max_supervised_percent"] == 10.0
    assert opts["honey_soft_supervised_percent"] == 9.0 and opts["decontaminate_honey"] is True
    assert opts["chunk_percent"] == 35 and opts["rollout_percent"] == 15
    assert opts["think_mode"] == "fast" and opts["max_actions"] == 4
    for source in ("fineart", "hy_umi"):
        assert opts[source + "_root"] == f"${{DATA_DIR}}/processed/llm_wm/wm_fast_v1/{source}_history"
        assert opts[source + "_format"] == "nanoastra_events"

    page = ASSETS / f"experiments/{run}.html"
    snapshot = _fast_snapshot(page)
    markup = page.read_text()
    assert 'id="steps"' in markup and snapshot.title == f"wmLLM-Fast V1 · {model}"
    assert f"../experiments/{page.name}#steps" in archive.links
    assert f"../experiments/{page.name}#config" in archive.links
    for section, rel in (("config", train), ("eval", evaluation)):
        path = DOCS.parent / rel
        assert "../../../" + rel in archive.links and "../../../" + rel in snapshot.links
        block = markup.split(f'<section id="{section}">')[1].split("</section>")[0]
        assert f"<code>{rel}</code>" in block
        assert sha256(path.read_bytes()).hexdigest() in block
        assert unescape(block.split("<pre>")[1].split("</pre>")[0]) == path.read_text()
    independent = yaml.safe_load((DOCS.parent / evaluation).read_text())
    assert independent["serving"]["tp"] == recipe["evaluation"]["after_train_options"]["serving"]["tp"] == tp
    assert independent["iters"] == list(range(400, 3201, 400))
    assert independent["model"] == recipe["output_dir"]
    assert independent["tasks"] == recipe["evaluation"]["tasks"]
    assert [t["model_protocol"] for t in independent["tasks"] if t["task"] in ("robotwin", "libero")] == [
        "eef_delta_cm_rad_v4"
    ] * 5
    header = " ".join(config.read_text().split("\nENV:")[0].split())
    for entry in FAST_DISTRIBUTION:
        assert " ".join(entry) in header


def test_wm_fast_pack_schedule(sample_payload, tmp_path):
    from collections import Counter

    from wmllm.dataset import WmFastV1Source, parse_datasets_config

    recipe = sample_payload["configs"]["WMF1-9B"]
    # Resolve all paths into an empty fixture, independent of any running materialization.
    (spec,), _, _ = parse_datasets_config({"train": [recipe["train"]]}, {"DATA_DIR": str(tmp_path)})
    source = WmFastV1Source(spec.path, **spec.options)
    budget = recipe["max_global_batch_size"] * recipe["max_steps"]
    assert budget == 48 * 27 * 3200 == 4_147_200
    # Include the partial final period of the deterministic permille scheduler.
    periods, tail = divmod(budget, 1000)
    counts = Counter(source.pack_kind(i) for i in range(1000))
    slots = {key: count * periods for key, count in counts.items()}
    for i in range(tail):
        slots[source.pack_kind(i)] += 1
    keys = ("spar", "fineart", "hy_umi", "sim_calvin", "sim_robocasa", "sim_libero", "sim_robodojo", "honey")
    assert slots == {k: int(row[3].replace(",", "")) for k, row in zip(keys, FAST_DISTRIBUTION, strict=True)}


def _fast_live_sample(key, path, sample, options):
    import random
    from io import BytesIO
    from itertools import islice

    from wmllm.dataset.spar_v7_adapters import (
        fineart_to_v7_dialogue,
        hy_umi_to_v7_dialogue,
    )

    index = sample["line"] - 1
    if key in ("fineart", "hy_umi"):
        with path.open("rb") as stream:
            row = json.loads(next(islice(stream, index, None)))
        convert = fineart_to_v7_dialogue if key == "fineart" else hy_umi_to_v7_dialogue
        fmt = key + "_format"
        live = convert(row, random.Random(42), shard_path=path, **{fmt: options[fmt]})
        return live["messages"], [Path(p).read_bytes() for p in live["images"]]

    from pyarrow.parquet import ParquetFile

    from wmllm.dataset.spar_v7_sim import admitted, sim_to_v7_dialogue

    columns = ["id", "suite", "replay_success", "turn_n", "masked_turns", "task", "messages", "images"]
    with ParquetFile(path) as shard:
        rows = shard.iter_batches(batch_size=1, columns=columns)
        row = next(islice(rows, index, None)).to_pylist()[0]
    assert row["id"] == sample["record_id"] and admitted(key, row)
    # These two-turn illustrations use a fixed cut. The production scheduler
    # keeps complete base prefixes and selects multi-step cuts on offset windows.
    assert options["sim_offset_windows"] is True and sample["sim_offset_windows"] is False
    assert sample["start"] == 0
    if key == "libero":
        # This mirrored source says "right", but the canonical task requires the left compartment.
        raw = json.loads(row["messages"])
        assert "right compartment" in raw[0]["content"]
        assert "left compartment" in sample["instruction"]
    live = sim_to_v7_dialogue(
        row, key, sample["start"], random.Random(sample["seed"]),
        window_turns=options["sim_window_turns"], sim_offset_windows=sample["sim_offset_windows"],
        chunk_percent=options["chunk_percent"],
        rollout_percent=options["rollout_percent"],
        max_actions=options["max_actions"],
        libero_image_size=tuple(options["sim_libero_image_size"]),
        robodojo_image_size=tuple(options["sim_robodojo_image_size"]),
    )
    frames = []
    for frame in live["images"]:
        assert list(frame.size) == options[f"sim_{key}_image_size"]
        # Archive the actual RGB output of the converter, including both LIBERO flips.
        buf = BytesIO()
        frame.save(buf, format="JPEG", quality=95, subsampling=0)
        frames.append(buf.getvalue())
    return live["messages"], frames


@pytest.mark.parametrize(
    "key, anchor, source, kind, count",
    [
        ("fineart", "wm-fast-v1-fineart", "processed/llm_wm/fineart_history/train/train.jsonl", "actions", 4),
        ("hy_umi", "wm-fast-v1-hyumi", "processed/llm_wm/hy_umi_history/train/train.jsonl", "actions", 3),
        ("libero", "wm-fast-v1-libero", "SPAR-CoSFT-Sim/data/libero/train-00001-of-00030.parquet", "rollout", 2),
        ("robodojo", "wm-fast-v1-robodojo", "SPAR-CoSFT-Sim/data/robodojo/train-00000-of-00157.parquet", "actions", 3),
    ],
)
def test_wm_fast_cards(sample_payload, key, anchor, source, kind, count):
    import base64
    from html import unescape

    samples = sample_payload["v1Samples"]
    assert "v7Samples" not in sample_payload and "SP7-9B" not in sample_payload["configs"]
    assert set(samples) == {"fineart", "hy_umi", "libero", "robodojo"}
    sample = samples[key]
    assert sample["anchor"] == anchor
    turns = sample["turns"]
    sim = key in ("libero", "robodojo")
    assert len(turns) == 2 and turns[0]["loss"] is sim and turns[1]["loss"] is True
    assert sample["line"] >= 1 and sample["origin"] == f"{source} · 第 {sample['line']} 行"
    system = sample["system"]
    assert system.endswith("## TASK\n" + sample["instruction"])
    images = [src for turn in turns for src in turn["cameras"].values()]
    assert len(images) == (4 if key == "libero" else 6)
    frames = [base64.b64decode(src.split(",")[1], validate=True) for src in images]
    assert all(frame.startswith(b"\xff\xd8") and frame.endswith(b"\xff\xd9") for frame in frames)

    page = (DOCS / "sft.html").read_text()
    section = page.split('<section id="wm-fast-v1-samples"')[1].split('<section id="v6-samples"')[0]
    for text in (section, (ASSETS / "data/wm_fast_v1.html").read_text()):
        opened = " open" if key in ("fineart", "libero") else ""
        tag = f'<details id="{anchor}" class="v4-case"{opened}>'
        assert text.count(tag) == 1
        card, origin, tail = text.split(tag, 1)[1].partition(f"<code>{sample['origin']}</code>")
        assert origin and sample["note"] in card
        if sim:
            assert sample["record_id"] in tail.split("</details>", 1)[0]
        prompt, users, replies = _card_text(card)
        assert prompt == system and users == [turn["user"] for turn in turns]
        assert replies == [turn["answer"] for turn in turns if turn["loss"]]
        history = re.findall(r"历史上下文 · Assistant（不计损失）</b><pre>(.*?)</pre>", card)
        assert list(map(unescape, history)) == [t["answer"] for t in turns if not t["loss"]]
        assert re.findall(r'src="(data:image/jpeg;base64,[^"]+)"', card) == images

    for i, turn in enumerate(turns):
        state = turn["state"]
        assert state == json.loads(turn["user"].splitlines()[0])
        assert list(turn["cameras"]) == re.findall(r"\[(\w+)\]<image>", turn["user"])
        assert turn["checks"]["image_count_matches"] and turn["checks"]["sparse_reversible"]
        assert turn["checks"]["end_token"] is turn["loss"]
        reply = json.loads(turn["answer"])
        if sim:
            assert reply["subtask"] == "approach target"
            assert set(reply) == {"subtask", "action" if i == 0 else kind}
        if "rollout" in reply:
            actions = [pair["action"] for pair in reply["rollout"]]
            assert all(pair["outcome"] for pair in reply["rollout"])
        else:
            actions = reply.get("actions") or [reply["action"]]
        for dense, sparse in zip(turn["dense"], actions, strict=True):
            assert {p: set(v) for p, v in dense.items()} == {p: set(v) for p, v in state.items()}
            assert {
                part: {k: v for k, v in fields.items() if v}
                for part, fields in dense.items() if any(fields.values())
            } == sparse
    segment = json.loads(turns[-1]["answer"])[kind]
    assert len(segment) == count
    if not sim:
        assert "low_camera" not in system
        for turn in turns:
            assert list(turn["cameras"]) == ["overview", "left_camera", "right_camera"]
        assert segment[2]["right_gripper"]["width"] == (-3.17 if key == "fineart" else 5.76)
    elif key == "libero":
        assert turns[0]["state"]["arm"]["z"] == 35.6
        assert list(turns[0]["cameras"]) == ["ext1", "wrist"]
    else:
        assert list(turns[0]["cameras"]) == ["head", "left_wrist", "right_wrist"]

    if os.getenv("DATA_DIR"):
        options = sample_payload["configs"]["WMF1-9B"]["train"]["options"]
        path = Path(os.environ["DATA_DIR"]) / source
        messages, live_frames = _fast_live_sample(key, path, sample, options)
        assert messages[0]["content"] == system
        assert [m["content"] for m in messages[1::2]] == [t["user"] for t in turns]
        assert [m["content"] for m in messages[2::2]] == [t["answer"] for t in turns]
        assert [m.get("loss", True) for m in messages[2::2]] == [t["loss"] for t in turns]
        assert live_frames == frames
