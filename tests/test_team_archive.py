"""Offline checks for the team workbook and its linked version snapshots."""

import base64
import json
import os
import re
from html import unescape
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest

from scripts.reports.sync_team import (
    POST,
    SFT,
    SIM,
    SOURCE,
    anchor,
    coordinate,
    export,
    link_sources,
    merge_map,
    read_sheet,
    render,
    render_header,
    sim_comments,
)

DOCS = Path(__file__).resolve().parents[1] / "docs"
TEAM = DOCS / "team"
ASSETS = DOCS / "assets"
DEMO = "fineart_cot_demo.html"
S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
SHEETS = ["数据源", "事后CoT打标", "仿真CoT轨迹生成", "SFT实验记录"]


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
        rels = ET.fromstring(source.read("xl/_rels/workbook.xml.rels"))
        sheets = {r.get("Id"): Path(r.get("Target")).name for r in rels}
        for tab in book.iter(S + "sheet"):
            filename = sheets[tab.get(RID)]
            sheet = ET.fromstring(source.read(f"xl/worksheets/{filename}"))
            cells = {}
            for c in sheet.iter(S + "c"):
                val = c.findtext(S + "v")
                if c.get("t") == "inlineStr":
                    cells[c.get("r")] = "".join(c.itertext())
                elif val is not None:
                    cells[c.get("r")] = text[int(val)] if c.get("t") == "s" else val
            rels = ET.fromstring(
                source.read(f"xl/worksheets/_rels/{filename}.rels")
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
    for folder, (_, _, links) in zip(("data", "data", "data", "experiments"), workbook, strict=True):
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
        row
        for ref, value in cells.items()
        for col, row in [coordinate(ref)]
        if col == column and row >= start and value
    )


def test_indexes_only(workbook):
    notebook = json.loads((TEAM / "preview.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4 and len(notebook["cells"]) == len(SHEETS)
    assert [cell["id"] for cell in notebook["cells"]] == [
        "runs-index", "sources-index", "data-index", "sim-index"
    ]
    contents = ["".join(cell["source"]) for cell in notebook["cells"]]
    contents = contents[1:] + contents[:1]
    notebook["cells"] = notebook["cells"][1:] + notebook["cells"][:1]
    index = (ASSETS / "index.html").read_text(encoding="utf-8")
    for pos, prefix in enumerate(("src", "post", "sim", "run")):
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
        numbers = row_numbers(cells, "BCBE"[pos], 5 if prefix == "sim" else 3)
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
        if prefix == "sim":
            fields = ("数据版本", "物理引擎", "代表样例", "状态排期")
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
    assert cot["C3"] == "EP34542 · 示例" and cot["D3"] == "插入 USB"
    assert cot["K3"] == "仅演示" and not cot.get("H3")
    assert cot["L3"] == "ljx" and cot["G3"] == "90 个动作"
    assert cot["B3"] == sources["B5"] == "FineART"
    assert links["B3"] == "#'数据源'!B5"
    assert source_links["K5"] == "#'事后CoT打标'!C3"
    assert links["C3"].endswith(DEMO)
    assert links["F3"].endswith(DEMO + "#example")
    assert all(not x.endswith(DEMO) for x in workbook[3][2].values())
    assert not any("Fast Action" in v or "SPAR V" in v for v in cot.values())


def test_cot_pilot_rows(workbook):
    sheet, cot, links = workbook[1]
    assert [cot[c + "2"] for c in "ABCDEFGHIJKLM"] == [
        "构造类型", "数据源", "构建批次", "任务", "输出协议与内容", "样例图解", "演示规模", "正式产出",
        "单集额度与耗时", "重点能力", "进度", "负责人", "下一步",
    ]
    merges = {m.get("ref") for m in sheet.iter(S + "mergeCell")}
    assert merges == {"A1:B1", "C1:H1", "J1:K1", "L1:M1", "A3:A5"}
    assert cot["A3"] == "事后打标" and row_numbers(cot, "C") == [3, 4, 5]
    assert links["J1"] == "#'仿真CoT轨迹生成'!A1"
    assert not any(v.get("sqref").startswith("A3") for v in sheet.iter(S + "dataValidation"))
    assert cot["C4"] == "Pilot-200 · 长视频试标" and cot["C5"] == "Pilot-200 · 多源短集试标"
    assert "sft_assembly" in cot["E4"] and "sft_assembly" in cot["E5"]
    pane = sheet.find(".//" + S + "pane")
    assert pane.get("state") == "frozen" and pane.get("topLeftCell") == "C3"
    assert links["I1"] == "#'数据源'!A1" and links["L1"] == "#'SFT实验记录'!A2"
    for row, src, page, batch, example, scale in [
        (4, 5, "posthoc", "", "example", "20 完成 · 2,310 个动作"),
        (5, 3, "posthoc", "#short-sources", "robodojo-example", "140 完成集"),
    ]:
        path = f"../assets/data/cot_{page}_pilot.html"
        assert cot[f"B{row}"] == workbook[0][1][f"B{src}"]
        assert links[f"B{row}"] == f"#'数据源'!B{src}"
        assert links[f"C{row}"] == path + batch
        assert links[f"F{row}"] == path + "#" + example
        assert links[f"I{row}"] == path + "#cost"
        assert scale in cot[f"G{row}"] and not cot.get(f"H{row}")
        assert cot[f"K{row}"] == "试产待核验"
        assert cot.get(f"L{row}", "") == "ljx"


def test_workbook_preservation(workbook):
    sources, cells, links = workbook[0]
    assert row_numbers(cells) == list(range(3, 17))
    assert sources.find(f".//{S}c[@r='F1']/{S}f").text == "SUM(F3:F1048576)/1000"
    assert cells["F1"] == "24.134283608064006"
    assert [links[c] for c in ("J1", "L1", "M1")] == [
        "#'事后CoT打标'!A1",
        "#'仿真CoT轨迹生成'!A1",
        "#'SFT实验记录'!A2",
    ]
    for (sheet, _, _), extent, freeze in zip(
        workbook, ("N16", "M5", "AG14", "S37"), ("C3", "C3", "E5", "C3"), strict=True
    ):
        assert sheet.find(S + "dimension").get("ref") == "A1:" + extent
        pane = sheet.find(".//" + S + "pane")
        assert pane.get("topLeftCell") == freeze and pane.get("state") == "frozen"
    sft, runs, _ = workbook[3]
    assert row_numbers(runs, "E") == list(range(3, 33))
    assert [int(r.get("r")) for r in sft.iter(S + "row")] == list(range(1, 38))
    with ZipFile(TEAM / "data_and_training.xlsx") as book:
        root = ET.fromstring(book.read("xl/workbook.xml"))
        assert root.find(".//" + S + "workbookView").get("activeTab") == "3"
        names = list(root.iter(S + "definedName"))
        assert [n.text for n in names if n.get("name") == "SourceList"] == [
            "'数据源'!$B$3:$B$502"
        ]
        for i, name in enumerate(SHEETS):
            scoped = [n.text for n in names if n.get("localSheetId") == str(i)]
            assert len(scoped) == 2 and all(t.startswith(f"'{name}'!") for t in scoped)
            if i == 2:
                assert "'仿真CoT轨迹生成'!$A$1:$AG$14" in scoped
        for i, count in [(1, 14), (2, 18), (3, 24)]:
            comments = ET.fromstring(book.read(f"xl/comments/comment{i}.xml"))
            assert len(list(comments.iter(S + "comment"))) == count
            assert book.read(f"xl/drawings/commentsDrawing{i}.vml")


SIM_FIELDS = [
    "数据版本", "物理引擎", "环境资产", "本体视角",
    "方位消歧", "深度净空", "姿态对位", "容器置入", "堆叠排序", "铰链机关", "开关触控", "工具施力", "长程编排",
    "并行分拣", "同步抬升", "按稳抽拉", "跨手交接", "清障避碰", "颗粒柔性",
    "尺度标定", "夹爪标定", "物性试探", "主动取证", "标准自主", "残局接管",
    "失误恢复", "回执纠偏", "扰动停手", "产出/题量", "输出配比", "代表样例", "额度耗时", "状态排期",
]


@pytest.fixture(scope="module")
def sim_notes(workbook):
    sheet = workbook[2][0]
    assert sheet.find(S + "drawing") is None
    rid = sheet.find(S + "legacyDrawing").get(RID)
    with ZipFile(TEAM / "data_and_training.xlsx") as book:
        rels = ET.fromstring(book.read("xl/worksheets/_rels/sheet4.xml.rels"))
        drawing = next(r for r in rels if r.get("Id") == rid)
        assert drawing.get("Type").endswith("/vmlDrawing")
        assert drawing.get("Target").endswith("commentsDrawing3.vml")
        vml = ET.fromstring(book.read("xl/drawings/commentsDrawing3.vml"))
        anchors = [
            (int(n.findtext("{*}Row")), int(n.findtext("{*}Column")))
            for n in vml.findall(".//{*}ClientData[@ObjectType='Note']")
        ]
        assert anchors == [(3, i) for i in range(4, 28)]
        notes = sim_comments(book, "sheet4.xml")
        assert set(notes) == {c + "4" for c in SIM.columns[4:28]}
        assert all(v.strip() for v in notes.values())
        assert "Δx/Δy/Δz" in notes["F4"] and "绝不强撞" in notes["AB4"]
        return notes


@pytest.mark.parametrize("bad", ["missing", "empty", "duplicate"])
def test_invalid_sim_comments(bad):
    buf = BytesIO()
    with ZipFile(TEAM / "data_and_training.xlsx") as source, ZipFile(buf, "w") as dest:
        dest.writestr("xl/worksheets/_rels/sheet4.xml.rels", source.read("xl/worksheets/_rels/sheet4.xml.rels"))
        root = ET.fromstring(source.read("xl/comments/comment3.xml"))
        comments = root.find(S + "commentList")
        if bad == "missing":
            comments.remove(comments[0])
        elif bad == "empty":
            comments[0].find(".//" + S + "t").text = " "
        else:
            comments.append(comments[0])
        dest.writestr("xl/comments/comment3.xml", ET.tostring(root))
    with ZipFile(buf) as book, pytest.raises(ValueError, match="批注"):
        sim_comments(book, "sheet4.xml")


def test_matrix_headers(workbook):
    sheet, values, _ = workbook[2]
    assert sheet.find(S + "dimension").get("ref") == "A1:AG14"
    assert sheet.find(f".//{S}pane").get("topLeftCell") == "E5"
    assert all(coordinate(c.get("r"))[0] in SIM.columns for c in sheet.iter(S + "c"))
    assert all(int(c.get("max")) <= 33 and c.get("hidden", "0") == "0" for c in sheet.iter(S + "col"))
    assert sheet.find(f".//{S}dataValidation").get("sqref") == "E5:AB14"
    expected = (
        "A2:D2 E2:G2 H2:M2 N2:S2 T2:W2 X2:AB2 AC2:AG2 "
        "A3:B3 C3:D3 E3:G3 H3:M3 N3:O3 P3:Q3 R3:S3 T3:U3 V3:W3 X3:Y3 Z3:AB3 AC3:AE3 AF3:AG3 "
        "A5:A6 A8:A12 B12:D12 A13:A14"
    )
    refs = {m.get("ref") for m in sheet.iter(S + "mergeCell")}
    assert {ref for ref in refs if not ref.endswith("1")} == set(expected.split())
    assert [values[c + "2"] for c in [*"AEHNTX", "AC"]] == [
        "版本与四层来源", "空间定位", "单臂与通用功能", "双臂协同", "试探标定", "纠错接管", "产出样例与排产账单",
    ]
    assert [values[c + "3"] for c in [*"ACEHNPRTVXZ", "AC", "AF"]] == [
        "版本与引擎", "环境与本体", "三维几何定位", "收纳、机关与工具操作", "并行同步", "主从接力",
        "避障介质", "现场标定", "物性取证", "常态续接", "异常纠偏", "规模与样例", "预算与排期",
    ]
    assert [values[c + "4"] for c in SIM.columns] == SIM_FIELDS
    assert all(len(name) == 4 for name in SIM_FIELDS[4:28])
    with ZipFile(TEAM / "data_and_training.xlsx") as book:
        styles = ET.fromstring(book.read("xl/styles.xml"))
        xfs = styles.find(S + "cellXfs")
        ids = [int(sheet.find(f".//{S}c[@r='{c}2']").get("s")) for c in [*"AEHNTX", "AC"]]
        assert len({xfs[i].get("fillId") for i in ids}) == 7


def test_simulation_evidence(workbook):
    sheet, cells, links = workbook[2]
    assert row_numbers(cells, "C", 5) == [5, 6, 7, 8, 9, 10, 11, 13, 14]
    assert [cells[f"A{i}"].split()[1] for i in (5, 7, 8, 13)] == ["V0.1", "V0.2", "V1.0", "V1.1"]
    assert [cells[f"AG{i}"].split("（")[0] for i in range(5, 15)] == (
        ["试产待核验"] * 3 + ["待排产"] * 5 + ["二期储备"] * 2
    )
    bank = json.loads((DOCS.parent / "configs/data/cot/problem_bank/sim_cot_v1_10k_manifest.json").read_bytes())
    expected = {
        5: ([0,8,8,6,8,0], [0,0,0,0, 2,13,12,3,0], 30, 54),
        6: ([13,0,0,0,0,0], [0,0,0,0, 2,2,6,3,0], 13, 17),
        7: ([28,9,36,20,23,0], [0,0,0,15, 0,42,49,10,0], 116, 300),
        13: ([15,15,0,15,0,15,0,0,0,0,0,0,0,0,0], [15,10,10,5, 20,0,0,0,0], 60, None),
        14: ([0,0,0,0,0,36], [4,4,12,0, 16,0,0,0,0], 36, None),
    }
    for n in range(5, 15):
        vector = [int(cells[f"{col}{n}"]) for col in SIM.columns[4:28]]
        if n in expected:
            tasks, mechanisms, count, attempts = expected[n]
            assert vector == [0] * (15 - len(tasks)) + tasks + mechanisms
            assert cells[f"AC{n}"].startswith(f"{count:,} ")
            if attempts:
                assert f" / {attempts:,} 局" in cells[f"AC{n}"]
            else:
                assert cells[f"AC{n}"] == f"{count} 储备"
        else:
            count = [3200,3200,256,3344,10000][n-8]
            if n < 12:
                env = ("trossen_bimanual","libero","inspatio_mujoco","robotwin")[n-8]
                assert vector == [bank["matrix"][env][k] for k in SIM_FIELDS[4:28]]
            assert cells[f"AC{n}"] == f"预计 ~{round(count * 0.4):,} 条 / {count:,} 题"
        assert sum(vector[:15]) == sum(vector[15:]) == count
        for col in SIM.columns[4:28]:
            assert sheet.find(f".//{S}c[@r='{col}{n}']").get("t", "n") == "n"
    for col in SIM.columns[4:28]:
        assert int(cells[col + "12"]) == sum(int(cells[f"{col}{i}"]) for i in range(8, 12))
    assert "54 局" in cells["AC5"] and "58 轮" in cells["AC5"]
    assert "17 局" in cells["AC6"] and "27 轮" in cells["AC6"]
    assert "Pilot 6 + Batch 1 48" in cells["AC5"] and "Pilot 5 + Batch 1 12" in cells["AC6"]
    pilot = "../assets/data/cot_generate_pilot.html"
    page = (TEAM / pilot).read_text()
    controls = [
        json.loads(unescape(x))
        for x in re.findall(r'<pre class="control">(.*?)</pre>', page)
    ]
    for row, src, task, fragment, episode in [
        (5, 13, "P5", "example", "hold_and_pull_s62162_autonomous_actions"),
        (6, 14, "N6", "recovery-example", "dual_bin_sort_s62107_failure_recovery_action"),
    ]:
        assert "FineART Bimanual" in cells[f"C{row}"]
        assert links[f"C{row}"] == f"#'数据源'!B{src}"
        assert links[task] == links[f"AE{row}"] == pilot + "#" + fragment
        assert links[f"AF{row}"] == pilot + "#cost"
        for term in (episode, "eef_delta_cm_rad_v4", "<think>"):
            assert term in cells[f"AE{row}"] and term in unescape(page)
    assert links["Z6"] == links["AE6"] and "未松爪" in page
    assert controls[0]["actions"] == [
        {"right_gripper": {"width": -1.4}},
        {"right_arm": {"y": -4.0}},
        {"right_arm": {"y": -4.5}},
    ]
    assert controls[1]["action"] == {
        "left_gripper": {"width": 3.0},
        "right_arm": {"y": -9.5},
    }
    assert "−1.4 cm，右臂 Δy −4.0、−4.5 cm" in cells["AE5"]
    assert "+3.0 cm，右臂 Δy −9.5 cm" in cells["AE6"]
    assert cells["T1"] == "Pilot + Batch 1 + Batch 2 共 371 局 · 159 合格 · 394 轮"
    assert (
        "26,826" in cells["AF5"]
        and "1,019,406" in cells["AF6"]
        and "303,219" in cells["AF6"]
    )
    handbook = (DOCS / "cot.html").read_text()
    for ref, code, fragment in [
        ("Q5", "handover_reorient_s62153", "examples"),
        ("R5", "obstacle_deconfliction_s62143", "paired"),
    ]:
        assert links[ref] == "../cot.html#" + fragment
        assert (
            cells[ref].isdigit()
            and code in handbook.split(f'id="{fragment}"')[1].split("</section>")[0]
        )
    for ref, task, steps in [
        ("J9", "KITCHEN_SCENE10", 1800),
        ("N10", "piper_retail s20017", 1380),
        ("Q11", "handover_block s1", 200),
    ]:
        cell = f"AE{coordinate(ref)[1]}"
        assert links[ref] == links[cell] == "../cot.html#sim-matrix"
        assert task in cells[cell] and f"{steps} 物理步" in cells[cell]
    assert links["AE8"] == "../cot.html#examples" and "handover_reorient_s62153" in cells["AE8"]
    assert "厨房" in cells["AE13"] and "抽屉" in cells["AE13"]
    assert "36 种倒米" in cells["AE14"] and "折叠示教" in cells["AE14"]


def test_batch2_results(workbook):
    _, cells, links = workbook[2]
    assert "五任务 Batch 2" in cells["C7"] and links["W7"] == links["AE7"] == "../cot.html#batch2"
    for term in (
        "dual_bin_sort_s62233_autonomous_rollout · 第 1 轮",
        "<think> 蓝块在左、橙块在右",
        "eef_delta_cm_rad_v4 · rollout 共 4 步",
        "Δy 分别为 −3.0、+3.0 cm，双臂 Δz 均为 −4.0 cm",
    ):
        assert term in cells["AE7"]
    assert "116 合格 / 300 局" in cells["AC7"] and "122 物理成功 · 309 轮" in cells["AC7"]
    assert "action 35 轮\nactions 244 轮\nrollout 30 轮" in cells["AD7"]
    assert "1,160 次 · 5.01M tok" in cells["AF7"] and "43.2k tok · 30.9 秒" in cells["AF7"]


@pytest.mark.parametrize("notebook", [False, True])
def test_matrix_preview(notebook, sim_notes):
    if notebook:
        view = "".join(
            "".join(c["source"])
            for c in json.loads((TEAM / "preview.ipynb").read_text())["cells"]
        )
    else:
        view = (ASSETS / "index.html").read_text()
        assert (
            '<section id="sim">' in view and 'href="#sim">仿真CoT轨迹生成 · 9' in view
        )
    assert view.count('<table class="simulation">') == 1
    table = view.split('<table class="simulation">')[1].split("</table>")[0]
    assert "4 个版本 · 6 个环境 · 9 条来源登记 · 1 条规划汇总" in table
    assert "371 局 · 159 合格 · 394 轮" in table
    assert table.count("&lt;think&gt;") == 3 and "<think>" not in table
    batch2 = table.split('<tr id="sim-7">')[1].split("</tr>")[0]
    for term in ("dual_bin_sort_s62233_autonomous_rollout", "116 合格 / 300 局", "309 轮", "27%→28%", "试产待核验"):
        assert term in batch2
    head = ET.fromstring(
        "<thead>" + table.split("<thead>")[1].split("</thead>")[0] + "</thead>"
    )
    occupied = set()
    leaves = {}
    for y, row in enumerate(head):
        x = 0
        for th in row:
            while (x, y) in occupied:
                x += 1
            h, w = int(th.get("rowspan", 1)), int(th.get("colspan", 1))
            for i in range(x, x + w):
                for j in range(y, y + h):
                    assert (i, j) not in occupied
                    occupied.add((i, j))
            if y + h == 3:
                assert int(th.get("data-col")) == x
                leaves[x] = th.text
    assert occupied == {(x, y) for x in range(33) for y in range(3)}
    assert [leaves[x] for x in range(33)] == SIM_FIELDS
    details = view.split("<details><summary>展开 24 项子能力定义备注</summary>")[1].split("</details>")[0]
    assert details.count("<li>") == 24
    for i, col in enumerate(SIM.columns[4:28], 4):
        note = sim_notes[col + "4"]
        assert head[2][i].get("title") == note
        assert f"<li><b>{SIM_FIELDS[i]}</b>　{note}</li>" in unescape(details)
    assert '<td class="col0" rowspan="5"><strong>Sim-CoT V1.0' in table
    assert '<tr id="sim-12" class="subtotal"><td class="col1" colspan="3">' in table
    assert re.findall(r'<tr id="sim-(\d+)"', table) == [str(n) for n in range(5, 15)]
    for old, new in enumerate(("sim-5", "sim-6", "post-3", "post-4", "post-5"), 3):
        alias = f'id="build-{old}"'
        assert (
            view.count(alias) == 1
            and alias in view.split(f'id="{new}"')[1].split("</tr>")[0]
        )


@pytest.mark.parametrize(
    "refs",
    [
        "A2:D2 D2:G2",
        "B3:A3",
        "A4:A5",
        "A1:A2",
        "AG2:AH2",
        "AA2:Z2",
        "A0:A3",
        "A2:A1048577",
    ],
)
def test_invalid_merge(refs):
    root = ET.Element(S + "worksheet")
    for ref in refs.split():
        ET.SubElement(root, S + "mergeCell", ref=ref)
    with pytest.raises(ValueError, match="合并|单元格"):
        merge_map(root, SIM)


@pytest.mark.parametrize(
    "ref, error", [("A5:B5", "覆盖"), ("B5:B6", "越界")]
)
def test_invalid_body_merge(ref, error):
    buf = BytesIO()
    with ZipFile(buf, "w") as book:
        book.writestr(
            "xl/worksheets/test.xml",
            f'<worksheet xmlns="{S[1:-1]}"><dimension ref="A1:AG5"/>'
            '<sheetData><row r="5"><c r="B5"><v>1</v></c></row></sheetData>'
            f'<mergeCells><mergeCell ref="{ref}"/></mergeCells></worksheet>',
        )
    with ZipFile(buf) as book, pytest.raises(ValueError, match=error):
        read_sheet(book, "test.xml", [], [""], SIM)


def test_rectangular_merge_and_multiletter_links():
    from dataclasses import replace

    spec = replace(SIM, width=27)
    buf = BytesIO()
    with ZipFile(buf, "w") as book:
        book.writestr(
            "xl/worksheets/test.xml",
            f"""<worksheet xmlns="{S[1:-1]}">
        <sheetData><row r="5"><c r="AA5" t="inlineStr"><is><t>目标</t></is></c></row></sheetData>
        <mergeCells><mergeCell ref="Z2:AA3"/></mergeCells>
        <hyperlinks><hyperlink ref="AA5" location="'数据源'!$B$3"/></hyperlinks></worksheet>""",
        )
    with ZipFile(buf) as book:
        cells, spans = read_sheet(book, "test.xml", [], [""], spec)
    assert cells["AA5"] == ("目标", "", "#src-3")
    assert spans == {"Z2": (2, 2), "AA2": "Z2", "Z3": "Z2", "AA3": "Z2"}
    assert coordinate("AA5") == ("AA", 5)
    cells.update({f"{c}{r}": (c, "", "") for c in spec.columns for r in spec.headers})
    markup, labels = render_header(cells, spans, spec)
    assert 'rowspan="2" colspan="2">Z' in markup and len(labels) == 27


@pytest.fixture
def sim_sheet(workbook):
    sheet, values, _ = workbook[2]
    cells = {ref: (int(v) if v.isdecimal() else v, "", "") for ref, v in values.items()}
    return cells, merge_map(sheet, SIM)


def test_simulation_source_and_batch_validation(workbook, sim_sheet):
    cells, _ = sim_sheet
    origins = {k: (v, "", "") for k, v in workbook[0][1].items()}
    sheets = [(origins, {}), ({}, {}), sim_sheet, ({}, {})]
    link_sources(sheets)
    assert cells["C5"][2] == "#src-13" and cells["C6"][2] == "#src-14"
    page, count = render(DOCS, sim_sheet, SIM, False)
    assert count == 9 and page.count('class="subtotal"') == 1
    for name, link, error in [
        ("未知", "", "未登记"),
        (cells["C5"][0], "#src-14", "不一致"),
    ]:
        cells["C7"] = (name, "", link)
        with pytest.raises(ValueError, match=error):
            link_sources(sheets)
    with pytest.raises(ValueError, match="找不到章节"):
        anchor(DOCS, "../cot.html#absent-section", "样例", False)


@pytest.mark.parametrize("row", range(5, 15))
@pytest.mark.parametrize("status", ["正式已验收产出", "已核验", "试产待核验 · 正式已验收产出"])
def test_no_unverified_output(sim_sheet, row, status):
    sim_sheet[0][f"AG{row}"] = (status, "", "")
    with pytest.raises(ValueError, match="正式产出"):
        render(DOCS, sim_sheet, SIM, False)


@pytest.mark.parametrize(
    "changes,error",
    [
        ({"C6": "FineART Bimanual · 四任务"}, "重复登记"),
        ({"D7": ""}, "缺少必填的本体视角"),
        ({"B11": "SAPIEN"}, "引擎"),
        ({"K5": "8"}, "非负整数"),
        ({"J5": -1}, "非负整数"),
        ({"E8": 0.5}, "非负整数"),
        ({"U7": 15}, "合计不一致"),
        ({"E4": "方位"}, "四字"),
        ({"Q9": 167}, "合计不一致"),
        ({"AC5": "31 合格 / 54 局 · 55.56%"}, "合格轨迹数"),
        ({"E12": 969, "F12": 494}, "E12 规划汇总"),
        ({"T12": 1636, "U12": 1108}, "T12 规划汇总"),
        ({"AC12": "预计 ~4,000 条 / 10,001 题"}, "题量"),
        ({"AG9": "待排产（全题型）"}, "自主，90 个训练任务"),
        ({"AG10": "待排产（自主）"}, "锁定 train 布局"),
        ({"AG11": "待排产（多本体）"}, "Aloha 已标定"),
    ],
)
def test_invalid_simulation_matrix(sim_sheet, changes, error):
    sim_sheet[0].update({k: (v, "", "") for k, v in changes.items()})
    with pytest.raises(ValueError, match=error):
        render(DOCS, sim_sheet, SIM, False)


@pytest.mark.parametrize(
    "prefix,path",
    [(key, file) for key in ("src-3", "post-3", "sim-5", "run-3")
     for file in (ASSETS / "index.html", TEAM / "preview.ipynb")]
    + [(key, DOCS / "cot.html") for key in ('data-cell="Q12"', 'data-cell="AD11"', "2390 题 · 23.9%", "<b>方位消歧</b>")],
)
def test_check_rejects_preview_drift_without_writing(monkeypatch, prefix, path):
    read_text = Path.read_text

    def drifted(file, **kwargs):
        text = read_text(file, **kwargs)
        return text.replace(prefix, "drifted") if file == path else text

    monkeypatch.setattr(Path, "read_text", drifted)
    monkeypatch.setattr(
        Path, "write_text", lambda *a, **kw: pytest.fail("只读检查尝试写文件")
    )
    with pytest.raises(ValueError, match="预览与 Excel 不一致"):
        export(check=True)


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
    sheet, values, links = workbook[3]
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
    _, values, links = workbook[3]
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


def run_headers():
    return {c + row: (c, "", "") for row in "12" for c in "ABCDEFGHIJKLMNOPQRS"}


def test_step_comparison_rows():
    # Two checkpoints for the same configuration must survive synchronization.
    sheet = run_headers()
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
    spans = {c + "4": c + "3" for c in "ABCDEFGH"}
    for notebook in (True, False):
        page, count = render(DOCS, (sheet, spans), SFT, notebook)
        assert count == 1 and "3,000" in page and "2,000" in page
        assert 'rowspan="2"' in page
    sheet["I4"] = (3000, "", "")
    with pytest.raises(ValueError, match="重复"):
        render(DOCS, (sheet, spans), SFT, False)


def test_step_requires_checkpoint():
    sheet = run_headers()
    sheet.update(
        {c + "3": (v, "", "") for c, v in zip("ABEJ", ["FAST", "V1", "9B", 0.0])}
    )
    with pytest.raises(ValueError, match="checkpoint"):
        render(DOCS, (sheet, {}), SFT, False)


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
    spec = SFT if runs else SOURCE if sources else POST
    sheet = run_headers() if runs else {col + "2": (col, "", "") for col in columns}
    row = 3
    values = {
        "A": "Example" if runs or sources else "事后打标",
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
            page, count = render(DOCS, (sheet, {}), spec, False)
            assert (
                count == 1
                and "搬运放置" in page
                and "甲" in page
                and "复查 A&lt;B" in page
            )
    with pytest.raises(ValueError, match="重复登记"):
        render(DOCS, (sheet, {}), spec, False)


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
    view, count = render(DOCS, (cells, {}), POST, True)
    assert count == 3
    assert view.count(">FineART<") == 1
    assert 'class="col0" rowspan="3"' in view and 'class="col1" rowspan="2"' in view
    assert view.index('id="post-5"') < view.index('id="post-4"')
    assert view.index("V2") < view.index("SPAR")


def test_posthoc_requires_batch_and_rejects_sim_records():
    cells = {col + "2": (col, "", "") for col in "ABCDEFGHIJKLM"}
    cells.update(A3=("轨迹生成", "", ""), B3=("同源", "", ""), C3=("试产", "", ""))
    with pytest.raises(ValueError, match="仅允许事后打标"):
        render(DOCS, (cells, {}), POST, True)
    cells["A3"] = ("事后打标", "", "")
    cells["H3"] = ("1 局", "", "")
    cells["K3"] = ("仅演示", "", "")
    with pytest.raises(ValueError, match="正式产出"):
        render(DOCS, (cells, {}), POST, True)
    del cells["C3"]
    with pytest.raises(ValueError, match="缺少必填"):
        render(DOCS, (cells, {}), POST, True)
    sources = {"B3": ("同源", "", ""), "K3": ("试产", "", "#post-3")}
    with pytest.raises(ValueError, match="目标行不存在"):
        link_sources([(sources, {}), (cells, {}), ({}, {}), ({}, {})])


def test_cot_source_lookup():
    sources = {"B3": ("甲", "", ""), "B4": ("乙", "", "")}
    batches = {"B3": ("乙", "", ""), "B4": ("甲", "", "")}
    link_sources([(sources, {}), (batches, {}), ({}, {}), ({}, {})])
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
        link_sources([(origins, {}), ({"B3": (name, "", target)}, {}), ({}, {}), ({}, {})])


def test_source_previews_catch_missing_formula_value():
    from scripts.reports.sync_team import display

    buf = BytesIO()
    with ZipFile(buf, "w") as book:
        book.writestr(
            "xl/worksheets/sheet2.xml",
            f'<worksheet xmlns="{S[1:-1]}"><sheetData><row r="3"><c r="G3"><f>F3/SUM(F3:F4)</f><v/></c></row></sheetData></worksheet>',
        )
    with ZipFile(buf) as book, pytest.raises(ValueError, match="G3.*重新计算"):
        read_sheet(book, "sheet2.xml", [], [""], POST)
    assert display("G", 0.7353, "0.00%", False) == "73.53%"


def test_training_configuration_links(workbook):
    _, cells, links = workbook[3]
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
    cells = run_headers()
    for row in ("3", "4"):
        for c, value in zip("ABEGI", ("FAST", "V1", "9B", config, 3000)):
            cells[c + row] = (value, "", "")
    cells["G4"] = (config, "", "../../" + config)
    with pytest.raises(ValueError, match="重复登记"):
        render(tmp_path / "docs", (cells, {}), SFT, False)
    cells["G4"] = (config, "", "../../configs/training/sft/other.yaml")
    with pytest.raises(ValueError, match="链接不一致"):
        render(tmp_path / "docs", (cells, {}), SFT, False)


def test_base_9b_full_evaluation(workbook):
    _, cells, links = workbook[3]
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
    sheet, cells, links = workbook[3]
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
    cells = run_headers()
    cells.update(
        {
            c + "3": (v, "", "")
            for c, v in zip("ABEIQ", ["FAST", "V1", "9B", 3000, score])
        }
    )
    with pytest.raises(ValueError, match="Q3"):
        render(DOCS, (cells, {}), SFT, False)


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
    page, _ = render(DOCS, (cells, {}), SOURCE, False)
    assert "0.0044" in page and "17.12%" in page
    cells["G3"] = (74.43, "", "")
    with pytest.raises(ValueError, match="G3"):
        render(DOCS, (cells, {}), SOURCE, False)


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
    sheet, cells, targets = workbook[3]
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
    _, cells, targets = workbook[3]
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
