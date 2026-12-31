"""Offline contracts for the CoT handbook. No local pilot directories are required."""

import base64
import io
import json
import re
from collections import Counter
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest
from PIL import Image

from wmllm.api.protocol import EefDeltaProtocol
from wmllm.api.types import ThinkMode
from wmllm.dataset.cot.sft_assembly import posthoc_examples
from wmllm.dataset.cot.sim_adapters import (
    RECIPES,
    SIM_ENV_ADAPTERS,
    SIM_EXPANSION_CATALOG,
    historical_jobs,
)
from wmllm.dataset.cot.validation.forward import CHECKPOINTS, HOLDOUT

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
BOOK = DOCS / "cot.html"
HTML = BOOK.read_text(encoding="utf-8")
PILOTS = ["cot_generate_pilot", "cot_posthoc_pilot", "cot_pilot_200"]
SECTIONS = [
    "cot-plan",
    "protocol",
    "cot-sources",
    "examples",
    "comparison",
    "native-data",
    "cost",
]
GENERATED = {
    "dual_bin_sort_s62107": "action",
    "hold_and_pull_s62162": "actions",
    "handover_reorient_s62153": "rollout",
}


class Page(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.ids = Counter()
        self.links = []
        self.images = []
        self.feed(source)
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids[attrs["id"]] += 1
        for attr in ("href", "src", "poster", "xlink:href", "action"):
            if attr in attrs:
                self.links.append(attrs[attr])
        if tag == "img" and attrs.get("src"):
            self.images.append(attrs)


def test_incoming_fragments_and_sections():
    ids = Page(HTML).ids
    assert all(count == 1 for count in ids.values())
    assert re.findall(r'<section id="([^"]+)">', HTML) == SECTIONS
    anchors = set()
    sources = [
        ROOT / "README.md",
        *DOCS.glob("*.html"),
        *(DOCS / "assets").rglob("*.html"),
    ]
    for source in sources:
        for fragment in re.findall(
            r"\bcot\.html#([\w.%~-]+)", source.read_text(encoding="utf-8")
        ):
            anchor = unquote(fragment)
            assert ids[anchor] == 1, (source, anchor)
            anchors.add(anchor)
    assert len(anchors) >= 21
    assert "<noscript>" in HTML and "<details" in HTML and "<svg" in HTML
    for section in ("cot-plan", "cost"):
        body = HTML.split(f'<section id="{section}">')[1].split("</section>")[0]
        cards = body.split('<div class="grid three links gap">')[1].split("</div>")[0]
        assert re.findall(r'href="assets/data/([^"]+).html"', cards) == PILOTS


@pytest.mark.parametrize(
    "path", [BOOK, *(DOCS / "assets/data" / f"{name}.html" for name in PILOTS)]
)
def test_offline_resources_and_relative_links(path):
    source = path.read_text(encoding="utf-8")
    page = Page(source)
    assert not re.search(
        r"https?://|(?:url\(|@import\s+|=)\s*['\"]?//", source, re.IGNORECASE
    )
    for link in set(page.links):
        url = urlsplit(link)
        if url.scheme == "data":
            assert link.startswith("data:image/jpeg;base64,")
            continue
        assert not url.scheme and not url.netloc and not url.path.startswith("/")
        target = (path.parent / unquote(url.path)).resolve() if url.path else path
        assert target.is_relative_to(DOCS) and target.is_file(), (path, link)
        if url.fragment:
            ids = (
                page.ids
                if target == path
                else Page(target.read_text(encoding="utf-8")).ids
            )
            assert ids[unquote(url.fragment)] == 1, (path, link)
    data = re.findall(r'data:image/jpeg;base64,([^"]+)"', source)
    assert len(data) == source.count("data:image/")
    if path == BOOK:
        assert 800_000 <= path.stat().st_size <= 2_200_000
        assert len(data) == len(page.images) == 28
        for attrs in page.images:
            assert attrs["alt"] and attrs["loading"] == "lazy"
            size = int(attrs["width"]), int(attrs["height"])
            assert 0 < size[0] <= 640 and 0 < size[1] <= 480
            with Image.open(
                io.BytesIO(base64.b64decode(attrs["src"].split(",")[1]))
            ) as image:
                assert image.size == size
    for encoded in data:
        with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
            assert image.format == "JPEG"
            image.load()


def field(name, key):
    (value,) = re.findall(
        rf'data-{name}="{key}"[^>]*>(.*?)</(?:pre|code)>', HTML, re.DOTALL
    )
    return unescape(value)


def messages(key):
    return [
        {"role": role, "content": field("message", f"{key}-{role}")}
        for role in ("system", "user", "assistant")
    ]


def test_real_v4_messages_and_measured_branch():
    answers = dict(
        re.findall(
            r'<pre data-message="([^"]+)-assistant" data-v4="true">(.*?)</pre>',
            HTML,
            re.DOTALL,
        )
    )
    expected = {"W093": "actions", "W010": "actions", "close": "action", **GENERATED}
    expected.update({key + "-fast": "rollout" for key in GENERATED})
    assert answers.keys() == expected.keys()
    controls = {}
    for key, kind in expected.items():
        text = unescape(answers[key])
        fast = key.endswith("-fast")
        protocol = EefDeltaProtocol(
            action_mode="fast" if kind == "action" else kind, max_steps_per_turn=16
        )
        response = protocol.parse_response(
            text, think_mode=ThinkMode.FAST if fast else ThinkMode.SLOW_FREE
        )
        assert response.steps and response.protocol_id == "eef_delta_cm_rad_v4"
        assert bool(response.reasoning) != fast
        controls[key] = json.loads(text.split("</think>")[-1])
        assert kind in controls[key]
    for key, (_, _, _, assembled) in zip(
        ("close", "W010", "W093"), posthoc_examples(), strict=True
    ):
        assert messages(key) == assembled["messages"]
    assert (
        json.loads(field("record", "W093"))["provenance"]["pre_state_mode"]
        == "posthoc_2A"
    )

    for key, kind in GENERATED.items():
        slow, fast = controls[key], controls[key + "-fast"]
        steps = [slow[kind]] if kind == "action" else slow[kind]
        if kind == "rollout":
            steps = [step["action"] for step in steps]
        assert steps == [step["action"] for step in fast["rollout"]]
        for suffix in ("", "-fast"):
            user = field("message", key + suffix + "-user")
            assert user.count("<image>") == 4
            assert not re.search(
                r'"(?:outcome|task_success|failure_code|measured_outcomes)"|621\d\d',
                user,
            )
    rod = "handover_reorient_s62153"
    assert messages(rod)[1] == messages(rod + "-fast")[1]
    first = controls[rod]["rollout"][0]
    assert (
        first["action"]
        == first["outcome"]
        == {"right_arm": {"x": 1.5, "y": -0.5, "z": -4.0}}
    )
    assert controls[rod + "-fast"]["rollout"][0]["outcome"] == {
        "right_arm": {"x": 1.3, "y": -0.4, "z": -4.2},
        "right_gripper": {"width": -0.1},
    }


def table_rows(key):
    body = HTML.split(f'<table id="{key}">')[1].split("<tbody>")[1].split("</tbody>")[0]
    return [
        re.findall(r"<t[hd](?: [^>]*)?>(.*?)</t[hd]>", row)
        for row in re.findall(r"<tr[^>]*>(.*?)</tr>", body)
    ]


def test_distribution_quality_and_cost_totals():
    matrix = [list(map(int, row[1:])) for row in table_rows("batch")]
    assert [sum(row) for row in matrix[:-1]] == [12] * 5
    assert (
        list(map(sum, zip(*matrix[:-1], strict=True)))
        == matrix[-1]
        == [3, 14, 16, 5, 22]
    )
    assert sum(matrix[-1][:-1]) == 38 and sum(matrix[-1]) == 60
    assert "60 局 / 38 合格 / 73 轮" in HTML and "160 集" in HTML
    first_batch = HTML.split('id="progress">')[1].split('id="batch2">')[0]
    modes = re.findall(r"<code>(action|actions|rollout)</code> (\d+) 轮", first_batch)
    assert modes == [("action", "15"), ("actions", "51"), ("rollout", "7")]
    assert sum(int(n) for _, n in modes) == 73
    quality = table_rows("quality")
    assert [row[1] for row in quality[:5]] == [
        "70/73",
        "73/73",
        "71/73",
        "14/73",
        "73/73",
    ]
    assert [row[2] for row in quality] == ["0/73"] * 5 + ["73/73", "292/292"]


def test_generation_and_posthoc_ledger():
    ledger = table_rows("ledger")
    tokens = [int(row[2].replace(",", "")) for row in ledger]
    pilot, batch, two, refresh, revised, previous = tokens[:6]
    interrupted, batch2, total, estimate, short, long, all_episodes = tokens[6:]
    assert pilot + batch == two == 1_239_461
    assert two + refresh == revised == 1_542_680
    assert revised + 74_372 + 85_749 == previous == 1_702_801
    assert (interrupted, batch2) == (1_558_495, 5_012_675)
    assert previous + interrupted + batch2 == total == 8_273_971
    assert [row[3] for row in ledger] == [f"{n / 1_000_000:.2f}M" for n in tokens]
    calls = [int(re.search(r"([\d,]+) 次", row[1])[1].replace(",", "")) for row in ledger[:9]]
    assert calls == [42, 181, 223, 73, 296, 333, 357, 1160, 1850]
    assert "中断试跑" in ledger[6][0] and "Batch 2 完赛" in ledger[7][0]
    assert "300 局 / 116 合格 / 309 轮" in ledger[7][1]
    assert "全历史累计" in ledger[8][0] and "371 局 / 159 合格 / 394 轮" in ledger[8][1]
    assert f"{batch2 / 116:,.0f} tokens · {3582.17 / 116:.2f} 秒" in HTML
    assert "11,844 tokens" in HTML and "5,152,947.25 credits" in HTML
    assert round(batch / 38 * 140) == estimate == 3_755_706
    assert short == 29_901_381 and ledger[-3][1] == "140 集完成"
    assert "160 完成" in ledger[-1][1]
    assert short + long == all_episodes == 128_525_712
    assert [row[-1] for row in ledger[2:]] == [
        "≈ 0.231%",
        "官方直采 24% → 24%",
        "≈ 0.287%",
        "≈ 0.317%",
        "官方直采 27% → 27%",
        "官方直采 27% → 28%（Δ1%）",
        "未连续直采",
        "≈ 0.70%",
        "会话累计 ~7%",
        "≈ 18.3%",
        "≈ 23.8%",
    ]


def test_problem_bank_and_diagrams():
    assert not re.search(
        r"yuhaoyan|SLOW v0\.6|ece2202|slow(?:437|440|402|404)|data-view=|路线 C",
        HTML,
        re.IGNORECASE,
    )
    assert '<a href="#comparison">05 题库与仿真扩展</a>' in HTML
    for section in ("cot-plan", "comparison"):
        body = HTML.split(f'<section id="{section}">')[1].split("</section>")[0]
        figures = re.findall(
            r'<svg class="(desktop|mobile)" viewBox="[^"]+" role="img" aria-label="[^"]+">(.*?)</svg>',
            body,
            re.DOTALL,
        )
        if section == "comparison":
            layers = figures[2:]
            assert [name for name, _ in layers] == ["desktop", "mobile"]
            for _, graph in layers:
                assert all(word in graph for word in (
                    "物理仿真引擎", "框架与规划控制", "任务环境与场景资产", "机器人本体",
                    "MuJoCo", "PhysX", "SAPIEN", "CuRobo", "Robosuite", "ManiSkill2",
                    "FineART Bimanual", "LIBERO-90", "InSpatio", "RoboTwin", "SimplerEnv",
                    "Nero", "Foldyard", "RoboCasa", "CALVIN", "RoboDojo",
                    "Trossen VX300s", "AgileX PiPER", "Franka Panda", "Aloha",
                    "ARX-X5", "UR5", "AgileX Nero", "WidowX", "Google Robot",
                ))
            figures = figures[:2]
        assert [name for name, _ in figures] == ["desktop", "mobile"]
        for _, svg in figures:
            tokens = (
                (
                    "事后打标",
                    "闭环",
                    "物理回放",
                    "eef_delta_cm_rad_v4",
                    "慢思考 cot",
                    "快动作 fast",
                )
                if section == "cot-plan"
                else (
                    "五维题卡",
                    "generate.py",
                    "JSON-RPC",
                    "LIBERO-90",
                    "Trossen",
                    "InSpatio",
                    "RoboTwin",
                    "Simpler",
                    "Nero",
                    "离线三套件",
                    "负对照",
                    "&lt;think&gt;",
                )
            )
            assert all(
                token in svg for token in (*tokens, "SimEnvAdapter", "CoTSFTDataset")
            )
    taxonomy = table_rows("problem-taxonomy")
    assert [row[0] for row in taxonomy] == ["空间定位", "单臂与通用功能", "双臂协同", "试探标定", "纠错接管"]
    expected = [
        "方位消歧 深度净空 姿态对位", "容器置入 堆叠排序 铰链机关 开关触控 工具施力 长程编排",
        "并行分拣 同步抬升 按稳抽拉 跨手交接 清障避碰 颗粒柔性",
        "尺度标定 夹爪标定 物性试探 主动取证", "标准自主 残局接管 失误恢复 回执纠偏 扰动停手",
    ]
    for row, names, count in zip(taxonomy, expected, [2390, 3551, 4059, 5551, 4449], strict=True):
        assert re.findall(r'<span title="[^"]+">(.{4})</span>', row[1]) == names.split()
        assert row[2] == f"{count} 题 · {count / 10000:.1%}"
    difficulty = HTML.split('<table id="problem-taxonomy">')[1].split('<h3 id="environment">')[0]
    for key in ("L1", "L2", "L3", *SIM_EXPANSION_CATALOG["trossen_bimanual"]["modes"]):
        assert key in difficulty
    fields = " ".join(row[1] for row in table_rows("problem-card"))
    assert all(
        k in fields
        for k in (
            "problem_id",
            "split_group_id",
            "env_id",
            "seed",
            "layout_hash",
            "start_state_hash",
            "problem_type",
            "verifier_id",
            "negative_control",
        )
    )
    for key in (
        "物理可解性预检",
        "评测与历史留出零碰撞",
        "判题器防假阳性",
        "不干预即失败",
    ):
        assert key in HTML


def test_simulator_rows_match_catalog():
    rows = table_rows("sim-matrix")
    ids = re.findall(r'<tr data-env="([^"]+)">', HTML)
    assert ids == list(SIM_EXPANSION_CATALOG) and len(rows) == 7
    checks = {
        "trossen_bimanual": ("FineART Bimanual", "Trossen VX300s", "5 个任务族", "故障恢复", "114"),
        "libero": ("LIBERO-90", "Panda", "90 项", "自主", "LIBERO-Plus"),
        "inspatio_mujoco": ("InSpatio", "PiPER", "128", "自主", "train"),
        "robotwin": ("RoboTwin 2.0", "Aloha", "50 项", "自主", "NanoAstra"),
        "simpler": ("SimplerEnv", "WidowX", "RT-1", "计划在线", "评测初始化"),
        "nero_mujoco": ("Nero", "Nero", "36", "示教", "容器"),
        "spar_cosft_sim": ("SPAR-CoSFT-Sim", "ARX-X5", "24 类", "离线", "原始整集"),
    }
    for key, row in zip(ids, rows, strict=True):
        catalog = SIM_EXPANSION_CATALOG[key]
        assert catalog["tier"] in row[0] and catalog["runtime"] in row[0]
        assert catalog["source_kind"] in row[0]
        assert row[1:3] == [catalog["physics_engine"], catalog["framework"]]
        assert catalog["scene_asset"] in unescape(row[3])
        assert all(name in row[4] for name in catalog["embodiments"])
        if catalog["runtime"] == "offline":
            assert row[1] == "—"
            assert all(suite in row[3] for suite in ("RoboCasa", "CALVIN", "RoboDojo"))
        for value, cell in zip(checks[key], [row[3], row[4], row[3], *row[5:]], strict=True):
            assert value in cell
        if catalog["tier"] in ("P0", "P1"):
            assert all(camera in HTML for camera in catalog["cameras"])
            for mode, word in (
                ("autonomous", "自主"),
                ("checkpoint_takeover", "接管"),
                ("failure_recovery", "故障恢复"),
                ("feedback_self_correction", "回执纠错"),
            ):
                assert (word in row[5]) == (mode in SIM_ENV_ADAPTERS[key].supported_starts)


def test_v1_plan_matches_workbook():
    chapter = HTML.split('<section id="cot-sources">')[1].split("</section>")[0]
    assert chapter.index('id="batch2-plan"') < chapter.index('id="sim-v1-plan"')
    assert 'href="#sim-v1-plan"' in HTML.split('<section id="comparison">')[1]
    for term in ("三源合一", "65.44%", "34.56%", "10,000 题", "约 4,000 条", "85% 暂停",
                 "26 个分片", "试探标定", "自主采集与导出", "38,667 次调用", "167M tokens"):
        assert term in chapter
    with ZipFile(DOCS / "team/data_and_training.xlsx") as book:
        tabs = ET.fromstring(book.read("xl/workbook.xml")).find("{*}sheets")
        tab = next(t for t in tabs if t.get("name") == "仿真CoT轨迹生成")
        rid = tab.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
        rels = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        name = next(r.get("Target") for r in rels if r.get("Id") == rid)
        sheet = ET.fromstring(book.read("xl/worksheets/" + Path(name).name))
        cells = {c.get("r"): "".join(c.itertext()) for c in sheet.findall(".//{*}c")}
        root = ET.fromstring(book.read("xl/comments/comment3.xml"))
        notes = {c.get("ref"): "".join(c.itertext()) for c in root.findall("./{*}commentList/{*}comment")}
    plan = chapter.split('<table id="sim-v1-plan">')[1].split("</table>")[0]
    header = ET.fromstring(plan.split("<tbody>")[0].strip())
    assert [th.text for th in header[0][1:6]] == ["空间定位", "单臂与通用功能", "双臂协同", "试探标定", "纠错接管"]
    columns = [*"EFGHIJKLMNOPQRSTUVWXYZ", "AA", "AB", "AC", "AD", "AE", "AF", "AG"]
    assert [th.text for th in header[2]] == [cells[col + "4"] for col in columns]
    details = chapter.split("<details><summary>展开 24 项子能力定义备注</summary>")[1].split("</details>")[0]
    assert details.count("<li>") == len(notes) == 24
    for col, th in zip(columns[:24], header[2][:24], strict=True):
        note = notes[col + "4"]
        assert len(th.text) == 4 and note.strip() and th.get("title") == note
        assert f"<li><b>{th.text}</b>　{note}</li>" in unescape(details)
    rows = table_rows("sim-v1-plan")
    assert len(rows) == 5
    for n, row in enumerate(rows, 8):
        assert row[0] == cells[f"B{n}" if n == 12 else f"C{n}"].split(" · ")[0]
        for col, label in zip(columns, row[1:], strict=True):
            assert unescape(re.sub("<[^>]+>", "", label.replace("<br>", "\n"))) == cells[f"{col}{n}"]
            assert f'data-cell="{col}{n}"' in plan
    counts = [list(map(int, row[1:25])) for row in rows]
    for values, goal in zip(counts, [3200, 3200, 256, 3344, 10000], strict=True):
        assert sum(values[:15]) == sum(values[15:]) == goal
    assert list(map(sum, zip(*counts[:-1], strict=True))) == counts[-1]
    total = counts[-1]
    assert [sum(total[i:j]) for i, j in [(0, 3), (3, 9), (9, 15), (15, 19), (19, 24)]] == [
        2390, 3551, 4059, 5551, 4449,
    ]
    assert all(not any(row[20:]) for row in counts[1:4])
    cost = table_rows("sim-v1-cost")
    for n, (source, goal, rate, starts) in enumerate(cost, 8):
        if n < 12:
            assert source == rows[n - 8][0]
        estimated = int(goal.replace(",", ""))
        count = int(starts.replace(",", ""))
        assert count == sum(counts[n - 8][:15])
        assert estimated == round(count * 0.4)
        assert rate == f"{estimated / count:.2%}"
        assert cells[f"AC{n}"] == f"预计 ~{goal} 条 / {starts} 题"
    assert sum(int(r[1].replace(",", "")) for r in cost[:-1]) == 4000
    assert "15 条合格轨迹全部计入主动取证（L2 镜像）" in chapter


def test_batch2_measured_results():
    hero = HTML.split('<div class="hero">')[1].split("<section")[0]
    assert "300 局 / 116 合格 / 309 轮" in hero and "官方周额度直采 Δ1%" in hero
    body = HTML.split('id="batch2">')[1].split("</section>")[0]
    assert "300 个独立布局" in body and "122 局物理成功" in body
    rows = table_rows("batch2-results")
    plan = table_rows("batch2-plan")
    assert [(r[0], r[1]) for r in rows] == [(r[0], r[-1]) for r in plan]
    matrix = [list(map(int, row[1:])) for row in rows]
    assert [r[1:6] for r in matrix[:-1]] == [
        [8, 9, 7, 4, 28],
        [0, 0, 7, 2, 9],
        [7, 14, 11, 4, 36],
        [0, 11, 12, 0, 23],
        [0, 8, 12, 0, 20],
    ]
    for planned, *behaviors, accepted, rejected in matrix:
        assert sum(behaviors) == accepted and accepted + rejected == planned
    assert list(map(sum, zip(*matrix[:-1], strict=True))) == matrix[-1] == [
        300, 15, 42, 49, 10, 116, 184
    ]
    assert "17 局通过严格 F→R→C 配对，32 局由教师端到端完成" in body
    modes = re.findall(r"<code>(action|actions|rollout)</code> (\d+) 轮", body)
    assert modes == [("action", "35"), ("actions", "244"), ("rollout", "30")]
    assert sum(int(n) for _, n in modes) == 309 and "模板用语命中 0/309" in body


def test_batch2_recipe_and_geometry():
    (step,) = json.loads((RECIPES / "generate_batch2_300.yaml").read_bytes())["steps"]
    pairs = json.loads((RECIPES / "generate_batch2_300_pairs.json").read_bytes())
    jobs = step["jobs"]
    keys = re.findall(r'<tr data-family="([^"]+)">', HTML)
    assert len(keys) == 5 and set(keys) == set(CHECKPOINTS) == {
        job["scenario"] for job in jobs
    }
    rows = table_rows("batch2-plan")
    assert [r[0] for r in rows] == [r[0] for r in table_rows("batch")]
    starts = [
        "autonomous",
        "failure_recovery",
        "feedback_self_correction",
        "checkpoint_takeover",
    ]
    modes = ["action", "actions", "adaptive", "rollout"]
    for name, row in zip(keys, rows[:-1], strict=True):
        group = [job for job in jobs if job["scenario"] == name]
        by_start = Counter(job["start"] for job in group)
        by_mode = Counter(job["request_mode"] for job in group)
        assert (
            list(map(int, row[1:]))
            == [
                *(by_start[k] for k in starts),
                *(by_mode[k] for k in modes),
                len(group),
            ]
            == [20, 14, 10, 16, 6, 18, 18, 18, 60]
        )
        assert {j["checkpoint"] for j in group if "checkpoint" in j} == set(
            CHECKPOINTS[name]
        )
        assert Counter(p["axis"] for p in pairs if p["scenario"] == name) == {
            "x": 5,
            "y": 5,
        }
    assert sum(map(len, CHECKPOINTS.values())) == 12
    assert (
        [sum(int(row[i]) for row in rows[:-1]) for i in range(1, 10)]
        == list(map(int, rows[-1][1:]))
        == [
            100,
            70,
            50,
            80,
            30,
            90,
            90,
            90,
            300,
        ]
    )
    seeds = {j["seed"] for j in jobs}
    assert len(seeds) == len(jobs) == 300
    assert len(HOLDOUT) == 114 and seeds.isdisjoint(HOLDOUT)
    assert seeds.isdisjoint(j["seed"] for batch in historical_jobs() for j in batch)
    auto = [j for j in jobs if j["start"] == "autonomous"]
    assert all(j["max_turns"] == 6 for j in auto)
    assert Counter(
        (p["scenario"], seed) for p in pairs for seed in p["seeds"]
    ) == Counter((j["scenario"], j["seed"]) for j in auto)
    assert "90 局（30%）" in HTML and "50 对几何翻转" in HTML
