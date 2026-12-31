"""Offline contracts for the CoT handbook. No local pilot directories are required."""

import base64
import hashlib
import io
import json
import re
from collections import Counter
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
from PIL import Image

from wmllm.api.protocol import EefDeltaProtocol
from wmllm.api.types import ThinkMode
from wmllm.dataset.cot.sft_assembly import posthoc_examples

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
        self.images = {}
        self.feed(source)
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids[attrs["id"]] += 1
        for attr in ("href", "src", "poster", "xlink:href", "action"):
            if attr in attrs:
                self.links.append(attrs[attr])
        if tag == "img" and "data-view" in attrs:
            key = attrs["data-view"]
            assert key not in self.images
            self.images[key] = attrs["src"]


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
        assert len(data) >= 7 + 12 + 16  # posthoc, generated, four SLOW records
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


# lineage.jsonl at yuhaoyan04/Lerobot ece2202. Reconstruct each original row
# from the visible messages and the SHA-256 names of the four displayed JPEGs.
SLOW_ROWS = {
    402: "e5e7939464f0caf07917242d5a553a77941a284297a7b719f348c8e64158539e",
    404: "61d20274b29be014ee40668c7cfd52db8a55b8b30cab272d691f72fbe09953bb",
    437: "4b05e12f62d98bdbc2eaa74a90e0c4b0e7eea6093de0263917285abc58177ecc",
    440: "2d27c24b6752e143a8c470b595504d496d0f96e063fa9532bdc38adff5b1f484",
}


def test_slow_image_lineage_visual_flip_and_recovery():
    images = Page(HTML).images
    answers = {}
    for line, digest in SLOW_ROWS.items():
        paths = []
        for index in range(4):
            content = base64.b64decode(
                images[f"{line}-{index}"].split(",")[1], validate=True
            )
            paths.append(f"images/{hashlib.sha256(content).hexdigest()}.jpg")
        row = {"messages": messages(f"slow{line}"), "images": paths}
        raw = json.dumps(row, separators=(",", ":")).encode()
        assert hashlib.sha256(raw).hexdigest() == field("digest", line) == digest
        answers[line] = json.loads(row["messages"][-1]["content"])
    assert messages("slow437")[:2] == messages("slow440")[:2]
    assert images["437-3"] != images["440-3"]
    for line, choice, height in ((437, "A", 125.58), (440, "B", 125.51)):
        assert answers[line]["choice"] == choice
        assert answers[line]["predictions"][choice]["object_delta_mm"][2] == height
    assert answers[402]["failure_code"] == answers[404]["diagnosis"] == "RETAINED_GRASP"
    assert answers[402]["inside_bin_xy"] and not answers[402]["floor_contact"]
    assert answers[404]["check_next"] == "stable_in_bin_without_robot_contact"
    assert (
        field("checkpoint", 402)
        == field("checkpoint", 404)
        == ("35a735e189eb3bff8cf6fc7d9b9588cfb902d0eec94a69d24ccba8582723aebb")
    )


def table_rows(key):
    body = HTML.split(f'<table id="{key}">')[1].split("<tbody>")[1].split("</tbody>")[0]
    return [
        re.findall(r"<t[hd]>(.*?)</t[hd]>", row)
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
    assert "60 局 / 38 合格 / 73 轮" in HTML and "160 集" in HTML and "440 条" in HTML
    modes = re.findall(r"<code>(action|actions|rollout)</code> (\d+) 轮", HTML)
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
    ledger = table_rows("ledger")
    pilot, batch, two, refresh, revised, total, estimate, short, long, all_episodes = [
        int(row[2].replace(",", "")) for row in ledger
    ]
    assert pilot + batch == two == 1_239_461
    assert two + refresh == revised == 1_542_680
    assert revised + 74_372 + 85_749 == total == 1_702_801
    assert round(batch / 38 * 140) == estimate == 3_755_706
    assert short + long == all_episodes == 128_525_712
    assert [row[-1] for row in ledger[2:]] == [
        "≈ 0.231%",
        "官方直采 24% → 24%",
        "≈ 0.287%",
        "≈ 0.317%",
        "≈ 0.70%",
        "会话累计 ~7%",
        "≈ 18.3%",
        "≈ 23.8%",
    ]
