"""Pinned, ordered samples. Only the registry can select a file."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from .registry import SUITES
from .types import BenchmarkError, ManifestSpec, require

DIRECTORY = Path(__file__).resolve().parents[3] / "configs/eval/manifests"
ROBOTWIN = "robotwin_nanoastra_v1.json"
PLUS = "libero_plus_v1.json"
SHA256 = {
    ROBOTWIN: "800ab408f68b10d1e18de337550c575238e8c441301f20585f440a49306ff8cc",
    PLUS: "a5c44da5c283e8aed90733760984f6839937090121b00a063126ec8080dcfc06",
}
MANIFESTS = (
    *(
        ManifestSpec(
            key,
            "robotwin",
            "nanoastra",
            f"RoboTwin 2.0（nanoAstra）· {count} 局{scope}（每任务 {count // 50} 轮）",
            count,
            "frozen",
            ROBOTWIN,
            f"50 任务 × 前 {count // 50} 轮，固定种子与场景",
            timeout,
            "paused",
        )
        for key, count, scope, timeout in (
            ("sampled50", 50, "抽样", 86400),
            ("sampled100", 100, "抽样", 172800),
            ("full500", 500, "全量", 604800),
        )
    ),
    *(
        ManifestSpec(
            key,
            "libero",
            "libero_plus",
            f"LIBERO-Plus · {count} 局抽样",
            count,
            "pending_verification",
            PLUS,
            f"4 套件 × 7 扰动 × {count // 28} 局，覆盖 40 个原任务",
        )
        for key, count in (("sampled56", 56), ("sampled140", 140))
    ),
)
INDEX = {m.id: m for m in MANIFESTS}


def spec(key):
    require(isinstance(key, str) and key in INDEX, "未知 manifest")
    return INDEX[key]


def _robotwin(data):
    rounds = data["rounds"]
    require(list(rounds) == [f"s{i}" for i in range(1, 11)], "轮次不完整")
    tasks = {r["task"] for r in rounds["s1"]}
    require(len(tasks) == 50 and all(re.fullmatch("[a-z0-9_]+", t) for t in tasks), "任务无效")
    anchored = data["anchored40"]
    require(len(anchored) == len(set(anchored)) == 20 and set(anchored) <= tasks, "anchored40 无效")
    episodes, seeds, hashes = set(), set(), {}
    for rows in rounds.values():
        require(len(rows) == 50 and {r["task"] for r in rows} == tasks, "轮内任务缺失或重复")
        for row in rows:
            task, episode, seed = row["task"], row["episode"], row["seed"]
            sha = row["seed_file_sha256"]
            require(
                type(episode) is int
                and 0 <= episode < 10
                and type(seed) is int
                and 0 <= seed < 2**32
                and re.fullmatch("[0-9a-f]{64}", sha)
                and hashes.setdefault(task, sha) == sha,
                "局号、种子或摘要无效",
            )
            episodes.add((task, episode))
            seeds.add((task, seed))
    require(len(episodes) == len(seeds) == 500, "重复局号或种子")


def _plus(data):
    rows = data["samples"]
    require(len(rows) == 140, "Plus 清单数量无效")
    limits = dict(zip(SUITES, (2402, 2518, 2591, 2519)))
    for row in rows:
        i = row["task_id"]
        require(
            type(i) is int
            and 0 <= i < limits[row["suite"]]
            and type(row["classification_id"]) is int
            and row["classification_id"] == i + 1
            and row["original"]
            and row["name"].startswith(row["original"])
            and type(row["difficulty"]) is int
            and 1 <= row["difficulty"] <= 5,
            "Plus 任务索引或分类无效",
        )
    require(
        len({(r["suite"], r["task_id"]) for r in rows}) == len({r["name"] for r in rows}) == 140,
        "Plus 样本重复",
    )
    require(len({r["category"] for r in rows}) == 7, "扰动分类无效")
    for key, n in (("daily56", 2), ("dev140", 5)):
        subset = rows[: 28 * n]
        cells = Counter((r["suite"], r["category"]) for r in subset)
        require(len(cells) == 28 and set(cells.values()) == {n}, "扰动格不均衡")
        tasks = Counter((r["suite"], r["original"]) for r in subset)
        require(
            all(sum(s == suite for s, _ in tasks) == 10 for suite in SUITES)
            and set(tasks.values()) == ({1, 2} if n == 2 else {3, 4}),
            "原任务覆盖无效",
        )
        require(
            Counter(str(r["difficulty"]) for r in subset) == data["difficulty"][key], "难度分布无效"
        )


def load(key):
    filename = spec(key).source_file
    try:
        raw = (DIRECTORY / filename).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(raw).hexdigest() == SHA256[filename], "冻结清单 SHA256 不匹配")
        data = json.loads(raw)
        require(data["version"] == 1, "清单版本无效")
        if filename == ROBOTWIN:
            _robotwin(data)
        else:
            _plus(data)
        return data
    except (OSError, KeyError, TypeError, AttributeError, json.JSONDecodeError) as exc:
        raise BenchmarkError(f"冻结清单不可用：{filename}") from exc


def expand(key):
    data = load(key)
    count = spec(key).count
    if "rounds" in data:
        return tuple(
            dict(row, round=name) for name, rows in data["rounds"].items() for row in rows
        )[:count]
    return tuple(data["samples"][:count])


def digest(key):
    payload = json.dumps([key, expand(key)], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()
