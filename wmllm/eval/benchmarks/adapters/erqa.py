"""Projected metadata for browsing, separate image inputs and private scoring."""

import io
import os
import runpy
import sys
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from wmllm.paths import current_paths

from ..assets import vqa_hashes
from ..availability import digest, path_check, runtime, supported
from ..distributed import vqa_units
from ..models import complete, image_part
from ..types import CatalogNode, CheckItem, Preview, require

SHA = vqa_hashes("erqa")["test.parquet"]
META = ["question_id", "question_type", "question"]
INPUTS = [*META, "visual_indices", "images"]


def dataset():
    return current_paths().erqa_dir / "test.parquet"


def scorer():
    site = runtime() / "envs/vqa-eval-py312/lib/python3.12/site-packages"
    return site / "lmms_eval/tasks/_task_utils/mcq_extract.py"


def interpreter():
    py = runtime() / "envs/vqa-eval-py312/bin/python"
    return py if py.is_file() else Path(sys.executable)


def environment_checks(env_id):
    path = dataset()
    items = [
        CheckItem(
            "test.parquet", path.is_file(), str(path), "" if path.is_file() else "MISSING_DATA"
        )
    ]
    if interpreter() != Path(sys.executable):
        items.append(path_check("Python", interpreter()))
    return tuple(items)


def quick(protocol="official", shared=None):
    items = list(environment_checks("erqa") if shared is None else shared)
    if protocol != "official":
        items.extend(
            [
                path_check("lmms-eval 0.7.4", scorer().parents[3] / "lmms_eval-0.7.4.dist-info"),
                path_check("MCQ", scorer()),
            ]
        )
    return supported(
        "erqa",
        protocol,
        items,
        "配置 WM_BENCHMARK_ERQA_DIR、PyArrow 和 Pillow。历史协议需 vqa-eval-py312。",
    )


@lru_cache(maxsize=4)
def _metadata(path, mtime):
    import pyarrow.parquet as pq

    return pq.ParquetFile(path).read(columns=META).to_pylist()


def metadata():
    path = dataset()
    return _metadata(path, path.stat().st_mtime_ns)


def nodes(protocol, parent):
    rows = metadata()
    if not parent:
        return [
            CatalogNode(k, k, "question_type", v, True)
            for k, v in Counter(r["question_type"] for r in rows).most_common()
        ]
    return [
        CatalogNode(r["question_id"], r["question_id"], "question_id", description=r["question"])
        for r in rows
        if r["question_type"] == parent
    ]


def search_questions(query):
    return [
        CatalogNode(r["question_id"], r["question_id"], "question_id", description=r["question"])
        for r in metadata()
        if query.casefold() in (r["question_id"] + " " + r["question"]).casefold()
    ]


def normalize(req):
    rows = metadata()
    selected = tuple(
        r["question_id"]
        for r in rows
        if (not req.question_type or req.question_type == r["question_type"])
        and (not req.question_id or req.question_id == r["question_id"])
    )
    require(selected and len(set(selected)) == len(selected), "题目不存在或 ID 重复")
    if not (req.all or req.question_type or req.question_id):
        selected = selected[:1]
        req = replace(req, question_id=selected[0])
    return replace(req, model=req.model or "mock"), selected


@lru_cache(maxsize=4)
def _file_hash(path, mtime, size):
    return digest(path)


def fingerprint(req):
    path = dataset()
    stat = path.stat()
    return _file_hash(path, stat.st_mtime_ns, stat.st_size)


def rows_for(ids, *, scoring=False):
    import pyarrow.parquet as pq

    file = pq.ParquetFile(dataset())
    columns = INPUTS + (["answer"] if scoring else [])
    remaining = set(ids)
    for index in range(file.num_row_groups):
        group = file.read_row_group(index, columns=["question_id"]).column(0)
        if remaining.isdisjoint(group.to_pylist()):
            continue
        for row in file.read_row_group(index, columns=columns).to_pylist():
            if row["question_id"] in remaining:
                remaining.remove(row["question_id"])
                yield row
        if not remaining:
            return
    require(not remaining, "题目清单已改变")


def content(question, images, visual_indices, protocol):
    from PIL import Image

    positions = visual_indices if protocol == "official" and visual_indices else [0] * len(images)
    require(len(positions) == len(images), "图像数与插入位置不一致")
    parts = []
    cursor = 0
    for index, raw in sorted(zip(positions, images), key=lambda pair: pair[0]):
        if cursor < index <= len(question):
            parts.append({"type": "text", "text": question[cursor:index]})
            cursor = index
        with Image.open(io.BytesIO(raw["bytes"])) as image:
            parts.append(image_part(image.convert("RGB")))
    if cursor < len(question):
        parts.append({"type": "text", "text": question[cursor:]})
    return parts


def prompt(row, protocol):
    return content(row["question"], row["images"], row["visual_indices"], protocol)


def exact(prediction, target):
    return prediction.replace(".", "").strip().lower() == target.strip().lower()


@lru_cache(maxsize=1)
def legacy_extractor():
    # This pure module has no dependency on lmms_eval's model registry.
    return runpy.run_path(str(scorer()))["extract_mcq_answer"]


def score(prediction, target, protocol):
    if protocol == "official":
        return exact(prediction, target)
    return legacy_extractor()(prediction, choices=list("ABCD")) == target


def preview(req):
    row = next(rows_for([req.question_id]))
    return Preview("erqa", req.protocol, req.question_id, tuple(prompt(row, req.protocol)))


def inspect(req, level):
    from PIL import Image

    rows = metadata()
    ids = {r["question_id"] for r in rows}
    checksum = fingerprint(req)
    checks = [
        CheckItem("SHA256", checksum == SHA, checksum),
        CheckItem("400 unique IDs", len(rows) == len(ids) == 400, str(len(ids))),
    ]
    if level == "smoke":
        images = 0
        for row in rows_for(ids):
            for data in row["images"]:
                with Image.open(io.BytesIO(data["bytes"])) as image:
                    image.load()
                    images += 1
        ok = score("A", "A", req.protocol) and not score("B", "A", req.protocol)
        checks.extend(
            [
                CheckItem("630 images", images == 630, str(images)),
                CheckItem("scorer", ok, req.protocol),
            ]
        )
    return checks


def work_units(plan):
    return vqa_units(plan)


def run(req, selection, sink):
    run_unit(req, selection, sink, None)


def run_unit(req, selection, sink, unit):
    checksum = fingerprint(req)
    budget = 300 if req.protocol == "official" else 1024
    sink.environment(sha256=checksum, max_tokens=budget, temperature=0)
    indices = unit.indices if unit else range(len(selection))
    ordinals = dict(zip(selection, indices, strict=True))
    for row in rows_for(selection, scoring=True):
        name = f"response-{ordinals[row['question_id']]:04d}"
        target = row.pop("answer")
        prediction = complete(
            req.model,
            prompt(row, req.protocol),
            budget,
            record=(lambda reply, key=name: sink.raw(key, reply)) if req.save_logs else None,
        )
        correct = score(prediction, target, req.protocol)
        sink.sample(
            {
                "id": row["question_id"],
                "question_type": row["question_type"],
                "correct": correct,
                "prediction": prediction,
            }
        )


def eligibility(req, selection, fingerprint):
    if req.protocol != "official":
        return ("该协议或范围未通过完整正式评测验收",)
    if not req.all or len(selection) != 400 or req.model == "mock":
        return ("需真实模型完成全部 400 题",)

    if fingerprint != SHA or os.getenv("WM_ERQA_VERIFIED_SHA256") != SHA:
        return ("须先核验 FlagEval 与原始 ERQA 逐题一致性并登记 WM_ERQA_VERIFIED_SHA256",)
    return ()
