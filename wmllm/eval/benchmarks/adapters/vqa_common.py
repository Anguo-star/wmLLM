"""Read projected Parquet columns. Only the scorer may read answer labels."""

import ast
import io
import re
from collections import Counter
from dataclasses import replace
from functools import lru_cache

from wmllm.paths import current_paths

from .. import metrics, registry
from ..availability import digest, supported
from ..distributed import vqa_units
from ..models import complete, image_part
from ..types import CatalogNode, CheckItem, Preview, require
from .erqa import interpreter


@lru_cache(maxsize=8)
def _hash(path, mtime, size):
    return digest(path)


def _image(data):
    from PIL import Image

    with Image.open(io.BytesIO(data["bytes"])) as im:
        return image_part(im.convert("RGB"))


def options(row):
    value = row.get("options", row.get("choices", []))
    return ast.literal_eval(value) if isinstance(value, str) else value


def prompt(row):
    if "prompt" in row:
        return [
            _image(row["image"]),
            {"type": "text", "text": row["prompt"] + "\nReturn only the option letter."},
        ]
    text = row["question"]
    if row["question_type"] == "multiple-choice":
        text += "".join(f"\n({chr(65 + i)}) {choice}" for i, choice in enumerate(options(row)))
        text += "\nReturn only the option letter."
    else:
        text += "\nGive a short answer."
    parts = []
    for part in re.split(r"(<image [1-7]>)", text):
        if re.fullmatch(r"<image [1-7]>", part):
            parts.append(_image(row["image_" + part[-2]]))
        elif part:
            parts.append({"type": "text", "text": part})
    return parts


class ParquetAdapter:
    interpreter = staticmethod(interpreter)

    def __init__(self, name, files, columns, inputs):
        self.name, self.files, self.columns, self.inputs = name, files, columns, inputs

    def paths(self):
        root = current_paths().vqa_dir
        return tuple(root / self.name.replace("-", "_") / file for file in self.files)

    def quick(self, protocol):
        items = [
            CheckItem(p.name, p.is_file(), str(p), "" if p.is_file() else "MISSING_DATA")
            for p in self.paths()
        ]
        return supported(self.name, protocol, items, "配置 WM_VQA_DATA_DIR 并安装 PyArrow、Pillow。")

    def fingerprint(self, req):
        return "/".join(_hash(p, p.stat().st_mtime_ns, p.stat().st_size) for p in self.paths())

    def _rows(self, paths, extra=()):
        import pyarrow.parquet as pq

        for path in paths:
            for batch in pq.ParquetFile(path).iter_batches(
                batch_size=32, columns=[*self.columns, *extra]
            ):
                for row in batch.to_pylist():
                    row["question_id"] = str(row[self.columns[0]])
                    row["group"] = (
                        row["type"]
                        if self.name == "cv-bench"
                        else row["id"].split("_", 1)[1].rsplit("_", 1)[0]
                    )
                    yield row

    @lru_cache(maxsize=4)  # noqa: B019 - two registry singletons
    def _metadata(self, paths, timestamps):
        return tuple(self._rows(paths))

    def metadata(self):
        paths = self.paths()
        return self._metadata(paths, tuple(p.stat().st_mtime_ns for p in paths))

    def rows_for(self, ids, *, scoring=False):
        remaining = set(ids)
        extra = (*self.inputs, "answer") if scoring else self.inputs
        for row in self._rows(self.paths(), extra):
            if row["question_id"] in remaining:
                remaining.remove(row["question_id"])
                yield row
                if not remaining:
                    return
        require(not remaining, "缺失题目")

    def nodes(self, protocol, parent):
        if not parent:
            return [
                CatalogNode(k, k, "question_type", v, True)
                for k, v in Counter(r["group"] for r in self.metadata()).items()
            ]
        return self.search_questions("", parent)

    def search_questions(self, query, parent=None):
        return [
            CatalogNode(r["question_id"], r["question_id"], "question_id", description=r["question"])
            for r in self.metadata()
            if (not parent or r["group"] == parent)
            and query.casefold() in (r["question_id"] + " " + r["question"]).casefold()
        ]

    def normalize(self, req):
        ids = tuple(
            r["question_id"]
            for r in self.metadata()
            if (not req.question_type or r["group"] == req.question_type)
            and (not req.question_id or r["question_id"] == req.question_id)
        )
        require(ids and len(set(ids)) == len(ids), "题目不存在或 ID 重复")
        if not (req.all or req.question_id or req.question_type):
            ids = ids[:1]
            req = replace(req, question_id=ids[0])
        return replace(req, model=req.model or "mock"), ids

    def preview(self, req):
        row = next(self.rows_for([req.question_id]))
        return Preview(self.name, req.protocol, req.question_id, tuple(prompt(row)))

    def inspect(self, req, level):
        ids = {r["question_id"] for r in self.metadata()}
        valid = len(ids) == len(self.metadata()) == registry.protocol(self.name, req.protocol).count
        sha = self.fingerprint(req)
        items = [
            CheckItem("SHA256", sha == "/".join(self.files.values()), sha),
            CheckItem("unique IDs", valid, str(len(ids))),
        ]
        if level == "smoke":
            from PIL import Image

            count = 0
            for row in self.rows_for(ids):
                pictures = [v for k, v in row.items() if k.startswith("image") and v]
                for data in pictures:
                    with Image.open(io.BytesIO(data["bytes"])) as image:
                        image.load()
                count += bool(pictures)
            items.append(CheckItem("images", count == len(ids), str(count)))
        return items

    work_units = staticmethod(vqa_units)

    def run(self, req, selection, sink):
        self.run_unit(req, selection, sink, None)

    def run_unit(self, req, selection, sink, unit):
        sink.environment(sha256=self.fingerprint(req), max_tokens=1024, temperature=0)
        indices = unit.indices if unit else range(len(selection))
        ordinals = dict(zip(selection, indices, strict=True))
        for row in self.rows_for(selection, scoring=True):
            name = f"response-{ordinals[row['question_id']]:04d}"
            target = row.pop("answer")
            prediction = complete(
                req.model,
                prompt(row),
                1024,
                record=(lambda reply, key=name: sink.raw(key, reply)) if req.save_logs else None,
            )
            if self.name == "cv-bench":
                correct = metrics.parse_choice(prediction, options(row)) == target.strip("()")
            else:
                correct = metrics.score_mmmu(prediction, target, row["question_type"], options(row))
            sink.sample(
                {
                    "id": row["question_id"],
                    "question_type": row.get("question_type", row["group"]),
                    "source": row.get("source", row["group"]),
                    "prediction": prediction,
                    "correct": correct,
                }
            )
