"""Coverage, sharding and resume checks for online Swift packs."""

import json
from itertools import islice

import pytest

from wmllm.dataset.honey_packs import best_fit, honey_packs


def _ids(pack):
    return [row["id"] for row in pack]


def test_best_fit_preserves_all_rows_and_resumes_after_every_pack():
    sizes = [6, 7, 8, 2, 3, 4, 10, 8, 9, 7, 5, 5, 6, 2, 3, 1, 8]
    rows = [{"id": i, "input_ids": [i] * size} for i, size in enumerate(sizes)]
    reference = list(best_fit(rows, max_length=10))
    assert [_ids(pack) for pack in reference[:3]] == [[2, 3], [1, 4], [0, 5]]
    assert sorted(i for pack in reference for i in _ids(pack)) == list(range(len(rows)))
    assert all(0 < sum(len(r["input_ids"]) for r in pack) <= 10 for pack in reference)
    seen, pending = [], []

    def source():
        for row in rows:
            seen.append(row)
            yield row

    for i, actual in enumerate(best_fit(source(), 10, pending=pending)):
        assert actual == reference[i]
        assert len(pending) <= 3
        saved = [[rows[key] for key in _ids(p)] for p in pending]
        assert list(best_fit(rows[len(seen):], 10, pending=saved)) == reference[i + 1:]
    assert pending == []


@pytest.mark.parametrize("size", [0, 11])
def test_best_fit_does_not_truncate_or_drop_invalid_rows(size):
    with pytest.raises(ValueError, match="Cannot pack"):
        list(best_fit([{"input_ids": [1] * size}], 10))


class _Template:
    def __init__(self, size):
        self.size = size
        self.calls = []

    def encode(self, row, *, return_length):
        from swift.template import MaxLengthError

        assert return_length
        name = row["messages"][-1]["content"]
        self.calls.append(name)
        assert row["images"][0]["bytes"].decode() == name.rsplit("/", 1)[0]
        size = self.size(name)
        if size == "long":
            raise MaxLengthError("too many tokens")
        if size == "bad":
            raise ValueError("corrupt input")
        labels = [-100] * (size or 2)
        if size:
            labels[-1] = 1
        return {"id": name, "input_ids": [1] * len(labels), "labels": labels}


@pytest.fixture
def corpus(tmp_path):
    pytest.importorskip("swift")
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    root = tmp_path / "category" / "subset"
    root.mkdir(parents=True)
    for file in range(6):
        records = []
        for r in range(5):
            name = f"{file}/{r}"
            data = [{"messages": [{"from": "human", "value": "<image>"},
                                  {"from": "gpt", "value": f"{name}/{i}"}]} for i in range(2)]
            data.append({"messages": []})
            records.append({"data": data, "images": [{"bytes": name.encode()}]})
        pq.write_table(pa.Table.from_pylist(records), root / f"train-{file}.parquet", row_group_size=2)
    (root / "validation-0.parquet").write_bytes(b"held out")
    return tmp_path


def test_workers_get_disjoint_dialogues_and_reshuffle_each_pass(corpus):
    def read(rank, seed=42):
        stream = honey_packs(corpus, _Template(lambda _: 16384), seed=seed, rank=rank, world_size=2)
        return [_ids(pack)[0] for pack in islice(stream, 60)]

    a, b = read(0), read(1)
    assert not set(a).intersection(b)
    assert len(set(a[:30] + b[:30])) == 60
    assert a[:30] != a[30:] and sorted(a[:30]) == sorted(a[30:])
    assert a == read(0) and a != read(0, seed=99)
    with pytest.raises(ValueError, match="distinct"):
        next(honey_packs(corpus, None, seed=42, rank=0, world_size=7))


def test_cursor_restores_open_packs_without_reencoding_earlier_samples(corpus):
    def size(name):
        return 8000 + int(name[-1]) * 1200

    cfg = {"root": corpus, "seed": 52, "rank": 1, "world_size": 2}
    state = {}
    stream = honey_packs(**cfg, template=_Template(size), cursor=state)
    prefix = list(islice(stream, 12))
    snapshot = json.loads(json.dumps(state))
    assert snapshot["pending"]
    expected = [_ids(p) for p in islice(stream, 33)]
    assert all("_honey_key" not in r for p in prefix for r in p)
    restored = _Template(size)
    resumed = honey_packs(**cfg, template=restored, cursor=snapshot.copy())
    assert _ids(next(resumed)) == expected[0]
    assert not set(restored.calls).intersection(r["id"] for p in prefix for r in p)
    assert [_ids(p) for p in islice(resumed, 32)] == expected[1:]
    with pytest.raises(ValueError, match="different"):
        next(honey_packs(**dict(cfg, rank=0), template=restored, cursor=snapshot))


def test_honey_rejects_only_expected_invalid_or_overlong_examples(corpus):
    def size(name):
        return ["long", 17000, 0, 1000, 1000][int(name.split("/")[1])]

    cfg = {"root": corpus, "seed": 31, "rank": 0, "world_size": 1}
    state = {}
    stream = honey_packs(**cfg, template=_Template(size), cursor=state)
    first = next(stream)
    before_tail = state.copy()
    tail = next(stream)
    assert len(first) == 16 and len(tail) == 8
    assert len(set(_ids(first + tail))) == 24
    assert all(size(v) == 1000 for v in _ids(first + tail))
    assert _ids(next(honey_packs(**cfg, template=_Template(size), cursor=before_tail))) == _ids(tail)
    snapshot = json.loads(json.dumps(state))
    resumed = honey_packs(**cfg, template=_Template(size), cursor=snapshot)
    assert _ids(next(resumed)) == _ids(next(stream))
    with pytest.raises(ValueError, match="No valid"):
        next(honey_packs(**cfg, template=_Template(lambda _: 0)))
    with pytest.raises(ValueError, match="corrupt"):
        next(honey_packs(**cfg, template=_Template(lambda _: "bad")))
