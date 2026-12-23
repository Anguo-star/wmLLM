"""The static directory and quick checks are safe on a machine without simulators."""

import subprocess
import sys

from wmllm.eval.benchmarks import registry
from wmllm.eval.benchmarks.service import BenchmarkService


def test_lazy_directory():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from wmllm.eval.benchmarks.service import BenchmarkService
assert not any('.benchmarks.adapters.' in name for name in sys.modules)
service=BenchmarkService()
assert len(service.collections()["environments"])==13
assert not any('.benchmarks.adapters.' in name for name in sys.modules)
assert len(service.list())==11
for name in ('libero-max','mail-bench','roboquiz'):
    service.children(name)
assert not {'torch','sapien','mujoco','pyarrow','lmms_eval'} & sys.modules.keys()
""",
        ],
        check=True,
    )


def test_quick_does_not_launch_or_download(monkeypatch, tmp_path):
    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    monkeypatch.setenv("WM_BENCHMARK_ERQA_DIR", str(tmp_path))
    monkeypatch.setattr(
        subprocess, "Popen", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("spawn"))
    )
    service = BenchmarkService()
    assert [s["id"] for s in service.list()] == [
        "robotwin",
        "libero",
        "simpler",
        "erqa",
        "cv-bench",
        "mmmu",
        "inspatio",
        "track-b",
        "libero-max",
        "mail-bench",
        "roboquiz",
    ]
    assert service.check("erqa").status == "unavailable"
    assert all(
        p.kind == k
        for p, k in zip(
            registry.spec("roboquiz").protocols, ["vqa", "simulation", "simulation"], strict=True
        )
    )
    assert not list(tmp_path.iterdir())


def test_broken_adapter_does_not_break_others(monkeypatch):
    original = registry.adapter

    def load(name):
        if name == "robotwin":
            raise ImportError("no robot")
        return original(name)

    monkeypatch.setattr(registry, "adapter", load)
    specs = BenchmarkService().list()
    assert specs[0]["availability"][0].checks[0].detail == "no robot"
    assert len(specs) == 11
    assert all(s["availability"][0].checks[0].name != "adapter" for s in specs[1:])
