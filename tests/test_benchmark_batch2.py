"""Directory, mode separation, scoring, simulator semantics and journal recovery."""

import json
import shlex

import pytest

from apps.console.benchmark_api import BenchmarkAPI
from wmllm.eval.benchmarks import comparison, metrics, registry, results
from wmllm.eval.benchmarks.adapters import libero, simpler
from wmllm.eval.benchmarks.cli import parser
from wmllm.eval.benchmarks.service import BenchmarkService, validate
from wmllm.eval.benchmarks.types import BenchmarkError, RunRequest


def test_protocol_matrix():
    assert {spec.id: tuple(p.id for p in spec.protocols) for spec in registry.SPECS} == {
        "robotwin": ("official", "nanoastra"),
        "inspatio": ("public-mujoco", "official-isaac"),
        "track-b": ("next_state", "counterfactual", "language_idm", "postgrasp"),
        "erqa": ("official", "lmms_eval_0_7_4"),
        "libero-max": ("lite", "max"),
        "mail-bench": ("protocol-core", "robocasa-full"),
        "roboquiz": ("vqa3", "t1", "t3"),
        "libero": ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_plus"),
        "simpler": ("visual_matching", "variant_aggregation"),
        "cv-bench": ("test",),
        "mmmu": ("validation",),
    }
    assert [s.group for s in registry.SPECS] == ["core"] * 6 + ["local"] * 2 + ["extension"] * 3
    assert [s.category for s in registry.SPECS[:6]] == [
        "bimanual",
        "single_arm",
        "real2sim",
        "vqa",
        "vqa",
        "vqa",
    ]


@pytest.mark.parametrize(
    "benchmark,options",
    [
        ("erqa", {"execution_mode": "rua-clean"}),
        ("robotwin", {"execution_mode": "rua-sim"}),
        ("inspatio", {"execution_mode": "rua-clean", "policy": "reference"}),
        ("libero", {"tool_profile": "no-simulate"}),
        ("libero", {"budget_profile": "other"}),
        ("simpler", {"config": "demo_clean"}),
        ("libero", {"execution_mode": None}),
        ("cv-bench", {"episodes": 1}),
        ("roboquiz", {"protocol": "vqa3", "task": "foo"}),
    ],
)
def test_modes_fail_closed(benchmark, options):
    with pytest.raises(BenchmarkError):
        validate({"benchmark": benchmark, **options})


def test_budget_and_isolation(monkeypatch, tmp_path):
    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    req = validate(
        RunRequest("libero", seed=0, execution_mode="rua-sim", tool_profile="no-simulate")
    )
    assert req.budget_profile == "openvla-oft" and libero.WARMUP == 10
    assert list(libero.STEPS["openvla-oft"].values()) == [220, 280, 300, 520]
    assert list(libero.STEPS["fastwam-long"].values()) == [400, 400, 400, 700]
    service = BenchmarkService()
    a = service.check("libero")
    b = service.check("libero", execution_mode="rua-clean")
    c = service.check("libero", budget_profile="fastwam-long")
    assert a.execution_mode != b.execution_mode and a.config_fingerprint != c.config_fingerprint
    for target, name in [("libero_plus", "libero-plus"), ("libero_goal", "libero")]:
        env = {"PYTHONPATH": "project"}
        libero.worker_env(target, env)
        assert env["LIBERO_CONFIG_PATH"] == str(tmp_path / f"envs/{name}-py310/libero-config")
        assert str(libero.protocol_interpreter(target)).endswith(name + "-py310/bin/python")
    env = {"LD_LIBRARY_PATH": "robotwin", "VK_ICD_FILENAMES": "robotwin", "WM_ROOT": "project"}
    simpler.worker_env(None, env)
    assert "robotwin" not in str(env)
    assert env["MS2_REAL2SIM_ASSET_DIR"] == str(simpler.root() / "ManiSkill2_real2sim/data")
    native = tmp_path / "native/vulkan"
    (native / "lib").mkdir(parents=True)
    (native / "nvidia").mkdir()
    (native / "nvidia_icd.json").touch()
    env.update(VK_DRIVER_FILES="robotwin", LD_PRELOAD="robotwin")
    simpler.worker_env(None, env)
    assert "robotwin" not in str(env)
    assert env["LD_LIBRARY_PATH"].split(":") == [
        str(native / "lib"),
        str(native / "nvidia"),
        str(native),
    ]
    assert env["VK_ICD_FILENAMES"] == str(native / "nvidia_icd.json")
    assert any(c.name == "Vulkan ICD" and c.ok for c in simpler.quick("visual_matching").checks)


def test_profiles_roundtrip():
    api = BenchmarkAPI()
    if api.service.check("inspatio").installation != "installed":
        pytest.skip("no public MuJoCo")
    data = {"benchmark": "inspatio", "execution_mode": "rua-clean", "purpose": "official"}
    result, _ = api.post("/benchmark/plan", data)
    args = parser().parse_args(shlex.split(result["command"])[4:])
    assert args.execution_mode == "rua-clean" and args.policy == "model"
    assert not result["plan"].eligible_for_official_score


def test_original_and_plus_manifests():
    if not libero.paths("libero_plus").local.exists():
        pytest.skip("requires local sources")
    for name in registry.SUITES:
        assert len(libero.catalog(name)) == 10
    plus = libero.catalog("libero_plus")
    assert len(plus) == 10030
    groups = {(k.split(":")[0], libero.source_task(v)) for k, v in plus.items()}
    assert groups == {(s, t) for s in registry.SUITES for t in libero.catalog(s).values()}
    with pytest.raises(BenchmarkError):
        libero.normalize(RunRequest("libero", "libero_plus", episodes=2))


def test_simpler_final_done_and_subtasks():
    class Env:
        n = 0
        final = False

        def is_final_subtask(self):
            return self.final

        def advance_to_next_subtask(self):
            self.final = True

        def get_language_instruction(self):
            return str(self.n)

        def step(self, action):
            self.n += 1
            return self.n, 999, self.n == 1, False, {"success": True}

    assert simpler.rollout(Env(), 0, lambda o, t: ([0], True)) == (False, 2)
    env = Env()
    env.step = lambda a: (None, 0, True, True, {})
    assert simpler.rollout(env, 0, lambda o, t: ([0], False)) == (True, 1)


def test_installed_is_not_render_ready(tmp_path, monkeypatch):
    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    monkeypatch.setattr(simpler, "devices", lambda: False)
    for file in (
        simpler.interpreter(),
        simpler.manifest("visual_matching"),
        simpler.root() / "ManiSkill2_real2sim/mani_skill2_real2sim",
        simpler.root() / "simpler_env/evaluation/maniskill2_evaluator.py",
    ):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    check = BenchmarkService().check("simpler")
    assert (
        check.installation == "installed"
        and check.render_ready is False
        and "run" not in check.capabilities
    )


def test_cv_weighting_and_mmmu():
    rows = [
        {"source": name, "correct": name == "COCO"} for name in ["ADE20K", "COCO", "COCO", "Omni3D"]
    ]
    metric, score, parts = metrics.aggregate("cv-bench", rows, "vqa")
    assert metric == "cv_bench_weighted" and score == 0.25 and parts["cv_bench_2d"] == 0.5
    assert metrics.score_mmmu("The answer is (B).", "B", "multiple-choice", ["a", "b"])
    assert metrics.score_mmmu("Thus 1,123.456", "1123.46", "open")
    assert metrics.score_mmmu("Florida", "['Tampa','Florida']", "open")
    assert not metrics.score_mmmu("123", "1", "open")


@pytest.mark.parametrize("name,count", [("cv-bench", 2638), ("mmmu", 900)])
def test_vqa_catalog_and_legacy(name, count, monkeypatch, tmp_path):
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    service = BenchmarkService()
    if service.check(name).installation != "installed":
        pytest.skip("requires local parquet")
    assert sum(n.count for n in service.children(name).nodes) == count
    assert service.plan({"benchmark": name, "all": True}).expected == count
    req = {"benchmark": name, "model": "mock"}
    preview = service.preview(req)
    row = next(registry.adapter(name).rows_for([preview.id]))
    assert not ({"answer", "explanation", "bbox", "target_class"} & row.keys())
    assert any(p["type"] == "image_url" for p in preview.content)
    summary = service.run(req)
    assert summary["completed"] == 1 and summary["benchmark"] == name
    for s in service.results(name):
        if s.get("source") == "vqa-2000-local":
            assert service.result(s["run_id"])["verified"] and s["completed"] == count


def test_journal_repair_and_old_records(tmp_path):
    sink = results.RunFiles(tmp_path)
    path = tmp_path / "samples.jsonl"
    path.write_bytes(b'{"id":0}')
    inode = path.stat().st_ino
    for i in range(1, 10030):
        sink.sample({"id": i})
    assert inode == path.stat().st_ino
    with path.open("ab") as stream:
        stream.write(b'{"id":"\xe4')
    assert len(sink.samples) == 10030
    results.RunFiles(tmp_path).sample({"id": 10030})
    assert [row["id"] for row in sink.samples] == list(range(10031))
    with pytest.raises(ValueError):
        sink.sample({"invalid": float("nan")})
    assert len(sink.samples) == 10031


def test_history_and_paired_storage(tmp_path, monkeypatch):
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    service = BenchmarkService()
    ids = ["a" * 32, "b" * 32, "c" * 32]
    for i, key in enumerate(ids):
        directory = results.root() / "libero" / key
        directory.mkdir(parents=True)
        data = {
            "benchmark": "libero",
            "protocol": "libero_10",
            "run_id": key,
            "metric": "success_rate",
            "status": "completed",
            "completed": 4,
            "expected": 4,
            "fingerprint": "fixed",
        }
        if i == 1:
            data.update(execution_mode="rua-clean")
        for file, value in (("summary", data), ("plan", {}), ("environment", {})):
            results.atomic(directory / (file + ".json"), value)
        results.atomic(
            directory / "samples.jsonl",
            [
                {"id": str(n), "source_group": str(n // 2), "correct": n < [0, 4, 2][i]}
                for n in range(4)
            ],
            lines=True,
        )
    assert len(service.results("libero", protocol="libero_10", execution_mode="native")) == 2
    api = BenchmarkAPI(service)
    summary, _ = api.post(
        "/benchmark/compare", dict(zip(("baseline", "treatment", "distilled"), ids))
    )
    assert (
        summary["delta_sr"] == 1
        and summary["retention"] == 0.5
        and summary["groups"] == 2
        and summary["ci95"] == [1, 1]
    )
    assert api.get("/benchmark/comparison", {"id": [summary["comparison_id"]]}) == summary
    assert comparison.retention(0.5, 0.5, 0.75) is None
    runs = [service.result(key) for key in ids]
    runs[0]["summary"]["budget_profile"] = "fastwam-long"
    with pytest.raises(BenchmarkError):
        comparison.paired(runs)
    with pytest.raises(BenchmarkError):
        service.comparison("../../escape")


@pytest.mark.parametrize(
    "mode,profile",
    [
        ("native", "default"),
        ("rua-clean", "default"),
        ("rua-sim", "default"),
        ("rua-sim", "no-simulate"),
    ],
)
@pytest.mark.parametrize("save_trajectories", [True, False])
def test_libero_upstream_judge(monkeypatch, tmp_path, mode, profile, save_trajectories):
    from types import SimpleNamespace

    from wmllm.eval.benchmarks import rua

    sink = results.RunFiles(tmp_path)
    sink.upstream.mkdir()
    results.atomic(tmp_path / "environment.json", {})
    monkeypatch.setattr(libero, "fingerprint", lambda req: "test")
    envs = []

    class Fake:
        def __init__(self, *args):
            envs.append(self)
            self.n = 0

        def step(self, action):
            self.n += 1
            return {}, 1, self.n > 10, {"success": True}

        def get_sim_state(self):
            return [self.n]

        def set_init_state(self, state):
            self.n = state[0]
            return {}

        def check_success(self):
            return self.n > 10

        def close(self):
            self.closed = True

    task = SimpleNamespace(language="pick", problem_folder="libero_goal", name="pick_table_3")
    monkeypatch.setattr(libero, "task_data", lambda *a: (task, [[0]]))
    monkeypatch.setattr(libero, "create_env", Fake)

    def public(obs, *, frame=libero._legacy_frame):
        assert frame is libero._legacy_frame
        return {"images": {}, "proprio": []}

    monkeypatch.setattr(libero, "public", public)
    monkeypatch.setattr(libero, "native", lambda *a: [libero.NOOP])
    simulate = mode == "rua-sim" and profile == "default"
    calls = iter(
        [
            *([{"tool": "simulate", "actions": [libero.NOOP]}] if simulate else []),
            {"submit": True} if mode == "rua-sim" else {"tool": "finish"},
        ]
    )
    monkeypatch.setattr(rua, "complete", lambda *a: json.dumps(next(calls)))
    req = validate(
        RunRequest(
            "libero",
            "libero_goal",
            execution_mode=mode,
            tool_profile=profile,
            episodes=1,
            save_trajectories=save_trajectories,
        )
    )
    libero.run(req, ["libero_goal:0"], sink)
    (sample,) = sink.samples
    init = "privileged_sim_state" if simulate else None
    assert results.read(tmp_path / "environment.json").get("shadow_init") == init
    if mode != "native":
        (audit,) = results.records(sink.upstream / "rua/audit.jsonl")
        assert audit.get("shadow_init") == init
        for kind in ("decisions", "tools"):
            assert (sink.upstream / f"rua/{kind}.jsonl").exists() == save_trajectories
    traces = sink.upstream / "trajectories"
    assert traces.exists() == save_trajectories
    if save_trajectories:
        (path,) = traces.glob("*.jsonl")
        *physical, final = results.records(path)
        assert len(physical) == int(mode == "native")  # no warmup or shadow steps
        assert final == {"type": "final", "success": sample["correct"], "steps": sample["steps"]}
    assert sample["correct"] == (mode == "native")
    assert envs[0].n == (11 if mode == "native" else 10)
    assert len(envs) == (2 if simulate else 1)
    assert all(env.closed for env in envs)


def _blocked_camera(req, key):
    import time

    time.sleep(30)


def test_simpler_blocked_camera_is_reaped(monkeypatch):
    import multiprocessing
    import time

    req = validate(RunRequest("simpler", timeout=10))
    monkeypatch.setattr(simpler, "devices", lambda: True)
    monkeypatch.setattr(simpler, "normalize", lambda req: (req, ("pick_coke_can:0:0",)))
    monkeypatch.setattr(simpler, "_render", _blocked_camera)
    monkeypatch.setattr(simpler, "RENDER_TIMEOUT", 0.3)
    before = set(multiprocessing.active_children())
    start = time.monotonic()
    check = simpler.render_check(req)
    assert time.monotonic() - start < 5
    assert not check.ok and check.code == "RENDER_TIMEOUT" and "Vulkan" in check.detail
    assert not set(multiprocessing.active_children()) - before


def test_libero_physical_steps_and_agentview(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from wmllm.eval.benchmarks import recording

    class Env:
        n = 0

        def set_init_state(self, state):
            return {}

        def step(self, action):
            self.n += 1
            obs = {
                "robot0_eef_pos": [self.n],
                "robot0_eef_quat": [0],
                "robot0_gripper_qpos": [0],
                "agentview_image": np.full((4, 4, 3), self.n, dtype=np.uint8),
            }
            return obs, 0, self.n == 12, {}

        def close(self):
            pass

    sink = results.RunFiles(tmp_path)
    sink.upstream.mkdir()
    task = SimpleNamespace(language="pick", problem_folder="libero_goal", name="pick_table_3")
    monkeypatch.setattr(libero, "task_data", lambda *args: (task, [[0]]))
    monkeypatch.setattr(libero, "create_env", lambda *args: Env())
    def public(obs, *, frame):
        assert frame is libero._legacy_frame
        return {"images": {}, "proprio": libero.proprio(obs)}

    monkeypatch.setattr(libero, "public", public)
    reply = json.dumps({"action": libero.NOOP})
    monkeypatch.setattr(libero, "complete", lambda *args: reply)
    frames = []
    monkeypatch.setattr(
        recording.Video, "write", lambda self, frame: frames.append(int(frame[0, 0, 0]))
    )
    req = validate(RunRequest("libero", "libero_goal", save_videos=True))
    result = libero.rollout(req, "libero_goal:0", 0, sink)
    assert result["correct"] and result["steps"] == 2 and frames == [10, 11, 12]
    name = recording.safe_name(result["id"])
    assert ":" not in name
    *steps, final = results.records(sink.upstream / "trajectories" / (name + ".jsonl"))
    assert [step["proprio"][0] for step in steps] == [10, 11]
    assert [step["terminated"] for step in steps] == [False, True]
    assert all(step["action"] == libero.NOOP and step["raw_reply"] == reply for step in steps)
    assert final == {"type": "final", "steps": 2, "success": True}
