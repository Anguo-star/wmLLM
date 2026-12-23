"""Exercise both transports and the real calibration wrapper without a GPU or model."""

import json
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from apps.console.benchmark_api import BenchmarkAPI
from wmllm.env.robotwin import worker
from wmllm.eval.benchmarks import comparison, results
from wmllm.eval.benchmarks.adapters import nanoastra, robotwin
from wmllm.eval.benchmarks.cli import dispatch, parser
from wmllm.eval.benchmarks.execution import Job
from wmllm.eval.benchmarks.service import BenchmarkService, validate
from wmllm.eval.benchmarks.types import BenchmarkError, wire

REQUEST = {"benchmark": "robotwin", "protocol": "nanoastra"}
SEEDS = [17, 21, 40, 54, 62, 71, 85, 89, 92, 93, *range(100, 110)]

# A stand-in for the external CLI. Only the calibrated launcher sets this TMPDIR.
EVALUATOR = """
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
video = "--no_video" not in args
if not video:
    args.remove("--no_video")
opts = dict(zip(args[::2], args[1::2]))
assert "aloha-agilex-" in os.environ["TMPDIR"]
assert opts["--model"] == "second"
assert opts["--api_base"] == "http://localhost:1234/v1"
task = opts["--task"]
root = Path(os.environ["NANOASTRA_ROOT"])
seeds = json.loads((root / "nanoastra/robotwin/seeds" / (task + ".json")).read_text())["seeds"]
start = int(opts.get("--start_episode",0))
for i in range(start,start + int(opts["--episodes"])):
    path = Path(opts["--output"]) / f"episode_{i:03d}"
    path.mkdir(parents=True)
    record = dict(task=task, mode=opts["--mode"], episode=i, seed=seeds[i], success=i == 0)
    (path / "result.json").write_text(json.dumps(record))
    (path.parent / "results.json").write_text(json.dumps([record]))
    for name in ("trace.json", "system_prompt.txt", "turn000_cam.jpg", "turn000_cam.png"):
        (path / name).write_text("detail")
    if video:
        (path / "video.mp4").write_bytes(b"movie")
"""


@pytest.fixture
def service(monkeypatch, tmp_path):
    repo = tmp_path / "nanoAstra"
    monkeypatch.setenv("NANOASTRA_ROOT", str(repo))
    monkeypatch.setenv("WM_RUNTIME", str(tmp_path / "runtime"))
    monkeypatch.setenv("WM_LOCAL_ENV_ROOT", str(tmp_path / "local"))
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path / "eval"))
    monkeypatch.setenv("WM_BENCHMARK_MODELS", "first,local:second")
    monkeypatch.setenv("WM_BENCHMARK_XPOLICY_MODEL", "ws-only")
    monkeypatch.setenv("WM_BENCHMARK_BASE_URL", "http://localhost:1234/v1")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://unused")
    monkeypatch.setattr(robotwin, "devices", lambda: True)
    monkeypatch.setattr(robotwin, "interpreter", lambda: Path(sys.executable))

    def write(path, text=""):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    write(repo / "scripts/eval_robotwin.py", EVALUATOR)
    write(repo / "nanoastra/robotwin/env.py")
    write(tmp_path / "local/robotwin-py310/robotwin-env/run.sh")
    write(robotwin.root() / "env_cfg/task_config/demo_randomized.yml")
    for name in ("objects", "embodiments", "background_texture"):
        (robotwin.root() / "assets" / name).mkdir(parents=True)
    for name in ["click_bell"] + [f"task_{i}" for i in range(49)]:
        file = name + ".json"
        write(
            repo / "nanoastra/robotwin/seeds" / file,
            json.dumps({"seeds": SEEDS, "infos": [{}] * len(SEEDS)}),
        )
        write(
            robotwin.root() / "description/task_instruction" / file, '{"full_description":"click"}'
        )
    return BenchmarkService()


@pytest.mark.parametrize("config,episodes", [("paused", 10), ("blocking", 5), ("streaming", 5)])
def test_shared_plan(service, config, episodes):
    api = BenchmarkAPI(service)
    info = wire(api.get("/benchmark/info", {"id": ["robotwin"]}))
    official, nano = info["protocols"]
    assert official["models"] == ["ws-only"]
    assert nano["models"] == ["first", "local:second"]
    assert nano["episode_defaults"][config] == episodes
    assert [f["key"] for f in nano["numbers"]] == ["episodes"]
    page = service.children(**REQUEST)
    assert page.total == 50 and all(n.description == "click" for n in page.nodes)
    data = dict(REQUEST, config=config, all=True, model="local:second", purpose="official")
    response, status = api.post("/benchmark/plan", data)
    plan = response["plan"]
    assert status == 200 and plan.expected == 50 * episodes
    assert not plan.eligible_for_official_score and plan.request.seed is None
    assert "--seed" not in response["command"]
    args = vars(parser().parse_args(shlex.split(response["command"])[4:] + ["--dry-run"]))
    args.pop("json")
    assert dispatch(service, args.pop("operation"), args) == plan
    assert service.plan({**REQUEST, "episodes": 1, "config": config}).expected == 1
    with pytest.raises(BenchmarkError):
        validate({"benchmark": "robotwin", "model": "local:second"})


@pytest.mark.parametrize(
    "invalid",
    [
        {"config": "demo_randomized"},
        {"seed": 100000},
        {"execution_mode": "rua-clean"},
        {"episodes": 0},
        {"episodes": 21},
        {"episodes": True},
        {"task": "unknown"},
        {"model": "ws-only"},
        {"model": "mock"},
        {"policy": "empty"},
    ],
)
def test_invalid_requests(service, invalid):
    with pytest.raises(BenchmarkError):
        service.plan({**REQUEST, **invalid})


def test_twenty_episodes_use_all_seeds(service, tmp_path):
    plan = service.plan(dict(REQUEST, all=True, episodes=20))
    assert plan.expected == 1000 and plan.request.manifest is None
    files = nanoastra.seed_files()
    batches = nanoastra.batches(plan.request, plan.selection, files, tmp_path, None)
    assert [expected for _, _, expected, _ in batches] == [SEEDS] * 50
    for seeds, count in ((SEEDS[:-1], 20), (SEEDS, 19), (SEEDS[:-1] + [SEEDS[0]], 20)):
        files["click_bell"].write_text(json.dumps({"seeds": seeds, "infos": [{}] * count}))
        with pytest.raises(BenchmarkError, match="种子"):
            nanoastra.seeds(files["click_bell"])


def test_checks_and_fingerprint(service):
    check = service.check(**REQUEST)
    assert check.installation == "installed" and "run" in check.capabilities
    assert not any(item.name == "XPolicyLab" for item in check.checks)
    before = service.plan(REQUEST).fingerprint
    path = nanoastra.seed_files()["click_bell"]
    path.write_text(json.dumps({"seeds": SEEDS[::-1], "infos": [{}] * len(SEEDS)}))
    assert service.plan(REQUEST).fingerprint != before
    path.write_text("{}")
    assert service.check(**REQUEST, refresh=True).status == "unavailable"
    path.unlink()
    assert service.check(**REQUEST, refresh=True).status == "unavailable"


def test_preview_one_fixed_seed(monkeypatch, service):
    class Camera:
        def __init__(self, root):
            assert root == robotwin.root()

        def reset(self, task):
            assert task.seed == SEEDS[0] and task.init_kwargs["task_config"] == "demo_randomized"
            frame = SimpleNamespace(camera="head", mime_type="image/jpeg", image_base64="YQ==")
            return SimpleNamespace(frames=[frame] * 3)

        def close(self):
            pass

    monkeypatch.setattr(worker, "RoboTwinWorkerBackend", Camera)
    monkeypatch.setattr(Job, "worker", lambda self: wire(robotwin.preview(self.req)))
    preview = service.preview({**REQUEST, "task": "click_bell", "config": "blocking"})
    assert preview.protocol == "nanoastra" and len(preview.content) == 3


def test_calibrated_worker_and_separate_scores(service):
    summary = service.run(dict(REQUEST, config="streaming", episodes=2, model="local:second"))
    assert summary["score"] == 0.5 and summary["config"] == "streaming"
    assert service.results("robotwin", protocol="official") == []
    assert service.results(**REQUEST) == [summary]
    run = service.result(summary["run_id"])
    assert run["samples"] == [
        {"id": "click_bell-17", "source_group": "click_bell", "seed": 17, "correct": True},
        {"id": "click_bell-21", "source_group": "click_bell", "seed": 21, "correct": False},
    ]
    assert run["environment"]["version"] == summary["version"]
    assert summary["fingerprint"].endswith(run["environment"]["seed_fingerprint"])
    for other in ({"protocol": "official"}, {"config": "blocking"}):
        with pytest.raises(BenchmarkError, match="协议"):
            comparison.paired([run, {**run, "summary": {**summary, **other}}])


@pytest.mark.parametrize(
    "error",
    [
        {"mode": "blocking"},
        {"seed": 18},
        {"episode": 1},
        {"episode": False},
        {"seed": 17.0},
        {"task": "other"},
        {"success": "false"},
    ],
)
def test_mismatched_result_is_not_scored(tmp_path, error):
    path = tmp_path / "episode_000"
    path.mkdir()
    record = {"task": "click_bell", "mode": "paused", "episode": 0, "seed": 17, "success": False}
    results.atomic(path / "result.json", {**record, **error})
    with pytest.raises(BenchmarkError):
        list(nanoastra.samples(tmp_path, "click_bell", "paused", [17]))


def test_missing_calibrated_episode_fails_without_a_score(service):
    # nanoAstra can catch an exception and exit zero without writing all results.
    (nanoastra.root() / "scripts/eval_robotwin.py").write_text("pass")
    with pytest.raises(BenchmarkError) as exc:
        service.run(dict(REQUEST, episodes=1))
    assert exc.value.code == "EVALUATOR_FAILED" and "localhost" not in str(exc.value)
    (summary,) = service.results(**REQUEST)
    assert summary["status"] == "failed" and summary["score"] is None
    assert summary["completed"] == 0 and not summary["eligible_for_official_score"]


def test_manifest_wrapper_with_nonzero_start(service, monkeypatch, tmp_path):
    rows = [
        {"task": "click_bell", "round": name, "episode": i, "seed": SEEDS[i]}
        for name, i in (("s1", 7), ("s2", 3))
    ]
    monkeypatch.setattr(nanoastra, "manifest_rows", lambda key, files: rows)
    req = validate(
        {**REQUEST, "model": "local:second", "manifest": "sampled100", "config": "paused"}
    )
    sink = results.RunFiles(tmp_path / "wrapper")
    sink.upstream.mkdir(parents=True)
    results.atomic(sink.path / "environment.json", {})
    nanoastra.run(req, nanoastra.selection_ids(rows), sink, robotwin.root())
    assert [(r["round"], r["episode"], r["seed"]) for r in sink.samples] == [
        ("s1", 7, SEEDS[7]),
        ("s2", 3, SEEDS[3]),
    ]
    assert len(list(sink.upstream.glob("sampled100/*/click_bell/episode_*/result.json"))) == 2


def test_api_base_fallback(monkeypatch):
    monkeypatch.delenv("WM_BENCHMARK_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:1234/v1")
    assert nanoastra.api_base() == "http://localhost:1234/v1"
    monkeypatch.delenv("OPENAI_BASE_URL")
    assert nanoastra.api_base() == "http://127.0.0.1:8000/v1"


def test_finished_reason_distinguishes_model_outage(tmp_path):
    path = tmp_path / "episode_000/result.json"
    path.parent.mkdir()
    row = {"task": "bell", "episode": 0, "seed": 17, "mode": "paused", "success": False}
    for reason in ("format_error", "action_error", "timeout"):
        path.write_text(json.dumps(dict(row, finished_reason=reason)))
        (sample,) = nanoastra.samples(tmp_path, "bell", "paused", [17])
        assert sample["finished_reason"] == reason and sample["correct"] is False
    path.write_text(json.dumps(dict(row, finished_reason="model_error")))
    with pytest.raises(BenchmarkError) as exc:
        list(nanoastra.samples(tmp_path, "bell", "paused", [17]))
    assert (exc.value.code, exc.value.status) == ("MODEL_UNAVAILABLE", 503)


@pytest.mark.parametrize("video", [True, False])
@pytest.mark.parametrize("trajectory", [True, False])
def test_episode_artifacts(service, video, trajectory):
    from wmllm.eval.benchmarks.types import ExecutionOptions

    summary = service.run(
        dict(
            REQUEST,
            model="local:second",
            episodes=1,
            save_videos=video,
            save_trajectories=trajectory,
            save_logs=False,
        ),
        execution=ExecutionOptions(run_key="record", poll_interval=0.01),
    )
    path = results.lookup(summary["run_id"]).upstream
    assert not (path / "worker.log").exists()
    for root in [
        path,
        results.root() / ".distributed" / summary["run_id"] / "shards/unit_000000/upstream",
    ]:
        folder = root / "click_bell/run_000"
        episode = folder / "episode_000"
        assert (episode / "result.json").is_file() and (folder / "results.json").is_file()
        assert (episode / "video.mp4").exists() == video
        for name in ("trace.json", "system_prompt.txt", "turn000_cam.jpg", "turn000_cam.png"):
            assert (episode / name).is_file() == trajectory


@pytest.mark.parametrize("replacement", ["pass", '(path / "video.mp4").touch()'])
def test_missing_or_empty_video_fails(service, replacement):
    script = nanoastra.root() / "scripts/eval_robotwin.py"
    script.write_text(EVALUATOR.replace('(path / "video.mp4").write_bytes(b"movie")', replacement))
    with pytest.raises(BenchmarkError, match="video.mp4"):
        service.run(dict(REQUEST, model="local:second", episodes=1, save_videos=True))
