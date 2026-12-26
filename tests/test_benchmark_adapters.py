"""Exercise the public contracts without importing a physics engine."""

import io
import json

import pytest
from PIL import Image

from wmllm.eval.benchmarks.adapters import erqa, inspatio, robotwin
from wmllm.eval.benchmarks.service import BenchmarkService
from wmllm.eval.benchmarks.types import RunRequest, wire


def picture():
    stream = io.BytesIO()
    Image.new("RGB", (2, 2)).save(stream, "PNG")
    return {"bytes": stream.getvalue()}


def test_interleave_and_exact():
    images = [picture()] * 4
    parts = erqa.content("abcdefgh", images, [0, 3, 3, 7], "official")
    assert [p.get("text", "img") for p in parts] == ["img", "abc", "img", "img", "defg", "img", "h"]
    legacy = erqa.content("abcdefgh", images, [0, 3, 3, 7], "lmms_eval_0_7_4")
    assert [p.get("text", "img") for p in legacy] == ["img"] * 4 + ["abcdefgh"]
    assert erqa.exact(" a. ", "A") and not erqa.exact("Answer A", "A")


def test_no_leak(monkeypatch):
    row = {
        "question_id": "Q",
        "question_type": "T",
        "question": "abc",
        "visual_indices": [1],
        "images": [picture()],
        "answer": "SECRET",
    }

    def rows(ids, *, scoring=False):
        yield dict(row)

    monkeypatch.setattr(erqa, "rows_for", rows)
    monkeypatch.setattr(erqa, "fingerprint", lambda req: "test")
    req = RunRequest("erqa", protocol="official", question_id="Q", model="test")
    shown = wire(erqa.preview(req))
    assert "SECRET" not in json.dumps(shown)
    calls = []

    def complete(model, content, *args, **kwargs):
        calls.append(content)
        return "A"

    monkeypatch.setattr(erqa, "complete", complete)

    class Sink:
        def sample(self, sample):
            assert not sample["correct"]

        def environment(self, **kw):
            pass

    erqa.run(req, ["Q"], Sink())
    assert calls == [shown["content"]] and "SECRET" not in json.dumps(calls)


def test_local_erqa_and_legacy():
    if not erqa.dataset().is_file():
        pytest.skip("local ERQA unavailable")
    service = BenchmarkService()
    groups = service.children("erqa")
    assert groups.total == 8 and sum(n.count for n in groups.nodes) == 400
    page = service.children("erqa", parent="Spatial Reasoning", offset=1, limit=3)
    assert page.total == 84 and len(page.nodes) == 3
    row = next(erqa.rows_for(["ERQA_116"]))
    assert "answer" not in row
    assert [p.get("text", "image") for p in erqa.prompt(row, "official")] == [
        "image",
        row["question"][:79],
        "image",
        "image",
        "image",
        row["question"][79:],
    ]
    for result in service.results("erqa"):
        if result.get("source") == "vqa-2000-local":
            assert len(service.result(result["run_id"])["samples"]) == result["completed"]


def test_public_layouts_and_isaac():
    service = BenchmarkService()
    assert [n.id for n in service.children("inspatio").nodes] == list(inspatio.CASES)
    check = service.check("inspatio", "official-isaac")
    assert check.status == "unavailable" and "6.2" in check.guidance
    assert "UNSUPPORTED_GPU" in {c.code for c in check.checks}
    assert sum(n.count for n in service.children("libero-max").nodes) == 800
    assert service.children("roboquiz", "vqa3").total == 3


def test_all_tasks():
    if not robotwin.root().is_dir():
        pytest.skip("local RoboTwin unavailable")
    service = BenchmarkService()
    page = service.children("robotwin")
    assert page.total == 50
    assert all(node.description for node in page.nodes)
    assert {n.id for n in page.nodes} == set(robotwin.tasks())
    assert service.children("robotwin", search="click_bell").total == 1
    assert all(
        robotwin.yaml_data("task_config/" + cfg)["eval_instruction"] == kind
        for cfg, kind in [("demo_clean", "seen"), ("demo_randomized", "unseen")]
    )


def test_xpolicylab_bridge_preserves_retry_and_denominator(tmp_path):
    from types import SimpleNamespace

    from wmllm.eval.benchmarks.results import RunFiles

    env = SimpleNamespace(test_num=0)

    def main(args):
        assert (
            args["seed"] == 1 and args["expert_check"] and args["task_config"] == "demo_randomized"
        )
        output = evaluator.build_eval_save_dir()
        output.mkdir(parents=True)
        for seed, success in ((200001, False), (200002, True)):
            evaluator.notify_trial_end(None, "click_bell", seed, success)
        env.test_num = 1
        (output / "_result.txt").write_text("1.0")

    evaluator = SimpleNamespace(
        class_decorator=lambda name: env,
        build_eval_save_dir=lambda: None,
        notify_trial_end=lambda *_: None,
        main=main,
    )
    sink = RunFiles(tmp_path)
    req = RunRequest("robotwin", seed=200000, episodes=1, config="demo_randomized")
    robotwin.run_task(evaluator, req, "click_bell", "ws://127.0.0.1:18080", sink)
    assert sink.samples == [{"id": "click_bell-200002", "seed": 200002, "correct": True}]
    assert json.loads((sink.upstream / "click_bell-skipped.json").read_text()) == [200000, 200001]
    assert evaluator.build_eval_save_dir() is None


@pytest.mark.parametrize(
    "name,protocol", [("erqa", "official"), ("cv-bench", "test"), ("mmmu", "validation")]
)
def test_optional_raw_responses(monkeypatch, tmp_path, name, protocol):
    from wmllm.eval.benchmarks import registry, results
    from wmllm.eval.benchmarks.adapters import vqa_common

    adapter = registry.adapter(name)
    module = erqa if name == "erqa" else vqa_common
    sink = results.RunFiles(tmp_path)
    sink.upstream.mkdir()
    results.atomic(tmp_path / "environment.json", {})
    row = {
        "question_id": "q",
        "question_type": "multiple-choice",
        "group": "2D",
        "choices": ["yes", "no"],
        "options": ["yes", "no"],
        "answer": "A",
    }

    def complete(model, prompt, budget, record):
        assert record is None
        return "A"

    monkeypatch.setattr(adapter, "rows_for", lambda *a, **kw: [row.copy()])
    monkeypatch.setattr(adapter, "fingerprint", lambda req: "fixture")
    monkeypatch.setattr(module, "complete", complete)
    monkeypatch.setattr(module, "prompt", lambda *a: "?")
    adapter.run(RunRequest(name, protocol, save_logs=False), ["q"], sink)
    assert not list(sink.upstream.iterdir()) and sink.samples[0]["correct"]


@pytest.mark.parametrize(
    "trajectories,videos", [(True, True), (False, True), (True, False), (False, False)]
)
def test_inspatio_grade_and_front_camera(tmp_path, monkeypatch, trajectories, videos):
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np

    from wmllm.eval.benchmarks import results
    from wmllm.eval.benchmarks.recording import safe_name

    frames = []

    class Writer:
        def __init__(self, path, codec, fps, size):
            self.path = Path(path)
            assert codec == "mp4v" and size == (6, 4)

        def isOpened(self):
            return True

        def write(self, frame):
            frames.append(frame[0, 0].tolist())

        def release(self):
            self.path.write_bytes(b"movie")

    def camera(name):
        assert name == "front"
        return SimpleNamespace(rgb=np.full((4, 6, 3), [1, 2, 3], dtype=np.uint8))

    obs = SimpleNamespace(q_pos={"left": np.zeros(6)}, gripper_pos={"left": 0.5}, get_camera=camera)
    grade = SimpleNamespace(
        success=True, to_dict=lambda: {"success": True, "safety_passed": True, "steps": grade.steps}
    )

    def step(action):
        obs.q_pos["left"][:] = 9
        return obs, True

    backend = SimpleNamespace(
        list_regimes=lambda split: None,
        reset=lambda *a: obs,
        step=step,
        grade=lambda: grade,
        close=lambda: None,
    )
    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(VideoWriter=Writer, VideoWriter_fourcc=lambda *s: "".join(s)),
    )
    monkeypatch.setitem(
        sys.modules,
        "r2s2r.code_policy.contract",
        SimpleNamespace(load_contract=lambda *a: ({"evaluation": {"max_episode_steps": 8}}, None)),
    )
    monkeypatch.setitem(
        sys.modules,
        "r2s2r.code_policy.evaluate",
        SimpleNamespace(load_backend=lambda *a: backend, load_policy=None),
    )
    monkeypatch.setitem(
        sys.modules,
        "r2s2r.policies.code_policy.interfaces",
        SimpleNamespace(Action=SimpleNamespace),
    )
    reply = json.dumps(
        {
            "joint_targets": {"left": [1] * 6, "right": [0] * 6},
            "gripper_targets": {"left": 1, "right": 0},
            "done": False,
        }
    )
    monkeypatch.setattr(inspatio, "complete", lambda *args: reply)
    monkeypatch.setattr(inspatio, "frames", lambda obs: ())
    sink = results.RunFiles(tmp_path)
    sink.upstream.mkdir()
    req = RunRequest(
        "inspatio",
        "public-mujoco",
        policy="model",
        model="test",
        save_trajectories=trajectories,
        save_videos=videos,
    )
    case = inspatio.CASES[0]
    result = inspatio.episode(req, case, sink=sink)
    assert result == {"success": True, "safety_passed": True, "steps": 1}
    assert (sink.upstream / "trajectories").exists() == trajectories
    assert (sink.upstream / "videos").exists() == videos
    assert frames == ([[3, 2, 1]] * 2 if videos else [])
    if trajectories:
        step, final = results.records(sink.upstream / "trajectories" / (safe_name(case) + ".jsonl"))
        assert step["proprio"]["q_pos"]["left"] == [0] * 6
        assert step["terminated"] and step["action"]["joint_targets"]["left"] == [1] * 6
        assert step["raw_reply"] == reply and step["step"] == 1
        assert final["success"] and final["grade"] == result


@pytest.mark.parametrize("opened,empty", [(False, False), (True, True), (True, False)])
def test_video_failure_is_fatal(tmp_path, monkeypatch, opened, empty):
    import sys
    from types import SimpleNamespace

    import numpy as np

    from wmllm.eval.benchmarks import recording, results
    from wmllm.eval.benchmarks.types import BenchmarkError

    def writer(path, *args):
        if empty:
            open(path, "wb").close()
        return SimpleNamespace(
            isOpened=lambda: opened, write=lambda frame: None, release=lambda: None
        )

    monkeypatch.setitem(
        sys.modules, "cv2", SimpleNamespace(VideoWriter=writer, VideoWriter_fourcc=lambda *s: 1)
    )
    sink = results.RunFiles(tmp_path)
    sink.upstream.mkdir()
    with (
        pytest.raises(BenchmarkError, match="mp4v" if not opened else r"\.mp4"),
        recording.EpisodeRecorder(
            RunRequest("libero", save_videos=True), sink, "a/b", "pick"
        ) as rec,
    ):
        rec.video.write(np.zeros((4, 4, 3), dtype=np.uint8))


def test_libero_worker_env_relocates_mount_prefix(tmp_path, monkeypatch):
    import hashlib
    import io
    import os
    from pathlib import Path
    from types import SimpleNamespace

    from wmllm.eval.benchmarks import libero_runtime
    from wmllm.eval.benchmarks.adapters import libero

    shared = tmp_path / "cloud/wm_runtime"
    cfg = shared / "envs/libero-py310/libero-config"
    cfg.mkdir(parents=True)
    (cfg / "config.yaml").write_text(
        json.dumps({"benchmark_root": "/old/dev/prefix/libero"}), encoding="utf8"
    )
    monkeypatch.setenv("WM_RUNTIME", str(shared))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "nonexistent-readonly-nfs-tmpdir"))
    env = {"PYTHONPATH": ""}
    libero.worker_env("libero_spatial", env)
    relocated = Path(env["LIBERO_CONFIG_PATH"])
    assert relocated != cfg
    if os.name == "posix":
        assert str(relocated).startswith("/tmp/")
        assert env["MPLCONFIGDIR"].startswith("/tmp/")
        assert env["NUMBA_CACHE_DIR"].startswith("/tmp/")
    assert Path(env["MPLCONFIGDIR"]).is_dir()
    assert Path(env["NUMBA_CACHE_DIR"]).is_dir()
    data = json.loads((relocated / "config.yaml").read_text(encoding="utf8"))
    assert data["benchmark_root"] == str(shared / "simulators/libero/libero/libero")
    assert data["assets"] == str(shared / "simulators/libero/libero/libero/assets")
    assert data["datasets"] == str(shared / "envs/libero-py310/datasets")
    (cfg / "config.yaml").write_text(json.dumps(data), encoding="utf8")
    env2 = {"PYTHONPATH": ""}
    libero.worker_env("libero_spatial", env2)
    assert Path(env2["LIBERO_CONFIG_PATH"]) == cfg
    assert "LD_LIBRARY_PATH" not in env2
    x11 = shared / "envs/x11-jammy/lib"
    mesa = shared / "envs/fineart-mujoco-py310/native/usr/lib/x86_64-linux-gnu"
    for folder in (x11, mesa):
        folder.mkdir(parents=True)
    for renderer, expected in (("osmesa", [x11, mesa]), ("egl", [x11])):
        worker = {"PYTHONPATH": "", "MUJOCO_GL": renderer}
        libero.worker_env("libero_spatial", worker)
        assert worker["LD_LIBRARY_PATH"].split(":") == list(map(str, expected))

    # Symlinked WM_RUNTIME mount must resolve relative init_files key cleanly in load_state.
    real_lib = shared / "simulators/libero/libero/libero"
    init_file = real_lib / "init_files/libero_spatial/demo.pruned_init"
    init_file.parent.mkdir(parents=True)
    payload = b"trusted-state-bytes"
    init_file.write_bytes(payload)
    states = {"init_files/libero_spatial/demo.pruned_init": hashlib.sha256(payload).hexdigest()}
    (cfg / "states.json").write_text(json.dumps(states), encoding="utf8")
    alias_rt = tmp_path / "symlink_mount/wm_runtime"
    alias_rt.parent.mkdir(parents=True)
    alias_rt.symlink_to(shared, target_is_directory=True)
    monkeypatch.setenv("WM_RUNTIME", str(alias_rt))
    libero_runtime.trusted_states.cache_clear()
    monkeypatch.setitem(
        __import__("sys").modules,
        "torch",
        SimpleNamespace(load=lambda buf, **kw: buf.read()),
    )
    alias_paths = SimpleNamespace(
        lib=alias_rt / "simulators/libero/libero/libero",
        config=alias_rt / "envs/libero-py310/libero-config",
        info={"states": libero_runtime.manifest_hash(states)},
    )
    assert libero_runtime.load_state(alias_paths, alias_paths.lib / "init_files/libero_spatial/demo.pruned_init") == payload


def test_libero_native_parses_fenced_json_and_handles_invalid_reply(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from wmllm.eval.benchmarks import results
    from wmllm.eval.benchmarks.adapters import libero
    from wmllm.eval.benchmarks.types import BenchmarkError

    assert libero._parse_json_object('```json\n{"action": [0,0,0,0,0,0,-1]}\n```') == {
        "action": [0, 0, 0, 0, 0, 0, -1]
    }
    assert libero._parse_json_object('Plan: {"action": [0.1,0,0,0,0,0,1]} done') == {
        "action": [0.1, 0, 0, 0, 0, 0, 1]
    }

    task = SimpleNamespace(name="pick_bowl", problem_folder="libero_spatial", language="pick bowl")
    obs = {
        "agentview_image": np.zeros((4, 4, 3), dtype=np.uint8),
        "robot0_eye_in_hand_image": np.zeros((4, 4, 3), dtype=np.uint8),
        "robot0_eef_pos": np.zeros(3),
        "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
        "robot0_gripper_qpos": np.zeros(2),
    }

    class FakeEnv:
        def set_init_state(self, state):
            return obs

        def step(self, action):
            return obs, 0.0, False, {}

        def check_success(self):
            return False

        def close(self):
            pass

    monkeypatch.setattr(libero, "task_data", lambda proto, key: (task, [b"s0"]))
    monkeypatch.setattr(libero, "create_env", lambda t, seed: FakeEnv())

    # Truncated / non-JSON reply records an episode failure without crashing the worker.
    monkeypatch.setattr(libero, "complete", lambda *a, **kw: '{"action": "unterminated')
    sink = results.RunFiles(tmp_path)
    sink.upstream.mkdir()
    req = RunRequest(
        "libero",
        protocol="libero_spatial",
        model="test-model",
        seed=42,
        budget_profile="openvla-oft",
        save_trajectories=True,
    )
    row = libero.rollout(req, "libero_spatial:0", 0, sink=sink)
    assert row["correct"] is False
    assert row["steps"] == 0
    assert row["finished_reason"] == "invalid_action"
    traj = list((sink.upstream / "trajectories").glob("*.jsonl"))
    assert len(traj) == 1
    final = json.loads(traj[0].read_text(encoding="utf8").splitlines()[-1])
    assert final["type"] == "final" and final["finished_reason"] == "invalid_action"
    assert final["raw_reply"] == '{"action": "unterminated'

    # Model service outage must still fail fast rather than silently scoring 0%.
    def outage(*a, **kw):
        raise BenchmarkError("down", "MODEL_UNAVAILABLE", 503)

    monkeypatch.setattr(libero, "complete", outage)
    with pytest.raises(BenchmarkError) as err:
        libero.rollout(req, "libero_spatial:0", 0, sink=sink)
    assert err.value.code == "MODEL_UNAVAILABLE"
