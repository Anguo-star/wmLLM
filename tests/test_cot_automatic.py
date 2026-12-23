"""Exercise the model-free collection and review path without requiring MuJoCo."""

import base64
import io
import json

import pytest
from PIL import Image

from wmllm.api.types import ArmState, CameraFrame, Observation, StepOutcome, TaskSpec
from wmllm.dataset.cot import automatic, pipeline, review
from wmllm.workflow.native import bank, episode


@pytest.fixture
def questions(tmp_path, monkeypatch):
    spec = TaskSpec(
        "dual_bin_sort",
        "双箱分拣",
        "bimanual_code",
        seed=6,
        init_kwargs={"scenario_name": "dual_bin_sort"},
    )
    config = tmp_path / "bank.yaml"
    config.write_text(
        """version: 1
layouts:
  - {scene: bimanual_code/dual_bin_sort, seed: 7}
instructions:
  - {scene: bimanual_code/dual_bin_sort, instruction: 只拿蓝块, task: dual_bin_sort, difficulty: easy}
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        episode, "scenes", lambda _: {"bimanual_code/dual_bin_sort": spec}
    )
    items = bank.catalog(episode.scenes(None), config)["items"]
    return config, items[1]["id"], items[2]["id"]


class Simulator:
    def __init__(self):
        self.seeds = []
        self.closed = False
        self.views = [camera for camera, _ in automatic.CAMERAS]

    def observation(self):
        buf = io.BytesIO()
        Image.new("RGB", (4, 4), (self.seed * 10, self.index * 30, 0)).save(buf, "PNG")
        data = base64.b64encode(buf.getvalue()).decode()
        arm = ArmState((0, 0, self.index * 10), (0, 0, 0, 1), 22)
        return Observation(
            self.index,
            tuple(CameraFrame(k, image_base64=data) for k in self.views),
            {"left": arm, "right": arm},
        )

    def reset(self, task):
        assert task.seed == task.init_kwargs["seed"]
        self.seed = task.seed
        self.seeds.append(task.seed)
        self.index = 0
        return self.observation()

    def privileged_state(self):
        return {
            "time": self.index / 4,
            "world_state": {"objects": [{"name": "box", "pos_cm": [1, 2, 3]}]},
            "reference_steps": [{"left": ["move z +1"], "right": ["wait"]}] * 2,
        }

    def step(self, action):
        assert len(action.steps) == 1 and action.steps[0]["left"][0].value == 10
        if self.seed == 9:
            return StepOutcome(
                self.observation(), 0, success=False, execution_error="IK"
            )
        self.index += 1
        success = self.seed == 11 or self.seed == 7 and self.index == 2
        return StepOutcome(
            self.observation(),
            1,
            terminated=success,
            success=success,
            execution_error="collision" if self.seed == 10 else None,
        )

    def close(self):
        self.closed = True


def test_automatic_keeps_success_failure_and_rejection(
    questions, tmp_path, monkeypatch
):
    config, question, _ = questions
    sim = Simulator()
    monkeypatch.setattr(automatic, "create_env", lambda *a, **kw: sim)
    out = tmp_path / "run"
    pipeline.run(
        {
            "steps": [
                {
                    "id": "source",
                    "op": "automatic",
                    "question": question,
                    "count": 5,
                    "bank_config": str(config),
                },
                {
                    "id": "pack",
                    "op": "prepare",
                    "trajectory": "@source/trajectory.jsonl",
                },
            ]
        },
        out,
    )
    assert sim.closed and sim.seeds == [7, 8, 9, 10, 11]
    summary = json.loads((out / "source/summary.json").read_bytes())
    assert (summary["successes"], summary["failures"]) == (2, 3)
    assert (summary["recorded"], summary["executed"]) == (7, 6)
    episodes = summary["episodes"]
    assert [e["seed"] for e in episodes] == sim.seeds
    assert [e["task_success"] for e in episodes] == [True, False, False, False, True]
    assert [e["executed"] for e in episodes] == [2, 2, 0, 1, 1]
    assert len({e["episode_id"] for e in episodes}) == 5
    expected = review.layout("dual_bin_sort", sim.privileged_state()["world_state"])
    assert {e["layout_id"] for e in episodes} == {expected}
    assert episodes[0]["source_scene_id"] == "dual_bin_sort_s0007"
    path = out / "source" / summary["trajectory"]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0]["after"] == rows[1]["before"]
    assert rows[0]["after"]["actual"]["left"]["position_mm"] == [0, 0, 10]
    assert rows[4]["before"] == rows[4]["after"] and not rows[4]["executed"]
    assert rows[4]["feedback"]["error"] == "IK"
    assert rows[5]["executed"] and rows[5]["feedback"]["error"] == "collision"
    assert all(len(row["before"]["images"]) == 4 for row in rows)
    assert all("decision" not in row and "model" not in row for row in rows)
    prompts = (out / "pack/posthoc.jsonl").read_text()
    assert len(prompts.splitlines()) == 7 and "task_success" not in prompts
    assert not (out / "pack/sft_chat.jsonl").read_bytes()


def test_override_seed_and_missing_camera(questions, tmp_path, monkeypatch):
    config, question, _ = questions
    sim = Simulator()
    monkeypatch.setattr(automatic, "create_env", lambda *a, **kw: sim)
    result = automatic.automatic(question, 2, tmp_path / "custom", config, start_seed=6)
    assert sim.seeds == [6, 7]
    assert [e["source_layout_id"] for e in result["episodes"]] == [
        "bimanual_code/dual_bin_sort",
        "bimanual_code/dual_bin_sort-7",
    ]
    sim.views.pop()
    sim.closed = False
    with pytest.raises(ValueError, match="视角"):
        automatic.automatic(question, 1, tmp_path / "bad", config)
    assert sim.closed and not (tmp_path / "bad/trajectory.jsonl").exists()


def test_invalid_goal_and_range_never_start_a_worker(questions, tmp_path, monkeypatch):
    config, question, other = questions
    monkeypatch.setattr(automatic, "create_env", lambda *a, **kw: pytest.fail("worker"))
    dest = tmp_path / "invalid"
    for key in (other, "missing"):
        with pytest.raises(ValueError, match="题"):
            automatic.automatic(key, 1, dest, config)
    for count, seed in (
        (0, 6),
        (21, 6),
        (True, 6),
        (1, False),
        (1, -1),
        (2, 2**32 - 1),
    ):
        with pytest.raises(ValueError):
            automatic.automatic(question, count, dest, config, seed)
    assert not dest.exists()
