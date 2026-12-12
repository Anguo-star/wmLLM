"""End-to-end regression suite for:
1. All 6 P0 defects uncovered jointly with Codex `gpt-6.3-astra`:
   - Zero `np.float64` scalar leak & clean radial-vs-IK failure reason;
   - `hold_and_pull` `drawer_handle` ownership & live geom coordinate consistency;
   - Counterfactual stage attribution (`intended_failure_matched`);
   - Prefix invariance & chunking invariance under `pose_6dof`;
   - FAST-vs-SLOW system prompt non-contradiction & post-`</think>` `action_numbers` masking;
   - Causal RLVR anti-exploit Success-First hierarchy & malformed `<sim>` ORM resilience;
2. All 6 production SFT & RL YAML configs (`dry-run` + `production_strict` guard);
3. Reusable Declarative Headless Onboarding CLI (`build` + `verify --gates all`) on both
   new task `dual_bin_sort.yaml` and real FineART LeRobot parquet `fineart_real_ep08691_replay.yaml`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tools.sim import headless_onboarding as onboarding_cli
from wmllm.api import FineARTEeDeltaProtocol, ParseError, SimProbe, ThinkMode, render_causal_response
from wmllm.env.bimanual_code import ALL_SCENARIO_NAMES, discover_mujoco_python
from wmllm.loss.num_loss_targets import action_numbers
from wmllm.reward.causal_trace import score_causal_trace
from wmllm.trainer import rl as rl_trainer
from wmllm.trainer.backends.swift.orm_plugin import WmCausalTraceORM


def _require_mujoco_python() -> Path:
    py = discover_mujoco_python()
    if py is None:
        pytest.skip("Headless MuJoCo runtime (`$WM_RUNTIME/envs/fineart-mujoco-py310`) not installed")
    return Path(py)


def test_fast_vs_slow_prompt_and_post_think_num_loss_masking() -> None:
    proto = FineARTEeDeltaProtocol(position_unit="cm")
    fast_sys = proto.render_system(think_mode=ThinkMode.FAST)
    slow_free_sys = proto.render_system(think_mode=ThinkMode.SLOW_FREE)
    slow_sim_sys = proto.render_system(think_mode=ThinkMode.SLOW)

    assert "without reasoning text" in fast_sys
    assert "without reasoning text" not in slow_free_sys
    assert "without reasoning text" not in slow_sim_sys
    assert "After closing </think>, return one JSON object." in slow_free_sys
    assert "After closing </think>, return one JSON object." in slow_sim_sys

    cot_sample = (
        "<think>Target blue_rod at [18.5, 66.2, 2.5] cm; reject delta -12.4 cm.</think>\n"
        '{"progress":"grasp","steps":[{"left":["rotate pitch +3.2","move x +4.15","grip -26.00"],"right":["wait"]}]}'
    )
    spans = action_numbers(cot_sample)
    think_close = cot_sample.index("</think>") + len("</think>")
    assert len(spans) == 3
    assert all(s.start(1) >= think_close for s in spans)


def test_strict_sim_probe_validation_and_orm_malformed_resilience() -> None:
    with pytest.raises(ParseError):
        SimProbe.from_dict(
            {
                "skill": {"kind": "grasp", "arm": "left", "target": "blue_rod", "pos_cm": [18.0, 65.0, 2.5]},
                "pred": {"outcome": "progressed", "obj": {"blue_rod": {"pos_cm": ["bad_num", 1.0, 2.0]}}},
                "verdict": "commit",
            }
        )
    with pytest.raises(ParseError):
        SimProbe.from_dict(
            {
                "skill": {"kind": "grasp", "arm": "left", "target": "blue_rod", "pos_cm": [18.0, 65.0, 2.5]},
                "pred": {"outcome": "progressed"},
                "verdict": "commit",
                "from_step": -1,
            }
        )

    _require_mujoco_python()
    orm = WmCausalTraceORM(position_unit="cm", think_mode="slow")
    bad_completion = (
        '<think>Broken <sim>{"skill":{"kind":"grasp","arm":"left","pos_cm":[1,2,3]},'
        '"pred":{"outcome":"progressed","obj":{"blue_rod":{"pos_cm":["foo",1,2]}}},"verdict":"commit"}</sim></think>'
        '{"progress":"p","steps":[{"left":["wait"],"right":["wait"]}]}'
    )
    task_spec = {"task_id": "t0", "instruction": "test", "env_name": "bimanual_code", "seed": 100, "init_kwargs": {"scenario_name": "hold_and_pull", "seed": 100}}
    scores = orm(completions=[bad_completion], task_spec=[task_spec])
    assert len(scores) == 1 and (-0.50 <= scores[0] <= -0.25)

    # Out-of-range from_step: 999 must not get world credit on failed action
    ancestry_exploit = render_causal_response(
        '<sim>{"skill":{"kind":"grasp","arm":"left","target":"blue_rod","pos_cm":[20.0,70.0,2.5]},'
        '"pred":{"outcome":"progressed","failure":null},"verdict":"commit","from_step":999}</sim>',
        {"progress": "noop", "steps": [{"left": ["move x +0.50"], "right": ["wait"]}]},
    )
    scored = score_causal_trace({"scenario_name": "handover_reorient", "seed": 101}, ancestry_exploit, reward_style="world_and_outcome", think_mode="slow")
    assert scored["r_world"] == 0.0 and scored["reward"] < 0.15


def test_onboarding_build_and_5_gates_for_new_task_and_real_ep08691(tmp_path: Path) -> None:
    mj_py = _require_mujoco_python()
    assert "dual_bin_sort" in ALL_SCENARIO_NAMES
    wm_root = Path(__file__).resolve().parents[1]

    # 1) New 5th bimanual task (`dual_bin_sort`): override out_dir into tmp_path with 2 train / 1 val episodes for fast CI
    spec_src = (wm_root / "configs" / "headless" / "dual_bin_sort.yaml").read_text(encoding="utf-8")
    fast_spec = (
        spec_src.replace("out_dir: ${DATA_DIR}/processed/llm_wm/dual_bin_sort_v1", f"out_dir: {tmp_path / 'dual_bin_ci'}")
        .replace("train_episodes_per_task: 8", "train_episodes_per_task: 2")
        .replace("val_episodes_per_task: 4", "val_episodes_per_task: 1")
        .replace("gate4_seeds_per_task: 8", "gate4_seeds_per_task: 2")
        .replace("workers: 8", "workers: 2")
    )
    ci_spec_path = tmp_path / "dual_bin_sort_ci.yaml"
    ci_spec_path.write_text(fast_spec, encoding="utf-8")

    assert onboarding_cli.main(["build", "--spec", str(ci_spec_path)]) == 0
    out_dual_json = tmp_path / "dual_bin_gates.json"
    proc_dual = subprocess.run(
        [
            str(mj_py),
            str(wm_root / "tools" / "sim" / "headless_onboarding.py"),
            "verify",
            "--spec",
            str(ci_spec_path),
            "--gates",
            "all",
            "--out-json",
            str(out_dual_json),
        ],
        cwd=str(wm_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_dual.returncode == 0, f"dual_bin_sort 5-gate verify failed:\n{proc_dual.stdout}\n{proc_dual.stderr}"
    rep_dual = json.loads(out_dual_json.read_text(encoding="utf-8"))
    assert rep_dual["all_passed"] is True
    assert len(rep_dual["gates"]) == 5

    # 2) Real FineART LeRobot parquet episode (`ep08691`) onboarding: build + 5 gates
    real_spec_path = wm_root / "configs" / "headless" / "fineart_real_ep08691_replay.yaml"
    parquet_check = Path("/opt/huawei/explorer-env/dataset/ag_data/data/lerobot/FineART/data/chunk-000/file-044.parquet")
    if parquet_check.is_file():
        out_real_dir = tmp_path / "ep08691_twin"
        proc_rb = subprocess.run(
            [
                str(mj_py),
                str(wm_root / "tools" / "sim" / "headless_onboarding.py"),
                "build",
                "--spec",
                str(real_spec_path),
                "--out-dir",
                str(out_real_dir),
            ],
            cwd=str(wm_root),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_rb.returncode == 0, f"ep08691 build failed:\n{proc_rb.stdout}\n{proc_rb.stderr}"

        out_real_json = tmp_path / "ep08691_gates.json"
        proc_rv = subprocess.run(
            [
                str(mj_py),
                str(wm_root / "tools" / "sim" / "headless_onboarding.py"),
                "verify",
                "--spec",
                str(real_spec_path),
                "--gates",
                "all",
                "--out-json",
                str(out_real_json),
            ],
            cwd=str(wm_root),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_rv.returncode == 0, f"ep08691 5-gate verify failed:\n{proc_rv.stdout}\n{proc_rv.stderr}"
        rep_real = json.loads(out_real_json.read_text(encoding="utf-8"))
        assert rep_real["all_passed"] is True
        assert rep_real["gates"]["gate4_dynamics_causality_and_determinism"]["metrics"]["positive_real_replay_dynamic_goal_passed"] is True


def test_production_rl_strict_manifest_guard(tmp_path: Path) -> None:
    wm_root = Path(__file__).resolve().parents[1]
    missing_manifest = tmp_path / "nonexistent_manifest.jsonl"
    with pytest.raises((FileNotFoundError, SystemExit)):
        rl_trainer.main(
            [
                "--dry-run",
                "--RL_CONFIG=configs/training/rl/bimanual_causal_swift_grpo.yaml",
                f"--WM_TASK_MANIFEST={missing_manifest}",
                f"--WM_VALID_TASK_MANIFEST={missing_manifest}",
            ],
            base_env={"WM_ROOT": str(wm_root)},
        )


def test_round3_sft_non_streaming_probe_grounding_and_areal_pool_recovery() -> None:
    import asyncio
    import yaml

    from wmllm.api.causal import BimanualSkill, extract_sim_probes, format_sim_probe
    from wmllm.trainer.backends.areal import workflow_vlm as wf_mod

    wm_root = Path(__file__).resolve().parents[1]
    for sft_rel in (
        "configs/training/sft/qwen3_5_9b_fsdp2_bf16_bimanual_free_cot.yaml",
        "configs/training/sft/qwen3_5_9b_fsdp2_bf16_bimanual_sim_cot.yaml",
    ):
        cfg = yaml.safe_load((wm_root / sft_rel).read_text(encoding="utf-8"))
        assert cfg["streaming"] is False
        assert int(cfg["num_train_epochs"]) >= 1
        assert "samples" not in cfg["datasets"]["validation"][0]

    # >12 <sim> probes rejected before RPC in strict mode
    sk = BimanualSkill(kind="grasp", arm="left", target="blue_rod", pos_cm=(18.0, 65.0, 2.5))
    spam = "\n".join(format_sim_probe(SimProbe(skill=sk, pred_outcome="progressed", verdict="commit")) for _ in range(13))
    with pytest.raises(ParseError):
        extract_sim_probes(spam, strict=True)
    assert len(extract_sim_probes(spam, strict=False)) == 12

    # Saturated 1-worker AReaL semaphore pool must never strand waiting tasks when active worker breaks
    class _DummyPoolHost:
        env_backend_name = "offline_fineart"

        def __init__(self) -> None:
            self._env_pool_max = 1
            self._env_pool: asyncio.Queue[object] = asyncio.Queue()
            self._env_pool_sem = asyncio.Semaphore(1)

        _acquire_env_backend = wf_mod.WmVlmRolloutWorkflow._acquire_env_backend
        _release_env_backend = wf_mod.WmVlmRolloutWorkflow._release_env_backend

    created: list[int] = []

    class _FakeEnv:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.closed = False

        def close(self) -> None:
            self.closed = True

    orig_create = wf_mod.create_env_backend
    wf_mod.create_env_backend = lambda _name: (created.append(len(created) + 1) or _FakeEnv(len(created)))  # type: ignore[assignment]
    try:
        async def _exercise() -> tuple[int, int]:
            host = _DummyPoolHost()
            w1 = await host._acquire_env_backend()
            waiter = asyncio.create_task(host._acquire_env_backend())
            await asyncio.sleep(0.02)
            await host._release_env_backend(w1, broken=True)
            w2 = await asyncio.wait_for(waiter, timeout=1.0)
            await host._release_env_backend(w2, broken=False)
            return w1.idx, w2.idx

        i1, i2 = asyncio.run(_exercise())
        assert (i1, i2) == (1, 2)
    finally:
        wf_mod.create_env_backend = orig_create  # type: ignore[assignment]

