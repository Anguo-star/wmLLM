"""Pure-CPU unit tests for decoupled `wmllm.eval` (objective metrics) & `wmllm.reward` (RLVR)."""

from __future__ import annotations

import base64
import http.server
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import wmllm.eval as wm_eval
from tools.data.export_fineart_rlvr_manifest import compute_file_sha256
from tools.data.export_fineart_rlvr_manifest import main as export_main
from wmllm.api.protocol import partial_format_score
from wmllm.api.types import CameraFrame, ThinkMode
from wmllm.dataset.fineart_fast import FineARTFastDataset
from wmllm.env.offline_fineart import task_spec_from_fineart_row
from wmllm.eval import (
    FineARTOfflineEvaluator,
    MockPolicyClient,
    OpenAICompatiblePolicyClient,
    OracleFineARTPolicyClient,
    StaticWaitPolicyClient,
    build_openai_messages,
    evaluate_fineart_offline,
    load_task_manifest,
)
from wmllm.reward import (
    FineARTRLRewardScorer,
    score_fineart_group,
    score_fineart_response,
)

# 1x1 valid PNG pixel for zero-dependency image tests
_TINY_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)

_STRUCTURED_FINEART_PROMPT = """Protocol: ee_delta_mm_deg_v3
Robot profile: fineart_trossen_v1
You control the FineART Trossen dual-arm robot: 6 revolute joints and a symmetric gripper per arm.
Frame: {"name":"world","handedness":"right","z_axis":"up","base_positions_mm":{"right":[0,0,0],"left":[0,915,0]}}
Effectors: {"left":{"commands":["rotate","move","grip","wait"],"reference_frame":"left_arm/ee_gripper_link","gripper":{"state_field":"carriage_mm","coordinate":"single_carriage_displacement","range_mm":[0,44],"positive":"opening","mirrored":true}},"right":{"commands":["rotate","move","grip","wait"],"reference_frame":"right_arm/ee_gripper_link","gripper":{"state_field":"carriage_mm","coordinate":"single_carriage_displacement","range_mm":[0,44],"positive":"opening","mirrored":true}}}
Action encoding: {"rotate":{"unit":"deg","quantum":"0.1","decimals":1},"move":{"unit":"mm","quantum":"0.1","decimals":1},"grip":{"unit":"mm","quantum":"0.01","decimals":2}}
State encoding: {"position_mm":{"quantum":"0.01","decimals":2},"quaternion_xyzw":{"quantum":"0.000001","decimals":6}}
Mode FAST: no reasoning text. Return JSON:
{"progress":text_or_null,"steps":[{"left":[commands],"right":[commands]}]}.
move x/y/z: relative world-axis translation in mm.
Signed decimals follow Action encoding.
State is position_mm, quaternion_xyzw and carriage_mm from recorded data/FK."""


def _write_dummy_cameras(directory: Path, prefix: str = "f") -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for idx in range(4):
        p = directory / f"{prefix}_cam{idx}.png"
        p.write_bytes(_TINY_PNG_BYTES)
        paths.append(str(p))
    return paths


def _make_fineart_row(
    images: list[str],
    *,
    task_name: str,
    right_cmds_mm: list[str] | None = None,
    left_cmds_mm: list[str] | None = None,
    steps: list[dict[str, list[str]]] | None = None,
    progress: str | None = "Grasp item",
    carriage_mm: float = 20.0,
) -> dict[str, Any]:
    user_payload = {
        "task": task_name,
        "state": {
            "left": {
                "position_mm": [50.82, 667.57, 193.64],
                "quaternion_xyzw": [-0.186365, 0.079874, -0.624233, 0.754467],
                "carriage_mm": carriage_mm,
            },
            "right": {
                "position_mm": [13.33, 257.06, 156.02],
                "quaternion_xyzw": [0.15869, 0.156609, 0.613526, 0.757547],
                "carriage_mm": carriage_mm,
            },
        },
    }
    assistant_payload = {
        "progress": progress,
        "steps": steps
        or [
            {
                "left": left_cmds_mm or ["wait"],
                "right": right_cmds_mm or ["move x +10.0"],
            }
        ],
    }
    cam_header = "cam_high: <image>\ncam_low: <image>\ncam_left_wrist: <image>\ncam_right_wrist: <image>\n"
    return {
        "images": images,
        "messages": [
            {"role": "user", "content": cam_header + json.dumps(user_payload)},
            {"role": "assistant", "content": json.dumps(assistant_payload)},
        ],
    }


def test_eval_and_reward_have_clean_boundary_and_zero_torch_import() -> None:
    assert not hasattr(wm_eval, "score_fineart_response")
    assert not hasattr(wm_eval, "score_fineart_group")
    code = (
        "import sys, wmllm.eval, wmllm.reward; "
        "heavy = [m for m in ('torch', 'swift', 'areal', 'megatron') if m in sys.modules]; "
        "assert not heavy, f'Unexpected heavy imports: {heavy}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


def test_byte_exact_prompt_parity_between_sft_dataset_and_evaluator(tmp_path: Path) -> None:
    imgs = _write_dummy_cameras(tmp_path / "ep0")
    row = _make_fineart_row(imgs, task_name="Stock candles on shelf", right_cmds_mm=["move x +12.0"])

    sft_ds = FineARTFastDataset([row], robot_prompt=_STRUCTURED_FINEART_PROMPT, position_unit="cm")
    sft_messages = sft_ds[0]["messages"][:2]

    evaluator = FineARTOfflineEvaluator(
        position_unit="cm", robot_prompt=_STRUCTURED_FINEART_PROMPT
    )
    eval_messages, eval_frames = evaluator.build_prompt(row)

    assert eval_messages == sft_messages
    assert [f.path for f in eval_frames] == imgs


def test_objective_kinematics_ade_fde_gripper_timing_and_so3_rotation(tmp_path: Path) -> None:
    imgs = _write_dummy_cameras(tmp_path / "kin")
    evaluator = FineARTOfflineEvaluator(position_unit="cm")

    # 1. Multi-step premature gripper close (`close-before-move` vs `move-then-close`)
    grasp_row = _make_fineart_row(
        imgs,
        task_name="Reach and grasp",
        steps=[
            {"left": ["wait"], "right": ["move z -50.0"]},
            {"left": ["wait"], "right": ["grip -10.0"]},
        ],
        progress=None,
    )
    exact_grasp = evaluator.evaluate_response(
        grasp_row,
        '{"progress":null,"steps":[{"left":["wait"],"right":["move z -5.0"]},{"left":["wait"],"right":["grip -10.0"]}]}',
    )
    premature_grasp = evaluator.evaluate_response(
        grasp_row,
        '{"progress":null,"steps":[{"left":["wait"],"right":["grip -10.0"]},{"left":["wait"],"right":["move z -5.0"]}]}',
    )
    assert exact_grasp["metrics"]["chunk_pos_ade_mm"] == pytest.approx(0.0)
    assert exact_grasp["metrics"]["chunk_grip_ade_mm"] == pytest.approx(0.0)
    # Final FDE matches (0.0), but 1-Step and Chunk ADE expose the timing inversion!
    assert premature_grasp["metrics"]["chunk_grip_fde_mm"] == pytest.approx(0.0)
    assert premature_grasp["metrics"]["first_grip_l1_mm"] == pytest.approx(5.0)
    assert premature_grasp["metrics"]["chunk_grip_ade_mm"] == pytest.approx(2.5)
    assert premature_grasp["metrics"]["chunk_pos_ade_mm"] == pytest.approx(12.5)

    # 2. SO(3) non-commutative 3D rotation across steps (roll +60 -> pitch +60 vs pitch +60 -> roll +60)
    rot_row = _make_fineart_row(
        imgs,
        task_name="Reorient tool",
        steps=[
            {"left": ["wait"], "right": ["rotate roll +60.0"]},
            {"left": ["wait"], "right": ["rotate pitch +60.0"]},
        ],
        progress=None,
    )
    swapped_rot = evaluator.evaluate_response(
        rot_row,
        '{"progress":null,"steps":[{"left":["wait"],"right":["rotate pitch +60.0"]},{"left":["wait"],"right":["rotate roll +60.0"]}]}',
    )
    assert swapped_rot["metrics"]["chunk_rot_so3_fde_deg"] == pytest.approx(28.955, abs=0.05)


def test_hierarchical_rl_reward_in_wmllm_reward_package(tmp_path: Path) -> None:
    imgs = _write_dummy_cameras(tmp_path / "rl")

    # 1. Strict 5-tier non-overlapping hierarchy:
    #    parse_error < unsafe_oob < wrong_intent / all_wait < right_intent_noisy < exact_expert
    row = _make_fineart_row(
        imgs,
        task_name="Pick bottle",
        right_cmds_mm=["move x +20.0", "grip -4.0"],
        progress="Grasp bottle",
        carriage_mm=35.0,
    )
    r_parse = score_fineart_response(row, "INVALID JSON")["reward"]
    r_oob = score_fineart_response(
        row,
        '{"progress":"Grasp bottle","steps":[{"left":["wait"],"right":["move x +2.0","grip +15.0"]}]}',
    )["reward"]
    r_wait = score_fineart_response(
        row, '{"progress":null,"steps":[{"left":["wait"],"right":["wait"]}]}'
    )["reward"]
    r_flip_grip = score_fineart_response(
        row,
        '{"progress":"Grasp bottle","steps":[{"left":["wait"],"right":["move x +2.0","grip +4.0"]}]}',
    )["reward"]
    r_noisy = score_fineart_response(
        row,
        '{"progress":"Grasp bottle","steps":[{"left":["wait"],"right":["move x +1.4","grip -3.0"]}]}',
    )["reward"]
    r_exact = score_fineart_response(
        row,
        '{"progress":"Grasp bottle","steps":[{"left":["wait"],"right":["move x +2.0","grip -4.0"]}]}',
    )["reward"]

    assert r_parse < r_oob < 0.0 <= r_wait <= 0.025
    assert r_flip_grip <= 0.025
    assert 0.50 <= r_noisy < r_exact == pytest.approx(1.0)

    # 1b. Adversarial anti-reward-hacking checks:
    #   - Epsilon twitch (`move x +0.1` cm = 1 mm on a 40 mm pure-translation GT) MUST NOT free-ride
    #     stationary rotation/gripper DoFs!
    pure_trans_row = _make_fineart_row(
        imgs, task_name="Reach", right_cmds_mm=["move x +40.0"], progress=None
    )
    r_twitch = score_fineart_response(
        pure_trans_row, '{"progress":null,"steps":[{"left":["wait"],"right":["move x +0.1"]}]}'
    )["reward"]
    assert r_twitch < 0.10

    #   - Spurious 15-deg wrist twist on a stationary rotation axis is heavily penalized
    r_spurious_rot = score_fineart_response(
        pure_trans_row,
        '{"progress":null,"steps":[{"left":["wait"],"right":["rotate roll +15.0","move x +4.0"]}]}',
    )["reward"]
    assert r_spurious_rot < 0.10

    #   - Smooth deadzone boundary: -0.26 mm GT vs -0.24 mm Pred (0.02 mm diff) has NO cliff
    deadzone_row = _make_fineart_row(
        imgs, task_name="Micro grip", right_cmds_mm=["grip -0.26"], progress=None
    )
    r_boundary = score_fineart_response(
        deadzone_row, '{"progress":null,"steps":[{"left":["wait"],"right":["grip -0.24"]}]}'
    )["reward"]
    assert r_boundary > 0.90

    #   - Non-string / empty responses never crash with AttributeError
    assert score_fineart_response(row, "")["parse_ok"] is False
    assert score_fineart_response(row, None)["parse_ok"] is False  # type: ignore[arg-type]

    #   - Singularity-free 180-deg SO(3) multi-step rotation slerp
    rot180_row = _make_fineart_row(
        imgs,
        task_name="Flip 180",
        steps=[
            {"left": ["wait"], "right": ["rotate yaw +90.0"]},
            {"left": ["wait"], "right": ["rotate yaw +90.0"]},
        ],
        progress=None,
    )
    res180 = FineARTOfflineEvaluator(position_unit="cm").evaluate_response(
        rot180_row,
        '{"progress":null,"steps":[{"left":["wait"],"right":["rotate yaw +90.0"]}]}',
    )
    assert res180["metrics"]["chunk_rot_so3_fde_deg"] == pytest.approx(45.0, abs=0.05)

    # 2. Scale invariance: 10% relative error on 100 mm reach == 10% relative error on 10 mm alignment
    coarse_row = _make_fineart_row(imgs, task_name="Coarse", right_cmds_mm=["move x +100.0"], progress=None)
    fine_row = _make_fineart_row(imgs, task_name="Fine", right_cmds_mm=["move x +10.0"], progress=None)
    r_coarse_90 = score_fineart_response(
        coarse_row, '{"progress":null,"steps":[{"left":["wait"],"right":["move x +9.0"]}]}'
    )["reward"]
    r_fine_90 = score_fineart_response(
        fine_row, '{"progress":null,"steps":[{"left":["wait"],"right":["move x +0.9"]}]}'
    )["reward"]
    assert r_coarse_90 == pytest.approx(r_fine_90, abs=1e-5)

    # 3. GRPO group advantage scoring & cold-start command-level partial format variance
    s_zero_valid = '{"progress":"p","steps":[{"left":["move 0,0,0"],"right":["move 1,2,3"]}]}'
    s_half_valid = '{"progress":"p","steps":[{"left":["wait"],"right":["move 1,2,3"]}]}'
    assert 0.0 < partial_format_score(s_zero_valid) < partial_format_score(s_half_valid) < 0.9

    scorer = FineARTRLRewardScorer(position_unit="cm")
    group = scorer.score_group(
        row,
        [
            '{"progress":"Grasp bottle","steps":[{"left":["wait"],"right":["move x +2.0","grip -4.0"]}]}',
            '{"progress":"Grasp bottle","steps":[{"left":["wait"],"right":["move x +1.4","grip -3.0"]}]}',
            '{"progress":null,"steps":[{"left":["wait"],"right":["wait"]}]}',
            s_half_valid,
        ],
    )
    assert group["informative"] is True
    assert group["rewards"][0] > group["rewards"][1] > group["rewards"][2] > group["rewards"][3]
    assert sum(group["advantages"]) == pytest.approx(0.0, abs=1e-4)
    assert score_fineart_group(row, ["a", "b"])["informative"] is False


def test_build_openai_messages_placeholder_expansion_and_validation(tmp_path: Path) -> None:
    img_paths = _write_dummy_cameras(tmp_path)
    frames = [CameraFrame(camera=f"cam_{i}", path=p) for i, p in enumerate(img_paths)]
    messages = [
        {"role": "system", "content": "System instructions"},
        {"role": "user", "content": "<image>\n<image>\n<image>\n<image>\n\nTASK\nSort blocks"},
    ]
    expanded = build_openai_messages(messages, frames)
    assert expanded[0] == {"role": "system", "content": "System instructions"}
    user_blocks = expanded[1]["content"]
    img_blocks = [b for b in user_blocks if b["type"] == "image_url"]
    txt_blocks = [b for b in user_blocks if b["type"] == "text"]
    assert len(img_blocks) == 4
    assert all(b["image_url"]["url"].startswith("data:image/png;base64,") for b in img_blocks)
    assert len(txt_blocks) == 1
    assert "TASK\nSort blocks" in txt_blocks[0]["text"]

    with pytest.raises(ValueError, match="placeholders"):
        build_openai_messages(messages, frames[:3])

    vqa_msgs = [{"role": "user", "content": "What color is the object?"}]
    vqa_expanded = build_openai_messages(vqa_msgs, frames[:2])
    assert len(vqa_expanded[0]["content"]) == 3
    assert vqa_expanded[0]["content"][-1] == {"type": "text", "text": "What color is the object?"}


def test_openai_client_streaming_retry_and_fallback(tmp_path: Path) -> None:
    img_paths = _write_dummy_cameras(tmp_path)
    frames = [CameraFrame(camera=f"cam_{i}", path=p) for i, p in enumerate(img_paths)]
    received_payloads: list[dict[str, Any]] = []
    call_counter = {"count": 0}

    class _StubHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return None

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            received_payloads.append(payload)
            call_counter["count"] += 1

            if call_counter["count"] == 1:
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":"server warming up"}')
                return

            if self.path.startswith("/strict") and "chat_template_kwargs" in payload:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":"Unrecognized field chat_template_kwargs"}')
                return

            if payload.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [
                    {"choices": [{"delta": {"content": '{"progress":null,'}}]},
                    {"choices": [{"delta": {"content": '"steps":[{"left":["wait"],"right":["wait"]}]}'}}]},
                    {"choices": [], "usage": {"prompt_tokens": 310, "completion_tokens": 18}},
                ]
                for idx, chunk in enumerate(chunks):
                    if idx == 0:
                        time.sleep(0.01)
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                resp = {
                    "choices": [
                        {
                            "message": {
                                "reasoning_content": "target aligned",
                                "content": '{"progress":"align","steps":[{"left":["wait"],"right":["grip -2.0"]}]}',
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 22},
                }
                self.wfile.write(json.dumps(resp).encode("utf-8"))

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = OpenAICompatiblePolicyClient(
            base_url=f"http://127.0.0.1:{port}/v1",
            model_name="test-qwen",
            think_mode=ThinkMode.FAST,
            retry_backoff_s=0.01,
            max_retries=2,
            stream=True,
        )
        msgs = [{"role": "user", "content": "<image>\n<image>\n<image>\n<image>\nGo"}]
        resp = client.generate(msgs, frames)
        assert '"steps":[{"left":["wait"],"right":["wait"]}]' in resp.text
        assert resp.stats.retries == 1
        assert resp.stats.ttft_ms is not None and resp.stats.ttft_ms > 0.0
        assert resp.stats.latency_ms >= resp.stats.ttft_ms
        assert resp.stats.prompt_tokens == 310
        assert resp.stats.completion_tokens == 18
        assert received_payloads[-1]["chat_template_kwargs"] == {"enable_thinking": False}

        strict_client = OpenAICompatiblePolicyClient(
            base_url=f"http://127.0.0.1:{port}/strict/v1",
            model_name="strict-vlm",
            think_mode=ThinkMode.SLOW_SHORT,
            stream=False,
        )
        resp2 = strict_client.generate([{"role": "user", "content": "Go"}], ())
        assert resp2.text.startswith("<think>target aligned</think>\n{")
        assert "chat_template_kwargs" not in received_payloads[-1]
    finally:
        server.shutdown()
        server.server_close()


def test_task_balanced_manifest_export_and_cli_entrypoints(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    groups_dir = data_root / "processed" / "llm_wm" / "fineart_file_groups_7"
    groups_dir.mkdir(parents=True, exist_ok=True)
    (groups_dir / "groups.json").write_text(
        json.dumps({"groups": [{"group": 0}, {"group": 6}]}), encoding="utf-8"
    )

    for grp in (0, 6):
        fast_dir = groups_dir / "runs" / f"group-{grp}" / "fast"
        shard_dir = fast_dir / "chunk-0" / "file-0"
        shard_dir.mkdir(parents=True, exist_ok=True)
        (fast_dir / "system_prompt.txt").write_text(_STRUCTURED_FINEART_PROMPT, encoding="utf-8")
        jsonl_path = shard_dir / "candidates.jsonl"

        rows: list[str] = []
        for i in range(12):
            imgs = _write_dummy_cameras(data_root / f"g{grp}" / f"ep00{i % 2}", prefix=f"a{i}")
            rows.append(
                json.dumps(_make_fineart_row(imgs, task_name="Task A", right_cmds_mm=["move x +10.0"]))
            )
        for i in range(3):
            imgs = _write_dummy_cameras(data_root / f"g{grp}" / f"ep10{i}", prefix=f"b{i}")
            rows.append(
                json.dumps(_make_fineart_row(imgs, task_name="Task B", right_cmds_mm=["grip -5.0"]))
            )
        for i in range(3):
            imgs = _write_dummy_cameras(data_root / f"g{grp}" / f"ep20{i}", prefix=f"c{i}")
            rows.append(
                json.dumps(_make_fineart_row(imgs, task_name="Task C", right_cmds_mm=["rotate yaw +6.0"]))
            )
        jsonl_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        (fast_dir / "index.json").write_text(
            json.dumps(
                {
                    "files": {
                        "f0": {
                            "status": "data_path_verified",
                            "rows": len(rows),
                            "jsonl": "chunk-0/file-0/candidates.jsonl",
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

    out_dir = tmp_path / "exported_eval"
    rc = export_main(
        [
            "--groups-dir",
            str(groups_dir),
            "--out-dir",
            str(out_dir),
            "--train-samples",
            "0",
            "--val-samples",
            "9",
            "--stride",
            "1",
            "--balance-by-task",
        ]
    )
    assert rc == 0
    val_manifest = out_dir / "val.jsonl"
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    val_info = summary["val"]
    assert val_info["exported"] == 9
    assert val_info["group_id"] == 6
    assert val_info["task_counts"] == {"Task A": 3, "Task B": 3, "Task C": 3}
    assert val_info["manifest_sha256"] == compute_file_sha256(val_manifest)

    loaded = load_task_manifest(val_manifest)
    task_a_eps = {t.metadata["episode_id"] for t in loaded if t.instruction == "Task A"}
    assert len(task_a_eps) == 2

    cli_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "wmllm.eval",
            "fineart-offline",
            "--manifest",
            str(val_manifest),
            "--policy",
            "oracle",
            "--concurrency",
            "3",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    cli_json = json.loads(cli_proc.stdout)
    assert cli_json["parse_success_rate"] == 1.0
    assert cli_json["chunk_pos_ade_mm"]["median"] == 0.0
    assert cli_json["pos_ade_reduction_vs_zero_motion"] == pytest.approx(1.0)
    assert "task_success_rate" not in cli_json

    repo_root = Path(__file__).resolve().parents[1]
    dry_proc = subprocess.run(
        [
            "bash",
            str(repo_root / "scripts" / "eval" / "run_eval.sh"),
            "--dry-run",
            "--MODEL_DIR=/tmp/fake_qwen",
            "--SERVER_ARG=--port=30201",
            "--SERVER_ARG=--served-model-name=test-model",
            f"--MANIFEST={val_manifest}",
            f"--OUT_DIR={tmp_path / 'dry_out'}",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "sglang.launch_server" in dry_proc.stdout
    assert not (tmp_path / "dry_out").exists()
    assert "wmllm.eval fineart-offline" in dry_proc.stdout
    assert "WM_SERVER_URL=http://127.0.0.1:30201/v1 WM_SERVER_MODEL=test-model" in dry_proc.stdout


def test_evaluate_fineart_offline_pure_objective_metrics_and_html(tmp_path: Path) -> None:
    imgs0 = _write_dummy_cameras(tmp_path / "imgs" / "ep01", prefix="s0")
    imgs1 = _write_dummy_cameras(tmp_path / "imgs" / "ep02", prefix="s1")
    imgs2 = _write_dummy_cameras(tmp_path / "imgs" / "ep03", prefix="s2")
    imgs3 = _write_dummy_cameras(tmp_path / "imgs" / "ep04", prefix="s3")

    rows = [
        _make_fineart_row(
            imgs0,
            task_name="Pick Bottle",
            right_cmds_mm=["move x +20.0", "move z -10.0", "grip -4.0"],
            progress="Grasp bottle",
            carriage_mm=30.0,
        ),
        _make_fineart_row(
            imgs1,
            task_name="Pick Bottle",
            right_cmds_mm=["move y +15.0", "grip +6.0"],
            progress="Release bottle",
            carriage_mm=20.0,
        ),
        _make_fineart_row(
            imgs2,
            task_name="Sort Battery",
            right_cmds_mm=["rotate yaw -5.0", "move x -10.0"],
            progress="Align battery",
            carriage_mm=40.0,
        ),
        _make_fineart_row(
            imgs3,
            task_name="Sort Battery",
            right_cmds_mm=["move z +25.0"],
            progress="Lift battery",
            carriage_mm=15.0,
        ),
    ]
    tasks = [
        task_spec_from_fineart_row(r, task_id=f"val_{i}", metadata={"episode_id": f"ep0{i+1}"})
        for i, r in enumerate(rows)
    ]

    oracle_summary = evaluate_fineart_offline(
        tasks,
        OracleFineARTPolicyClient(tasks, position_unit="cm"),
        out_dir=None,
        concurrency=4,
    )
    assert "task_success_rate" not in oracle_summary["overall"]
    assert "verifier_progress_mean" not in oracle_summary["overall"]
    assert oracle_summary["overall"]["parse_success_rate"] == 1.0
    assert oracle_summary["overall"]["chunk_pos_ade_mm"]["median"] == pytest.approx(0.0)
    assert oracle_summary["overall"]["pos_ade_reduction_vs_zero_motion"] == pytest.approx(1.0)
    assert oracle_summary["overall"]["grip_action_macro_f1"] == pytest.approx(1.0)
    assert oracle_summary["zero_motion_baseline"]["pos_ade_reduction_vs_zero_motion"] == pytest.approx(0.0)

    def _mixed_fn(messages: Any, frames: Any, turn_idx: int) -> str:
        del frames, turn_idx
        user_txt = messages[-1]["content"]
        if "carriage 30.0 mm" in user_txt:
            return json.dumps(
                {
                    "progress": "Grasp bottle",
                    "steps": [{"left": ["wait"], "right": ["move x +2.0", "move z -1.0", "grip -4.0"]}],
                }
            )
        if "carriage 20.0 mm" in user_txt:
            return "NOT VALID JSON"
        if "carriage 40.0 mm" in user_txt:
            return json.dumps(
                {
                    "progress": "Align battery",
                    "steps": [{"left": ["wait"], "right": ["move x -1.0", "grip +10.0"]}],
                }
            )
        raise RuntimeError("Simulated connection reset")

    mixed_out = tmp_path / "mixed_eval"
    mixed_summary = evaluate_fineart_offline(
        tasks,
        MockPolicyClient(_mixed_fn, model_name="mixed_model"),
        out_dir=mixed_out,
        concurrency=3,
        top_k_badcases=3,
    )
    ov = mixed_summary["overall"]
    assert ov["num_samples"] == 4
    assert ov["num_parsed"] == 2
    assert ov["num_transport_errors"] == 1
    assert ov["parse_success_rate"] == pytest.approx(0.5)
    assert ov["carriage_violation_rate"] == pytest.approx(0.5)
    assert set(mixed_summary["per_task"]) == {"Pick Bottle", "Sort Battery"}

    preds = [
        json.loads(line)
        for line in (mixed_out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [p["sample_index"] for p in preds] == [0, 1, 2, 3]

    html_text = (mixed_out / "badcases.html").read_text(encoding="utf-8")
    assert "FineART Offline Open-Loop Quantitative Action Evaluation" in html_text
    assert "data:image/" in html_text
    assert "http://" not in html_text and "https://" not in html_text
    assert "Carriage Out-of-Bounds" in html_text
    assert "Parse Failed" in html_text

    wait_summary = evaluate_fineart_offline(
        tasks, StaticWaitPolicyClient(), out_dir=None, concurrency=1
    )
    assert wait_summary["overall"]["pos_ade_reduction_vs_zero_motion"] == pytest.approx(0.0)
