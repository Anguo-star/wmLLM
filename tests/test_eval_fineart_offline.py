"""Pure-CPU unit tests for Step 2.1 FineART offline action evaluation suite."""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from tools.data.export_fineart_rlvr_manifest import compute_file_sha256, main as export_main
from wmllm.api.types import CameraFrame, ThinkMode
from wmllm.env.offline_fineart import task_spec_from_fineart_row
from wmllm.eval import (
    MockPolicyClient,
    OpenAICompatiblePolicyClient,
    StaticWaitPolicyClient,
    build_openai_messages,
    evaluate_fineart_offline,
    load_task_manifest,
)

# 1x1 valid PNG pixel for zero-dependency image tests
_TINY_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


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
    right_cmds_mm: list[str],
    left_cmds_mm: list[str] | None = None,
    progress: str | None = "Grasp item",
    carriage_mm: float = 20.0,
) -> dict[str, Any]:
    user_payload = {
        "task": task_name,
        "state": {
            "left": {
                "position_mm": [100.0, 500.0, 250.0],
                "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                "carriage_mm": carriage_mm,
            },
            "right": {
                "position_mm": [200.0, -100.0, 220.0],
                "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                "carriage_mm": carriage_mm,
            },
        },
    }
    assistant_payload = {
        "progress": progress,
        "steps": [
            {
                "left": left_cmds_mm or ["wait"],
                "right": right_cmds_mm,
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


def test_eval_module_has_zero_torch_import() -> None:
    code = (
        "import sys, wmllm.eval; "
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

    # Mismatched `<image>` count must fail loudly
    with pytest.raises(ValueError, match="placeholders"):
        build_openai_messages(messages, frames[:3])

    # Generic VQA mode without `<image>` tags attaches images to last user message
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
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return None

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            received_payloads.append(payload)
            call_counter["count"] += 1

            # 1st attempt: transient 503 to test backoff retry
            if call_counter["count"] == 1:
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":"server warming up"}')
                return

            # Strict mode endpoint test: reject chat_template_kwargs on `/strict/v1/chat/completions`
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
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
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

        # Strict endpoint fallback + SLOW_SHORT non-streaming reasoning wrap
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


def test_task_balanced_manifest_export_and_sha256(tmp_path: Path) -> None:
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
        (fast_dir / "system_prompt.txt").write_text("Robot profile: fineart_trossen_v1", encoding="utf-8")
        jsonl_path = shard_dir / "candidates.jsonl"

        rows: list[str] = []
        # Imbalanced distribution: Task A has 12 rows across 2 episodes, Task B has 3, Task C has 3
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
            "--data-root",
            str(data_root),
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
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert "train" not in summary
    val_info = summary["val"]
    assert val_info["exported"] == 9
    assert val_info["group_id"] == 6
    assert val_info["unique_tasks"] == 3
    assert val_info["task_counts"] == {"Task A": 3, "Task B": 3, "Task C": 3}
    assert val_info["manifest_sha256"] == compute_file_sha256(out_dir / "val.jsonl")

    loaded = load_task_manifest(out_dir / "val.jsonl")
    assert len(loaded) == 9
    assert all(t.metadata["group_id"] == 6 for t in loaded)
    # Task A has 2 episodes ep000 and ep001; balanced export must cover both episodes
    task_a_eps = {t.metadata["episode_id"] for t in loaded if t.instruction == "Task A"}
    assert len(task_a_eps) == 2


def test_evaluate_fineart_offline_oracle_mixed_and_html(tmp_path: Path) -> None:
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

    # 1. Oracle policy (converted from mm -> cm) must achieve 100% success and 0 error
    oracle_cm_responses = [
        json.dumps(
            {
                "progress": "Grasp bottle",
                "steps": [{"left": ["wait"], "right": ["move x +2.0", "move z -1.0", "grip -4.0"]}],
            }
        ),
        json.dumps(
            {
                "progress": "Release bottle",
                "steps": [{"left": ["wait"], "right": ["move y +1.5", "grip +6.0"]}],
            }
        ),
        json.dumps(
            {
                "progress": "Align battery",
                "steps": [{"left": ["wait"], "right": ["rotate yaw -5.0", "move x -1.0"]}],
            }
        ),
        json.dumps(
            {
                "progress": "Lift battery",
                "steps": [{"left": ["wait"], "right": ["move z +2.5"]}],
            }
        ),
    ]
    by_prompt = {
        "Grasp": oracle_cm_responses[0],
        "Release": oracle_cm_responses[1],
        "Align": oracle_cm_responses[2],
        "Lift": oracle_cm_responses[3],
    }

    def _oracle_fn(messages: Any, frames: Any, turn_idx: int) -> str:
        del frames, turn_idx
        user_txt = messages[-1]["content"]
        if "200.0" in user_txt or "20.0" in user_txt:
            # Match by carriage_mm which is unique (30.0, 20.0, 40.0, 15.0)
            pass
        if "carriage 30.0 mm" in user_txt:
            return by_prompt["Grasp"]
        if "carriage 20.0 mm" in user_txt:
            return by_prompt["Release"]
        if "carriage 40.0 mm" in user_txt:
            return by_prompt["Align"]
        return by_prompt["Lift"]

    oracle_out = tmp_path / "oracle_eval"
    oracle_summary = evaluate_fineart_offline(
        tasks,
        MockPolicyClient(_oracle_fn, model_name="oracle_cm"),
        out_dir=oracle_out,
        concurrency=4,
    )
    assert oracle_summary["overall"]["parse_success_rate"] == 1.0
    assert oracle_summary["overall"]["task_success_rate"] == 1.0
    assert oracle_summary["overall"]["verifier_progress_mean"] == pytest.approx(1.0)
    assert oracle_summary["overall"]["blended_pos_err_mm"]["median"] == pytest.approx(0.0)
    assert oracle_summary["overall"]["grip_sign_macro_f1"] == pytest.approx(1.0)
    assert oracle_summary["delta_vs_all_wait"]["verifier_progress_mean_delta"] > 0.15

    # 2. Mixed policy: 1 exact, 1 carriage OOB (40mm + 10mm = 50mm > 44mm), 1 parse fail, 1 transport error
    def _mixed_fn(messages: Any, frames: Any, turn_idx: int) -> str:
        del frames, turn_idx
        user_txt = messages[-1]["content"]
        if "carriage 30.0 mm" in user_txt:
            return oracle_cm_responses[0]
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
    assert ov["out_of_bounds_rate"] == pytest.approx(0.5)
    assert set(mixed_summary["per_task"]) == {"Pick Bottle", "Sort Battery"}

    preds = [
        json.loads(line)
        for line in (mixed_out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [p["sample_index"] for p in preds] == [0, 1, 2, 3]
    assert [p["task_id"] for p in preds] == ["val_0", "val_1", "val_2", "val_3"]

    html_text = (mixed_out / "badcases.html").read_text(encoding="utf-8")
    assert "FineART Offline Quantitative Action Evaluation" in html_text
    assert "data:image/" in html_text
    assert "http://" not in html_text and "https://" not in html_text
    assert "Carriage Out-of-Bounds" in html_text
    assert "Parse Failed" in html_text

    # Sanity check StaticWaitPolicyClient directly
    wait_out = tmp_path / "wait_eval"
    wait_summary = evaluate_fineart_offline(
        tasks, StaticWaitPolicyClient(), out_dir=wait_out, concurrency=1
    )
    assert wait_summary["delta_vs_all_wait"]["verifier_progress_mean_delta"] == pytest.approx(0.0)
    assert hashlib.sha256 is not None
