"""Unit tests for wmllm.agent, ActionChunk/WorldState contracts, msgpack_numpy + RFC 6455 WS,
EmbodiedAgent (direct, predict_replan, lookahead), and bidirectional WS policy serving.
"""

from __future__ import annotations

import json
import urllib.request

import numpy as np
import pytest

from wmllm.agent import (
    EmbodiedAgent,
    MockPolicyClient,
    ShadowSimFutureSimulator,
    WebsocketAgentServer,
    WebsocketPolicyBackend,
    WsWorldModelSimulator,
    create_agent,
)
from wmllm.agent.backends.openai_api import build_openai_messages
from wmllm.api import (
    ActionChunk,
    ActionSpace,
    AgentMode,
    ArmState,
    CameraFrame,
    FineARTEeDeltaProtocol,
    Observation,
    TaskSpec,
    WorldState,
)
from wmllm.env.mock import MockEnvBackend, _TINY_PNG_B64
from wmllm.env.rpc import WsServer, msgpack_numpy, ws_connect


def test_arm_state_qpos_preserves_fineart_payload_parity() -> None:
    arm_no_q = ArmState((123.45, -67.8, 250.0), (0.0, 0.0, 0.0, 1.0), 32.5)
    arm_with_q = ArmState(
        (123.45, -67.8, 250.0),
        (0.0, 0.0, 0.0, 1.0),
        32.5,
        qpos=(0.1, -0.2, 0.3, 0.4, -0.5, 0.6),
    )
    assert arm_no_q.to_payload_dict("cm") == arm_with_q.to_payload_dict("cm")
    assert arm_with_q.qpos == (0.1, -0.2, 0.3, 0.4, -0.5, 0.6)


def test_world_state_roundtrip_and_summary() -> None:
    ws = WorldState.from_dict(
        {
            "subtask": "grasp red cube",
            "held_by": {"left": None, "right": "red_cube"},
            "relations": [["red_cube", "above", "blue_bin"]],
            "predicted_outcome": "cube lifted above bin",
            "failure_reason": None,
            "confidence": 0.92,
        }
    )
    assert ws.subtask == "grasp red cube"
    assert ws.held_by == {"left": None, "right": "red_cube"}
    assert ws.relations == (("red_cube", "above", "blue_bin"),)
    summary = ws.to_prompt_summary()
    assert "subtask=grasp red cube" in summary
    assert "right:red_cube" in summary
    assert "red_cube above blue_bin" in summary


def test_msgpack_numpy_roundtrip_and_object_rejection() -> None:
    rgb = np.arange(24 * 32 * 3, dtype=np.uint8).reshape(24, 32, 3)
    non_contig = rgb[:, ::2, :]
    payload = {
        "instruction": "stack the block",
        "rgb": non_contig,
        "qpos": np.array([0.1, -0.2, 0.3], dtype=np.float32),
        "scalar": np.float32(1.25),
    }
    packed = msgpack_numpy.packb(payload)
    unpacked = msgpack_numpy.unpackb(packed)
    assert unpacked["instruction"] == "stack the block"
    assert np.array_equal(unpacked["rgb"], non_contig)
    assert np.allclose(unpacked["qpos"], payload["qpos"])
    assert pytest.approx(float(unpacked["scalar"])) == 1.25

    with pytest.raises(ValueError, match="Unsupported NumPy dtype"):
        msgpack_numpy.packb({"bad": np.array([{"a": 1}], dtype=object)})


def test_rfc6455_ws_large_frames_ping_and_health() -> None:
    def echo_handler(conn) -> None:
        while True:
            try:
                msg = conn.recv()
            except ConnectionError:
                break
            conn.send(msg)

    server = WsServer(echo_handler, host="127.0.0.1", port=0)
    uri = server.start_background()
    try:
        # HTTP /health check on the same port
        with urllib.request.urlopen(f"http://127.0.0.1:{server.port}/health", timeout=5) as resp:
            assert json.loads(resp.read().decode("utf-8")) == {"status": "ok"}

        client = ws_connect(uri)
        try:
            # 1) Small text frame (<126B)
            client.send("hello-ws")
            assert client.recv() == "hello-ws"
            # 2) Ping interleaved before medium binary frame (126..65535B)
            client.ping(b"hb")
            med = os.urandom(4096) if "os" in globals() else np.arange(4096, dtype=np.uint8).tobytes()
            client.send(med)
            assert client.recv() == med
            # 3) Large 64-bit length frame (>65535B, e.g. multi-camera batch)
            big = np.arange(150_000, dtype=np.uint8).tobytes()
            client.send(big)
            assert client.recv() == big
        finally:
            client.close()
    finally:
        server.shutdown()


def test_non_4_camera_observation_renders_matching_placeholders() -> None:
    proto = FineARTEeDeltaProtocol(position_unit="cm")
    three_cam_obs = Observation(
        step_index=0,
        frames=tuple(
            CameraFrame(camera=c, image_base64=_TINY_PNG_B64, mime_type="image/png")
            for c in ("cam_head", "cam_left_wrist", "cam_right_wrist")
        ),
        arms={
            "left": ArmState((0.0, -100.0, 100.0), (0.0, 0.0, 0.0, 1.0), 40.0),
            "right": ArmState((0.0, 0.0, 100.0), (0.0, 0.0, 0.0, 1.0), 40.0),
        },
    )
    task = TaskSpec(task_id="t3", instruction="Pick up the cup")
    user_text = proto.render_user(task, three_cam_obs, turn=1)
    assert user_text.count("<image>") == 3
    assert "cam_head, cam_left_wrist, cam_right_wrist" in user_text
    openai_msgs = build_openai_messages(
        [{"role": "system", "content": proto.render_system()}, {"role": "user", "content": user_text}],
        three_cam_obs.frames,
    )
    img_blocks = [b for b in openai_msgs[1]["content"] if b["type"] == "image_url"]
    assert len(img_blocks) == 3


def test_embodied_agent_direct_closed_loop_and_format_retry() -> None:
    env = MockEnvBackend()
    task = TaskSpec(task_id="pick_place", instruction="Place object into target bin")
    obs = env.reset(task)

    # Malformed initial JSON triggers single-shot format retry before completing pick-and-place
    mock_client = MockPolicyClient(
        [
            "not valid json at all",
            '{"progress":"approach_and_grasp","steps":['
            '{"left":["wait"],"right":["move x +10.0","move z -8.0"]},'
            '{"left":["wait"],"right":["grip -30.0"]}'
            "]}",
            '{"progress":"lift_and_place","steps":['
            '{"left":["wait"],"right":["move z +8.0"]},'
            '{"left":["wait"],"right":["move y +10.0"," move z -8.0".strip()]}'
            "]}".replace('" move z -8.0".strip()', '"move z -8.0"'),
            '{"progress":"release","steps":[{"left":["wait"],"right":["grip +25.0"]}]}',
        ]
    )
    agent = EmbodiedAgent(mock_client, mode=AgentMode.DIRECT, retry_on_parse_error=True)
    chunk1 = agent.act(task, obs)
    assert chunk1.space == ActionSpace.EE_DELTA
    assert chunk1.horizon == 2
    assert chunk1.metadata["format_retried"] is True
    out1 = env.step(chunk1)
    assert env.privileged_state()["grasped"] is True

    chunk2 = agent.act(task, out1.observation, feedback=out1.feedback)
    out2 = env.step(chunk2)
    chunk3 = agent.act(task, out2.observation, feedback=out2.feedback)
    out3 = env.step(chunk3)
    assert out3.success is True


def test_embodied_agent_predict_replan_mode() -> None:
    env = MockEnvBackend()
    task = TaskSpec(task_id="replan_demo", instruction="Grasp the target cube")
    obs = env.reset(task)

    mock_client = MockPolicyClient(
        [
            # Turn 1 world-model DESCRIBE/PREDICT response
            '{"subtask":"approach cube","held_by":{"left":null,"right":null},'
            '"relations":[["cube","on","table"]],"predicted_outcome":"gripper aligned above cube",'
            '"failure_reason":null}',
            # Turn 1 ACT response
            '{"progress":"approach cube","steps":[{"left":["wait"],"right":["move x +10.0"]}]}',
            # Turn 2 world-model DESCRIBE/PREDICT triggered by execution feedback
            '{"subtask":"adjust z height","held_by":{"left":null,"right":null},'
            '"relations":[["gripper","above","cube"]],"predicted_outcome":"descend and close",'
            '"failure_reason":"too high to grasp"}',
            # Turn 2 ACT response
            '{"progress":"descend and grasp","steps":[{"left":["wait"],"right":["move z -8.0","grip -30.0"]}]}',
        ]
    )
    agent = EmbodiedAgent(
        mock_client,
        mode=AgentMode.PREDICT_REPLAN,
        predict_every_n_turns=5,  # Turn 2 would NOT predict unless feedback triggers replanning
        predict_on_feedback=True,
    )

    c1 = agent.act(task, obs)
    assert c1.progress == "approach cube"
    assert agent.world_state.relations == (("cube", "on", "table"),)
    # Verify world-state summary was injected into Turn 1 ACT user prompt
    act_call_1 = mock_client.calls[1]
    assert "[WORLD_STATE]" in act_call_1["messages"][-1]["content"]
    assert "cube on table" in act_call_1["messages"][-1]["content"]

    c2 = agent.act(task, obs, feedback="Grasp missed: end-effector is 80mm above cube.")
    assert c2.progress == "descend and grasp"
    assert len(mock_client.calls) == 4
    act_call_2 = mock_client.calls[3]
    assert "too high to grasp" in act_call_2["messages"][-1]["content"]


def test_websocket_agent_server_openpi_and_xpolicylab_dialects() -> None:
    mock_client = MockPolicyClient(
        [
            '{"progress":"move_right","steps":[{"left":["wait"],"right":["move x +5.0","grip -10.0"]}]}',
            '{"progress":"move_right","steps":[{"left":["wait"],"right":["move x +5.0","grip -10.0"]}]}',
        ]
    )
    served_agent = create_agent("vlm", client=mock_client, mode="direct")
    server = WebsocketAgentServer(served_agent, host="127.0.0.1", port=0)
    uri = server.start_background()

    try:
        # 1) wmLLM / starVLA / OpenPI client dialect
        ws_policy: WebsocketPolicyBackend = create_agent(  # type: ignore[assignment]
            "lawam",
            uri=uri,
            default_space="ee_delta",
        )
        try:
            meta = ws_policy.connect()
            assert meta["server_type"] == "wmllm_websocket"

            env = MockEnvBackend()
            task = TaskSpec(task_id="ws_test", instruction="Reach target")
            obs = env.reset(task)

            ws_policy.reset(task)
            chunk = ws_policy.act(task, obs)
            assert chunk.space == ActionSpace.EE_DELTA
            assert chunk.batch is not None
            assert chunk.progress == "move_right"
            assert chunk.batch.steps[0]["right"][0].value == pytest.approx(50.0)  # +5.0 cm == 50.0 mm
        finally:
            ws_policy.close()

        # 2) XPolicyLab / RoboTwin 2.0 stateful RPC dialect (`prepare_case -> reset -> update_obs -> get_action`)
        raw_conn = ws_connect(uri)
        try:
            _ = msgpack_numpy.unpackb(raw_conn.recv())  # initial metadata frame
            packer = msgpack_numpy.Packer()

            for req in (
                {"func_name": "prepare_case", "obs": {"task_name": "beat_block_hammer", "seed": 42, "instruction": "Pick hammer"}},
                {"func_name": "reset"},
                {
                    "func_name": "update_obs",
                    "obs": {
                        "instruction": "Pick hammer",
                        "vision": {
                            "cam_head": {"color": np.zeros((16, 16, 3), dtype=np.uint8)},
                            "cam_left_wrist": {"color": np.zeros((16, 16, 3), dtype=np.uint8)},
                            "cam_right_wrist": {"color": np.zeros((16, 16, 3), dtype=np.uint8)},
                        },
                        "state": {
                            # SAPIEN / RoboTwin wxyz quaternion (90 deg yaw around Z: qw=cos(45), qz=sin(45)) + [0, 1] gripper
                            "left_ee_pose": np.array([0.0, -0.1, 0.1, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                            "left_ee_joint_state": np.array([0.9], dtype=np.float32),
                            "right_ee_pose": np.array([0.0, 0.0, 0.1, 0.70710678, 0.0, 0.0, 0.70710678], dtype=np.float32),
                            "right_ee_joint_state": np.array([40.0 / 44.0], dtype=np.float32),
                        },
                    },
                },
            ):
                raw_conn.send(packer.pack(req))
                ack = msgpack_numpy.unpackb(raw_conn.recv())
                assert ack["status"] == "ok"

            raw_conn.send(packer.pack({"func_name": "get_action"}))
            actions = msgpack_numpy.unpackb(raw_conn.recv())
            assert isinstance(actions, list) and len(actions) == 1
            step0 = actions[0]
            assert step0["action_type"] == "endpose"
            # Right arm moved +0.05m along x, preserved wxyz quaternion (qw=0.7071, qz=0.7071),
            # and closed gripper by -10mm from 40mm -> 30mm => normalized 30/44
            assert step0["right_ee_pose"][0] == pytest.approx(0.05, abs=1e-5)
            assert step0["right_ee_pose"][3] == pytest.approx(0.70710678, abs=1e-4)
            assert step0["right_ee_pose"][6] == pytest.approx(0.70710678, abs=1e-4)
            assert step0["right_gripper"] == pytest.approx(30.0 / 44.0, abs=1e-4)
        finally:
            raw_conn.close()
    finally:
        server.shutdown()


def test_websocket_policy_backend_with_external_continuous_vla_server() -> None:
    """Verify WebsocketPolicyBackend parses external continuous `(H, D)` float32 arrays (e.g. OpenPI / LaWAM)."""
    expected_actions = np.linspace(-0.5, 0.5, num=8 * 14, dtype=np.float32).reshape(8, 14)

    def external_vla_handler(conn) -> None:
        packer = msgpack_numpy.Packer()
        conn.send(packer.pack({"server_type": "starvla_websocket", "framework_name": "LaWAM"}))
        while True:
            try:
                raw = conn.recv()
            except ConnectionError:
                break
            req = msgpack_numpy.unpackb(raw)
            assert "images" in req and len(req["images"]) == 4
            assert req["instruction"] == "Fold the towel"
            reply = {
                "status": "ok",
                "ok": True,
                "type": "inference_result",
                "request_id": req.get("request_id", "0"),
                "data": {"actions": expected_actions},
            }
            conn.send(packer.pack(reply))

    ext_server = WsServer(external_vla_handler, host="127.0.0.1", port=0)
    uri = ext_server.start_background()
    try:
        client = WebsocketPolicyBackend(uri=uri, default_space=ActionSpace.JOINT_POS)
        try:
            obs = MockEnvBackend().reset(TaskSpec(task_id="towel", instruction="Fold the towel"))
            chunk = client.act(TaskSpec(task_id="towel", instruction="Fold the towel"), obs)
            assert chunk.space == ActionSpace.JOINT_POS
            assert chunk.horizon == 8
            assert np.allclose(np.asarray(chunk.vectors, dtype=np.float32), expected_actions)
        finally:
            client.close()
    finally:
        ext_server.shutdown()


def test_lookahead_mode_vlm_future_simulator_rejects_and_replans() -> None:
    obs = MockEnvBackend().reset(TaskSpec(task_id="lookahead_vlm", instruction="Grasp mug safely"))
    mock_client = MockPolicyClient(
        [
            # 1) First candidate action (moves down too far)
            '{"progress":"descend","steps":[{"left":["wait"],"right":["move z -25.0"]}]}',
            # 2) VlmFutureSimulator rejects candidate 1
            '{"acceptable":false,"score":-0.5,"critique":"Right gripper will collide with table",'
            '"next_state":{"subtask":"collision","failure_reason":"table impact"}}',
            # 3) Replanned safer candidate action after [FUTURE_LOOKAHEAD_REJECTED]
            '{"progress":"safe_descend","steps":[{"left":["wait"],"right":["move z -8.0"]}]}',
            # 4) VlmFutureSimulator approves candidate 2
            '{"acceptable":true,"score":0.9,"critique":"",'
            '"next_state":{"subtask":"aligned_with_mug","predicted_outcome":"ready to close gripper"}}',
        ]
    )
    agent = EmbodiedAgent(mock_client, mode=AgentMode.LOOKAHEAD, max_lookahead_trials=2)
    chunk = agent.act(TaskSpec(task_id="lookahead_vlm", instruction="Grasp mug safely"), obs)
    assert chunk.progress == "safe_descend"
    assert chunk.metadata["lookahead_trials"] == 2
    assert chunk.metadata["future_prediction"]["acceptable"] is True
    assert agent.world_state.subtask == "aligned_with_mug"


def test_lookahead_with_external_visual_wm_and_shadow_sim() -> None:
    """Verify explicit future RGB generation via WsWorldModelSimulator and ShadowSimFutureSimulator."""

    def visual_wm_handler(conn) -> None:
        packer = msgpack_numpy.Packer()
        conn.send(packer.pack({"server_type": "context_world_wm"}))
        while True:
            try:
                raw = conn.recv()
            except ConnectionError:
                break
            req = msgpack_numpy.unpackb(raw)
            assert req["type"] == "rollout"
            assert "candidate_actions" in req
            # Generate an explicit 16x16 RGB future frame
            future_img = np.full((16, 16, 3), 180, dtype=np.uint8)
            conn.send(
                packer.pack(
                    {
                        "status": "ok",
                        "data": {
                            "predicted_images": {"head": future_img},
                            "acceptable": True,
                            "score": 0.88,
                        },
                    }
                )
            )

    wm_server = WsServer(visual_wm_handler, host="127.0.0.1", port=0)
    wm_uri = wm_server.start_background()
    try:
        critic_and_actor = MockPolicyClient(
            [
                # Candidate action
                '{"progress":"reach","steps":[{"left":["wait"],"right":["move x +10.0"]}]}',
                # Visual COMPARE critic inspecting current + generated future frame
                '{"acceptable":true,"score":0.95,"critique":""}',
            ]
        )
        agent = create_agent(
            "vlm",
            client=critic_and_actor,
            mode="lookahead",
            wm_uri=wm_uri,
            wm_use_vlm_critic=True,
        )
        task = TaskSpec(task_id="vis_wm", instruction="Reach cube")
        obs = MockEnvBackend().reset(task)
        chunk = agent.act(task, obs)
        pred_meta = chunk.metadata["future_prediction"]
        assert pred_meta["acceptable"] is True
        assert pred_meta["score"] == pytest.approx(0.95)
        assert len(pred_meta["predicted_frames"]) == 1
        assert pred_meta["predicted_frames"][0]["camera"] == "future_head"
    finally:
        wm_server.shutdown()

    # ShadowSimFutureSimulator: mental trial step with snapshot & restore
    shadow = MockEnvBackend()
    task = TaskSpec(task_id="shadow_sim", instruction="Trial step")
    obs0 = shadow.reset(task)
    sim_lookahead = ShadowSimFutureSimulator(
        shadow,
        snapshot_fn=lambda e: (list(e._right), e._step_index),  # type: ignore[attr-defined]
        restore_fn=lambda e, s: (setattr(e, "_right", list(s[0])), setattr(e, "_step_index", s[1])),
    )
    pred = sim_lookahead.simulate(task, obs0, chunk)
    assert pred.acceptable is True
    assert len(pred.predicted_frames) == 4
    # Confirm shadow simulator state was cleanly restored after lookahead rollout
    assert shadow._step_index == 0
    assert shadow._right == [0.0, 0.0, 100.0]

