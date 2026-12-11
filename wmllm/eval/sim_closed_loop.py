"""Closed-loop task execution & benchmark evaluator across sim and remote/real envs.

Drives any `AgentPolicy` (`EmbodiedAgent` in `direct | predict_replan | lookahead`,
external `LaWAM / OpenPI` WebSocket policy, or `all_wait` baseline) against any
`EnvBackend` (`mock`, `robotwin`, `remote`), reporting strictly objective outcomes.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import uuid
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from wmllm.agent import create_agent
from wmllm.api.protocol import ParseError
from wmllm.api.types import (
    ActionChunk,
    AgentPolicy,
    EnvBackend,
    EpisodeRecord,
    StepOutcome,
    TaskSpec,
    TurnRecord,
    VerifyResult,
)
from wmllm.env import EnvGuard, create_env
from wmllm.reward.verifier import TerminalBinaryVerifier, Verifier
from wmllm.workflow.sink import TrajectorySink


def _default_verifier_for_env(env_name: str) -> Verifier:
    del env_name
    return TerminalBinaryVerifier(success_key="task_success")


def run_agent_episode(
    env: EnvBackend,
    agent: AgentPolicy,
    task: TaskSpec,
    *,
    max_turns: int = 20,
    verifier: Verifier | None = None,
    sink: TrajectorySink | None = None,
    episode_id: str | None = None,
) -> EpisodeRecord:
    """Execute one closed-loop episode between `agent` and `env`."""
    ep_id = episode_id or f"{task.task_id}-s{task.seed}-{uuid.uuid4().hex[:6]}"
    active_verifier = verifier or _default_verifier_for_env(env.name)

    obs = env.reset(task)
    agent.reset(task)
    prev_priv = env.privileged_state()
    active_verifier.reset(prev_priv)

    turns: list[TurnRecord] = []
    feedback: str | None = None
    terminated = False
    truncated = False
    succeeded = False
    final_progress = 0.0

    for turn_idx in range(1, max(1, max_turns) + 1):
        t0 = time.perf_counter()
        parse_error: str | None = None
        chunk: ActionChunk | None = None
        raw_response = ""

        try:
            chunk = agent.act(task, obs, feedback=feedback)
            raw_response = chunk.raw_text or json.dumps(
                {"space": chunk.space.value, "horizon": chunk.horizon, "progress": chunk.progress},
                ensure_ascii=False,
            )
        except ParseError as exc:
            parse_error = str(exc)
        except Exception as exc:
            parse_error = f"{type(exc).__name__}: {exc}"
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if chunk is None:
            outcome = StepOutcome(
                observation=obs,
                executed_steps=0,
                terminated=False,
                truncated=False,
                success=False,
                execution_error=f"AgentActFailed: {parse_error}",
                feedback=f"Action generation failed ({parse_error}). Return a valid JSON action.",
            )
            curr_priv = prev_priv
            verify = VerifyResult(
                progress=final_progress,
                progress_delta=0.0,
                terminal_success=False,
                reason="parse_error",
            )
        else:
            outcome = env.step(chunk)
            curr_priv = env.privileged_state()
            verify = active_verifier.evaluate(prev_priv, curr_priv, outcome)

        turn_meta: dict[str, Any] = {
            "latency_ms": latency_ms,
            "intervened": outcome.intervened,
            "info": dict(outcome.info),
        }
        rendered_user_text = task.instruction
        if chunk is not None:
            turn_meta["action_space"] = chunk.space.value
            turn_meta["horizon"] = chunk.horizon
            if isinstance(chunk.metadata.get("user_text"), str):
                rendered_user_text = chunk.metadata["user_text"]
            for k in ("agent_mode", "format_retried", "lookahead_trials", "future_prediction", "world_state"):
                if k in chunk.metadata:
                    turn_meta[k] = chunk.metadata[k]

        frame_dicts = (
            sink.persist_frames(ep_id, turn_idx, obs.frames)
            if sink is not None
            else tuple(f.to_metadata_dict() for f in obs.frames)
        )
        turns.append(
            TurnRecord(
                turn_index=turn_idx,
                user_text=rendered_user_text,
                frames=frame_dicts,
                raw_response=raw_response,
                parse_error=parse_error,
                action=chunk.batch if chunk is not None else None,
                executed_steps=outcome.executed_steps,
                execution_error=outcome.execution_error,
                feedback=outcome.feedback,
                verify=verify,
                turn_reward=0.0,
                metadata=turn_meta,
            )
        )

        obs = outcome.observation
        prev_priv = curr_priv
        feedback = outcome.feedback or outcome.execution_error
        final_progress = verify.progress
        succeeded = bool(outcome.success) or verify.terminal_success
        terminated = outcome.terminated or succeeded
        truncated = outcome.truncated
        if terminated or truncated:
            break

    if not terminated and not truncated and len(turns) >= max_turns:
        truncated = True

    ep_meta: dict[str, Any] = {"agent_name": agent.name, "env_name": env.name}
    agent_proto = getattr(agent, "protocol", None)
    agent_think = getattr(agent, "think_mode", None)
    if agent_proto is not None and callable(getattr(agent_proto, "render_system", None)):
        ep_meta["system_prompt"] = (
            agent_proto.render_system(think_mode=agent_think)
            if agent_think is not None
            else agent_proto.render_system()
        )

    record = EpisodeRecord(
        episode_id=ep_id,
        task=task,
        turns=tuple(turns),
        success=succeeded,
        final_progress=round(final_progress, 4),
        total_reward=0.0,
        terminated=terminated,
        truncated=truncated,
        metadata=ep_meta,
    )
    if sink is not None:
        sink.write(record)
    return record


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    return float(sorted_vals[lo] * (1.0 - (pos - lo)) + sorted_vals[hi] * (pos - lo))


def _summarize_group(records: Sequence[EpisodeRecord]) -> dict[str, Any]:
    n_ep = len(records)
    if n_ep == 0:
        return {"num_episodes": 0, "success_rate": 0.0}

    successes = sum(1 for r in records if r.success)
    progresses = [float(r.final_progress) for r in records]
    turn_counts = [len(r.turns) for r in records]
    exec_step_counts = [sum(t.executed_steps for t in r.turns) for r in records]

    total_turns = 0
    error_turns = 0
    intervened_turns = 0
    episodes_with_feedback = 0
    episodes_adapted = 0
    latencies: list[float] = []

    for rec in records:
        had_feedback_event = False
        for t in rec.turns:
            total_turns += 1
            if t.parse_error is not None or t.execution_error is not None:
                error_turns += 1
                had_feedback_event = True
            if t.metadata.get("intervened"):
                intervened_turns += 1
            if t.metadata.get("latency_ms") is not None:
                latencies.append(float(t.metadata["latency_ms"]))
        if had_feedback_event:
            episodes_with_feedback += 1
            if rec.success:
                episodes_adapted += 1

    lat_sorted = sorted(latencies)
    return {
        "num_episodes": n_ep,
        "num_succeeded": successes,
        "success_rate": round(successes / n_ep, 4),
        "mean_final_progress": round(statistics.fmean(progresses), 4),
        "mean_turns": round(statistics.fmean(turn_counts), 2),
        "median_turns": round(float(statistics.median(turn_counts)), 2),
        "mean_executed_steps": round(statistics.fmean(exec_step_counts), 2),
        "turn_error_rate": round(error_turns / max(1, total_turns), 4),
        "episodes_with_feedback": episodes_with_feedback,
        "feedback_adaptation_rate": (
            round(episodes_adapted / episodes_with_feedback, 4)
            if episodes_with_feedback > 0
            else None
        ),
        "intervention_turn_rate": round(intervened_turns / max(1, total_turns), 4),
        "turn_latency_ms": {
            "mean": round(statistics.fmean(lat_sorted), 2) if lat_sorted else 0.0,
            "median": round(_percentile(lat_sorted, 0.50), 2),
            "p95": round(_percentile(lat_sorted, 0.95), 2),
        },
    }


def aggregate_closed_loop_records(
    records: Sequence[EpisodeRecord],
    *,
    agent_name: str,
    env_name: str,
) -> dict[str, Any]:
    by_task: dict[str, list[EpisodeRecord]] = defaultdict(list)
    for rec in records:
        by_task[rec.task.task_id].append(rec)

    overall = _summarize_group(records)
    return {
        "suite": "sim_closed_loop",
        "agent_name": agent_name,
        "env_name": env_name,
        "num_tasks": len(by_task),
        **overall,
        "per_task": {
            tid: _summarize_group(by_task[tid]) for tid in sorted(by_task)
        },
    }


def build_task_specs(
    *,
    tasks: Sequence[str] = (),
    manifest_path: str | Path | None = None,
    env_name: str = "robotwin",
    episodes_per_task: int = 1,
    seed_start: int = 100000,
    task_config: str = "demo_clean",
    step_lim: int | None = None,
) -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    if manifest_path is not None:
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    specs.append(TaskSpec.from_dict(json.loads(s)))
        return specs

    task_names = [t.strip() for t in tasks if t.strip()] or ["click_bell"]
    for t_name in task_names:
        for ep_idx in range(max(1, episodes_per_task)):
            init_kw: dict[str, Any] = {
                "task_name": t_name,
                "task_config": task_config,
            }
            if step_lim is not None:
                init_kw["step_lim"] = int(step_lim)
            specs.append(
                TaskSpec(
                    task_id=t_name,
                    instruction=t_name.replace("_", " "),
                    env_name=env_name,
                    seed=seed_start + ep_idx,
                    layout_index=ep_idx,
                    init_kwargs=init_kw,
                )
            )
    return specs


def evaluate_sim_closed_loop(
    *,
    env: EnvBackend,
    agent: AgentPolicy,
    tasks: Sequence[TaskSpec],
    max_turns: int = 20,
    use_guard: bool = True,
    save_frames: bool = False,
    out_dir: str | Path | None = None,
) -> tuple[dict[str, Any], list[EpisodeRecord]]:
    active_env: EnvBackend = EnvGuard(env) if use_guard and not isinstance(env, EnvGuard) else env
    out_path = Path(out_dir) if out_dir is not None else None
    sink: TrajectorySink | None = None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        sink = TrajectorySink(out_path / "trajectories.jsonl", save_frames=save_frames)

    records: list[EpisodeRecord] = []
    try:
        for spec in tasks:
            rec = run_agent_episode(
                active_env,
                agent,
                spec,
                max_turns=max_turns,
                sink=sink,
            )
            records.append(rec)
    finally:
        close_sink = getattr(sink, "close", None)
        if callable(close_sink):
            close_sink()

    summary = aggregate_closed_loop_records(
        records,
        agent_name=agent.name,
        env_name=active_env.name,
    )
    if out_path is not None:
        summary_txt = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
        (out_path / "summary.json").write_text(summary_txt, encoding="utf-8")
        (out_path / "sim_closed_loop_summary.json").write_text(summary_txt, encoding="utf-8")
    return summary, records


def build_argparser(prog: str | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog,
        description="Run closed-loop embodied task execution & objective evaluation.",
    )
    p.add_argument("--env", type=str, default="mock", choices=["mock", "bimanual_code", "robotwin", "remote"])
    p.add_argument("--remote-uri", type=str, default="ws://127.0.0.1:10096")
    p.add_argument("--tasks", type=str, default="click_bell", help="Comma-separated task names")
    p.add_argument("--manifest", type=str, default=None, help="Optional JSONL TaskSpec manifest")
    p.add_argument("--task-config", type=str, default="demo_clean")
    p.add_argument("--step-lim", type=int, default=None)
    p.add_argument("--episodes-per-task", type=int, default=1)
    p.add_argument("--seed-start", type=int, default=100000)
    p.add_argument("--max-turns", type=int, default=15)
    p.add_argument("--no-guard", action="store_true", help="Disable EnvGuard wrapper")
    p.add_argument("--save-frames", action="store_true", help="Save per-turn camera frames alongside trajectories.jsonl")

    p.add_argument("--agent", type=str, default="vlm", help="Agent backend: vlm, sglang, lawam, openpi, all_wait")
    p.add_argument("--base-url", type=str, default="http://127.0.0.1:30000/v1")
    p.add_argument("--model-name", "--model", dest="model_name", type=str, default="Qwen3.5-9B")
    p.add_argument("--api-key", type=str, default="EMPTY")
    p.add_argument("--mode", type=str, default="direct", choices=["direct", "predict_replan", "lookahead"])
    p.add_argument("--think-mode", type=str, default="fast", choices=["fast", "slow_short", "slow_free", "slow"])
    p.add_argument(
        "--position-unit",
        type=str,
        default=os.environ.get("WM_POSITION_UNIT", "cm"),
        choices=["cm", "mm"],
    )
    p.add_argument(
        "--robot-prompt-file",
        type=str,
        default=os.environ.get("WM_ROBOT_PROMPT_FILE") or None,
        help="Optional robot system_prompt.txt path for SFT/RL prompt parity",
    )
    p.add_argument("--wm-uri", type=str, default=None, help="External visual WM WebSocket URI for lookahead")
    p.add_argument("--ws-uri", type=str, default="ws://127.0.0.1:10093", help="External VLA/WAM WebSocket URI")
    p.add_argument("--action-space", type=str, default="joint_pos", choices=["ee_delta", "ee_pose", "joint_pos"])
    p.add_argument("--out-dir", type=str, default=None)
    return p


def main(argv: list[str] | None = None, *, prog: str | None = None) -> int:
    args = build_argparser(prog=prog).parse_args(argv)

    env_kwargs: dict[str, Any] = {}
    if args.env == "remote":
        env_kwargs["uri"] = args.remote_uri
    env = create_env(args.env, **env_kwargs)

    if args.agent in ("ws", "websocket", "lawam", "starvla", "openpi", "xpolicylab"):
        agent = create_agent(args.agent, uri=args.ws_uri, default_space=args.action_space)
    elif args.agent in ("all_wait", "wait"):
        agent = create_agent("all_wait")
    else:
        agent = create_agent(
            args.agent,
            base_url=args.base_url,
            model_name=args.model_name,
            api_key=args.api_key,
            mode=args.mode,
            think_mode=args.think_mode,
            position_unit=args.position_unit,
            robot_prompt_file=args.robot_prompt_file,
            wm_uri=args.wm_uri,
        )

    task_specs = build_task_specs(
        tasks=args.tasks.split(","),
        manifest_path=args.manifest,
        env_name=args.env,
        episodes_per_task=args.episodes_per_task,
        seed_start=args.seed_start,
        task_config=args.task_config,
        step_lim=args.step_lim,
    )

    try:
        summary, _ = evaluate_sim_closed_loop(
            env=env,
            agent=agent,
            tasks=task_specs,
            max_turns=args.max_turns,
            use_guard=not args.no_guard,
            save_frames=args.save_frames,
            out_dir=args.out_dir,
        )
    finally:
        close_agent = getattr(agent, "close", None)
        if callable(close_agent):
            close_agent()
        env.close()

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
