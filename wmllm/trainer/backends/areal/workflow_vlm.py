"""Thin AReaL-v2 RolloutWorkflow adapter for single-turn RLVR and multi-turn VLM episodes.

All protocol parsing, context budgeting, environment stepping, privileged
verification, reward computation, and trajectory logging live in wmllm.
"""

from __future__ import annotations

import asyncio
import base64
from io import BytesIO
from pathlib import Path
from typing import Any

from wmllm.api.protocol import FineARTEeDeltaProtocol
from wmllm.api.types import CameraFrame, TaskSpec, ThinkMode
from wmllm.env import EnvGuard, create_env_backend
from wmllm.env.offline_fineart import discover_fineart_robot_prompt
from wmllm.reward import RewardComposer, RewardConfig, create_verifier
from wmllm.workflow import AsyncEpisodeDriver, ContextBudget, ModelTurn, TrajectorySink

try:
    from areal.api.workflow_api import RolloutWorkflow as _RolloutWorkflowBase
except ImportError:  # Allow importing in CPU-only unit-test environments without areal.
    _RolloutWorkflowBase = object


def _load_pil_image(frame: CameraFrame, *, max_pixels: int):
    import math

    from PIL import Image

    if frame.image_base64 is not None:
        raw = base64.b64decode(frame.image_base64)
        image = Image.open(BytesIO(raw)).convert("RGB")
    elif frame.path is not None:
        with Image.open(frame.path) as opened:
            image = opened.convert("RGB")
    else:
        raise ValueError(f"CameraFrame({frame.camera!r}) has neither path nor image_base64")

    scale = min(1.0, math.sqrt(max_pixels / max(1, image.width * image.height)))
    if scale < 1.0:
        image = image.resize(
            (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
            Image.Resampling.LANCZOS,
        )
    return image


def _to_multimodal_messages(messages: list[dict[str, str]], *, has_images: bool = True) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for message in messages:
        role = message["role"]
        text = message["content"]
        if not has_images and role == "user":
            while text.startswith("<image>"):
                text = text.removeprefix("<image>").lstrip("\n")
            converted.append({"role": role, "content": text})
            continue
        if role != "user" or "<image>" not in text:
            converted.append({"role": role, "content": text})
            continue
        blocks: list[dict[str, Any]] = []
        parts = text.split("<image>")
        for idx, chunk in enumerate(parts):
            if chunk.strip():
                blocks.append({"type": "text", "text": chunk.strip()})
            if idx < len(parts) - 1:
                blocks.append({"type": "image"})
        converted.append({"role": role, "content": blocks})
    return converted


class WmVlmRolloutWorkflow(_RolloutWorkflowBase):
    """AReaL-v2 RolloutWorkflow bridging engine.agenerate() to AsyncEpisodeDriver."""

    def __init__(
        self,
        *,
        processor: str,
        gconfig: Any,
        env_backend: str = "mock",
        verifier: str = "terminal_binary",
        position_unit: str = "cm",
        think_mode: str = "fast",
        max_turns: int = 6,
        max_history_turns: int = 2,
        keep_images_turns: int = 1,
        reward_mode: str = "terminal_binary",
        trajectory_sink: str | None = None,
        save_rollout_frames: bool = False,
        robot_prompt_file: str | None = None,
        robot_prompt_text: str | None = None,
        max_pixels: int = 784000,
    ) -> None:
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(processor, trust_remote_code=True)
        self.tokenizer = self.processor.tokenizer
        self.gconfig = gconfig
        self.env_backend_name = env_backend
        self.verifier_name = verifier
        self.position_unit = position_unit
        robot_prompt = robot_prompt_text
        if robot_prompt is None and robot_prompt_file:
            robot_prompt = Path(robot_prompt_file).read_text(encoding="utf-8")
        self.protocol = FineARTEeDeltaProtocol(
            position_unit=position_unit,
            robot_prompt=robot_prompt,
            dynamic_views=env_backend in {"fineart_replay", "inspatio_mujoco"},
        )
        self.budget = ContextBudget(
            max_turns=max_turns,
            max_history_turns=max_history_turns,
            keep_images_for_last_k_turns=keep_images_turns,
            think_mode=ThinkMode(think_mode),
        )
        self.reward_composer = RewardComposer(RewardConfig(mode=reward_mode))
        self.sink = (
            TrajectorySink(trajectory_sink, save_frames=save_rollout_frames)
            if trajectory_sink
            else None
        )
        self.max_pixels = max_pixels
        self._env_pool_max = 8
        self._env_pool: asyncio.Queue[Any] = asyncio.Queue()
        self._env_pool_sem = asyncio.Semaphore(self._env_pool_max)

    async def _acquire_env_backend(self) -> Any:
        await self._env_pool_sem.acquire()
        try:
            try:
                return self._env_pool.get_nowait()
            except asyncio.QueueEmpty:
                pass
            raw_backend = await asyncio.to_thread(create_env_backend, self.env_backend_name)
            return raw_backend if self.env_backend_name == "offline_fineart" else EnvGuard(raw_backend)
        except BaseException:
            self._env_pool_sem.release()
            raise

    async def _release_env_backend(self, backend: Any, *, broken: bool = False) -> None:
        try:
            if broken:
                try:
                    await asyncio.to_thread(backend.close)
                except Exception:
                    pass
                return
            self._env_pool.put_nowait(backend)
        finally:
            self._env_pool_sem.release()

    def close(self) -> None:
        while True:
            try:
                b = self._env_pool.get_nowait()
            except asyncio.QueueEmpty:
                break
            try:
                b.close()
            except Exception:
                pass

    def _prepare_sglang_inputs(
        self, messages: list[dict[str, str]], frames: list[CameraFrame]
    ) -> tuple[list[int], list[str], list[int] | None, dict[str, Any] | None]:
        from areal import workflow_context
        from areal.experimental.openai.client import _process_multimodal_prompt
        from areal.utils.image import image2base64

        pil_images = [_load_pil_image(frame, max_pixels=self.max_pixels) for frame in frames]
        mm_messages = _to_multimodal_messages(messages, has_images=bool(pil_images))
        template_kwargs = (
            {"enable_thinking": False}
            if self.budget.think_mode == ThinkMode.FAST
            else {"enable_thinking": True, "preserve_thinking": True}
        )
        image_data = image2base64(pil_images) if pil_images else []
        try:
            cache = workflow_context.get().processor_cache
        except Exception:
            cache = None
        prepared = _process_multimodal_prompt(
            self.processor,
            self.tokenizer,
            mm_messages,
            image_data,
            None,
            template_kwargs,
            align_sglang_images=True,
            processor_cache=cache,
        )
        return (
            prepared.input_ids,
            prepared.image_data or image_data,
            prepared.mm_token_type_ids,
            prepared.multi_modal_input,
        )

    async def arun_episode(self, engine: Any, data: dict[str, Any]) -> dict[str, Any] | None:
        import torch

        from areal import workflow_context
        from areal.api.io_struct import ModelRequest
        from areal.experimental.openai.types import InteractionWithTokenLogpReward
        from areal.utils import stats_tracker
        from areal.utils.sglang_image import image_prompt_metadata

        task = TaskSpec.from_dict(data)
        pair = {task.env_name, self.env_backend_name}
        if len(pair) > 1 and pair & {"fineart_replay", "inspatio_mujoco"}:
            raise ValueError(f"Task environment {task.env_name} does not match {self.env_backend_name}")
        if (
            self.budget.think_mode in {ThinkMode.FAST, ThinkMode.SLOW_FREE}
            and isinstance(task.init_kwargs, dict)
            and task.init_kwargs.get("causal_trace_eval")
            and "reward_style" not in task.init_kwargs
        ):
            task = TaskSpec.from_dict(
                {
                    **task.to_dict(),
                    "init_kwargs": {**task.init_kwargs, "reward_style": "outcome_only"},
                }
            )
        protocol = self.protocol
        if protocol.robot_prompt is None and self.env_backend_name in {"offline_fineart", "bimanual_code"}:
            auto_prompt = discover_fineart_robot_prompt(
                tasks=(task,),
                fallback_canonical=(self.env_backend_name == "bimanual_code"),
            )
            if auto_prompt is not None:
                self.protocol = FineARTEeDeltaProtocol(
                    position_unit=self.position_unit,
                    robot_prompt=auto_prompt,
                )
                protocol = self.protocol
        backend = await self._acquire_env_backend()
        verifier = create_verifier(self.verifier_name)
        driver = AsyncEpisodeDriver(
            backend=backend,
            protocol=protocol,
            verifier=verifier,
            budget=self.budget,
            reward_composer=self.reward_composer,
            sink=self.sink,
        )

        async def generate_fn(
            messages: list[dict[str, str]],
            frames: list[CameraFrame],
            turn_index: int,
        ) -> ModelTurn:
            del turn_index
            input_ids, image_data, token_types, mm_input = await asyncio.to_thread(
                self._prepare_sglang_inputs, messages, frames
            )
            max_total_tokens = getattr(self.gconfig, "max_tokens", 32768)
            budget = min(
                self.gconfig.max_new_tokens,
                max_total_tokens - len(input_ids),
            )
            if budget <= 0:
                return ModelTurn(text="", aborted=True)
            metadata = image_prompt_metadata(
                {}, input_ids, token_types, image_data, self.processor
            )
            request = ModelRequest(
                input_ids=input_ids,
                image_data=image_data,
                metadata=metadata,
                processor=self.processor,
                tokenizer=self.tokenizer,
                gconfig=self.gconfig.new(max_new_tokens=budget, n_samples=1),
            )
            response = await engine.agenerate(request)
            if not response.output_tokens or response.stop_reason == "abort":
                return ModelTurn(text="", aborted=True)
            if response.input_tokens != input_ids:
                raise ValueError("Rollout response did not preserve actor prompt tokens")
            text = self.tokenizer.decode(
                response.output_tokens_without_stop, skip_special_tokens=True
            )
            return ModelTurn(
                text=text,
                output_tokens=response.output_len,
                backend_payload={
                    "rid": request.rid,
                    "response": response,
                    "input_ids": input_ids,
                    "token_types": token_types,
                    "mm_input": mm_input,
                },
            )

        broken_env = False
        try:
            rollout = await driver.run_episode(task, generate_fn)
        except Exception:
            broken_env = True
            raise
        finally:
            await self._release_env_backend(backend, broken=broken_env)

        if rollout.aborted or not rollout.transitions:
            return None

        interactions: dict[str, Any] = {}
        total_output_tokens = 0
        parse_errors = 0
        for turn_zero_idx, transition in enumerate(rollout.transitions):
            payload = transition.model_turn.backend_payload
            total_output_tokens += transition.model_turn.output_tokens
            if transition.turn.parse_error is not None:
                parse_errors += 1
            interaction = InteractionWithTokenLogpReward(
                model_response=payload["response"],
                prompt_token_ids=payload["input_ids"],
                mm_token_type_ids=payload["token_types"],
                multi_modal_input=payload["mm_input"],
                reward=transition.reward,
            )
            interaction.rollout_reward = rollout.record.total_reward
            tensors = interaction.to_tensor_dict()
            tensors["is_truncated"] = torch.tensor(
                [rollout.record.truncated], dtype=torch.bool
            )
            if "turn_ids" in tensors and "loss_mask" in tensors:
                tensors["turn_ids"][tensors["loss_mask"].bool()] = turn_zero_idx
            key = payload.get("rid") or f"{rollout.record.episode_id}-turn-{turn_zero_idx:02d}"
            interactions[key] = interaction

        stats_tracker.get(workflow_context.stat_scope()).scalar(
            reward=rollout.record.total_reward,
            success=float(rollout.record.success),
            final_progress=rollout.record.final_progress,
            num_turns=len(interactions),
            parse_errors=parse_errors,
            truncated=int(rollout.record.truncated),
            output_tokens=total_output_tokens,
        )
        return interactions
