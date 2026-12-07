"""Thin AReaL-v2 RolloutWorkflow adapter for multi-turn VLM robot episodes.

All protocol parsing, context budgeting, environment stepping, privileged
verification, reward computation, and trajectory logging live in env_runtime.
"""

from __future__ import annotations

import asyncio
import base64
from io import BytesIO
from typing import Any

from env_runtime.backends import create_env_backend
from env_runtime.context import ContextBudget
from env_runtime.driver import AsyncEpisodeDriver, ModelTurn
from env_runtime.protocol import FineARTEeDeltaProtocol
from env_runtime.reward import RewardComposer, RewardConfig
from env_runtime.sink import TrajectorySink
from env_runtime.types import CameraFrame, TaskSpec, ThinkMode
from env_runtime.verifier import create_verifier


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


def _to_multimodal_messages(messages: list[dict[str, str]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for message in messages:
        role = message["role"]
        text = message["content"]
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


class WmVlmRolloutWorkflow:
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
        max_pixels: int = 784000,
    ) -> None:
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(processor, trust_remote_code=True)
        self.tokenizer = self.processor.tokenizer
        self.gconfig = gconfig
        self.env_backend_name = env_backend
        self.verifier_name = verifier
        self.protocol = FineARTEeDeltaProtocol(position_unit=position_unit)
        self.budget = ContextBudget(
            max_turns=max_turns,
            max_history_turns=max_history_turns,
            keep_images_for_last_k_turns=keep_images_turns,
            think_mode=ThinkMode(think_mode),
        )
        self.reward_composer = RewardComposer(RewardConfig(mode=reward_mode))
        self.sink = TrajectorySink(trajectory_sink) if trajectory_sink else None
        self.max_pixels = max_pixels

    def _prepare_sglang_inputs(
        self, messages: list[dict[str, str]], frames: list[CameraFrame]
    ) -> tuple[list[int], list[str], list[int], dict[str, Any]]:
        from areal.experimental.openai.client import _process_multimodal_prompt
        from areal.utils.image import image2base64
        from areal.utils.qwen_vl_image import prepare_sglang_qwen_images, sglang_qwen_image_kwargs

        pil_images = [_load_pil_image(frame, max_pixels=self.max_pixels) for frame in frames]
        mm_messages = _to_multimodal_messages(messages)
        prompt = self.processor.apply_chat_template(
            mm_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        if self.budget.think_mode == ThinkMode.FAST and "<think>" not in prompt[-32:]:
            prompt = prompt + "<think>\n\n</think>\n"

        prepared_images = prepare_sglang_qwen_images(pil_images, self.processor)
        image_data = image2base64(prepared_images) if prepared_images else []
        kwargs = sglang_qwen_image_kwargs(self.processor) if prepared_images else {}
        processed = _process_multimodal_prompt(
            self.processor,
            prompt,
            images=prepared_images or None,
            **kwargs,
        )
        input_ids = processed["input_ids"][0].tolist()
        token_types = (
            processed["mm_token_type_ids"][0].tolist()
            if "mm_token_type_ids" in processed
            else [
                1 if token == getattr(self.processor, "image_token_id", -1) else 0
                for token in input_ids
            ]
        )
        mm_input = {
            key: processed[key].detach().cpu()
            for key in ("pixel_values", "image_grid_thw")
            if key in processed
        }
        return input_ids, image_data, token_types, mm_input

    async def arun_episode(self, engine: Any, data: dict[str, Any]) -> dict[str, Any] | None:
        from areal.api.io_struct import ModelRequest
        from areal.experimental.openai.types import InteractionWithTokenLogpReward
        from areal.utils.sglang_image import image_prompt_metadata

        task = TaskSpec.from_dict(data)
        backend = create_env_backend(self.env_backend_name)
        verifier = create_verifier(self.verifier_name)
        driver = AsyncEpisodeDriver(
            backend=backend,
            protocol=self.protocol,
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
            budget = min(
                self.gconfig.max_new_tokens,
                self.gconfig.max_tokens - len(input_ids),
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
            text = self.tokenizer.decode(response.output_tokens, skip_special_tokens=True)
            return ModelTurn(
                text=text,
                output_tokens=response.output_len,
                backend_payload={
                    "response": response,
                    "input_ids": input_ids,
                    "mm_input": mm_input,
                },
            )

        try:
            rollout = await driver.run_episode(task, generate_fn)
        finally:
            await asyncio.to_thread(backend.close)

        if rollout.aborted or not rollout.transitions:
            return None

        interactions: dict[str, Any] = {}
        for transition in rollout.transitions:
            payload = transition.model_turn.backend_payload
            key = f"{rollout.record.episode_id}-turn-{transition.turn.turn_index:02d}"
            interactions[key] = InteractionWithTokenLogpReward(
                model_response=payload["response"],
                prompt_token_ids=payload["input_ids"],
                reward=transition.reward,
                mm_input=payload["mm_input"],
            )
        return interactions
