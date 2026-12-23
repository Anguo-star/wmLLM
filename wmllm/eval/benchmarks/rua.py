"""Model transport and private episode accounting."""

import json
from dataclasses import asdict
from time import monotonic

from wmllm.agent.rua import Budget, Driver

from .models import complete, image_part
from .results import append


def rgb(array):
    from PIL import Image

    return image_part(Image.fromarray(array).convert("RGB"))["image_url"]["url"]


def multimodal(instruction, **observations):
    parts = [{"type": "text", "text": instruction}]

    def visit(label, value):
        if isinstance(value, dict):
            for key, item in value.items():
                visit(label + " " + key, item)
        elif isinstance(value, str) and value.startswith("data:image/"):
            parts.extend(
                [
                    {"type": "text", "text": label},
                    {"type": "image_url", "image_url": {"url": value}},
                ]
            )
        elif value is not None:
            parts.append({"type": "text", "text": label + " " + json.dumps(value)})

    visit("", observations)
    return parts


class Episode:
    def __init__(
        self,
        req,
        sink,
        sample_id,
        instruction,
        action_format,
        cameras,
        size,
        limit,
        *,
        shadow=None,
        shadow_init=None,
        validate=None,
    ):
        self.path = sink.upstream / "rua"
        self.path.mkdir(exist_ok=True)
        self.id = sample_id
        self.last_reply = None
        self.start = monotonic()
        self.model = req.model
        self.shadow_init = shadow_init
        self.driver = Driver(
            req.execution_mode,
            req.tool_profile,
            Budget(2 * limit + 8, limit),
            cameras,
            size,
            shadow=shadow,
            record=self.record if req.save_trajectories else None,
            validate=validate,
        )
        clean = req.execution_mode == "rua-clean"
        schema = (
            'move takes "action": vector. hold repeats the current pose. finish submits.'
            if clean
            else 'execute_chunk and simulate (when enabled) take "actions": [vector,...], max 8. Submit with {"submit":true}.'
        )
        self.prompt = (
            f"{instruction}\n{action_format}\nReturn one JSON object with key tool. Allowed tools: "
            f"{', '.join(self.driver.tools)}. {schema} Other tools take no arguments."
        )

    def record(self, kind, row):
        append(
            self.path / (kind + ".jsonl"),
            dict(id=self.id, elapsed_s=monotonic() - self.start, **row),
        )

    def decide(self, current, reply, tools):
        remaining = self.driver.budget.steps - self.driver.usage.steps
        prompt = f"{self.prompt} Remaining physical steps: {remaining}."
        self.last_reply = complete(
            self.model,
            multimodal(prompt, current=current, **({} if reply == current else {"result": reply})),
            512,
        )
        return self.last_reply

    def actions(self, obs, hold):
        return self.driver.next_actions(obs, hold, self.decide)

    def audit(self, correct):
        self.record(
            "audit",
            {
                "correct": bool(correct),
                **({"shadow_init": self.shadow_init} if self.shadow_init else {}),
                "usage": asdict(self.driver.usage),
                "budget": asdict(self.driver.budget),
            },
        )
