"""Thin ms-swift GRPO Outcome Reward Model (ORM) bridge calling `wmllm.reward`.

Registers `wmllm_fineart` (5-tier hierarchical action reward) and `wmllm_format`
(protocol syntax reward) into `ms-swift` when loaded via `--external_plugins`,
while remaining 100% importable and testable in pure-CPU environments without `swift`.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from wmllm.api.protocol import FineARTEeDeltaProtocol, ParseError, partial_format_score
from wmllm.api.types import TaskSpec, ThinkMode
from wmllm.env.offline_fineart import OfflineFineARTEnvBackend, discover_fineart_robot_prompt
from wmllm.reward.fineart import score_fineart_response

try:
    from swift.rewards.orm import ORM as _SwiftORMBase
    from swift.rewards.orm import orms as _SWIFT_ORMS
except ImportError:  # pragma: no cover - fallback for older ms-swift or pure-CPU tests
    try:
        from swift.plugin.orm import ORM as _SwiftORMBase  # type: ignore[no-redef]
        from swift.plugin.orm import orms as _SWIFT_ORMS  # type: ignore[no-redef]
    except ImportError:
        _SwiftORMBase = object  # type: ignore[assignment,misc]
        _SWIFT_ORMS = {}


def _extract_completion_text(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, Mapping):
        return str(item.get("content") or "")
    if isinstance(item, Sequence):
        for msg in reversed(item):
            if isinstance(msg, Mapping) and msg.get("role") in (None, "assistant"):
                return str(msg.get("content") or "")
        if item:
            return _extract_completion_text(item[-1])
    return str(item)


def _coerce_task_row(raw: Any) -> TaskSpec | dict[str, Any]:
    if isinstance(raw, TaskSpec):
        return raw
    if isinstance(raw, str):
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Expected JSON object in serialized task_spec/solution")
        raw = parsed
    if isinstance(raw, Mapping):
        d = dict(raw)
        if "task_id" in d and "instruction" in d:
            return TaskSpec.from_dict(d)
        return d
    raise TypeError(f"Unsupported task row type for WmFineArtORM: {type(raw).__name__}")


class WmFineArtORM(_SwiftORMBase):  # type: ignore[misc]
    """Stateless ms-swift ORM delegating directly to `wmllm.reward.score_fineart_response`."""

    def __init__(self, args: Any = None, **kwargs: Any) -> None:
        if _SwiftORMBase is not object:
            super().__init__(args, **kwargs)
        else:
            self.args = args
        self.position_unit = str(
            kwargs.get("position_unit") or os.environ.get("WM_POSITION_UNIT") or "cm"
        )
        self.think_mode = ThinkMode(
            str(kwargs.get("think_mode") or os.environ.get("WM_THINK_MODE") or "fast")
        )
        self.anchor_dir = kwargs.get("anchor_dir") or os.environ.get("WM_FINEART_ANCHOR_DIR")

    def __call__(self, completions: Sequence[Any], **kwargs: Any) -> list[float]:
        rows: Sequence[Any] | None = (
            kwargs.get("task_spec")
            or kwargs.get("raw_row")
            or kwargs.get("solution")
        )
        if rows is None:
            raise ValueError(
                "WmFineArtORM requires `task_spec` (or `raw_row` / `solution`) column in GRPO dataset"
            )
        if len(rows) != len(completions):
            raise ValueError(
                f"Length mismatch between completions ({len(completions)}) and task rows ({len(rows)})"
            )

        rewards: list[float] = []
        for comp, raw_row in zip(completions, rows):
            text = _extract_completion_text(comp)
            task_or_row = _coerce_task_row(raw_row)
            scored = score_fineart_response(
                task_or_row,
                text,
                position_unit=self.position_unit,
                think_mode=self.think_mode,
                anchor_dir=self.anchor_dir,
            )
            rewards.append(float(scored["reward"]))
        return rewards


class WmActionFormatORM(_SwiftORMBase):  # type: ignore[misc]
    """Protocol syntax ORM (`1.0` when valid JSON action, graduated `[-0.5, -0.25]` otherwise)."""

    def __init__(self, args: Any = None, **kwargs: Any) -> None:
        if _SwiftORMBase is not object:
            super().__init__(args, **kwargs)
        else:
            self.args = args
        self.position_unit = str(
            kwargs.get("position_unit") or os.environ.get("WM_POSITION_UNIT") or "cm"
        )
        self.think_mode = ThinkMode(
            str(kwargs.get("think_mode") or os.environ.get("WM_THINK_MODE") or "fast")
        )
        self.protocol = FineARTEeDeltaProtocol(position_unit=self.position_unit)

    def __call__(self, completions: Sequence[Any], **_: Any) -> list[float]:
        rewards: list[float] = []
        for comp in completions:
            text = _extract_completion_text(comp)
            try:
                self.protocol.parse_response(text, think_mode=self.think_mode)
                rewards.append(1.0)
            except ParseError:
                p_score = partial_format_score(text)
                rewards.append(round(-0.50 + 0.25 * min(1.0, p_score / 0.85), 6))
        return rewards


_SWIFT_ORMS["wmllm_fineart"] = WmFineArtORM
_SWIFT_ORMS["wmllm_format"] = WmActionFormatORM


def prepare_swift_grpo_dataset(
    manifest_path: str | Path,
    out_jsonl_path: str | Path,
    *,
    position_unit: str = "cm",
    think_mode: str = "fast",
    robot_prompt_file: str | Path | None = None,
) -> int:
    """Compile a wmLLM `TaskSpec` JSONL manifest into a byte-parity ms-swift GRPO JSONL dataset."""
    src = Path(manifest_path).resolve()
    dst = Path(out_jsonl_path).resolve()
    specs: list[TaskSpec] = []
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                specs.append(TaskSpec.from_dict(json.loads(s)))
    if not specs:
        raise ValueError(f"Task manifest is empty: {src}")

    robot_prompt = discover_fineart_robot_prompt(
        manifest_path=src,
        tasks=specs[:4],
        explicit_prompt_file=robot_prompt_file,
    )
    t_mode = ThinkMode(think_mode)
    protocol = FineARTEeDeltaProtocol(position_unit=position_unit, robot_prompt=robot_prompt)
    sys_prompt = protocol.render_system(think_mode=t_mode)
    env = OfflineFineARTEnvBackend()

    dst.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    try:
        with dst.open("w", encoding="utf-8") as out:
            for spec in specs:
                obs = env.reset(spec)
                user_text = protocol.render_user(spec, obs, turn=1)
                images: list[str] = []
                for frame in obs.frames:
                    if frame.path:
                        images.append(str(Path(frame.path).resolve()))
                    elif frame.image_base64:
                        mime = frame.mime_type or "image/jpeg"
                        b64 = frame.image_base64
                        images.append(b64 if b64.startswith("data:") else f"data:{mime};base64,{b64}")
                record = {
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_text},
                    ],
                    "images": images,
                    "task_spec": json.dumps(spec.to_dict(), ensure_ascii=False),
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
    finally:
        env.close()
    return count
