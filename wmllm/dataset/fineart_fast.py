"""Load and render prepared FineART records for FAST ACT."""

import json
from collections.abc import Callable, Sequence
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

CAMERAS = (
    ("cam_high", "high camera"),
    ("cam_low", "low camera"),
    ("cam_left_wrist", "left wrist camera"),
    ("cam_right_wrist", "right wrist camera"),
)
_ARCHIVED_FAST_SCHEMA = '{"progress":text_or_null,"steps":[{"left":[commands],"right":[commands]}]}.'
_MILLIMETER_EXPONENTS = {"mm": 0, "cm": 1}


class _PositionEncoding(NamedTuple):
    source_unit: str
    target_unit: str
    scale: Decimal
    move_decimals: int

    def positions(self, values: list[float]) -> list[float]:
        return [float(Decimal(str(value)) * self.scale) for value in values]


def _validate_position_unit(position_unit: str | None) -> None:
    if position_unit is not None and position_unit not in _MILLIMETER_EXPONENTS:
        raise ValueError("FineART position_unit must be mm or cm")


def _render_fineart_system(
    fields: dict[str, str],
    rules: str,
    views: str,
    require_progress: bool,
    position_unit: str | None,
) -> tuple[str, _PositionEncoding]:
    frame = json.loads(fields["Frame"])
    effectors = json.loads(fields["Effectors"])
    actions = json.loads(fields["Action encoding"])
    move = actions["move"]
    source_unit = move["unit"]
    _validate_position_unit(source_unit)
    position_unit = position_unit or source_unit
    shift = _MILLIMETER_EXPONENTS[source_unit] - _MILLIMETER_EXPONENTS[position_unit]
    scale = Decimal(10) ** shift
    decimals = max(1, move["decimals"] - shift)
    encoding = _PositionEncoding(source_unit, position_unit, scale, decimals)
    if source_unit != position_unit:
        quantum = (Decimal(move["quantum"]) * scale).normalize()
        move.update(unit=position_unit, decimals=decimals, quantum=format(quantum, "f"))
        rules = rules.replace(
            f"world-axis translation in {source_unit}.",
            f"world-axis translation in {position_unit}.",
        )
    bases = ", ".join(
        f"{arm} {position if scale == 1 else encoding.positions(position)}"
        for arm, position in frame[f"base_positions_{source_unit}"].items()
    )
    ranges = []
    for arm, effector in effectors.items():
        minimum, maximum = effector["gripper"]["range_mm"]
        ranges.append(f"{arm} {minimum} to {maximum} mm")
    precision = ", ".join(
        f"{name} (increments of {spec['quantum']} {spec['unit']}, "
        f"{spec['decimals']} digits after the decimal point)"
        for name, spec in actions.items()
    )
    rules = rules.replace(
        "Signed decimals follow Action encoding.", f"Use signed values: {precision}."
    )
    rules = rules.replace(
        f"\nState is position_{source_unit}, quaternion_xyzw and carriage_mm from recorded data/FK.",
        "",
    )
    progress = 'Set "progress" to a short description of the current subtask.'
    if not require_progress:
        progress += " Use null if the current subtask is unknown."
    prompt = "\n\n".join((
        "Use the current images and robot state to choose the next executable steps.",
        "ROBOT\nA dual-arm robot with an end effector and a symmetric gripper on each arm.",
        f"COORDINATE FRAME\nUse the shared {frame['handedness']}-handed {frame['name']} frame. "
        f"The positive Z axis points {frame['z_axis']}. Arm bases in {position_unit}: {bases}.",
        f"IMAGES\nFour current camera views appear in this order:\n{views}",
        "GRIPPER\nThe state is the displacement of one mirrored carriage. "
        f"Allowed ranges: {', '.join(ranges)}.",
        f"ACTIONS\n{rules}",
        "RESPONSE FORMAT\nReturn one JSON object without reasoning text. "
        f"{progress}\n"
        '{"progress":"<current subtask>","steps":[{"left":["<command>"],"right":["<command>"]}]}',
    ))
    return prompt, encoding


@lru_cache(maxsize=64)
def _prepare_fast_system(
    robot_prompt: str, require_progress: bool, position_unit: str | None
) -> tuple[str, _PositionEncoding | None]:
    _validate_position_unit(position_unit)
    robot, separator, response = robot_prompt.strip().partition("\nMode FAST:")
    views = "\n".join(f"{index}. {name}" for index, (_, name) in enumerate(CAMERAS, 1))
    fields = dict(line.split(": ", 1) for line in robot.splitlines() if ": " in line)
    _, _, body = response.partition("\n")
    schema, _, rules = body.partition("\n")
    if (
        schema == _ARCHIVED_FAST_SCHEMA
        and fields.get("Protocol") == "ee_delta_mm_deg_v3"
        and {"Frame", "Effectors", "Action encoding"} <= fields.keys()
    ):
        return _render_fineart_system(fields, rules, views, require_progress, position_unit)

    if position_unit is not None:
        raise ValueError("A structured FineART action encoding is required to set position_unit")

    sections = [robot, f"CURRENT CAMERA VIEWS\n{views}\nImages follow this order."]
    if separator:
        if require_progress:
            response = response.replace(
                '"progress":text_or_null', '"progress":"<current subtask>"', 1
            )
        sections.append(separator.lstrip("\n") + response)
    return "\n\n".join(sections), None


def render_fast_system(
    robot_prompt: str, *, require_progress: bool = False, position_unit: str | None = None
) -> str:
    """Render the robot prompt in the requested model-facing position unit."""
    return _prepare_fast_system(robot_prompt, require_progress, position_unit)[0]


@lru_cache(maxsize=16384)
def _convert_move(command: str, scale: Decimal, decimals: int) -> str:
    axis, value = command.rsplit(" ", 1)
    converted = Decimal(value) * scale
    formatted = f"{converted:+.{decimals}f}"
    if Decimal(formatted) != converted:
        raise ValueError(f"Position conversion would round {command!r}")
    return f"{axis} {formatted}"


def _convert_position_unit(
    payload: dict, answer: str, encoding: _PositionEncoding
) -> str:
    source_key = f"position_{encoding.source_unit}"
    target_key = f"position_{encoding.target_unit}"
    for state in payload["state"].values():
        state[target_key] = encoding.positions(state.pop(source_key))

    response = json.loads(answer)
    for step in response["steps"]:
        for arm, commands in step.items():
            step[arm] = [
                _convert_move(command, encoding.scale, encoding.move_decimals)
                if command.startswith("move ") else command
                for command in commands
            ]
    return json.dumps(response, ensure_ascii=False, separators=(",", ":"))


def render_fast_user(
    payload: dict, *, turn: int = 1, feedback: str | None = None
) -> str:
    """Format one observation for training or inference, with optional past feedback."""
    sections = [
        "\n".join("<image>" for _ in CAMERAS),
        f"TASK\n{payload['task']}",
        f"TURN {turn}",
    ]
    if feedback:
        sections.append(f"PREVIOUS TURN FEEDBACK\n{feedback}")
    state_lines = []
    for arm in ("left", "right"):
        state = payload["state"][arm]
        position_unit = "cm" if "position_cm" in state else "mm"
        position = state[f"position_{position_unit}"]
        state_lines.append(
            f"{arm.title()} end-effector position {position} {position_unit}, "
            f"quaternion (x, y, z, w) {state['quaternion_xyzw']}, "
            f"gripper carriage {state['carriage_mm']} mm."
        )
    sections.append("CURRENT STATE\n" + "\n".join(state_lines))
    if "control" in payload:
        sections.append(
            "CONTROL\n" + json.dumps(payload["control"], ensure_ascii=False)
        )
    sections.append("CAMERA ORDER\n" + ", ".join(name for _, name in CAMERAS))
    sections.append(
        "Return one JSON object with the current progress and the next action steps."
    )
    return "\n\n".join(sections)


def _has_progress(messages: list[dict]) -> bool:
    progress = json.loads(messages[-1]["content"]).get("progress")
    return isinstance(progress, str) and bool(progress.strip())


class FineARTFastDataset(Sequence[dict]):
    """A map-style adapter over prepared records, with rendering at sample access."""

    def __init__(
        self,
        records: Sequence[dict],
        robot_prompt: str | None = None,
        *,
        require_progress: bool = False,
        position_unit: str | None = None,
        user_renderer: Callable[[dict], str] = render_fast_user,
        map_path: Callable[[Path], Path] | None = None,
    ):
        _validate_position_unit(position_unit)
        if require_progress:
            filter_records = getattr(records, "filter", None)
            if filter_records is None:
                records = [row for row in records if _has_progress(row["messages"])]
            else:
                records = filter_records(
                    _has_progress, input_columns=["messages"], desc="Select labeled progress"
                )
        self.records = records
        self.require_progress = require_progress
        self.position_unit = position_unit
        self.system_prompt, self._position_encoding = (
            _prepare_fast_system(robot_prompt, require_progress, position_unit)
            if robot_prompt else (None, None)
        )
        self.user_renderer = user_renderer
        self.map_path = map_path

    @classmethod
    def from_jsonl(
        cls,
        *paths: str | Path,
        cache_dir: str | Path | None = None,
        require_progress: bool = False,
        position_unit: str | None = None,
        **options,
    ):
        """Open prepared JSONL shards through the local Hugging Face Arrow cache."""
        from datasets import load_dataset

        files = list(dict.fromkeys(Path(path).resolve(strict=True) for path in paths))
        if not files:
            raise ValueError("Supply at least one FineART JSONL file")
        if "robot_prompt" not in options:
            prompt_files = {
                path.with_name("system_prompt.txt").resolve() for path in files
            }
            prompts = {
                path.read_text(encoding="utf-8")
                for path in prompt_files
                if path.is_file()
            }
            if len(prompts) > 1:
                raise ValueError(
                    "FineART shards use different robot prompts. Load each profile separately."
                )
            options["robot_prompt"] = next(iter(prompts), None)
        records = load_dataset(
            "json",
            data_files=[str(path) for path in files],
            split="train",
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        )
        return cls(
            records, require_progress=require_progress, position_unit=position_unit, **options
        )

    @classmethod
    def from_indexes(
        cls,
        *indexes: str | Path,
        map_path: Callable[[Path], Path] | None = None,
        require_progress: bool = False,
        position_unit: str | None = None,
        **options,
    ):
        """Read verified candidate shards listed in one or more fast/index.json files."""
        paths = []
        for index in indexes:
            index = Path(index)
            entries = json.loads(index.read_text(encoding="utf-8"))["files"]
            for entry in entries.values():
                if entry["status"] == "data_path_verified" and entry["rows"]:
                    path = index.parent / entry["jsonl"]
                    paths.append(map_path(path) if map_path is not None else path)
        return cls.from_jsonl(
            *paths,
            map_path=map_path,
            require_progress=require_progress,
            position_unit=position_unit,
            **options,
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]

        return self.render(self.records[index], index)

    def render(self, row: dict, index: int | None = None) -> dict:
        """Render a prepared record without materializing the source shard."""
        messages = row["messages"]
        roles = [message["role"] for message in messages]
        if roles == ["system", "user", "assistant"]:
            system, encoding = _prepare_fast_system(
                messages[0]["content"], self.require_progress, self.position_unit
            )
        elif roles == ["user", "assistant"] and self.system_prompt is not None:
            system, encoding = self.system_prompt, self._position_encoding
        else:
            raise ValueError(
                f"Sample {index} requires a FineART system prompt and a user/assistant pair"
            )

        user, assistant = messages[-2:]
        *camera_lines, payload = user["content"].split("\n", len(CAMERAS))
        expected = [f"{key}: <image>" for key, _ in CAMERAS]
        if camera_lines != expected or len(row["images"]) != len(CAMERAS):
            raise ValueError(f"Unexpected camera inputs in FineART sample {index}")
        images = list(row["images"])
        if self.map_path is not None:
            images = [str(self.map_path(Path(path))) for path in images]
        payload = json.loads(payload)
        answer = assistant["content"]
        if encoding is not None and encoding.source_unit != encoding.target_unit:
            answer = _convert_position_unit(payload, answer, encoding)
        return {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": self.user_renderer(payload)},
                {"role": "assistant", "content": answer},
            ],
            "images": images,
        }

    def inference_input(self, index: int) -> dict:
        sample = self[index]
        return {**sample, "messages": sample["messages"][:-1]}
