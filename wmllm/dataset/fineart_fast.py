"""Load and render prepared FineART records for FAST ACT."""

import json
import random
from collections.abc import Callable, Iterator, Sequence
from decimal import Decimal
from functools import lru_cache, partial
from itertools import islice
from pathlib import Path
from typing import Any, NamedTuple

from .split_files import split_files, stream_rows, shuffled_locations
from .registry import BaseDatasetSource, register_dataset_class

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
    cameras: tuple,
    allow_null_progress: bool,
    position_unit: str | None,
) -> tuple[str, _PositionEncoding]:
    views = "\n".join(f"{i}. {name}" for i, (_, name) in enumerate(cameras, 1))
    count = {2: "Two", 3: "Three", 4: "Four"}[len(cameras)]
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
    if allow_null_progress:
        progress += " Use null if the current subtask is unknown."
    prompt = "\n\n".join((
        "Use the current images and robot state to choose the next executable steps.",
        "ROBOT\nA dual-arm robot with an end effector and a symmetric gripper on each arm.",
        f"COORDINATE FRAME\nUse the shared {frame['handedness']}-handed {frame['name']} frame. "
        f"The positive Z axis points {frame['z_axis']}. Arm bases in {position_unit}: {bases}.",
        f"IMAGES\n{count} current camera views appear in this order:\n{views}",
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
    robot_prompt: str, allow_null_progress: bool, position_unit: str | None, cameras=CAMERAS
) -> tuple[str, _PositionEncoding | None]:
    _validate_position_unit(position_unit)
    robot, separator, response = robot_prompt.strip().partition("\nMode FAST:")
    views = "\n".join(f"{index}. {name}" for index, (_, name) in enumerate(cameras, 1))
    fields = dict(line.split(": ", 1) for line in robot.splitlines() if ": " in line)
    _, _, body = response.partition("\n")
    schema, _, rules = body.partition("\n")
    if (
        schema == _ARCHIVED_FAST_SCHEMA
        and fields.get("Protocol") == "ee_delta_mm_deg_v3"
        and {"Frame", "Effectors", "Action encoding"} <= fields.keys()
    ):
        return _render_fineart_system(fields, rules, cameras, allow_null_progress, position_unit)

    if position_unit is not None:
        raise ValueError("A structured FineART action encoding is required to set position_unit")

    sections = [robot, f"CURRENT CAMERA VIEWS\n{views}\nImages follow this order."]
    if separator:
        if not allow_null_progress:
            response = response.replace(
                '"progress":text_or_null', '"progress":"<current subtask>"', 1
            )
        sections.append(separator.lstrip("\n") + response)
    return "\n\n".join(sections), None


def render_fast_system(
    robot_prompt: str, *, allow_null_progress: bool = True, position_unit: str | None = None
) -> str:
    """Render the robot prompt in the requested model-facing position unit."""
    return _prepare_fast_system(robot_prompt, allow_null_progress, position_unit)[0]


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
    payload: dict, *, turn: int = 1, feedback: str | None = None, cameras=CAMERAS
) -> str:
    """Format one observation for training or inference, with optional past feedback."""
    sections = [
        "\n".join("<image>" for _ in cameras),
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
    sections.append("CAMERA ORDER\n" + ", ".join(name for _, name in cameras))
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
        allow_null_progress: bool = True,
        position_unit: str | None = None,
        user_renderer: Callable[[dict], str] = render_fast_user,
        map_path: Callable[[Path], Path] | None = None,
    ):
        _validate_position_unit(position_unit)
        if not allow_null_progress:
            filter_records = getattr(records, "filter", None)
            if filter_records is None:
                records = [row for row in records if _has_progress(row["messages"])]
            else:
                records = filter_records(
                    _has_progress, input_columns=["messages"], desc="Select labeled progress"
                )
        self.records = records
        self.allow_null_progress = allow_null_progress
        self.position_unit = position_unit
        self.robot_prompt = robot_prompt
        self.system_prompt, self._position_encoding = (
            _prepare_fast_system(robot_prompt, allow_null_progress, position_unit)
            if robot_prompt else (None, None)
        )
        self.user_renderer = user_renderer
        self.map_path = map_path

    @classmethod
    def from_jsonl(
        cls,
        *paths: str | Path,
        cache_dir: str | Path | None = None,
        allow_null_progress: bool = True,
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
            records,
            allow_null_progress=allow_null_progress,
            position_unit=position_unit,
            **options,
        )

    @classmethod
    def from_indexes(
        cls,
        *indexes: str | Path,
        map_path: Callable[[Path], Path] | None = None,
        allow_null_progress: bool = True,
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
            allow_null_progress=allow_null_progress,
            position_unit=position_unit,
            **options,
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]

        return self.render(self.records[index], index)

    def render(self, row: dict, index: int | None = None, *, cameras=CAMERAS) -> dict:
        """Render a prepared record without materializing the source shard."""
        messages = row["messages"]
        roles = [message["role"] for message in messages]
        if roles == ["system", "user", "assistant"]:
            system, encoding = _prepare_fast_system(
                messages[0]["content"], self.allow_null_progress, self.position_unit, cameras
            )
        elif roles == ["user", "assistant"] and self.system_prompt is not None:
            system, encoding = _prepare_fast_system(self.robot_prompt, self.allow_null_progress, self.position_unit, cameras)
        else:
            raise ValueError(
                f"Sample {index} requires a FineART system prompt and a user/assistant pair"
            )

        user, assistant = messages[-2:]
        *camera_lines, payload = user["content"].split("\n", len(CAMERAS))
        expected = [f"{key}: <image>" for key, _ in CAMERAS]
        if camera_lines != expected or len(row["images"]) != len(CAMERAS):
            raise ValueError(f"Unexpected camera inputs in FineART sample {index}")
        images = [image for camera, image in zip(CAMERAS, row["images"]) if camera in cameras]
        if self.map_path is not None:
            images = [str(self.map_path(Path(path))) for path in images]
        payload = json.loads(payload)
        answer = assistant["content"]
        if encoding is not None and encoding.source_unit != encoding.target_unit:
            answer = _convert_position_unit(payload, answer, encoding)
        return {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": (self.user_renderer(payload) if cameras == CAMERAS else render_fast_user(payload, cameras=cameras))},
                {"role": "assistant", "content": answer},
            ],
            "images": images,
        }

    def inference_input(self, index: int) -> dict:
        sample = self[index]
        return {**sample, "messages": sample["messages"][:-1]}


def resolve_fineart_local_path(recorded: str | Path, anchor_dir: Path) -> Path:
    """Resolve a recorded shard or image path relative to the configured dataset ``anchor_dir``.

    Contains zero hardcoded mount or directory names: if ``recorded`` was saved
    with an absolute prefix from another mount, it anchors onto the deepest
    matching parent directory of ``anchor_dir`` that exists locally.
    """
    p = Path(recorded)
    if not p.is_absolute():
        candidate = anchor_dir / p
        return candidate.resolve() if candidate.exists() else p
    # Prefer the configured copy even when the original mount is still online.
    parts = p.parts
    current = anchor_dir.resolve()
    for _ in range(5):
        name = current.name
        if name:
            for idx in range(len(parts) - 2, -1, -1):
                if parts[idx] == name:
                    candidate = current.joinpath(*parts[idx + 1 :])
                    if candidate.exists():
                        return candidate
        if current.parent == current:
            break
        current = current.parent
    return p


def _read_fineart_index_shards(index_path: Path) -> list[tuple[str, int, int]]:
    manifest = json.loads(index_path.read_text(encoding="utf-8"))
    if manifest.get("unfinished"):
        raise ValueError(f"Incomplete FineART index {index_path}")
    shards: list[tuple[str, int, int]] = []
    for entry in manifest.get("files", {}).values():
        if entry.get("status") != "data_path_verified":
            raise ValueError(f"Unverified FineART shard in {index_path}")
        if entry.get("rows"):
            shard_path = resolve_fineart_local_path(entry["jsonl"], index_path.parent)
            prompt_path = shard_path.with_name("system_prompt.txt")
            if not prompt_path.is_file():
                alt = index_path.parent / "system_prompt.txt"
                prompt_path = alt if alt.is_file() else prompt_path
            prompt_mtime = prompt_path.stat().st_mtime_ns if prompt_path.is_file() else 0
            shards.append((str(shard_path), shard_path.stat().st_mtime_ns, prompt_mtime))
    return shards


def read_fineart_shards(
    dataset_path: Path,
    *,
    split: str = "train",
) -> list[tuple[str, int, int]]:
    """Read explicit files, indexed processing outputs, or standard split directories."""
    root = dataset_path.expanduser().absolute()
    if root.is_file() and root.name == "index.json":
        return _read_fineart_index_shards(root.resolve())
    if root.is_file() and root.suffix.lower() != ".jsonl":
        raise ValueError(f"Unsupported FineART file {root}")
    if (root / "groups.json").is_file():
        # A processing group is a storage unit. It has no train/evaluation meaning.
        shards = []
        for group in json.loads((root / "groups.json").read_bytes())["groups"]:
            index = root / "runs" / f"group-{group['group']}" / "fast" / "index.json"
            if len(json.loads(index.read_bytes())["files"]) != group["files"]:
                raise ValueError(f"Incomplete FineART index {index}")
            shards.extend(_read_fineart_index_shards(index))
    elif (root / "fast/index.json").is_file():
        shards = _read_fineart_index_shards(root / "fast/index.json")
    elif (root / "index.json").is_file():
        shards = _read_fineart_index_shards(root / "index.json")
    elif (root / split / "index.json").is_file():
        shards = _read_fineart_index_shards(root / split / "index.json")
    else:
        shards = []
        for path in split_files(root, split, (".jsonl",)):
            prompt = path.with_name("system_prompt.txt")
            if not prompt.is_file() and len(path.parents) >= 3:
                prompt = path.parents[2] / "system_prompt.txt"
            shards.append((str(path), path.stat().st_mtime_ns,
                           prompt.stat().st_mtime_ns if prompt.is_file() else 0))

    if not shards:
        raise ValueError(
            f"FineART split {split!r} has no rows in {root}"
        )
    return shards


def _line_offsets(path):
    import numpy as np
    with path.open("rb") as stream:
        sizes = np.fromiter((len(line) for line in stream), dtype=np.int64)
    return sizes.cumsum() - sizes


def _fineart_renderer(shard_path, allow_null_progress, position_unit):
    prompt_file = shard_path.with_name("system_prompt.txt")
    if not prompt_file.is_file() and len(shard_path.parents) >= 3:
        prompt_file = shard_path.parents[2] / "system_prompt.txt"
    prompt = prompt_file.read_text(encoding="utf-8") if prompt_file.is_file() else None
    return FineARTFastDataset([], prompt, allow_null_progress=allow_null_progress,
                              position_unit=position_unit,
                              map_path=partial(resolve_fineart_local_path, anchor_dir=shard_path.parent))


def iter_fineart_fast_records(shards, allow_null_progress, position_unit, limit,
                              global_shuffle=False, external_view_dropout=0.0, seed=42, task_split=None):
    rng = random.Random(seed)
    renderer_for = lru_cache(maxsize=64)(partial(
        _fineart_renderer, allow_null_progress=allow_null_progress, position_unit=position_unit
    ))

    def render(path, row):
        cameras = CAMERAS
        if external_view_dropout:
            cameras = tuple(camera for camera in CAMERAS[:2] if rng.random() >= external_view_dropout) + CAMERAS[2:]
        return renderer_for(path).render(row, cameras=cameras)

    if global_shuffle or task_split:
        order = None
        if task_split:
            from .fineart_sampling import stratified_order, task_rows

            validation = task_split == "validation"
            order = stratified_order(task_rows(shards, validation), 42 if validation else seed,
                                     validation=validation, limit=limit)

        @lru_cache(maxsize=32)
        def reader(filename):
            return open(filename, "rb")
        for filename, offset in shuffled_locations(shards, _line_offsets, seed, order=order):
            if limit == 0:
                return
            stream = reader(filename)
            stream.seek(int(offset))
            line = stream.readline()
            if not line.strip():
                continue
            row = json.loads(line)
            if allow_null_progress or _has_progress(row["messages"]):
                yield render(Path(filename), row)
                if limit is not None:
                    limit -= 1
        return

    remaining = limit
    for i, (filename, *_) in enumerate(shards):
        if remaining == 0:
            break
        path = Path(filename)
        records = stream_rows(path)
        if not allow_null_progress:
            records = (row for row in records if _has_progress(row["messages"]))
        if remaining is not None:
            pending = len(shards) - i
            records = islice(records, (remaining + pending - 1) // pending)
        for row in records:
            yield render(path, row)
            if remaining is not None:
                remaining -= 1


@register_dataset_class("fineart_fast")
class FineARTFastSource(BaseDatasetSource):
    """Configurable FineART FAST dataset source (groups dir, batch dir, index.json, or .jsonl)."""

    def __init__(
        self,
        path: str | Path,
        *,
        split: str = "train",
        seed: int = 42,
        position_unit: str | None = "cm",
        allow_null_progress: bool = True,
        global_shuffle: bool = False,
        external_view_dropout: float = 0.0,
        task_stratified: bool = False,
    ) -> None:
        super().__init__(path, split=split, seed=seed)
        _validate_position_unit(position_unit)
        if split not in {"train", "val", "validation", "test"}:
            raise ValueError(f"Unsupported FineART split {split!r}; expected train, validation, or test")
        if not 0 <= external_view_dropout <= 1 or (external_view_dropout and split != "train"):
            raise ValueError("external_view_dropout must be in [0, 1] and is only enabled for training")
        if task_stratified and (split == "test" or not allow_null_progress):
            raise ValueError("task_stratified requires train or validation and allow_null_progress=true")
        self.task_stratified = task_stratified
        self.global_shuffle = global_shuffle
        self.external_view_dropout = external_view_dropout
        self.position_unit = position_unit
        self.allow_null_progress = bool(allow_null_progress)

    def validate(self) -> None:
        root = self.path.expanduser()
        if not root.exists():
            raise FileNotFoundError(
                f"Dataset 'fineart_fast' path does not exist: {root}. "
                "Update datasets in your training YAML or override --DATASET_PATH.fineart_fast=..."
            )
        if root.is_file():
            if root.name != "index.json" and root.suffix.lower() != ".jsonl":
                raise ValueError(
                    f"Dataset 'fineart_fast' file must be index.json or *.jsonl, got {root}"
                )
            if root.stat().st_size == 0:
                raise ValueError(f"Dataset 'fineart_fast' file is empty: {root}")
            return

    def _discover_shards(self) -> list[tuple[str, int, int]]:
        return read_fineart_shards(self.path, split="train" if self.task_stratified else self.split)

    def generator_and_kwargs(
        self, limit: int | None = None
    ) -> tuple[Callable[..., Iterator[dict[str, Any]]], dict[str, Any]]:
        if limit is not None and limit < 1:
            raise ValueError("FineARTFastSource sample limit must be positive")
        shards = self._discover_shards()
        indexed = self.global_shuffle or self.task_stratified
        kwargs = {
            "shards": tuple(shards) if limit is not None or indexed else shards,
            "allow_null_progress": self.allow_null_progress,
            "position_unit": self.position_unit,
            "limit": limit,
        }
        if indexed or self.external_view_dropout:
            kwargs.update(global_shuffle=self.global_shuffle, external_view_dropout=self.external_view_dropout,
                          seed=self.seed)
        if self.task_stratified:
            kwargs["task_split"] = "train" if self.split == "train" else "validation"
        return iter_fineart_fast_records, kwargs
