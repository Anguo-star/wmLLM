"""Wire contracts shared by the console, CLI and isolated workers."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Literal

ExecutionMode = Literal["native", "rua-clean", "rua-sim"]
Kind = Literal["simulation", "vqa"]
Level = Literal["quick", "runtime", "smoke"]


@dataclass(frozen=True)
class NumberField:
    key: str
    label: str
    default: int | None
    minimum: int
    maximum: int
    step: int = 1


@dataclass(frozen=True)
class EnvironmentSpec:
    id: str
    name: str
    engine: str
    embodiment: str
    assets_note: str


@dataclass(frozen=True)
class ManifestSpec:
    id: str
    benchmark: str
    protocol: str
    title: str
    count: int
    status: str
    source_file: str
    summary: str
    default_timeout: int = 3600
    config: str | None = None
    execution_mode: ExecutionMode = "native"


@dataclass(frozen=True)
class CollectionNode:
    id: str
    title: str
    kind: Literal["group", "protocol", "catalog", "planned"]
    children: tuple[CollectionNode, ...] = ()
    benchmark: str = ""
    protocol: str = ""
    preset: dict | None = None
    description: str = ""
    count: int | None = None

    def __post_init__(self):
        require(self.kind in ("group", "protocol", "catalog", "planned"), "未知收录类型")


@dataclass(frozen=True)
class ProtocolSpec:
    id: str
    name: str
    kind: Kind
    version: str
    count: int | None = None
    policies: tuple[str, ...] = ()
    configs: tuple[str, ...] = ()
    selectors: tuple[str, ...] = ()
    numbers: tuple[NumberField, ...] = ()
    evaluator: str = ""
    execution_modes: tuple[ExecutionMode, ...] = ("native",)
    budgets: tuple[str, ...] = ("default",)
    render_required: bool = False
    unit: str = "任务"
    episode_defaults: dict[str, int] | None = None
    env_id: str = field(kw_only=True)
    manifests: tuple[str, ...] = ()
    training_exposure: str = "未核验"
    additional_env_ids: tuple[str, ...] = ()

    @property
    def env_ids(self) -> tuple[str, ...]:
        return (self.env_id, *self.additional_env_ids)


@dataclass(frozen=True)
class BenchmarkSpec:
    id: str
    name: str
    source: str
    protocols: tuple[ProtocolSpec, ...]
    group: Literal["core", "local", "extension"] = "core"
    category: str = ""


@dataclass(frozen=True)
class CatalogNode:
    id: str
    title: str
    kind: str
    count: int | None = None
    expandable: bool = False
    description: str = ""
    seed: int | None = None


@dataclass(frozen=True)
class NodePage:
    nodes: tuple[CatalogNode, ...]
    total: int
    offset: int
    limit: int


@dataclass(frozen=True)
class CheckItem:
    name: str
    ok: bool
    detail: str
    code: str = ""
    required: bool = True
    env_id: str = ""


@dataclass(frozen=True)
class AvailabilityCheck:
    benchmark: str
    protocol: str
    level: Level
    installation: Literal["installed", "partial", "missing"]
    status: Literal["unchecked", "ready", "degraded", "unavailable", "checking"]
    checks: tuple[CheckItem, ...]
    capabilities: tuple[str, ...]
    guidance: str = ""
    execution_mode: ExecutionMode = "native"
    config_fingerprint: str = ""
    render_ready: bool | None = None
    environment_checks: tuple[CheckItem, ...] = ()


RECORDING = {"save_trajectories": True, "save_videos": False, "save_logs": True}


def recording_bool(value):
    require(isinstance(value, str) and value.lower() in ("true", "false"), "请使用 true 或 false")
    return value.lower() == "true"


def recording_default(name, settings=RECORDING):
    value = os.getenv("WM_BENCHMARK_" + name.upper())
    return settings[name] if value is None else recording_bool(value)


def resolve_recording(overrides, defaults=RECORDING):
    """Explicit request flags take precedence over the operator environment and recipe."""
    values = {}
    for name in RECORDING:
        value = overrides[name] if name in overrides else recording_default(name, defaults)
        require(type(value) is bool, f"{name} 必须为布尔值")
        values[name] = value
    return values


@dataclass(frozen=True)
class RunRequest:
    benchmark: str
    protocol: str | None = None
    purpose: Literal["smoke", "experiment", "official"] = "smoke"
    model: str | None = None
    policy: str | None = None
    task: str | None = None
    config: str | None = None
    seed: int | None = None
    episodes: int | None = None
    case: str | None = None
    question_id: str | None = None
    question_type: str | None = None
    event: str | None = None
    pairs: int | None = None
    all: bool = False
    timeout: int = 3600
    execution_mode: ExecutionMode = "native"
    budget_profile: str = "default"
    tool_profile: str = "default"
    manifest: str | None = None
    save_trajectories: bool = field(default_factory=lambda: recording_default("save_trajectories"))
    save_videos: bool = field(default_factory=lambda: recording_default("save_videos"))
    save_logs: bool = field(default_factory=lambda: recording_default("save_logs"))
    model_protocol: str = "native"

    def __post_init__(self):
        for key in RECORDING:
            require(type(getattr(self, key)) is bool, f"{key} 必须为布尔值")

    @property
    def recording(self):
        return {name: getattr(self, name) for name in RECORDING}


@dataclass(frozen=True)
class ExecutionOptions:
    nnodes: int = 1
    node_rank: int = 0
    workers_per_node: int = 1
    run_key: str | None = None
    run_id: str | None = None
    attempt_id: str | None = None
    resume: bool = True
    gpus: tuple[str, ...] = ()
    endpoints: tuple[str, ...] = ()
    gpu_endpoints: dict[str, str] | None = None
    min_free_gpu_mb: int = 0
    stagger_seconds: float = 0.0
    checkpoint_identity: str = ""
    serving_signature: str = ""
    poll_interval: float = 1.0
    node_timeout: float = 600.0
    # Only standalone recipes opt in to a named view over the run archive.
    layout: Literal["legacy", "named"] = "legacy"
    name: str = ""
    iter: str = ""
    checkpoint: str = ""
    auto_run_key: bool = False
    batch_index: int | None = None  # Rendezvous only, independent of the checkpoint cache.


@dataclass(frozen=True)
class WorkUnit:
    unit_id: str
    ordinal: int
    selection: tuple[str, ...]
    indices: tuple[int, ...] = ()
    episodes: tuple[int, ...] = ()
    weight: float = 1.0
    expected: int = 1


@dataclass(frozen=True)
class BenchmarkRunPlan:
    request: RunRequest
    kind: Kind
    version: str
    selection: tuple[str, ...]
    expected: int
    eligible_for_official_score: bool
    reasons: tuple[str, ...]
    evaluator: str
    fingerprint: str
    env_id: str = ""
    manifest: str | None = None
    manifest_digest: str = ""


@dataclass(frozen=True)
class Preview:
    benchmark: str
    protocol: str
    id: str
    content: tuple[dict, ...]


@dataclass(frozen=True)
class RunResult:
    run_id: str
    benchmark: str
    protocol: str
    status: str
    expected: int
    completed: int
    correct: int
    metric: str
    score: float | None
    eligible_for_official_score: bool
    reasons: tuple[str, ...]
    source_group: str
    model: str
    version: str
    purpose: str
    evaluator: str
    fingerprint: str
    incorrect: int
    skipped_seeds: int
    unit: str = "fraction"
    execution_mode: ExecutionMode = "native"
    budget_profile: str = "default"
    tool_profile: str = "default"
    breakdown: dict | None = None
    config: str | None = None
    env_id: str = ""
    manifest: str | None = None
    manifest_digest: str = ""
    eligible: int | None = None
    valid: int | None = None
    excluded: int = 0
    coverage: float | None = None
    valid_rate: float | None = None
    exclusion_reasons: dict[str, int] | None = None
    higher_is_better: bool = True


class BenchmarkError(ValueError):
    def __init__(self, message, code="INVALID_REQUEST", status=400, **details):
        super().__init__(message)
        self.code, self.status, self.details = code, status, details

    def response(self):
        return {"error": str(self), "code": self.code, **self.details}


def require(condition, message):
    if not condition:
        raise BenchmarkError(message)


def wire(value):
    if is_dataclass(value):
        return wire(asdict(value))
    if isinstance(value, (list, tuple)):
        return [wire(item) for item in value]
    if isinstance(value, dict):
        return {k: wire(v) for k, v in value.items()}
    return value
