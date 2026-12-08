"""Pluggable external training framework adapters (swift, areal, verl)."""

from .areal.rl import ArealRLBackend
from .base import (
    BaseRLBackend,
    ConsoleLog,
    LaunchPlan,
    RLBackend,
    RLJobSpec,
    fail,
    flatten_overrides,
    get_rl_backend,
    list_rl_backends,
    load_yaml_recipe,
    parse_cli_settings,
    register_rl_backend,
    sanitize_env,
    save_launch_record,
)
from .swift.rl import SwiftRLBackend
from .verl.rl import VerlRLBackend

__all__ = [
    "ArealRLBackend",
    "BaseRLBackend",
    "ConsoleLog",
    "LaunchPlan",
    "RLBackend",
    "RLJobSpec",
    "SwiftRLBackend",
    "VerlRLBackend",
    "fail",
    "flatten_overrides",
    "get_rl_backend",
    "list_rl_backends",
    "load_yaml_recipe",
    "parse_cli_settings",
    "register_rl_backend",
    "sanitize_env",
    "save_launch_record",
]
