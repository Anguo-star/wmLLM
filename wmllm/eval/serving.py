"""Compatibility imports and backend entry point for existing evaluation callers."""

import sys

from wmllm.serving import (
    Endpoint,
    _launch,
    _native_booleans,
    _serve,
    _server_options,
    configure_eval_parallelism,
    node_replica,
    normalize_backend_args,
    recipe_value,
    replica_count,
    run_checkpoint,
    socket,
    subprocess,
)

__all__ = [
    "Endpoint",
    "_launch",
    "_native_booleans",
    "_serve",
    "_server_options",
    "configure_eval_parallelism",
    "node_replica",
    "normalize_backend_args",
    "recipe_value",
    "replica_count",
    "run_checkpoint",
    "socket",
    "subprocess",
]

if __name__ == "__main__":
    _serve(sys.argv[1], sys.argv[2:])
