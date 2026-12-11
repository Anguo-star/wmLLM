"""External ms-swift & Megatron-SWIFT backend adapters (SFT / CPT / reserved GRPO)."""

from .rl import SwiftRLBackend

__all__ = ["SwiftRLBackend"]


def swanlab_metrics(logs, step):
    """Keep both native callbacks on the historic Megatron chart names."""
    metrics = {key.replace("/", "_"): value for key, value in logs.items() if not isinstance(value, str)}
    metrics["global_step"] = step
    return metrics
