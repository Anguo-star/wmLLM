"""Pass a configured rank order to Megatron Core from Swift's plugin entry point."""

import os
from functools import wraps
from inspect import signature


def log_placement(mpu, dist, parameters, order):
    tp = parameters.get("tensor_model_parallel_size", 1)
    pp = parameters.get("pipeline_model_parallel_size", 1)
    cp = parameters.get("context_parallel_size", 1)
    dp = dist.get_world_size() // (tp * pp * cp)
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE") or os.environ.get("NPROC_PER_NODE") or 0)
    ranks_by_replica = mpu.RankGenerator(tp=tp, pp=pp, cp=cp, dp=dp, ep=1, order=order).get_ranks("tp-pp-cp")
    print(f"[wm-parallel] order={order.replace('-', '_')} TP={tp} PP={pp} CP={cp} DP={dp}", flush=True)
    for replica, ranks in enumerate(ranks_by_replica):
        nodes = sorted({rank // local_world_size for rank in ranks}) if local_world_size else "unknown"
        print(f"[wm-parallel] replica={replica} nodes={nodes} ranks={ranks}", flush=True)


def install_rank_order(mpu, dist, order):
    original = mpu.initialize_model_parallel
    order = order.replace("_", "-")
    if getattr(original, "_wm_parallel_order", None) == order:
        return
    parameters = signature(original)

    @wraps(original)
    def initialize(*args, **kwargs):
        bound = parameters.bind(*args, **kwargs)
        bound.arguments["order"] = order
        result = original(*bound.args, **bound.kwargs)
        if dist.get_rank() == 0:
            log_placement(mpu, dist, bound.arguments, order)
        return result

    initialize._wm_parallel_order = order
    mpu.initialize_model_parallel = initialize


if order := os.environ.get("MODEL_PARALLEL_ORDER"):
    from megatron.core import mpu
    from torch import distributed

    install_rank_order(mpu, distributed, order)
