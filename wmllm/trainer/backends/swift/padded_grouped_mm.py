"""Avoid empty expert groups in PyTorch 2.8's grouped_mm backward on Hopper."""

import torch
from torch.nn.functional import pad
from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS, grouped_mm_experts_forward


def padded_grouped_mm(module, hidden_states, top_k_index, top_k_weights):
    # Cover every expert once without reading routing counts back from the GPU.
    k = top_k_index.size(-1)
    rows = (module.num_experts + k - 1) // k
    extra = torch.arange(rows * k, device=top_k_index.device, dtype=top_k_index.dtype)
    extra = extra.remainder(module.num_experts).view(rows, k)
    output = grouped_mm_experts_forward(
        module, pad(hidden_states, (0, 0, 0, rows)),
        torch.cat((top_k_index, extra)), pad(top_k_weights, (0, 0, 0, rows)),
    )
    return output[:hidden_states.size(0)]


ALL_EXPERTS_FUNCTIONS.register("padded_grouped_mm", padded_grouped_mm)
