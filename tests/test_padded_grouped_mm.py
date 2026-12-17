from types import SimpleNamespace

import pytest


def test_empty_experts_match_eager():
    torch = pytest.importorskip("torch")
    experts = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    from wmllm.trainer.backends.swift import padded_grouped_mm  # noqa: F401  register with Transformers

    cfg = SimpleNamespace(num_experts=5, hidden_size=16, moe_intermediate_size=8, hidden_act="silu",
                          _experts_implementation="eager")
    model = experts.Qwen4MoeTextExperts(cfg)
    for param in model.parameters():
        torch.nn.init.uniform_(param, -0.1, 0.1)
    inputs = torch.randn(3, 16, requires_grad=True)
    indices = torch.tensor([[0, 2], [2, 4], [4, 0]])
    weights = torch.rand(3, 2, requires_grad=True)

    def run(implementation):
        cfg._experts_implementation = implementation
        output = model(inputs, indices, weights)
        return output, torch.autograd.grad(output.sum(), (inputs, weights, *model.parameters()))

    torch.testing.assert_close(run("padded_grouped_mm"), run("eager"))
