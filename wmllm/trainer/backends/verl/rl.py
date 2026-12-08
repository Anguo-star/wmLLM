"""Reserved verl RL backend extension slot (aligned with Fast-RUA)."""

from __future__ import annotations

from ..base import BaseRLBackend, LaunchPlan, RLJobSpec, register_rl_backend


class VerlRLBackend(BaseRLBackend):
    """Extension stub for plugging in verl + LMCache without modifying wmllm.workflow."""

    name = "verl"
    runtime_profile = "verl"

    def build_launch(self, spec: RLJobSpec) -> LaunchPlan:
        self.validate(spec)
        raise NotImplementedError(
            "RL_BACKEND=verl is a reserved extension slot. Implement verl command "
            "translation in wmllm/trainer/backends/verl/rl.py reusing wmllm.workflow.AsyncEpisodeDriver."
        )


register_rl_backend(VerlRLBackend())
