"""Reserved ms-swift lightweight single-node GRPO backend extension slot."""

from __future__ import annotations

from ..base import BaseRLBackend, LaunchPlan, RLJobSpec, register_rl_backend


class SwiftRLBackend(BaseRLBackend):
    """Extension stub for single-node ms-swift GRPO smoke runs."""

    name = "swift"
    runtime_profile = "swift"

    def build_launch(self, spec: RLJobSpec) -> LaunchPlan:
        self.validate(spec)
        raise NotImplementedError(
            "RL_BACKEND=swift is a reserved extension slot. Implement ms-swift GRPO "
            "translation in wmllm/trainer/backends/swift/rl.py reusing wmllm.workflow.AsyncEpisodeDriver."
        )


register_rl_backend(SwiftRLBackend())
