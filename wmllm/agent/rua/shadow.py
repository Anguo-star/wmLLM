"""A disposable replica, never a step/restore on the scored instance."""

from .contracts import public_observation


class Shadow:
    def __init__(self, primary, factory, project, cameras):
        self.primary = primary
        self.factory = factory
        self.project = project
        self.cameras = tuple(cameras)

    def simulate(self, actions):
        # LIBERO constructors seed global RNGs. A trial must not move the
        # scored environment's noise or randomization stream.
        import random

        import numpy as np

        python_state = random.getstate()
        numpy_state = np.random.get_state()
        try:
            return self._rollout(actions)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)

    def _rollout(self, actions):
        if not actions:
            raise ValueError("empty trial")
        replica = self.factory()
        if replica is self.primary or replica is None:
            raise RuntimeError("independent shadow required")
        try:
            for action in actions:
                observation = replica.step(list(action))
            return public_observation(self.project(observation), self.cameras)
        finally:
            replica.close()
