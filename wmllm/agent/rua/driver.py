"""One bounded episode. No judge or audit result is available to the policy."""

import json
from copy import deepcopy
from dataclasses import asdict

from .contracts import Usage, public_observation
from .tools import compare, estimate_scene, parse, tools_for


class Driver:
    def __init__(self, mode, profile, budget, cameras, size, *, shadow=None, record=None, validate=None):
        self.tools = tools_for(mode, profile)
        if "simulate" in self.tools and shadow is None:
            raise ValueError("rua-sim requires an isolated replica")
        self.shadow = shadow
        self.cameras = tuple(cameras)
        self.size = size
        self.budget = budget
        self.usage = Usage()
        self.record = record or (lambda *args: None)
        self.validate = validate
        self.finished = False
        self.prediction = None
        self.previous = None

    def next_actions(self, raw, hold, decide):
        """Run local tools until an action, a submission or budget exhaustion."""
        current = public_observation(raw, self.cameras)
        reply = current
        while (
            not self.finished
            and self.usage.calls < self.budget.calls
            and self.usage.steps < self.budget.steps
        ):
            self.usage.calls += 1
            call = decide(deepcopy(current), deepcopy(reply), self.tools)
            self.record(
                "decisions",
                {"turn": self.usage.calls, "call": call if isinstance(call, str) else repr(call)},
            )
            try:
                if isinstance(call, str):
                    call = json.loads(call)
                name, actions = parse(call, self.tools, self.size, self.budget.chunk, hold)
                if self.validate:
                    for action in actions:
                        self.validate(action)
                if name == "simulate":
                    if self.usage.simulated_steps + len(actions) > self.budget.simulated_steps:
                        raise ValueError("simulation budget exhausted")
                    self.usage.simulated_steps += len(actions)
                elif self.usage.steps + len(actions) > self.budget.steps:
                    raise ValueError("execution budget exhausted")
            except (TypeError, ValueError, OverflowError, RecursionError):
                self.usage.invalid += 1
                self.record("tools", {"tool": "invalid", "usage": asdict(self.usage)})
                reply = {"error": "invalid call or insufficient budget"}
                continue
            if name == "simulate":
                self.record("tools", {"tool": name, "usage": asdict(self.usage)})
                self.prediction = public_observation(self.shadow.simulate(actions), self.cameras)
                reply = {"predicted": self.prediction}
                continue
            if name in ("finish", "submit"):
                self.finished = True
            elif actions:
                self.previous = current
                self.usage.steps += len(actions)
            elif name == "compare":
                reply = compare(self.prediction or self.previous or current, current)
            elif name == "estimate_scene":
                reply = estimate_scene(current)
            else:
                reply = current
            self.record("tools", {"tool": name, "usage": asdict(self.usage)})
            if actions:
                return actions
        self.finished = True
        return []
