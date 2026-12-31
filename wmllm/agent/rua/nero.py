"""Build reusable task programs from raw Nero demonstrations. Offline use only."""

from __future__ import annotations

import re
from dataclasses import asdict

import numpy as np

from wmllm.agent.rua import Budget, Driver
from wmllm.env.nero_twin import Twin


def image_feature(rgb):
    """Coarse head-camera appearance of the table, including cup positions."""
    if rgb.shape != (720, 1280, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 1280x720 RGB8 from the Nero head camera")
    return rgb[:480].reshape(12, 40, 32, 40, 3).mean(axis=(1, 3)).round().astype(np.uint8)


def resample(values, length):
    ticks = np.linspace(0, len(values) - 1, length)
    left = ticks.astype(int)
    return (
        values[left]
        + (values[np.minimum(left + 1, len(values) - 1)] - values[left]) * (ticks - left)[:, None]
    )


def learn(records, recipe):
    tasks = {}
    for r in records:
        if r.score is None or r.score < recipe["minimum_skill_score"]:
            continue
        key = str(len(r.colors) - 1)
        task = tasks.setdefault(key, {"order": list(r.stages), "examples": [], "skills": {}})
        if task["order"] != list(r.stages):
            raise ValueError(f"Inconsistent task order in {r.episode}")
        task["examples"].append({"episode": r.episode, "colors": r.colors, "head": r.image.tolist()})
        for name, s in r.stages.items():
            skill = task["skills"].setdefault(name, {"ticks": [], "targets": []})
            skill["ticks"].append(s.stop - s.start)
            skill["targets"].append(resample(r.commands[s], recipe["knots"]).round(6).tolist())
    if set(tasks) != {"1", "3"} or any(len(t["examples"]) < 2 for t in tasks.values()):
        raise ValueError("Need at least two qualified demos per task")
    return tasks


def render(tasks):
    """Render the two learned task graphs. Only identifier literals enter Python source."""
    code = '''"""Generated Nero RUA controller. Use with the adjacent bundle.json in wmLLM."""
from wmllm.agent.rua.nero import Controller, image_feature


def make_policy(bundle, colors, first_rgb, mode="rua-sim"):
    return from_feature(bundle, colors, image_feature(first_rgb), mode)


def from_feature(bundle, colors, head, mode="rua-sim"):
    """Use first-frame appearance and the ordered colors from the task instruction."""
'''
    for key in ("1", "3"):
        order = tasks[key]["order"]
        if not all(type(s) is str and re.fullmatch("[a-z][a-z0-9_]*", s) for s in order):
            raise ValueError("Invalid skill name")
        code += f"    if len(colors) == {int(key) + 1}:\n        stages = (\n"
        code += "".join(f'            "{s}",\n' for s in order)
        code += "        )\n        return Controller(bundle, colors, head, stages, mode)\n"
    return code + '    raise ValueError("Expected one or three receiving cups")\n'


def factory(tasks):
    # Never import a policy file supplied by an operator or a previous run.
    namespace = {}
    exec(compile(render(tasks), "<generated Nero policy>", "exec"), namespace)  # noqa: S102 - static template, validated names
    return namespace["from_feature"]


def role_maps(image, colors):
    """Compare color evidence in instruction order, including unseen color permutations."""
    r, g, b = np.moveaxis(image.astype(float), -1, 0)
    channels = {
        "red": r - np.maximum(g, b),
        "blue": b - np.maximum(g, r),
        "green": g - np.maximum(r, b),
        "yellow": np.minimum(r, g) - b,
    }
    return np.stack([np.clip(channels[c], 0, 80) for c in colors])


def blend(task, colors, head, count):
    """One set of weights for the whole task to keep adjacent skills continuous."""
    examples = task["examples"]
    images = np.array([x["head"] for x in examples], dtype=float)
    # Compare in units of between-demonstration appearance variation.
    appearance = np.mean((images - head) ** 2, axis=(1, 2, 3))
    roles = np.stack([role_maps(img, x["colors"]) for img, x in zip(images, examples)])
    layout = np.mean((roles - role_maps(head, colors)) ** 2, axis=(1, 2, 3))
    mismatch = np.mean(np.array([x["colors"] for x in examples]) != colors, axis=1)
    distance = (
        appearance / max(float(np.median(appearance)), 1.0)
        + layout / max(float(np.median(layout)), 1.0)
        + task["color_weight"] * mismatch
    )
    chosen = np.argsort(distance, kind="stable")[:count]
    weights = np.exp(-3 * (distance[chosen] - distance[chosen[0]]))
    return chosen, weights / weights.sum()


class Controller:
    """RUA decision callback. The only feedback is current proprioception and shadow replies."""

    def __init__(self, bundle, colors, head, stages, mode):
        if mode not in ("rua-clean", "rua-sim"):
            raise ValueError("Unsupported execution mode")
        if len(set(colors)) != len(colors) or set(colors) - {"red", "green", "blue", "yellow"}:
            raise ValueError("Expected distinct Nero task colors")
        self.mode = mode
        if np.shape(head) != (12, 32, 3):
            raise ValueError("Invalid Nero image feature")
        task = bundle["tasks"][str(len(colors) - 1)]
        recipe = bundle["recipe"]
        chosen, weights = blend(task, colors, head, recipe["neighbors"])
        self.support = {task["examples"][i]["episode"]: float(w) for i, w in zip(chosen, weights)}
        self.stages = {}
        self.gain = recipe["feedback_gain"]
        self.rate = np.array(bundle["servo"]["rate"])
        self.cursor = 0
        refs = []
        pos = 0
        for name in stages:
            skill = task["skills"][name]
            ticks = int(np.median(skill["ticks"]))
            targets = np.asarray(skill["targets"])[chosen]
            refs.append(resample(np.einsum("i,ijk->jk", weights, targets), ticks))
            self.stages[name] = slice(pos, pos + ticks)
            pos += ticks
        self.ref = np.vstack(refs)

    def decide(self, obs, reply, tools):
        sim = self.mode == "rua-sim"
        i = self.cursor
        if i >= len(self.ref):
            return {"submit": True} if sim else {"tool": "finish"}
        size = 8 if sim else 1
        desired = self.ref[i : i + size]
        current = np.asarray(obs["proprio"])
        # Limit correction to learned per-channel excursions. Do not use future measurements.
        window = self.rate * np.arange(1, len(desired) + 1)[:, None] * 3

        def bounded(target):
            return np.clip(target, current - window, current + window).tolist()

        if sim and "predicted" not in reply:
            return {"tool": "simulate", "actions": bounded(desired)}
        estimate = reply["predicted"]["proprio"] if sim else current
        error = desired[-1] - estimate
        correction = self.gain * np.clip(error, -self.rate, self.rate)
        actions = bounded(desired + correction)
        self.cursor += len(actions)
        return (
            {"tool": "execute_chunk", "actions": actions} if sim else {"tool": "move", "action": actions[0]}
        )


def rollout(policy, servo, initial):
    """Run closed loop from a single initial state until RUA submission."""
    twin = Twin(servo, initial)
    n = len(policy.ref)
    driver = Driver(
        policy.mode, "default", Budget(calls=2 * n + 2, steps=n + 1, simulated_steps=n), (), 16, shadow=twin
    )
    states = [twin.state]
    while not driver.finished:
        hold = twin.state.tolist()
        actions = driver.next_actions({"proprio": hold}, hold, policy.decide)
        for action in actions:
            states.append(twin.step(action))
    if driver.usage.invalid or driver.usage.steps != n:
        raise RuntimeError("RUA did not complete the generated program")
    return np.asarray(states), asdict(driver.usage)
