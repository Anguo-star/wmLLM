"""Pre-grasp checkpoints and language actions shared by annotation and policy rollouts."""

import numpy as np

from wmllm.api import ActionChunk, FineARTEeDeltaProtocol

PROTO = FineARTEeDeltaProtocol(position_unit="mm", dynamic_views=True)
SIDES = ("left", "right")


def prefix(batch, task):
    # Stop before the first closing command. Do not pass the continuation to the agent.
    with np.load(batch / "traces" / f"{task.seed}.npz") as trace:
        rows = trace["commands"]
    grips = rows.reshape(len(rows), len(SIDES), -1)[:, :, -1]
    closing = np.argwhere(grips < grips[0] - 1)
    if not len(closing) or closing[0, 0] == 0:
        raise ValueError("No pre-grasp checkpoint")
    i, side = closing[0]
    return ActionChunk.from_vectors(rows[:i]), SIDES[side]


def payload(arm, close, lift):
    if (
        arm not in SIDES
        or type(close) is not int
        or not 5 <= close <= 80
        or lift not in ("vertical", "tilt")
    ):
        raise ValueError("Invalid lift proposal")
    move = ["move z +140"]
    if lift == "tilt":
        # Mirrored PiPER workcell. The right base is offset and yawed.
        offset = ["rotate pitch +4", "move x -8"] if arm == "right" else []
        move = ["rotate roll +20", *offset, "move y +44", *move]

    def step(commands):
        return {"left": ["wait"], "right": ["wait"], arm: commands}

    return {"progress": "抓起并保持", "steps": [step([f"grip -{close}"]), step(move)]}
