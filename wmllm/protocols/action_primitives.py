"""Format the verified dual-arm Fast command language and its short motion labels."""

from .robot_profile import ARMS


def describe_primitives(primitives):
    if set(primitives) != {"move", "rotate", "gripper", "wait"}:
        raise ValueError("Unsupported EEF primitive set")
    return "\n".join(primitives.values())


def motion(step):
    parts = []
    for side in ARMS:
        commands = step[side]
        if commands == ["wait"]:
            continue
        verbs = []
        for command in commands:
            if command.startswith("gripper "):
                value = command.split()[1]
                verb = value if value in {"open", "close"} else "adjust gripper"
            else:
                verb = command.split()[0]
            if verb not in verbs:
                verbs.append(verb)
        parts.append(side + " arm " + " and ".join(verbs))
    return ", ".join(parts).capitalize() if parts else "Wait"
