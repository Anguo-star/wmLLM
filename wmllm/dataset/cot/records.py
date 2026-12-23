"""Public response text and actor identity for online trajectories."""

import re


def public(text):
    if (
        not isinstance(text, str)
        or not text.strip()
        or re.search(
            r"<(?:\||/?(?:think|image|reasoning|analysis)\b)", text, re.IGNORECASE
        )
    ):
        raise ValueError("missing or non-public text")
    return text.strip()


def actor_for(model, actor=None):
    # Explicit roles only exist in older runs and controlled handoff experiments.
    if actor not in (None, "operator", "student", "teacher"):
        raise ValueError("unknown actor")
    return actor or "operator"


def validate_handoff(options):
    """Check a switch policy before launching a model or creating a batch."""
    path, turn = options.get("correct_from"), options.get("failure_turn")
    correcting = path is not None or turn is not None
    if correcting and (
        not path
        or type(turn) is not int
        or turn < 1
        or not options.get("parent_episode_id")
        or len(options.get("question") or []) != 1
        or options.get("teacher")
        or options.get("actor")
        or options.get("views")
        or options.get("mode", "autonomous") != "autonomous"
    ):
        raise ValueError(
            "纠偏需要原题、原场次和失败轮次，沿用原视角，不指定角色或接手条件"
        )
    after = options.get("handoff_after")
    teacher = options.get("teacher")
    on_error = options.get("handoff_on_error", False)
    if type(on_error) is not bool:
        raise ValueError("handoff_on_error must be boolean")
    if not teacher:
        if (
            on_error
            or after is not None
            or options.get("teacher_effort")
            or options.get("teacher_endpoint")
        ):
            raise ValueError("请指定接手的教师模型")
        return
    if options.get("actor") != "student" or not isinstance(teacher, str):
        raise ValueError("教师接手需要学生先操作")
    if teacher == options.get("model"):
        raise ValueError("请为学生和教师选择不同的模型")
    rounds = options.get("rounds", 12)
    if on_error and after is not None:
        raise ValueError("教师纠偏与按轮次接手不能同时启用")
    if type(rounds) is not int or not 2 <= rounds <= 999:
        raise ValueError("请为学生和教师各留至少一轮，总轮数不超过 999")
    if not on_error and (type(after) is not int or not 1 <= after < rounds):
        raise ValueError("按轮次接手时，学生操作轮数须大于零且小于总轮数")


def correction_trigger(action, feedback):
    """An explicit failure receipt, never a warning, a dry run or the final verdict."""
    if (
        not feedback.get("error")
        or feedback.get("preview")
        or not isinstance(action, str)
        or not action.strip()
    ):
        return None
    if action.strip().split(maxsplit=1)[0] in {"check", "plan", "stop"}:
        return None
    return "execution_error" if feedback["ticks"] > 0 else "rejection"
