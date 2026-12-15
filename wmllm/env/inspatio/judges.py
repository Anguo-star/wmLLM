"""Trusted task conditions for the PiPER workcell. No simulator imports or reward weights."""

from dataclasses import replace

PLACE = "retail_lift_release_park@v1"
HOLD = "retail_hold@v1"


def placed(grade):
    return bool(
        grade.success
        and grade.metrics["lift_ok"]
        and grade.metrics["park_ok"]
        and grade.metrics["placed_in_bin"]
    )


def held(grade):
    # The upstream lift_ok records the BEST window, even after a subsequent drop.
    return grade.metrics["end_hold_s"] >= 0.5 and grade.metrics["final_lift_mm"] >= 80


# A manifest selects a known rule, never executable code or a reward value.
RULES = {
    PLACE: ({"object": "active_product", "container": "basket"}, placed),
    HOLD: ({"object": "active_product", "state": "held"}, held),
}


def task_success(grade, judge_ref):
    _, check = RULES[judge_ref]
    return bool(grade.safety_passed and not grade.safety_violations and check(grade))


def lift_task(task):
    """Use the same registered layout for a different goal, with a distinct identity."""
    if task.init_kwargs["judge_ref"] != PLACE:
        raise ValueError("Expected a retail placement task")
    side = {"left": "左", "right": "右"}[task.init_kwargs["regime"].removeprefix("public_")]
    return replace(
        task,
        task_id=f"{task.task_id}-hold",
        instruction=f"把{side}边的商品抓起并保持，暂不移向篮子。",
        init_kwargs={**task.init_kwargs, "goal": dict(RULES[HOLD][0]), "judge_ref": HOLD},
    )
