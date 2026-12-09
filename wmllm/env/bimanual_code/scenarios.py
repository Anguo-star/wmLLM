"""Four canonical bimanual rigid/articulated counterfactual benchmark scenarios.

1. `handover_reorient`: Far-left peg -> center handover & affordance reorientation -> far-right socket.
2. `hold_and_pull`: Stabilize lightweight cabinet top with left arm while right arm pulls drawer open.
3. `obstacle_deconfliction`: Clear red obstacle blocking target tray before placing green block, avoiding midline collision.
4. `simultaneous_lift`: Synchronized dual-arm balanced grasp & lift of wide heavy beam without gravity torque topple.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from wmllm.api.causal import BimanualSkill

from .engine import HeadlessTrossenEngine, SceneObjectSpec

SCENARIO_NAMES: tuple[str, ...] = (
    "handover_reorient",
    "hold_and_pull",
    "obstacle_deconfliction",
    "simultaneous_lift",
)


@dataclass(frozen=True)
class CounterfactualBranchSpec:
    """One counterfactual intervention branch to test & explain physical failure mechanisms."""

    branch_id: str
    category: str
    skills: tuple[BimanualSkill, ...]
    expected_failure_code: str


@dataclass(frozen=True)
class ScenarioInstance:
    """Complete procedural instance of one bimanual counterfactual scenario."""

    scenario_name: str
    seed: int
    instruction: str
    objects: tuple[SceneObjectSpec, ...]
    table_rgba: tuple[float, float, float, float]
    nominal_skills: tuple[BimanualSkill, ...]
    counterfactual_branches: tuple[CounterfactualBranchSpec, ...]
    perturbation_step_idx: int
    perturbation_obj: str
    perturbation_delta_cm: tuple[float, float, float]


def _rand_table_rgba(rng: random.Random) -> tuple[float, float, float, float]:
    r = round(rng.uniform(0.76, 0.90), 3)
    g = round(r - rng.uniform(0.01, 0.05), 3)
    b = round(g - rng.uniform(0.01, 0.06), 3)
    return (r, g, b, 1.0)


def build_scenario_instance(scenario_name: str, seed: int = 0) -> ScenarioInstance:
    """Procedurally sample a physically valid bimanual scene instance with exact ground-truth anchors."""
    if scenario_name not in SCENARIO_NAMES:
        raise ValueError(f"Unknown scenario {scenario_name!r}; expected one of {SCENARIO_NAMES}")
    rng = random.Random(seed)
    table_rgba = _rand_table_rgba(rng)

    if scenario_name == "handover_reorient":
        rod_x = round(rng.uniform(14.0, 20.0), 1)
        rod_y = round(rng.uniform(68.5, 74.0), 1)  # far_left: unreachable by right arm!
        sock_x = round(rng.uniform(14.0, 20.0), 1)
        sock_y = round(rng.uniform(17.5, 23.0), 1)  # far_right: unreachable by left arm!
        xfer_x = round(0.5 * (rod_x + sock_x), 1)
        xfer_y = 45.8

        objects = (
            SceneObjectSpec(
                name="blue_rod",
                shape="rod",
                pos_m=(rod_x / 100.0, rod_y / 100.0, 0.020),
                size_m=(0.016, 0.080, 0.016),  # 16 cm long along Y
                rgba=(0.18, 0.44, 0.86, 1.0),
                tip_rgba=(0.96, 0.56, 0.12, 1.0),
                mass_kg=0.14,
            ),
            SceneObjectSpec(
                name="target_socket",
                shape="socket",
                pos_m=(sock_x / 100.0, sock_y / 100.0, 0.022),
                size_m=(0.042, 0.095, 0.022),
                rgba=(0.86, 0.78, 0.24, 1.0),
                static=True,
            ),
        )
        # Left end of blue_rod is at rod_y + 0.72*8.0 = rod_y + 5.8 cm; center is rod_y; insert_tip is rod_y + 6.4 cm
        #Wait: in engine._part_offset_m: left_end is +0.72*hy, right_end is -0.72*hy, insert_tip is +0.80*hy!
        # Let's rotate blue_rod yaw=pi so `insert_tip` points toward -Y (right side) and `left_end` handle is at +Y!
        objects = (
            SceneObjectSpec(
                name="blue_rod",
                shape="rod",
                pos_m=(rod_x / 100.0, rod_y / 100.0, 0.020),
                size_m=(0.016, 0.080, 0.016),
                rgba=(0.18, 0.44, 0.86, 1.0),
                tip_rgba=(0.96, 0.56, 0.12, 1.0),
                mass_kg=0.14,
                yaw_rad=3.141592653589793,
            ),
            objects[1],
        )
        # With yaw=pi: `right_end` is at rod_y + 5.8 cm (closer to left arm base Y=91.5 cm),
        # `center` is at rod_y, and `insert_tip` points toward -Y (rod_y - 6.4 cm, toward target_socket).
        # Left arm grasps `right_end`, leaving `center` free on the -Y side for right arm handover
        # and keeping `insert_tip` unobstructed for socket insertion!
        grasp_y = round(rod_y + 5.8, 1)
        nominal = (
            BimanualSkill(kind="grasp", arm="left", target="blue_rod", pos_cm=(rod_x, grasp_y, 2.5), part="right_end", axis="y"),
            BimanualSkill(kind="handover", arm="left", to_arm="right", target="blue_rod", pos_cm=(xfer_x, xfer_y, 14.0), part="center", axis="y"),
            BimanualSkill(kind="place", arm="right", target="target_socket", pos_cm=(sock_x, sock_y, 3.0), axis="y"),
        )
        cfs = (
            CounterfactualBranchSpec(
                branch_id="cf_right_direct_unreachable",
                category="kinematic_reachability",
                skills=(BimanualSkill(kind="grasp", arm="right", target="blue_rod", pos_cm=(rod_x, rod_y, 2.5), part="center", axis="y"),),
                expected_failure_code="IK_UNREACHABLE",
            ),
            CounterfactualBranchSpec(
                branch_id="cf_center_grasp_handover_blocked",
                category="affordance_blocking",
                skills=(
                    BimanualSkill(kind="grasp", arm="left", target="blue_rod", pos_cm=(rod_x, rod_y, 2.5), part="center", axis="y"),
                    BimanualSkill(kind="handover", arm="left", to_arm="right", target="blue_rod", pos_cm=(xfer_x, xfer_y, 14.0), part="center", axis="y"),
                ),
                expected_failure_code="AFFORDANCE_BLOCKED",
            ),
            CounterfactualBranchSpec(
                branch_id="cf_insert_tip_blocked_at_socket",
                category="affordance_blocking",
                skills=(
                    BimanualSkill(kind="grasp", arm="left", target="blue_rod", pos_cm=(rod_x, grasp_y, 2.5), part="right_end", axis="y"),
                    BimanualSkill(kind="handover", arm="left", to_arm="right", target="blue_rod", pos_cm=(xfer_x, xfer_y, 14.0), part="insert_tip", axis="y"),
                    BimanualSkill(kind="place", arm="right", target="target_socket", pos_cm=(sock_x, sock_y, 3.0), axis="y"),
                ),
                expected_failure_code="AFFORDANCE_BLOCKED",
            ),
        )
        return ScenarioInstance(
            scenario_name=scenario_name,
            seed=seed,
            instruction="Transfer the blue rod from the far-left table into the far-right yellow socket with its orange insert tip unobstructed.",
            objects=objects,
            table_rgba=table_rgba,
            nominal_skills=nominal,
            counterfactual_branches=cfs,
            perturbation_step_idx=0,
            perturbation_obj="blue_rod",
            perturbation_delta_cm=(3.8, -4.0, 0.0),
        )

    if scenario_name == "hold_and_pull":
        cab_x = round(rng.uniform(16.0, 21.0), 1)
        cab_y = round(rng.uniform(46.0, 50.0), 1)
        # Cabinet half-extents: hx=6.5cm, hy=7.5cm, hz=4.5cm -> top at Z=9.0cm, handle at Y = cab_y - 7.5 - 1.8 = cab_y - 9.3cm
        handle_y = round(cab_y - 9.3, 1)
        objects = (
            SceneObjectSpec(
                name="drawer_box",
                shape="drawer_cabinet",
                pos_m=(cab_x / 100.0, cab_y / 100.0, 0.045),
                size_m=(0.065, 0.075, 0.045),
                rgba=(0.36, 0.42, 0.52, 1.0),
                mass_kg=0.38,
                friction=(0.20, 0.01, 0.002),
                hinge_travel_m=0.11,
                hinge_damping=4.5,
            ),
        )
        hold_sk = BimanualSkill(
            kind="hold_stabilize",
            arm="left",
            target="drawer_box",
            pos_cm=(cab_x, round(cab_y + 2.5, 1), 9.0),
            part="top_rim",
            axis="-z",
        )
        pull_sk = BimanualSkill(
            kind="articulate",
            arm="right",
            target="drawer_handle",
            pos_cm=(cab_x, handle_y, 4.8),
            part="handle",
            axis="-y",
            delta_cm=(0.0, -9.5, 0.0),
        )
        nominal = (BimanualSkill(kind="simultaneous", left=hold_sk, right=pull_sk),)
        cfs = (
            CounterfactualBranchSpec(
                branch_id="cf_pull_without_hold_slips",
                category="missing_bimanual_stabilization",
                skills=(pull_sk,),
                expected_failure_code="BASE_SLIPPED",
            ),
            CounterfactualBranchSpec(
                branch_id="cf_sequential_release_before_pull",
                category="missing_bimanual_stabilization",
                skills=(hold_sk, pull_sk),
                expected_failure_code="BASE_SLIPPED",
            ),
            CounterfactualBranchSpec(
                branch_id="cf_left_arm_pull_unreachable_handle",
                category="kinematic_reachability",
                skills=(
                    BimanualSkill(
                        kind="articulate",
                        arm="left",
                        target="drawer_handle",
                        pos_cm=(cab_x, 20.0, 4.8),
                        part="handle",
                        axis="-y",
                        delta_cm=(0.0, -9.5, 0.0),
                    ),
                ),
                expected_failure_code="IK_UNREACHABLE",
            ),
        )
        return ScenarioInstance(
            scenario_name=scenario_name,
            seed=seed,
            instruction="Open the drawer of the lightweight cabinet by at least 7 cm without letting the cabinet housing slide.",
            objects=objects,
            table_rgba=table_rgba,
            nominal_skills=nominal,
            counterfactual_branches=cfs,
            perturbation_step_idx=0,
            perturbation_obj="drawer_box",
            perturbation_delta_cm=(3.5, 2.5, 0.0),
        )

    if scenario_name == "obstacle_deconfliction":
        zone_x = round(rng.uniform(15.0, 20.0), 1)
        zone_y = round(rng.uniform(43.5, 47.5), 1)
        cube_x = round(rng.uniform(15.0, 20.0), 1)
        cube_y = round(rng.uniform(62.0, 67.0), 1)

        objects = (
            SceneObjectSpec(
                name="yellow_tray",
                shape="socket",
                pos_m=(zone_x / 100.0, zone_y / 100.0, 0.016),
                size_m=(0.048, 0.048, 0.016),
                rgba=(0.92, 0.80, 0.22, 1.0),
                static=True,
            ),
            SceneObjectSpec(
                name="red_obstacle",
                shape="box",
                pos_m=(zone_x / 100.0, zone_y / 100.0, 0.032),
                size_m=(0.026, 0.026, 0.024),
                rgba=(0.86, 0.24, 0.22, 1.0),
                mass_kg=0.16,
            ),
            SceneObjectSpec(
                name="green_cube",
                shape="box",
                pos_m=(cube_x / 100.0, cube_y / 100.0, 0.024),
                size_m=(0.022, 0.022, 0.022),
                rgba=(0.20, 0.74, 0.36, 1.0),
                mass_kg=0.11,
            ),
        )
        clear_sk = BimanualSkill(
            kind="push_clear",
            arm="right",
            target="red_obstacle",
            pos_cm=(zone_x, zone_y, 3.2),
            part="center",
            axis="-y",
            delta_cm=(0.0, -15.0, 0.0),
        )
        grasp_sk = BimanualSkill(
            kind="grasp",
            arm="left",
            target="green_cube",
            pos_cm=(cube_x, cube_y, 2.4),
            part="center",
            axis="-z",
        )
        place_sk = BimanualSkill(
            kind="place",
            arm="left",
            target="yellow_tray",
            pos_cm=(zone_x, zone_y, 2.8),
            axis="-z",
        )
        nominal = (clear_sk, grasp_sk, place_sk)
        cfs = (
            CounterfactualBranchSpec(
                branch_id="cf_place_without_clearing_obstacle",
                category="workspace_deconfliction",
                skills=(grasp_sk, place_sk),
                expected_failure_code="TARGET_ZONE_OCCUPIED",
            ),
            CounterfactualBranchSpec(
                branch_id="cf_midline_simultaneous_collision",
                category="workspace_deconfliction",
                skills=(
                    grasp_sk,
                    BimanualSkill(kind="simultaneous", left=place_sk, right=clear_sk),
                ),
                expected_failure_code="ARM_ARM_COLLISION",
            ),
            CounterfactualBranchSpec(
                branch_id="cf_right_arm_grasp_far_left_cube",
                category="kinematic_reachability",
                skills=(
                    BimanualSkill(kind="grasp", arm="right", target="green_cube", pos_cm=(cube_x, 73.0, 2.4), part="center", axis="-z"),
                ),
                expected_failure_code="IK_UNREACHABLE",
            ),
        )
        return ScenarioInstance(
            scenario_name=scenario_name,
            seed=seed,
            instruction="Clear the red obstacle out of the yellow tray and place the green cube cleanly inside the yellow tray.",
            objects=objects,
            table_rgba=table_rgba,
            nominal_skills=nominal,
            counterfactual_branches=cfs,
            perturbation_step_idx=1,
            perturbation_obj="green_cube",
            perturbation_delta_cm=(3.6, -3.5, 0.0),
        )

    # scenario_name == "simultaneous_lift"
    beam_x = round(rng.uniform(16.0, 21.0), 1)
    beam_y = round(rng.uniform(44.5, 47.0), 1)
    # 38 cm wide beam (`hy = 0.19 m`): left_end at beam_y + 0.72*19 = beam_y + 13.7 cm (~59.5 cm),
    # right_end at beam_y - 13.7 cm (~32.1 cm).
    left_end_y = round(beam_y + 13.7, 1)
    right_end_y = round(beam_y - 13.7, 1)

    objects = (
        SceneObjectSpec(
            name="balance_beam",
            shape="beam",
            pos_m=(beam_x / 100.0, beam_y / 100.0, 0.022),
            size_m=(0.022, 0.190, 0.018),
            rgba=(0.56, 0.34, 0.78, 1.0),
            mass_kg=0.68,
        ),
    )
    l_grasp = BimanualSkill(
        kind="grasp",
        arm="left",
        target="balance_beam",
        pos_cm=(beam_x, left_end_y, 2.4),
        part="left_end",
        axis="-z",
    )
    r_grasp = BimanualSkill(
        kind="grasp",
        arm="right",
        target="balance_beam",
        pos_cm=(beam_x, right_end_y, 2.4),
        part="right_end",
        axis="-z",
    )
    nominal = (BimanualSkill(kind="simultaneous", left=l_grasp, right=r_grasp),)
    cfs = (
        CounterfactualBranchSpec(
            branch_id="cf_single_left_arm_torque_topple",
            category="torque_balance",
            skills=(l_grasp,),
            expected_failure_code="TORQUE_TOPPLED",
        ),
        CounterfactualBranchSpec(
            branch_id="cf_single_right_arm_torque_topple",
            category="torque_balance",
            skills=(r_grasp,),
            expected_failure_code="TORQUE_TOPPLED",
        ),
        CounterfactualBranchSpec(
            branch_id="cf_unbalanced_center_and_end_grasp",
            category="torque_balance",
            skills=(
                BimanualSkill(
                    kind="simultaneous",
                    left=BimanualSkill(kind="grasp", arm="left", target="balance_beam", pos_cm=(beam_x, beam_y, 2.4), part="center", axis="-z"),
                    right=r_grasp,
                ),
            ),
            expected_failure_code="TORQUE_TOPPLED",
        ),
    )
    return ScenarioInstance(
        scenario_name=scenario_name,
        seed=seed,
        instruction="Lift the heavy purple balance beam horizontally above 13 cm while keeping its tilt below 12 degrees.",
        objects=objects,
        table_rgba=table_rgba,
        nominal_skills=nominal,
        counterfactual_branches=cfs,
        perturbation_step_idx=0,
        perturbation_obj="balance_beam",
        perturbation_delta_cm=(3.5, 0.0, 0.0),
    )


def evaluate_scenario_goal(engine: HeadlessTrossenEngine, instance: ScenarioInstance) -> tuple[bool, float, dict[str, Any]]:
    """Evaluate exact physical task completion and stage progress `[0.0, 1.0]` in headless MuJoCo."""
    ws = engine.build_world_state()
    obj_by_name = {o.name: o for o in ws.objects}
    rels = set(ws.relations)

    if instance.scenario_name == "handover_reorient":
        rod = obj_by_name["blue_rod"]
        in_socket = ("blue_rod", "inside", "target_socket") in rels
        progress = 0.0
        if rod.held_by == "left":
            progress = 0.35
        elif rod.held_by == "right":
            progress = 0.70
        if in_socket and rod.held_by == "none":
            progress = 1.0
        return (progress >= 1.0), progress, {"in_socket": in_socket, "rod_zone": rod.zone}

    if instance.scenario_name == "hold_and_pull":
        open_cm = engine.drawer_open_cm()
        cab_init = instance.objects[0].pos_m
        cab_now = obj_by_name["drawer_box"].pos_cm or (0.0, 0.0, 0.0)
        slip_cm = ((cab_now[0] - cab_init[0] * 100.0) ** 2 + (cab_now[1] - cab_init[1] * 100.0) ** 2) ** 0.5
        ok = open_cm >= 6.5 and slip_cm < 3.0
        progress = min(1.0, max(0.0, open_cm / 7.0)) * (1.0 if slip_cm < 3.0 else 0.25)
        return ok, round(progress, 4), {"drawer_open_cm": open_cm, "cabinet_slip_cm": round(slip_cm, 2)}

    if instance.scenario_name == "obstacle_deconfliction":
        obs_blocking = ("red_obstacle", "blocking", "yellow_tray") in rels
        cube_inside = ("green_cube", "inside", "yellow_tray") in rels
        cube_held = obj_by_name["green_cube"].held_by != "none"
        progress = 0.0
        if not obs_blocking:
            progress += 0.4
        if cube_held and not obs_blocking:
            progress = max(progress, 0.7)
        if cube_inside and not obs_blocking:
            progress = 1.0
        return (cube_inside and not obs_blocking), round(progress, 4), {
            "obstacle_cleared": not obs_blocking,
            "cube_inside": cube_inside,
        }

    # simultaneous_lift
    beam = obj_by_name["balance_beam"]
    z_cm = (beam.pos_cm or (0.0, 0.0, 0.0))[2]
    tilt = engine.object_tilt_deg("balance_beam")
    ok = beam.held_by == "both" and z_cm >= 12.5 and tilt < 12.0
    progress = min(1.0, max(0.0, (z_cm - 2.2) / 11.0)) if (beam.held_by == "both" and tilt < 12.0) else 0.0
    return ok, round(progress, 4), {"beam_z_cm": z_cm, "tilt_deg": tilt, "held_by": beam.held_by}
