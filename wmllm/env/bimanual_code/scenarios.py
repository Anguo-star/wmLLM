"""Four canonical bimanual rigid/articulated counterfactual benchmark scenarios.

1. `handover_reorient`: Far-left peg -> center handover & affordance reorientation -> far-right socket.
2. `hold_and_pull`: Stabilize lightweight cabinet top with left arm while right arm pulls drawer open.
3. `obstacle_deconfliction`: Clear red obstacle blocking target tray before placing green block, avoiding midline collision.
4. `simultaneous_lift`: Synchronized dual-arm balanced grasp & lift of wide heavy beam without gravity torque topple.
"""

from __future__ import annotations

import math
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
    # Sample realistic matte robotics workbench finishes (FineART green mat, warm birch wood, slate gray; never clipping white).
    palette = (
        (0.24, 0.39, 0.31),  # matte FineART ESD green mat
        (0.46, 0.41, 0.35),  # matte warm workbench wood
        (0.35, 0.38, 0.42),  # matte neutral slate gray
    )
    base_r, base_g, base_b = rng.choice(palette)
    jitter = rng.uniform(-0.025, 0.025)
    return (
        round(min(0.55, max(0.18, base_r + jitter)), 3),
        round(min(0.55, max(0.18, base_g + jitter)), 3),
        round(min(0.55, max(0.18, base_b + jitter)), 3),
        1.0,
    )


def _half_span_decoy(val: float, lo: float, hi: float) -> float:
    """Return a uniform-distribution-preserving spatial decoy shifted by exact `0.5 * (hi - lo)`."""
    span = hi - lo
    return round(lo + ((val - lo + 0.5 * span) % span), 1)


def _inward_delta(val: float, lo: float, hi: float, mag: float) -> float:
    """Direct perturbation toward workspace box interior so edge seeds never leave reach or camera FOV."""
    mid = 0.5 * (lo + hi)
    return -abs(mag) if val > mid else abs(mag)


def build_scenario_instance(scenario_name: str, seed: int = 0) -> ScenarioInstance:
    """Procedurally sample a physically valid bimanual scene instance with exact ground-truth anchors."""
    if scenario_name not in SCENARIO_NAMES:
        raise ValueError(f"Unknown scenario {scenario_name!r}; expected one of {SCENARIO_NAMES}")
    rng = random.Random(seed)
    table_rgba = _rand_table_rgba(rng)

    if scenario_name == "handover_reorient":
        rx_lo, rx_hi = 16.6, 23.6
        ry_lo, ry_hi = 64.0, 69.5  # far_left (hypot >= 66.1 cm > 62.5 cm from right base): unreachable by right arm!
        sx_lo, sx_hi = 16.0, 23.5
        sy_lo, sy_hi = 18.5, 25.5  # far_right (hypot >= 67.9 cm > 62.5 cm from left base): unreachable by left arm!

        rod_x = round(rng.uniform(rx_lo, rx_hi), 1)
        rod_y = round(rng.uniform(ry_lo, ry_hi), 1)
        sock_x = round(rng.uniform(sx_lo, sx_hi), 1)
        sock_y = round(rng.uniform(sy_lo, sy_hi), 1)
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
                yaw_rad=3.141592653589793,
            ),
            SceneObjectSpec(
                name="target_socket",
                shape="socket",
                pos_m=(sock_x / 100.0, sock_y / 100.0, 0.022),
                size_m=(0.066, 0.132, 0.022),
                rgba=(0.86, 0.78, 0.24, 1.0),
                static=True,
            ),
        )
        # With yaw=pi: `right_end` is at rod_y + 5.8 cm (closer to left arm base Y=91.5 cm),
        # `center` is at rod_y, and `insert_tip` points toward -Y (rod_y - 6.4 cm, toward target_socket).
        grasp_y = round(rod_y + 5.8, 1)
        nominal = (
            BimanualSkill(kind="grasp", arm="left", target="blue_rod", pos_cm=(rod_x, grasp_y, 2.5), part="right_end", axis="y"),
            BimanualSkill(kind="handover", arm="left", to_arm="right", target="blue_rod", pos_cm=(xfer_x, xfer_y, 14.0), part="center", axis="y"),
            BimanualSkill(kind="place", arm="right", target="target_socket", pos_cm=(sock_x, sock_y, 4.8), axis="y"),
        )
        rod_x_d = _half_span_decoy(rod_x, rx_lo, rx_hi)
        rod_y_d = _half_span_decoy(rod_y, ry_lo, ry_hi)
        sock_x_d = _half_span_decoy(sock_x, sx_lo, sx_hi)
        sock_y_d = _half_span_decoy(sock_y, sy_lo, sy_hi)
        xfer_x_d = round(0.5 * (rod_x_d + sock_x_d), 1)
        grasp_y_d = round(rod_y_d + 5.8, 1)

        cfs = (
            CounterfactualBranchSpec(
                branch_id="cf_right_direct_unreachable",
                category="kinematic_reachability",
                skills=(BimanualSkill(kind="grasp", arm="right", target="blue_rod", pos_cm=(rod_x, rod_y, 2.5), part="center", axis="y"),),
                expected_failure_code="IK_UNREACHABLE",
            ),
            CounterfactualBranchSpec(
                branch_id="cf_insert_tip_blocked_at_socket",
                category="affordance_blocking",
                skills=(
                    BimanualSkill(kind="grasp", arm="left", target="blue_rod", pos_cm=(rod_x, grasp_y, 2.5), part="right_end", axis="y"),
                    BimanualSkill(kind="handover", arm="left", to_arm="right", target="blue_rod", pos_cm=(xfer_x, xfer_y, 14.0), part="insert_tip", axis="y"),
                    BimanualSkill(kind="place", arm="right", target="target_socket", pos_cm=(sock_x, sock_y, 4.8), axis="y"),
                ),
                expected_failure_code="AFFORDANCE_BLOCKED",
            ),
            CounterfactualBranchSpec(
                branch_id="cf_visual_pose_misaligned",
                category="visual_grounding",
                skills=(
                    BimanualSkill(kind="grasp", arm="left", target="blue_rod", pos_cm=(rod_x_d, grasp_y_d, 2.5), part="right_end", axis="y"),
                    BimanualSkill(kind="handover", arm="left", to_arm="right", target="blue_rod", pos_cm=(xfer_x_d, xfer_y, 14.0), part="center", axis="y"),
                    BimanualSkill(kind="place", arm="right", target="target_socket", pos_cm=(sock_x_d, sock_y_d, 4.8), axis="y"),
                ),
                expected_failure_code="MISSED_GRASP",
            ),
        )
        p_dx = _inward_delta(rod_x, rx_lo, rx_hi, 2.8)
        p_dy = _inward_delta(rod_y, ry_lo, ry_hi, 2.2)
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
            perturbation_delta_cm=(p_dx, p_dy, 0.0),
        )

    if scenario_name == "hold_and_pull":
        cx_lo, cx_hi = 11.5, 26.5
        cy_lo, cy_hi = 42.5, 52.5
        cab_x = round(rng.uniform(cx_lo, cx_hi), 1)
        cab_y = round(rng.uniform(cy_lo, cy_hi), 1)
        handle_y = round(cab_y - 10.6, 1)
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
            delta_cm=(0.0, -10.0, 0.0),
        )
        nominal = (BimanualSkill(kind="simultaneous", left=hold_sk, right=pull_sk),)

        cab_x_d = _half_span_decoy(cab_x, cx_lo, cx_hi)
        cab_y_d = _half_span_decoy(cab_y, cy_lo, cy_hi)
        hold_sk_d = BimanualSkill(
            kind="hold_stabilize",
            arm="left",
            target="drawer_box",
            pos_cm=(cab_x_d, round(cab_y_d + 2.5, 1), 9.0),
            part="top_rim",
            axis="-z",
        )
        pull_sk_d = BimanualSkill(
            kind="articulate",
            arm="right",
            target="drawer_handle",
            pos_cm=(cab_x_d, round(cab_y_d - 10.6, 1), 4.8),
            part="handle",
            axis="-y",
            delta_cm=(0.0, -10.0, 0.0),
        )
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
                branch_id="cf_visual_pose_misaligned",
                category="visual_grounding",
                skills=(BimanualSkill(kind="simultaneous", left=hold_sk_d, right=pull_sk_d),),
                expected_failure_code="MISSED_HOLD",
            ),
        )
        p_dx = _inward_delta(cab_x, cx_lo, cx_hi, 3.6)
        p_dy = _inward_delta(cab_y, cy_lo, cy_hi, 3.0)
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
            perturbation_delta_cm=(p_dx, p_dy, 0.0),
        )

    if scenario_name == "obstacle_deconfliction":
        zx_lo, zx_hi = 12.0, 24.5
        zy_lo, zy_hi = 42.0, 50.0
        qx_lo, qx_hi = 12.0, 24.5
        qy_lo, qy_hi = 58.0, 65.0

        zone_x = round(rng.uniform(zx_lo, zx_hi), 1)
        zone_y = round(rng.uniform(zy_lo, zy_hi), 1)
        cube_x = round(rng.uniform(qx_lo, qx_hi), 1)
        cube_y = round(rng.uniform(qy_lo, qy_hi), 1)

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

        zone_x_d = _half_span_decoy(zone_x, zx_lo, zx_hi)
        zone_y_d = _half_span_decoy(zone_y, zy_lo, zy_hi)
        cube_x_d = _half_span_decoy(cube_x, qx_lo, qx_hi)
        cube_y_d = _half_span_decoy(cube_y, qy_lo, qy_hi)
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
                branch_id="cf_visual_pose_misaligned",
                category="visual_grounding",
                skills=(
                    BimanualSkill(
                        kind="push_clear",
                        arm="right",
                        target="red_obstacle",
                        pos_cm=(zone_x_d, zone_y_d, 3.2),
                        part="center",
                        axis="-y",
                        delta_cm=(0.0, -15.0, 0.0),
                    ),
                    BimanualSkill(
                        kind="grasp",
                        arm="left",
                        target="green_cube",
                        pos_cm=(cube_x_d, cube_y_d, 2.4),
                        part="center",
                        axis="-z",
                    ),
                    BimanualSkill(
                        kind="place",
                        arm="left",
                        target="yellow_tray",
                        pos_cm=(zone_x_d, zone_y_d, 2.8),
                        axis="-z",
                    ),
                ),
                expected_failure_code="MISSED_PUSH",
            ),
        )
        p_dx = _inward_delta(cube_x, qx_lo, qx_hi, 3.6)
        p_dy = _inward_delta(cube_y, qy_lo, qy_hi, 3.4)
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
            perturbation_delta_cm=(p_dx, p_dy, 0.0),
        )

    # scenario_name == "simultaneous_lift"
    bx_lo, bx_hi = 13.5, 25.5
    by_lo, by_hi = 41.5, 50.0
    beam_x = round(rng.uniform(bx_lo, bx_hi), 1)
    beam_y = round(rng.uniform(by_lo, by_hi), 1)
    # 38 cm wide beam (`hy = 0.19 m`): left_end at beam_y + 0.72*19 = beam_y + 13.7 cm,
    # right_end at beam_y - 13.7 cm.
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

    beam_x_d = _half_span_decoy(beam_x, bx_lo, bx_hi)
    beam_y_d = _half_span_decoy(beam_y, by_lo, by_hi)
    l_grasp_d = BimanualSkill(
        kind="grasp",
        arm="left",
        target="balance_beam",
        pos_cm=(beam_x_d, round(beam_y_d + 13.7, 1), 2.4),
        part="left_end",
        axis="-z",
    )
    r_grasp_d = BimanualSkill(
        kind="grasp",
        arm="right",
        target="balance_beam",
        pos_cm=(beam_x_d, round(beam_y_d - 13.7, 1), 2.4),
        part="right_end",
        axis="-z",
    )
    cfs = (
        CounterfactualBranchSpec(
            branch_id="cf_single_left_arm_torque_topple",
            category="torque_balance",
            skills=(l_grasp,),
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
        CounterfactualBranchSpec(
            branch_id="cf_visual_pose_misaligned",
            category="visual_grounding",
            skills=(BimanualSkill(kind="simultaneous", left=l_grasp_d, right=r_grasp_d),),
            expected_failure_code="MISSED_GRASP",
        ),
    )
    p_dx = _inward_delta(beam_x, bx_lo, bx_hi, 3.6)
    p_dy = _inward_delta(beam_y, by_lo, by_hi, 2.8)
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
        perturbation_delta_cm=(p_dx, p_dy, 0.0),
    )


def _compute_approach_progress(
    engine: HeadlessTrossenEngine,
    targets_by_arm: dict[str, tuple[float, float, float] | None],
) -> float:
    """Pure-physics EE-to-object distance reduction in `[0.0, 1.0]` relative to initial pose (0 expert action GT)."""
    init_pos = engine.initial_arm_positions_cm()
    curr_arms = engine.arm_states()
    scores: list[float] = []
    for side, tgt in targets_by_arm.items():
        if tgt is None or side not in init_pos or side not in curr_arms:
            continue
        cur_cm = tuple(v / 10.0 for v in curr_arms[side].position_mm)
        d0 = math.dist(init_pos[side], tgt)
        dt = math.dist(cur_cm, tgt)
        if d0 > 1e-3:
            scores.append(max(0.0, min(1.0, (d0 - dt) / max(5.0, d0))))
    if not scores:
        return 0.0
    return round(sum(scores) / len(scores), 4)


def build_recovery_skills_from_world_state(
    instance: ScenarioInstance,
    world_state_dict: dict[str, Any],
) -> tuple[BimanualSkill, ...]:
    """Construct the physically grounded recovery skill sequence from the settled post-perturbation `WorldState`."""
    objs = {o["name"]: o for o in world_state_dict.get("objects", []) if isinstance(o, dict) and "name" in o}

    if instance.scenario_name == "handover_reorient":
        rod_pos = objs["blue_rod"]["pos_cm"]
        sock_pos = objs["target_socket"]["pos_cm"]
        rod_x, rod_y = round(float(rod_pos[0]), 1), round(float(rod_pos[1]), 1)
        sock_x, sock_y = round(float(sock_pos[0]), 1), round(float(sock_pos[1]), 1)
        xfer_x = round(0.5 * (rod_x + sock_x), 1)
        grasp_y = round(rod_y + 5.8, 1)
        return (
            BimanualSkill(kind="grasp", arm="left", target="blue_rod", pos_cm=(rod_x, grasp_y, 2.5), part="right_end", axis="y"),
            BimanualSkill(kind="handover", arm="left", to_arm="right", target="blue_rod", pos_cm=(xfer_x, 45.8, 14.0), part="center", axis="y"),
            BimanualSkill(kind="place", arm="right", target="target_socket", pos_cm=(sock_x, sock_y, 4.8), axis="y"),
        )

    if instance.scenario_name == "hold_and_pull":
        cab_pos = objs["drawer_box"]["pos_cm"]
        cab_x, cab_y = round(float(cab_pos[0]), 1), round(float(cab_pos[1]), 1)
        handle_y = round(cab_y - 10.6, 1)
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
            delta_cm=(0.0, -10.0, 0.0),
        )
        return (BimanualSkill(kind="simultaneous", left=hold_sk, right=pull_sk),)

    if instance.scenario_name == "obstacle_deconfliction":
        tray_pos = objs["yellow_tray"]["pos_cm"]
        cube_pos = objs["green_cube"]["pos_cm"]
        zone_x, zone_y = round(float(tray_pos[0]), 1), round(float(tray_pos[1]), 1)
        cube_x, cube_y = round(float(cube_pos[0]), 1), round(float(cube_pos[1]), 1)
        rels = {tuple(r) for r in world_state_dict.get("relations", []) if isinstance(r, list | tuple) and len(r) == 3}
        skills_out: list[BimanualSkill] = []
        if ("red_obstacle", "blocking", "yellow_tray") in rels:
            obs_pos = objs["red_obstacle"]["pos_cm"]
            skills_out.append(
                BimanualSkill(
                    kind="push_clear",
                    arm="right",
                    target="red_obstacle",
                    pos_cm=(round(float(obs_pos[0]), 1), round(float(obs_pos[1]), 1), 3.2),
                    part="center",
                    axis="-y",
                    delta_cm=(0.0, -15.0, 0.0),
                )
            )
        skills_out.append(
            BimanualSkill(kind="grasp", arm="left", target="green_cube", pos_cm=(cube_x, cube_y, 2.4), part="center", axis="-z")
        )
        skills_out.append(
            BimanualSkill(kind="place", arm="left", target="yellow_tray", pos_cm=(zone_x, zone_y, 2.8), axis="-z")
        )
        return tuple(skills_out)

    # simultaneous_lift
    beam_pos = objs["balance_beam"]["pos_cm"]
    beam_x, beam_y = round(float(beam_pos[0]), 1), round(float(beam_pos[1]), 1)
    l_grasp = BimanualSkill(
        kind="grasp",
        arm="left",
        target="balance_beam",
        pos_cm=(beam_x, round(beam_y + 13.7, 1), 2.4),
        part="left_end",
        axis="-z",
    )
    r_grasp = BimanualSkill(
        kind="grasp",
        arm="right",
        target="balance_beam",
        pos_cm=(beam_x, round(beam_y - 13.7, 1), 2.4),
        part="right_end",
        axis="-z",
    )
    return (BimanualSkill(kind="simultaneous", left=l_grasp, right=r_grasp),)


def evaluate_scenario_goal(engine: HeadlessTrossenEngine, instance: ScenarioInstance) -> tuple[bool, float, dict[str, Any]]:
    """Evaluate exact physical task completion and stage progress `[0.0, 1.0]` in headless MuJoCo."""
    ws = engine.build_world_state()
    obj_by_name = {o.name: o for o in ws.objects}
    rels = set(ws.relations)

    if instance.scenario_name == "handover_reorient":
        rod = obj_by_name["blue_rod"]
        in_socket = ("blue_rod", "inside", "target_socket") in rels
        rp_m, R_rod = engine._body_pos_rot("obj_blue_rod")
        sp_m, _ = engine._body_pos_rot("obj_target_socket")
        tilt_deg = engine.object_tilt_deg("blue_rod")
        # Local +Y is the orange `insert_tip`; with `yaw=pi` it must point cleanly along -Y world (`R_rod[1, 1] < -0.75`)
        # and rest directly in contact with `geom_target_socket_floor` (`rp_m[2] <= sp_m[2] + 0.012`), rejecting occupant stacking!
        tip_oriented = (rod.major_axis == "y") and (tilt_deg < 15.0) and (float(R_rod[1, 1]) < -0.75)
        floor_contact = engine.has_socket_floor_contact("blue_rod", "target_socket")
        seated_depth_ok = floor_contact and (float(rp_m[2]) <= float(sp_m[2]) + 0.012)
        progress = 0.0
        if rod.held_by == "left":
            progress = 0.35
        elif rod.held_by == "right":
            progress = 0.70
        if in_socket and rod.held_by == "none" and tip_oriented and seated_depth_ok:
            progress = 1.0
        elif in_socket and rod.held_by == "none":
            progress = 0.45
        approach = _compute_approach_progress(engine, {"left": rod.pos_cm})
        return (progress >= 1.0), progress, {
            "in_socket": in_socket,
            "tip_oriented": tip_oriented,
            "floor_contact": floor_contact,
            "seated_depth_ok": seated_depth_ok,
            "rod_zone": rod.zone,
            "approach_progress": approach,
        }

    if instance.scenario_name == "hold_and_pull":
        open_cm = engine.drawer_open_cm()
        cab_anchor = engine.cabinet_anchor_xy_m("drawer_box")
        cab_ref_xy = cab_anchor if cab_anchor is not None else instance.objects[0].pos_m[:2]
        cab_now = obj_by_name["drawer_box"].pos_cm or (0.0, 0.0, 0.0)
        slip_cm = math.hypot(cab_now[0] - cab_ref_xy[0] * 100.0, cab_now[1] - cab_ref_xy[1] * 100.0)
        ok = open_cm >= 7.0 and slip_cm < 3.0
        progress = min(1.0, max(0.0, open_cm / 7.0)) * (1.0 if slip_cm < 3.0 else 0.25)
        handle_pos = obj_by_name["drawer_handle"].pos_cm if "drawer_handle" in obj_by_name else cab_now
        approach = _compute_approach_progress(engine, {"left": cab_now, "right": handle_pos})
        return ok, round(progress, 4), {
            "drawer_open_cm": open_cm,
            "cabinet_slip_cm": round(slip_cm, 2),
            "approach_progress": approach,
        }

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
        approach = _compute_approach_progress(
            engine,
            {
                "right": obj_by_name["red_obstacle"].pos_cm if obs_blocking else None,
                "left": obj_by_name["green_cube"].pos_cm,
            },
        )
        return (cube_inside and not obs_blocking), round(progress, 4), {
            "obstacle_cleared": not obs_blocking,
            "cube_inside": cube_inside,
            "approach_progress": approach,
        }

    # simultaneous_lift
    beam = obj_by_name["balance_beam"]
    beam_p = beam.pos_cm or (0.0, 0.0, 0.0)
    z_cm = beam_p[2]
    tilt = engine.object_tilt_deg("balance_beam")
    ok = beam.held_by == "both" and z_cm >= 13.0 and tilt < 12.0
    progress = min(1.0, max(0.0, (z_cm - 2.2) / 10.8)) if (beam.held_by == "both" and tilt < 12.0) else 0.0
    approach = (
        0.0
        if "balance_beam" in getattr(engine, "_stretch_dropped_objects", set())
        else _compute_approach_progress(
            engine,
            {
                "left": (beam_p[0], beam_p[1] + 13.7, beam_p[2]),
                "right": (beam_p[0], beam_p[1] - 13.7, beam_p[2]),
            },
        )
    )
    return ok, round(progress, 4), {
        "beam_z_cm": z_cm,
        "tilt_deg": tilt,
        "held_by": beam.held_by,
        "approach_progress": approach,
    }
