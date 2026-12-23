"""PiPER contact diagnostics. Use a dedicated process for each audited simulation."""

from contextlib import contextmanager
from dataclasses import replace

import mujoco as mj
import numpy as np
from r2s2r.code_policy.evaluate import load_policy

from .judges import PLACE, task_success
from .physics import reset_case, settled, stable, surface


@contextmanager
def contacts(env):
    """Measure every item contact in this isolated offline process."""
    b = env._bundle
    table = b.model.geom("table_collision").id
    phase = [None]
    record = {}
    min_distance = {"gripper": 0.0, "table": 0.0, "bin": 0.0}
    peak = 0.0
    detail = {}
    impact = {}
    deep = 0
    # Sample every integrator step through the one-second grade window. The
    # diagnostic runs alone in this process and restores mj_step even on failure.
    physics_step = mj.mj_step

    def sample(model, data, nstep=1):
        for _ in range(nstep):
            sample_step(model, data)

    def sample_step(model, data):
        nonlocal peak, detail, deep
        physics_step(model, data)
        if not data.ncon:
            return
        ids = data.contact.geom
        pairs = model.geom_bodyid[ids]
        which = np.nonzero((pairs == b.item_bid).any(axis=1) & (data.contact.dist < 0))[0]
        depth = 0.0
        for k in which:
            side = int(pairs[k, 0] == b.item_bid)
            other = ids[k, side]
            name = model.body(pairs[k, side]).name
            kind = (
                "table"
                if other == table
                else "bin"
                if pairs[k, side] == b.bin_bid
                else "gripper"
                if "gripper" in name
                else "other"
            )
            dist = float(data.contact.dist[k] * 1000)
            if dist < min_distance.get(kind, 0.0):
                min_distance[kind] = dist
                impact[kind] = {
                    "geom": model.geom(other).name,
                    "step": env._step_idx - 1,
                    "phase": phase[0],
                }
            if kind == "gripper":
                depth = min(depth, dist)
                if depth < peak:
                    peak = depth
                    detail = {
                        "actor": name,
                        "geom": model.geom(other).name,
                        "time": round(float(data.time), 4),
                        "step": env._step_idx - 1,
                        "phase": phase[0],
                    }
        deep += int(depth < -2)

    mj.mj_step = sample
    try:
        yield record, phase
    finally:
        mj.mj_step = physics_step
        record.update(
            contact_mm={k: round(v, 4) for k, v in min_distance.items()},
            impact=impact,
            peak=detail,
            deep_substeps=deep,
        )


def trial(root, contract, env, c, variant, actions):
    env.list_regimes("dev")
    obs = reset_case(env, c) if "partition" in c else env.reset(c["regime"], c["seed"])
    b = env._bundle
    m, d = b.model, b.data
    # Intervene after reset so identical initial state and commands are compared.
    if variant.startswith("dt"):
        m.opt.timestep = float(variant[2:]) / 1000
    if variant.startswith("mass"):
        factor = int(variant[4:]) / 100
        m.body_mass[b.item_bid] *= factor
        m.body_inertia[b.item_bid] *= factor
        tmp = mj.MjData(m)
        mj.mj_setConst(m, tmp)
        mj.mj_forward(m, d)
    pts = surface(b)
    start_xy = (pts.min(0)[:2] + pts.max(0)[:2]) / 2
    xy_err = float(np.linalg.norm(start_xy - c["item_xy_m"]) * 1000)
    table = m.geom("table_collision").id
    table_z = d.geom_xpos[table, 2] + m.geom_size[table, 2]
    initial_gap = float((pts[:, 2].min() - table_z) * 1000)
    if variant == "reference":
        policy, _ = load_policy("policies/qwen_pickbin.py", root, env.task_info())
        policy.reset(env.task_info())
    try:
        with contacts(env) as (contact, phase):
            for step in range(contract["evaluation"]["max_episode_steps"]):
                if variant == "reference":
                    a = policy.act(obs)
                    actions.append(a)
                else:
                    a = actions[step]
                    if variant == "open":
                        a = replace(
                            a,
                            gripper_targets={
                                s: contract["robot"]["gripper"]["max_opening_m"]
                                for s in contract["robot"]["sides"]
                            },
                        )
                phase[0] = a.metadata.get("phase")
                obs, done = env.step(a)
                if done or (variant != "reference" and step + 1 == len(actions)):
                    break
            grade = env.grade()
    finally:
        if variant == "reference":
            policy.close()
    test, later, drift = settled(b)
    return {
        "completed": task_success(grade, PLACE) and stable(test, later, drift),
        "failure": grade.failure_reason,
        "violations": grade.safety_violations,
        "steps": obs.step,
        "case": c["case_id"],
        "variant": variant,
        "success": grade.success,
        "safe": grade.safety_passed,
        "lift": grade.metrics["lift_ok"],
        "park": grade.metrics["park_ok"],
        "start_xy_mm": round(xy_err, 4),
        "start_gap_mm": round(initial_gap, 4),
        **contact,
        "settled": test,
        "extra_second": later,
        "dt_ms": round(m.opt.timestep * 1000, 4),
        "drift_mm": round(drift, 4),
    }
