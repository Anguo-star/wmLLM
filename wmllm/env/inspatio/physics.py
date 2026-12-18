"""PiPER model binding, reset and independent geometry checks in the isolated runtime."""

import json
from hashlib import sha256

import mujoco as mj
import numpy as np
from r2s2r.code_policy.contract import load_contract

from . import task_dir
from .layouts import bind_manifest, digest

# One 50 Hz action contains exactly twenty substeps. Preserve the native default for dev.
STEP_MS = 1


def package(cfg, path=None, key=None):
    root = task_dir(cfg)
    for file, field in (("task_contract.yaml", "contract_sha256"), ("backend.py", "backend_sha256")):
        if sha256((root / file).read_bytes()).hexdigest() != cfg[field]:
            raise ValueError(f"Unverified task package: {file}")
    contract, _ = load_contract(root)
    ev = contract["evaluation"]
    data = (path or (root / ev["dev_case_manifest"])).read_bytes()
    if sha256(data).hexdigest() != (key or ev["dev_case_sha256"]):
        raise ValueError("Layout checksum mismatch")
    manifest = json.loads(data)
    if path:
        if manifest["scene"] != digest(cfg) or manifest["step_ms"] != STEP_MS:
            raise ValueError("Rebuild the batch for this scene and simulation step")
        bind_manifest(contract, path, manifest)
    return root, contract, manifest


def couple_servos(bundle):
    """Use the same discrete inertia for contacts and the PiPER position drives.

    For a direct PD drive with damping D, implicit velocity integration solves
    (M + dt D) dv = dt (tau - D v + J.T f). IMPLICITFAST computes contact f
    with M first. At a change of direction that can kick a grasped object out.
    Fold dt D into the joint diagonal once and use Euler to avoid counting
    it twice. This native console approximation assumes unsaturated motors.
    """
    m = bundle.model
    if getattr(bundle, "_servo_dt", None) == m.opt.timestep:
        return
    joints = m.actuator_trnid[:, 0]
    if not (
        m.opt.integrator == mj.mjtIntegrator.mjINT_IMPLICITFAST
        and np.all(m.actuator_trntype == mj.mjtTrn.mjTRN_JOINT)
        and np.all(m.actuator_dyntype == mj.mjtDyn.mjDYN_NONE)
        and np.all(m.actuator_gaintype == mj.mjtGain.mjGAIN_FIXED)
        and np.all(m.actuator_biastype == mj.mjtBias.mjBIAS_AFFINE)
        and np.all(m.actuator_gear[:, 0] == 1)
        and np.all(m.actuator_biasprm[:, 2] <= 0)
    ):
        raise ValueError("Expected the verified PiPER direct position drives")
    damping = -m.actuator_biasprm[:, 2]
    np.add.at(m.dof_armature, m.jnt_dofadr[joints], m.opt.timestep * damping)
    m.opt.integrator = mj.mjtIntegrator.mjINT_EULER
    mj.mj_setConst(m, bundle.data)
    bundle._servo_dt = m.opt.timestep


def reset_case(env, case, step_ms=STEP_MS):
    # The native backend caches models. Update constants before the 0.5 s settling
    # period, including on the first trial after a different mass/step was used.
    b = env._get_bundle(case["product"])
    model = b.model
    model.opt.timestep = step_ms / 1000
    # Only rigid product contacts. Higher-priority finger pads retain their own response.
    gids = [g for g in b.item_gids if model.geom_contype[g] or model.geom_conaffinity[g]]
    model.geom_solref[gids, 0] = case["contact_time_ms"] / 1000
    scale = case["perturbation"]["mass_scale"]
    model.body_mass[b.item_bid] = b.base_item_mass * scale
    model.body_inertia[b.item_bid] = b.base_item_inertia * scale
    mj.mj_setConst(model, b.data)
    return env.reset(case["regime"], case["seed"])


def settled(b):
    first = bounds(b)
    p = b.data.xpos[b.item_bid].copy()
    mj.mj_step(b.model, b.data, nstep=round(1 / b.model.opt.timestep))
    later = bounds(b)
    drift = float(np.linalg.norm(b.data.xpos[b.item_bid] - p) * 1000)
    return first, later, drift


def stable(first, later, drift):
    return first["inside"] and later["inside"] and drift <= 2


def surface(b):
    m, d = b.model, b.data
    # Collision vertices in world coordinates, independent of the upstream judge.
    clouds = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != b.item_bid or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        if m.geom_type[g] != mj.mjtGeom.mjGEOM_MESH:
            raise ValueError("Expected a mesh-based product")
        k = m.geom_dataid[g]
        i = m.mesh_vertadr[k]
        v = m.mesh_vert[i : i + m.mesh_vertnum[k]]
        clouds.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return np.concatenate(clouds)


def bounds(b):
    m, d = b.model, b.data
    pts = (surface(b) - d.xpos[b.bin_bid]) @ d.xmat[b.bin_bid].reshape(3, 3)
    walls = []
    floor = None
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != b.bin_bid or m.geom_type[g] != mj.mjtGeom.mjGEOM_BOX:
            continue
        name = m.geom(g).name
        if "Floor" in name:
            floor = m.geom_pos[g, 2] + m.geom_size[g, 2]
        elif "Wall" in name:
            a = 0 if "WallX" in name else 1
            w = m.geom_pos[g, a]
            walls.append(abs(w) - m.geom_size[g, a] - (np.sign(w) * pts[:, a]).max())
    if len(walls) != 4 or floor is None:
        raise ValueError("Expected four basket walls and a floor")
    gap = float((pts[:, 2].min() - floor) * 1000)
    edge = float(min(walls) * 1000)
    center = (pts.min(0) + pts.max(0)) * 500
    # Local acceptance tolerance for this workcell.
    return {
        "aabb_center_in_basket_mm": np.round(center, 4).tolist(),
        "wall_margin_mm": round(edge, 4),
        "floor_gap_mm": round(gap, 4),
        "inside": bool(edge >= -0.5 and abs(gap) <= 1.0),
    }
