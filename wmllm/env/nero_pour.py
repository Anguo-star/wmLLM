"""MuJoCo table, free hollow cups, friction-driven fingers and coarse granular rice.

All coordinates in this module are SI, quaternion interface xyzw.
No attachment, reset-to-target or scripted particle transfer during a rollout.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def vector(x):
    return " ".join(f"{v:.9g}" for v in x)


def particles(cfg, xy):
    radius = cfg["grain_radius_m"]
    dz = 2.05 * radius
    for k in range(cfg["layers"]):
        for u in range(-3, 4):
            for v in range(-3, 4):
                offset = np.array([u + (0.25 if k % 2 else -0.25), v]) * dz
                if np.linalg.norm(offset) < cfg["cup_radius_m"] - cfg["wall_m"] - radius - 0.001:
                    yield [*(xy + offset), cfg["wall_m"] + 0.001 + radius + k * dz]


def scene_xml(cfg, scene):
    h, r, w = cfg["cup_height_m"], cfg["cup_radius_m"], cfg["wall_m"]
    xml = [
        f"""<mujoco model="nero_pour">
    <compiler angle="radian"/>
    <option timestep="{cfg["dt"]}" gravity="0 0 -{cfg["gravity"]}" integrator="implicitfast"
            solver="Newton" iterations="12" tolerance="1e-7" cone="elliptic" impratio="2"/>
    <default><geom friction="{cfg["friction"]} 0.001 0.0001" solref=".009 1" solimp=".85 .95 .001" /></default>
    <worldbody>
    <geom name="table" type="plane" size=".7 .46 .01" rgba=".16 .22 .26 1"/>"""
    ]
    color_map = {"green": ".25 .77 .55", "red": ".95 .33 .37", "blue": ".3 .55 .96", "yellow": ".94 .76 .32"}
    for i, (xy, color) in enumerate(zip(scene["xy"], scene["colors"], strict=True)):
        rgb = color_map[color]
        xml.append(
            f'<geom type="cylinder" name="pad{i}" pos="{vector(scene["goals"][i])} .0001" size=".044 .0001" rgba="{rgb} 1" contype="0" conaffinity="0"/>'
        )
        mass = cfg["cup_mass_kg"]
        inertia = mass * np.array([r * r / 2 + h * h / 12] * 2 + [r * r])
        xml.append(f"""<body name="cup{i}" pos="{vector(xy)} {h / 2 + 0.0005}"><freejoint/>
            <inertial mass="{mass}" diaginertia="{vector(inertia)}" pos="0 0 0"/>
            <geom type="cylinder" size="{r} {w / 2}" pos="0 0 {(w - h) / 2}" rgba="{rgb} 1"/>""")
        n = 16
        for angle in np.arange(n) * 2 * np.pi / n:
            pos = [(r - w / 2) * np.cos(angle), (r - w / 2) * np.sin(angle), w / 2]
            xml.append(
                f'<geom type="box" size="{w / 2} {r * np.tan(np.pi / n)} {(h - w) / 2}" pos="{vector(pos)}" euler="0 0 {angle}" rgba="{rgb} 1"/>'
            )
        xml.append("</body>")
    for i, pos in enumerate(particles(cfg, np.array(scene["xy"][0]))):
        xml.append(f"""<body name="rice{i}" pos="{vector(pos)}"><freejoint/>
            <geom type="sphere" size="{cfg["grain_radius_m"]}" mass="{cfg["grain_mass_kg"]}" rgba=".97 .91 .72 1"/></body>""")
    welds = []
    for i in range(4):
        xml.append(f"""<body name="drive{i}" mocap="true" pos="{i * 0.1} 0 .6"/>
        <body name="padjaw{i}" pos="{i * 0.1} 0 .6"><freejoint/>
            <inertial mass=".06" pos="0 0 0" diaginertia=".00003 .00003 .00003"/>
            """)
        # A shallow V on each finger resists tangential rolling of the cylindrical cup.
        sign = (-1) ** i
        for side in (-1, 1):
            xml.append(f"""<geom type="box" size=".011 .014 .004" pos="{side * 0.010} 0 {-sign * 0.001}"
                euler="0 {sign * side * 0.27} 0" friction="{cfg["grip_friction"]} .002 .0002"
                priority="2" condim="4" solref=".005 1" rgba=".68 .71 .76 1"/>""")
        xml.append("</body>")
        welds.append(
            f'<weld body1="drive{i}" body2="padjaw{i}" solref=".009 1" solimp=".85 .93 .002" torquescale="1"/>'
        )
    return "".join(xml + ["</worldbody><equality>", *welds, "</equality></mujoco>"])


def inventory(cups, rotation, grains, cfg):
    delta = (grains[None] - cups[:, None]) @ rotation
    local = (np.linalg.norm(delta[:, :, :2], axis=2) < cfg["cup_radius_m"]) & (
        abs(delta[:, :, 2]) < cfg["cup_height_m"] / 2
    )
    counts = local.sum(axis=1)
    if np.any(local.sum(axis=0) > 1):
        raise RuntimeError("Overlapping cup volumes")
    return [*counts.tolist(), int(len(grains) - counts.sum())]


class Pour:
    def __init__(self, cfg, scene, initial):
        import mujoco as mj

        self.mj = mj
        self.cfg = cfg
        self.scene = scene
        self.xml = scene_xml(cfg, scene)
        self.model = m = mj.MjModel.from_xml_string(self.xml)
        self.data = d = mj.MjData(m)
        self.n = len(scene["colors"])
        self.cups = slice(1, 1 + self.n)
        self.rice = slice(1 + self.n, m.nbody - 8)
        self.jaw_ids = [m.body(f"padjaw{i}").id for i in range(4)]
        self.start = initial
        self.peak = np.zeros(self.n)
        self.touch = np.zeros((2, self.n), dtype=int)
        self.frames = []
        self.tick = 0
        self._set(*drives(initial[None]))
        for i, j in enumerate(self.jaw_ids):
            adr = m.jnt_qposadr[m.body_jntadr[j]]
            d.qpos[adr : adr + 3] = d.mocap_pos[i]
            d.qpos[adr + 3 : adr + 7] = d.mocap_quat[i]
        mj.mj_forward(m, d)
        mj.mj_step(m, d, nstep=round(0.3 / cfg["dt"]))
        self.capture()

    def _set(self, pos, quat):
        self.data.mocap_pos[:] = pos
        self.data.mocap_quat[:] = quat

    def capture(self):
        d = self.data
        xyz = d.xpos[self.cups]
        self.peak = np.maximum(self.peak, xyz[:, 2])
        active = np.zeros((4, self.n), dtype=bool)
        bodies = self.model.geom_bodyid[d.contact.geom]
        for i, b in enumerate(self.jaw_ids):
            both = bodies[(bodies == b).any(axis=1)]
            peers = both[(both >= 1) & (both <= self.n)]
            active[i, peers - 1] = True
        self.contacts = active[::2] & active[1::2]
        self.touch += self.contacts
        grains = d.xpos[self.rice]
        rotation = d.xmat[self.cups].reshape(-1, 3, 3)
        self.frames.append(
            {
                "time": round(self.tick / 20, 3),
                "cups": np.c_[xyz, d.xquat[self.cups]].round(5).tolist(),
                "jaws": np.c_[d.xpos[self.jaw_ids], d.xquat[self.jaw_ids]].round(5).tolist(),
                "grains": np.rint(grains * 1000).astype(int).tolist(),
                "counts": inventory(xyz, rotation, grains, self.cfg),
            }
        )

    def step_many(self, targets):
        d = self.data
        count = round(0.05 / self.cfg["dt"])
        track = np.concatenate([self.start[None], targets])
        t = np.arange(1, len(targets) * count + 1) / count
        pieces = []
        for i in (0, 1):
            arm = track[:, i]
            rot = Slerp(np.arange(len(track)), Rotation.from_quat(arm[:, 3:7]))(t).as_quat()
            xyz = np.column_stack([np.interp(t, np.arange(len(track)), v) for v in arm.T[[0, 1, 2, 7]]])
            pieces.append(np.c_[xyz[:, :3], rot, xyz[:, -1]])
        pos, quat = drives(np.stack(pieces, axis=1))
        for k in range(0, len(pos), count):
            for j in range(k, k + count):
                self._set(pos[j], quat[j])
                self.mj.mj_step(self.model, d)
            self.tick += 1
            if self.tick % 2 == 0:
                self.capture()
        self.start = targets[-1]

    def finish(self):
        self.mj.mj_step(self.model, self.data, nstep=round(0.75 / self.cfg["dt"]))
        self.tick += 15
        self.capture()
        if self.data.warning.number.any() or not np.isfinite(self.data.qpos).all():
            raise RuntimeError("Unstable MuJoCo simulation")
        last = self.frames[-1]
        h = self.cfg["cup_height_m"]
        cups = self.data.xpos[self.cups]
        limits = self.cfg["targets"]
        dist = np.linalg.norm(cups[:, :2] - self.scene["goals"], axis=1)
        tilt = np.degrees(np.arccos(self.data.xmat[self.cups, 8].clip(-1, 1)))
        counts = last["counts"]
        total = sum(counts)
        checks = {
            "grasped": bool(self.touch[1, 0] and np.all(self.touch[0, 1:] > 0)),
            "released": not self.contacts.any(),
            "lifted": bool(np.all(self.peak > h / 2 + 0.035)),
            "upright": bool(np.all(tilt < limits["max_tilt_deg"])),
            "placed": bool(
                np.all(dist < limits["coaster_tolerance_m"]) and np.all(abs(cups[:, 2] - h / 2) < 0.008)
            ),
            "received": bool(
                min(counts[1:-1]) >= total * limits["minimum_each_fraction"]
                and sum(counts[1:-1]) >= total * limits["minimum_total_fraction"]
            ),
            "spill": bool(counts[-1] <= total * limits["max_spill_fraction"]),
        }
        return {
            "checks": checks,
            "success": all(checks.values()),
            "grains": total,
            "remaining": counts[0],
            "received": counts[1:-1],
            "spilled": counts[-1],
            "final_xy": cups[:, :2].tolist(),
            "placement_mm": (dist * 1000).round(1).tolist(),
            "tilt_deg": tilt.round(2).tolist(),
            "lift_mm": ((self.peak - h / 2) * 1000).round(1).tolist(),
            "bilateral_contacts": self.touch.tolist(),
            "duration_s": last["time"],
        }


def drives(track):
    q = track[:, :, 3:7]
    axis = Rotation.from_quat(q.reshape(-1, 4)).as_matrix()[:, :, 2].reshape(-1, 2, 3)
    offset = axis * (0.004 + track[:, :, 7:8] / 2)
    xyz = track[:, :, :3]
    pos = np.stack([xyz + offset, xyz - offset], axis=2).reshape(-1, 4, 3)
    return pos, np.repeat(q[:, :, [3, 0, 1, 2]], 2, axis=1)
