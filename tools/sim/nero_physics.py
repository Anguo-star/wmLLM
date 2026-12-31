"""Isolated MuJoCo worker. Inputs are plain numeric arrays and JSON."""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from wmllm.agent.rua import nero_transfer
from wmllm.env.nero_ik import JointReplay, OutsideWorkspace
from wmllm.env.nero_pour import Pour


def run(folder):
    spec = json.loads((folder / "scene.json").read_bytes())
    scene = spec["scene"]
    cfg = spec["config"]
    if spec["mode"] in ("cartesian", "ik"):
        env = Pour(cfg, scene, nero_transfer.initial(scene))
        control = spec["control"]
        try:
            joints = JointReplay(control["calibration"], control["servo"], env.start)
            usage = nero_transfer.execute(env, joints)
        except OutsideWorkspace as exc:
            usage = {"unreachable": str(exc)}
        else:
            usage["kinematics"] = joints.metrics()
            np.save(folder / "joints.npy", joints.targets, allow_pickle=False)
    else:
        track = np.load(folder / "tools.npy", allow_pickle=False)
        env = Pour(cfg, scene, track[0])
        env.step_many(track[1:])
        usage = spec["control"]
    result = env.finish()
    if spec["mode"] in ("cartesian", "ik"):
        result["checks"]["reachable"] = "unreachable" not in usage
        result["success"] = all(result["checks"].values())
    result.update(usage=usage, engine=mujoco.__version__)
    (folder / "table.xml").write_text(env.xml, encoding="utf-8")
    for name, value in (("frames", env.frames), ("result", result)):
        (folder / f"{name}.json").write_text(
            json.dumps(value, allow_nan=False, separators=(",", ":")), encoding="utf-8"
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
