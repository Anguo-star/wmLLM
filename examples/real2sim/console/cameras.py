"""Camera discovery and geometry checks. IDs are stable, frame order is not."""

import numpy as np
from scipy.spatial.transform import Rotation

# Only the PiPER adapter supplies these defaults. Other cameras may be image-only.
VIEWS = {"front": "正面", "left_wrist": "左腕", "right_wrist": "右腕"}
MOUNTS = {"front": "fixed", "left_wrist": "left", "right_wrist": "right"}


def layout(obs, task=None):
    """An explicit mapping is also an allowlist. Never infer mounts from the image."""
    mounts = getattr(task, "metadata", {}).get("camera_mounts")
    if mounts is not None:
        if not isinstance(mounts, dict) or not all(
            isinstance(k, str) and k and (v is None or isinstance(v, str))
            for k, v in mounts.items()
        ):
            raise ValueError("camera_mounts 应为相机名与安装位置的映射")
        return mounts
    roles = (
        obs.camera_roles()
        if hasattr(obs, "camera_roles")
        else getattr(obs, "cameras", VIEWS)
    )
    return {k: MOUNTS.get(k) for k in roles}


def read(obs, name):
    try:
        cam = obs.get_camera(name)
    except (KeyError, TimeoutError):
        return None
    rgb = getattr(cam, "rgb", None)
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        return None
    return cam


def calibrated(cam):
    k, t = getattr(cam, "K", None), getattr(cam, "T_world_optical", None)
    return (
        np.shape(k) == (3, 3)
        and np.shape(t) == (4, 4)
        and np.isfinite(k).all()
        and np.isfinite(t).all()
        and k[0, 0] > 0
        and k[1, 1] > 0
        and abs(np.linalg.det(k)) > 1e-9
        and np.allclose(t[3], [0, 0, 0, 1])
        and np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-4)
        and np.linalg.det(t[:3, :3]) > 0
    )


def rgbd(cam):
    depth = getattr(cam, "depth_m", None)
    return (
        calibrated(cam)
        and np.shape(depth) == cam.rgb.shape[:2]
        and np.any(np.isfinite(depth) & (depth > 0)).item()
    )


def describe(cam, mount, arms):
    """Compare moving cameras in the tool frame, fixed cameras in the world frame."""
    if cam is None:
        return {"mount": mount}
    spec = {"mount": mount, "size": list(cam.rgb.shape[1::-1])}
    if not calibrated(cam) or (mount != "fixed" and mount not in arms):
        return spec
    pose = cam.T_world_optical
    if mount in arms:
        arm = arms[mount]
        tool = np.eye(4)
        tool[:3, :3] = Rotation.from_quat(arm.quaternion_xyzw).as_matrix()
        tool[:3, 3] = np.asarray(arm.position_mm) / 1000
        pose = np.linalg.solve(tool, pose)
    spec.update(K=cam.K.tolist(), pose=pose.tolist(), depth=rgbd(cam))
    return spec


def snapshot(obs, mounts, arms):
    cameras = {}
    for name, mount in mounts.items():
        cam = read(obs, name)
        spec = describe(cam, mount, arms)
        cameras[name] = spec
    return cameras


def matches(reference, current):
    return (
        reference.get("mount") == current.get("mount")
        and reference.get("size") == current.get("size")
        and "K" in reference
        and "K" in current
        and np.allclose(reference["K"], current["K"], rtol=1e-5)
        and np.allclose(reference["pose"], current["pose"], atol=1e-3, rtol=0)
    )
