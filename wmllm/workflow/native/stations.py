"""Optional scenes using the same measured-state and camera RPC as offline tests."""

import math
import os
from dataclasses import replace
from pathlib import Path

from wmllm.api.types import ActionChunk, TaskSpec
from wmllm.env import create_env
from wmllm.real2sim import discover_mujoco_python, inspatio_runtime

from . import motion

TROSSEN = {
    "dual_bin_sort": (
        "双箱分拣",
        "左手拿蓝块，右手拿橙块，同时拿起后分别放入同色盒子。",
    ),
    "obstacle_deconfliction": ("清障入盘", "把红块移出黄色托盘，再把绿块放入盘中。"),
    "hold_and_pull": ("开抽屉", "稳住柜体，拉开抽屉至少 7 厘米，保持柜体不滑动。"),
    "handover_reorient": (
        "交接与转向",
        "双手交接蓝杆，调整方向后放入右侧黄色槽，露出橙色端头。",
    ),
    "simultaneous_lift": (
        "双手抬杆",
        "双手把紫色平衡杆抬到 13 厘米以上，倾角小于 12 度。",
    ),
}
ROBOTWIN = {
    "click_bell": ("按铃", "按下桌上的铃。"),
    "place_container_plate": ("容器放盘", "把容器放到盘子上并松开。"),
    "open_laptop": ("打开笔记本", "打开桌上的笔记本电脑。"),
}
CAMERAS = {
    "cam_high": "俯视",
    "cam_low": "低机位",
    "cam_left_wrist": "左腕",
    "cam_right_wrist": "右腕",
    "head_camera": "头部",
    "left_camera": "左腕",
    "right_camera": "右腕",
}
FINEART = Path(__file__).resolve().parents[3] / "examples/real2sim/fineart_yellow_bin/task.jsonl"


def available():
    """Discover local assets without importing a physics engine or reserving a GPU."""
    urdf = Path(
        os.getenv("WM_TROSSEN_URDF")
        or inspatio_runtime()
        / "assets/fineart_geometry_20261130/trossen_dual_arm_SA.urdf"
    )
    python = discover_mujoco_python()
    if python and Path(python).is_file() and urdf.expanduser().is_file():
        options = {
            "render_init": True,
            "render_steps": True,
            "render_width": 480,
            "render_height": 270,
        }
        for name, (title, goal) in TROSSEN.items():
            yield TaskSpec(
                name,
                goal,
                "bimanual_code",
                seed=42121,
                init_kwargs=dict(options, scenario_name=name),
                metadata={"title": title},
            )
        if FINEART.is_file():
            t = next(TaskSpec.iter_manifest(FINEART))
            yield replace(
                t,
                instruction="用右手把黄块放进右侧分拣箱并松开。",
                init_kwargs=dict(t.init_kwargs, render_init=True, render_steps=True),
                metadata={"title": "黄块入箱"},
            )
    from wmllm.env.robotwin.env import discover_robotwin_runtime

    py, root = discover_robotwin_runtime()
    if not (
        py
        and root
        and Path(py).is_file()
        and Path(root, "assets/objects").is_dir()
        and Path("/dev/nvidiactl").exists()
        and os.getenv("CUDA_VISIBLE_DEVICES", "0") not in ("", "-1")
    ):
        return
    for name, (title, goal) in ROBOTWIN.items():
        if Path(root, "envs", name + ".py").is_file():
            yield TaskSpec(
                name,
                goal,
                "robotwin",
                seed=42121,
                init_kwargs={"interactive": True},
                metadata={"title": title},
            )


def uses_rpc(task):
    return task.env_name in ("robotwin", "bimanual_code", "fineart_replay")


def scene_info(task):
    if task.env_name == "robotwin":
        return {
            "group": "RoboTwin · SAPIEN",
            "name": task.metadata.get("title", task.task_id),
            "probe": False,
            "note": "每轮末保持 0.4 秒再读数。开度按单指行程显示。",
        }
    if task.env_name in ("bimanual_code", "fineart_replay"):
        group = "FineART" if task.env_name == "fineart_replay" else "Trossen"
        return {
            "group": group + " · MuJoCo",
            "name": task.metadata.get("title", task.task_id),
            "probe": False,
            "note": "辅助仿真，开度按单指行程显示。适合看动作顺序与协作。",
        }
    info = {"group": "PiPER · MuJoCo", "probe": True}
    product, _, side = task.task_id.partition("-")
    labels = {
        "obj_000022": "饮料罐",
        "obj_000010": "绿瓶口香糖",
        "obj_000002": "牛奶盒",
        "obj_000009": "巧克力棒",
        "obj_000017": "盒装香皂",
    }
    if product in labels and side in ("left", "right"):
        info["name"] = labels[product] + (" · 左侧" if side == "left" else " · 右侧")
    return info


class ObservationError(RuntimeError):
    """The required synchronous camera set was unavailable."""


class Station:
    """Drive one waypoint at a time. Report the observed state even after partial execution."""

    def __init__(self, task):
        self.controlled = (task.env_name == "bimanual_code" and
                           task.init_kwargs.get("judge_ref") is not None)
        self.robotwin = task.env_name == "robotwin"
        self.opening = 45 if self.robotwin else 44
        self.env = create_env(
            task.env_name, **({"timeout_s": 360} if self.robotwin else {})
        )

    def reset(self, task):
        self.obs = self.env.reset(task)
        self.sides = tuple(self.obs.arms)
        return self.obs

    def frame(self, views=None):
        frames = {f.camera: f for f in self.obs.frames if f.image_base64}
        names = list(frames) if views is None else views
        if not names or not set(names) <= frames.keys():
            if self.controlled:
                raise ObservationError("评测相机缺帧")
            raise ValueError("未收到所选相机的画面，请重新选择视角")
        frame = {
            # Atomic RPCs need not supply per-camera timestamps. Never relabel a
            # known stale camera as a current view, even if another camera is fresh.
            "images": {
                k: frames[k].image_base64
                for k in names
                if frames[k].timestamp_s is None
                or math.isclose(
                    frames[k].timestamp_s, self.obs.timestamp_s, abs_tol=1e-6
                )
            },
            "views": {k: CAMERAS.get(k, k) for k in names},
            "step": self.obs.step_index,
            "time": round(self.obs.timestamp_s, 3),
            "grip": {s: round(a.carriage_mm, 2) for s, a in self.obs.arms.items()},
        }

        if self.controlled and (
            set(frame["images"]) != set(names)
            or sum(f.camera in names for f in self.obs.frames) != len(names)
        ):
            raise ObservationError("评测相机帧缺失、重复或时间不同步")
        return frame

    def finalize(self):
        return self.env.finalize()

    def execute(self, rows, held, checkpoint, samples, emit, views, on_waypoint=None):
        # No hidden path or retry. Relative commands are based on the latest measurements.
        for i, row in enumerate(rows, 1):
            checkpoint()
            # SAPIEN keeps the drive target. Reissuing it would add a gripper trajectory.
            batch, desired = motion.batch(
                [row], self.obs.arms, {} if self.robotwin else held
            )
            action = (
                ActionChunk.from_batch(batch, metadata={"settle": True})
                if self.robotwin and i == len(rows)
                else batch
            )
            result = self.env.step(action)
            self.obs = result.observation
            if result.executed_steps:
                held.update(desired)
                samples.append(
                    {"step": self.obs.step_index, "actual": motion.state(self.obs.arms)}
                )
            if result.execution_error or not result.executed_steps:
                reason = "控制器拒绝执行" if self.controlled else result.execution_error or "未执行"
                return f"第 {i} 个目标点，{reason}", result.truncated
            if result.truncated:
                return (f"第 {i + 1} 个目标点起未执行" if i < len(rows) else ""), True
            if i < len(rows):
                frame = self.frame(views)
                emit("frame", **frame)
                if on_waypoint is not None:
                    on_waypoint(i, frame)
        return "", False

    def close(self):
        self.env.close()


def preview(task, views=None):
    worker = Station(task)
    try:
        worker.reset(task)
        return worker.frame(views)
    finally:
        worker.close()
