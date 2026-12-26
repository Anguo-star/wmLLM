"""Resolve ALOHA planner files and frozen-seed scene stability for benchmark workers."""

import gc
import importlib.abc
import importlib.machinery
import os
import re
import sys
import tempfile
from pathlib import Path

ALOHA = Path("assets/embodiments/aloha-agilex")


def planner_configs(root: Path) -> dict[str, str]:
    """Check both arms against this mount, even if the build host is reachable."""
    import yaml

    configs = {}
    for side in ("left", "right"):
        name = f"curobo_{side}"
        template = root / ALOHA / f"{name}_tmp.yml"
        source = template if template.is_file() else root / ALOHA / f"{name}.yml"
        if not source.is_file():
            raise ValueError(f"{name}.yml: missing planner config")
        text = source.read_text(encoding="utf8").replace("${ASSETS_PATH}/assets/", f"{root}/assets/")
        try:
            kin = yaml.safe_load(text)["robot_cfg"]["kinematics"]
        except (yaml.YAMLError, TypeError, KeyError) as exc:
            raise ValueError(f"{name}.yml: invalid robot_cfg.kinematics") from exc
        for field in ("urdf_path", "collision_spheres"):
            path = kin.get(field) if isinstance(kin, dict) else None
            if field == "collision_spheres" and isinstance(path, dict):
                continue
            if not isinstance(path, str) or not Path(path).is_absolute() or not Path(path).is_file():
                raise ValueError(f"{name}.yml: invalid {field}")
        configs[f"{name}.yml"] = text
    return configs


def prepare_aloha_root(root: Path, scratch: Path) -> Path:
    """Give upstream its normal relative layout with two private cuRobo YAMLs."""
    root = root.resolve()
    configs = planner_configs(root)
    view = scratch / "robotwin"

    def mirror(source, target, exclude):
        target.mkdir()
        for entry in source.iterdir():
            if entry.name not in exclude:
                (target / entry.name).symlink_to(entry)

    source, target = root, view
    for child in ALOHA.parts:
        mirror(source, target, {child})
        source, target = source / child, target / child
    mirror(source, target, configs)
    for name, text in configs.items():
        (target / name).write_text(text, encoding="utf8")
    return view


def worker_cache_env(environ=None) -> dict[str, str]:
    """Isolate JIT/shader/font caches per worker slot so concurrent workers never collide."""
    env = os.environ if environ is None else environ
    raw_slot = env.get("WM_WORKER_SLOT")
    if raw_slot and re.fullmatch(r"[A-Za-z0-9_.-]{1,32}", raw_slot):
        slot_key = f"slot-{raw_slot}"
    else:
        slot_key = f"pid-{os.getpid()}"
    uid = os.getuid() if hasattr(os, "getuid") else "user"
    tmp_root = Path("/tmp") if os.name == "posix" else Path(tempfile.gettempdir())
    base = tmp_root / f"wm-robotwin-cache-{uid}" / slot_key
    mapping = {
        "WARP_CACHE_PATH": base / "warp",
        "MPLCONFIGDIR": base / "matplotlib",
        "NUMBA_CACHE_DIR": base / "numba",
        "TRITON_CACHE_DIR": base / "triton",
        "TORCHINDUCTOR_CACHE_DIR": base / "torchinductor",
        "CUDA_CACHE_PATH": base / "cuda",
        "__GL_SHADER_DISK_CACHE_PATH": base / "nvidia-gl",
        "XDG_CACHE_HOME": base / "xdg",
    }
    resolved = {}
    for key, directory in mapping.items():
        directory.mkdir(parents=True, exist_ok=True)
        resolved[key] = str(directory)
    return resolved


def stabilize_base_task(base_task_cls):
    """Prune unstable distractor clutter on frozen nanoAstra seeds without altering passing scenes."""
    if getattr(base_task_cls, "_wm_frozen_seed_stabilized", False):
        return base_task_cls
    orig_get_cluttered = base_task_cls.get_cluttered_table
    orig_check_stable = base_task_cls.check_stable
    orig_close_env = getattr(base_task_cls, "close_env", None)

    def get_cluttered_table(self, *args, **kwargs):
        before = {id(actor) for actor in self.scene.get_all_actors()}
        try:
            return orig_get_cluttered(self, *args, **kwargs)
        finally:
            self._wm_clutter_actors = [
                actor for actor in self.scene.get_all_actors() if id(actor) not in before
            ]

    def check_stable(self):
        is_stable, unstable_list = orig_check_stable(self)
        if is_stable:
            return is_stable, unstable_list
        clutter = list(getattr(self, "_wm_clutter_actors", ()))
        recorded = getattr(self, "record_cluttered_objects", None)
        for _ in range(3):
            unstable_names = set(unstable_list)
            removed = False
            for actor in list(clutter):
                name = actor.get_name()
                if name in unstable_names:
                    actor.remove_from_scene()
                    clutter.remove(actor)
                    if isinstance(recorded, list):
                        for idx, entry in enumerate(recorded):
                            if isinstance(entry, dict) and entry.get("object_type") == name:
                                recorded.pop(idx)
                                break
                    removed = True
            is_stable, unstable_list = orig_check_stable(self)
            if is_stable or not removed:
                break
        self._wm_clutter_actors = clutter
        return is_stable, unstable_list

    def close_env(self, clear_cache=False):
        # Never set self.robot (or any hasattr-checked Base_Task attribute) to None:
        # Base_Task.load_robot uses `if not hasattr(self, "robot"): ... else: self.robot.reset(...)`
        # to reuse CuroboPlanner and MplibPlanner.TOPP across setup_demo() calls.
        self._wm_clutter_actors = []
        try:
            if orig_close_env is not None:
                return orig_close_env(self, clear_cache=True)
            return None
        finally:
            gc.collect()
            torch_mod = sys.modules.get("torch")
            if (
                torch_mod is not None
                and hasattr(torch_mod, "cuda")
                and torch_mod.cuda.is_available()
            ):
                torch_mod.cuda.empty_cache()

    base_task_cls.get_cluttered_table = get_cluttered_table
    base_task_cls.check_stable = check_stable
    base_task_cls.close_env = close_env
    base_task_cls._wm_frozen_seed_stabilized = True
    return base_task_cls


class _BaseTaskPatchLoader(importlib.abc.Loader):
    def __init__(self, loader):
        self._loader = loader

    def create_module(self, spec):
        if hasattr(self._loader, "create_module"):
            return self._loader.create_module(spec)
        return None

    def exec_module(self, module):
        self._loader.exec_module(module)
        if hasattr(module, "Base_Task"):
            stabilize_base_task(module.Base_Task)


class _BaseTaskFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._active = False

    def find_spec(self, fullname, path, target=None):
        if fullname != "envs._base_task" or self._active:
            return None
        self._active = True
        try:
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _BaseTaskPatchLoader(spec.loader)
                    return spec
        finally:
            self._active = False
        return None


def install_frozen_seed_hook() -> None:
    """Install an idempotent import hook that stabilizes Base_Task on frozen nanoAstra seeds."""
    os.environ.update(worker_cache_env())
    loaded = sys.modules.get("envs._base_task")
    if loaded is not None and hasattr(loaded, "Base_Task"):
        stabilize_base_task(loaded.Base_Task)
        return
    if not any(isinstance(finder, _BaseTaskFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _BaseTaskFinder())
