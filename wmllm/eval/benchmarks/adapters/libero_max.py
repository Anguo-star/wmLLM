"""Pair catalog and component diagnostics. Never import external Plus checkouts."""

from .. import libero_runtime
from ..availability import path_check, runtime, unavailable
from ..types import CatalogNode, CheckItem

EVENTS = (
    "target_relocation",
    "receptacle_relocation",
    "camera_shift",
    "sensor_noise_onset",
    "illumination_switch",
    "visual_theme_switch",
    "distractor_burst",
    "obstacle_insertion",
)


def nodes(protocol, parent):
    return [
        CatalogNode(event, event, "event", 100 if protocol == "lite" else 1000) for event in EVENTS
    ]


def environment_checks(env_id):
    sim = runtime() / "simulators"
    locations = libero_runtime.locations("plus")
    plus = locations.root if locations.root.exists() else locations.local
    ref = plus / "REVISION"
    if not ref.is_file():
        ref = plus / ".git/refs/heads/main"
    revision = ref.read_text().strip() if ref.is_file() else "未检测到 main"
    return (
        path_check("Python", runtime() / "envs/libero-max-py310/bin/python"),
        CheckItem("Plus revision", revision == locations.info["revision"], revision),
        path_check("Plus assets", locations.assets),
        path_check("Plus BDDL", plus / "libero/libero/bddl_files"),
        path_check("Plus initial states", plus / "libero/libero/init_files"),
        path_check("PRO", sim / "libero-pro"),
        path_check("PRO assets", runtime() / "assets/libero-max/pro"),
    )


def quick(protocol="lite", shared=None):
    filename = "lite/libero_max_lite.json" if protocol == "lite" else "max8000"
    assets = environment_checks("libero-max") if shared is None else shared
    items = [path_check("MAX", runtime() / "simulators/libero-max/benchmark" / filename), *assets]
    return unavailable(
        "libero-max",
        protocol,
        "quick",
        items,
        "需安装锁定版 MAX、Plus 和 PRO，校验 BDDL、初始状态和资产。Plus 与 PRO 需独立进程和配对执行器。",
    )
