"""Separate the frozen protocol from the full simulation footprint."""

import shutil
from dataclasses import replace

from ..availability import path_check, runtime, unavailable
from ..types import CatalogNode, CheckItem


def nodes(protocol, parent):
    return [CatalogNode("healthy", "Healthy", "condition", 900)] + [
        CatalogNode(f"{view}-{ratio}", f"{view} · {ratio}%", "condition", 900)
        for view in ("wrist", "external", "all")
        for ratio in (30, 45, 60)
    ]


def environment_checks(env_id):
    source = runtime() / "simulators/mail-bench"
    items = [
        path_check("MAIL-Bench", source / "docs/MAIL_BENCH_PROTOCOL.md"),
        path_check("Python", runtime() / "envs/mail-bench/bin/python"),
        path_check(
            "inventory",
            source / "data_inventory/robocasa_a07e365c958c4216cd6bbd5f30b47f09a65c6f00.json",
        ),
    ]
    zstd = shutil.which("zstd")
    items.extend(
        [
            CheckItem("zstd", bool(zstd), zstd or "缺少 zstd", "MISSING_RUNTIME", False),
            path_check("RoboCasa365", runtime() / "simulators/robocasa", False),
            path_check("RoboCasa assets · 24.07 GB", runtime() / "assets/robocasa", False),
        ]
    )
    return tuple(items)


def quick(protocol="protocol-core", shared=None):
    items = environment_checks("mail-bench") if shared is None else shared
    if protocol == "robocasa-full":
        items = [replace(c, required=True) for c in items]
    return unavailable(
        "mail-bench",
        protocol,
        "quick",
        items,
        "先准备冻结协议、900 场景及评分器。完整仿真需 zstd、RoboCasa365 的 24.07 GB 资产、EGL 和 mcr-policy-v1 服务。",
    )
