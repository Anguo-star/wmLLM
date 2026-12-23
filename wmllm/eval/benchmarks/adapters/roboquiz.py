"""Static shared questions do not require Isaac."""

from ..availability import isaac, path_check, runtime, unavailable
from ..types import CatalogNode

GROUPS = {
    "vqa3": ("A5 · 三维几何", "A6 · 二维指向", "C4 · 抓放区域"),
    "t1": ("ID", "V", "S", "B", "REC"),
    "t3": ("Simulation Deployment",),
}


def nodes(protocol, parent):
    return [CatalogNode(group.split()[0], group, "group") for group in GROUPS[protocol]]


def environment_checks(env_id):
    repo = runtime() / "simulators/roboquiz"
    items = [
        path_check("RoboQuiz", repo),
        path_check("e2rua", runtime() / "envs/roboquiz/bin/e2rua"),
    ]
    if env_id == "roboquiz-vqa":
        items.append(path_check("VQA Bank v3", runtime() / "assets/roboquiz/vqa3"))
    else:
        items.extend(isaac("5.1"))
        items.append(path_check("simulator", repo / "simulator"))
    return tuple(items)


def quick(protocol="vqa3", shared=None):
    vqa = protocol == "vqa3"
    items = (
        environment_checks("roboquiz-vqa" if vqa else "roboquiz-isaac51")
        if shared is None
        else shared
    )
    if vqa:
        guidance = "安装 Track 1 客户端，准备 VQA v3 题库、图像与有效标签，无需 Isaac。"
    else:
        guidance = "需支持 RTX 的主机、Isaac Sim 5.1、Isaac Lab、cuRobo 和执行场景。"
    return unavailable("roboquiz", protocol, "quick", items, guidance)
