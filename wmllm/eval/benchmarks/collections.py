"""L3 navigation. References are relative to their parent and carry only selection defaults."""

from . import manifest, registry
from .types import CollectionNode, require, wire


def group(key, title, *children, note=""):
    return CollectionNode(key, title, "group", children, description=note)


def ref(benchmark, protocol, title=None, **preset):
    key = preset.get("manifest", f"{benchmark}-{protocol}")
    return CollectionNode(
        key,
        title or registry.protocol(benchmark, protocol).name,
        "protocol",
        benchmark=benchmark,
        protocol=protocol,
        preset=preset or None,
    )


def fixed(key):
    item = manifest.spec(key)
    return ref(item.benchmark, item.protocol, item.title, manifest=key)


def planned(key, title, reason, count=None):
    return CollectionNode(key, title, "planned", description=reason, count=count)


def original(episodes):
    return tuple(
        ref("libero", s, f"{s} · 每任务 {episodes} 局", all=True, episodes=episodes)
        for s in registry.SUITES
    )


QUESTIONS = (
    ref("erqa", "official", "ERQA · 官方 400 题", all=True),
    ref("cv-bench", "test", "CV-Bench · 2,638 题", all=True),
    ref("mmmu", "validation", "MMMU · 900 题", all=True),
)
POINTING = planned("pointing", "2D Pointing", "二维指向能力，题库与坐标判分器待接入。", 438)
ABC = planned("ora-abc", "Ora ABC", "YAM 双臂跨本体评测，场景与连续控制执行器待接入。", 580)
PLUS = ref("libero", "libero_plus", "LIBERO-Plus · 全量 10,030 局", all=True)
INSPATIO = (ref("inspatio", "public-mujoco"), ref("inspatio", "official-isaac"))
EXTENSIONS = tuple(
    ref(b.id, p.id, f"{b.name} · {p.name}")
    for name in ("libero-max", "mail-bench", "roboquiz", "simpler")
    for b in (registry.spec(name),)
    for p in b.protocols
)

TRACK_B = (
    ref("track-b", "next_state"),
    ref("track-b", "counterfactual"),
    ref("track-b", "language_idm"),
    *(
        CollectionNode(
            f"postgrasp-{config}",
            f"B2 · 抓后{title}",
            "protocol",
            benchmark="track-b",
            protocol="postgrasp",
            preset={"config": config},
        )
        for config, title in (
            ("offline1", "单步离线"),
            ("offline3", "三步离线"),
            ("closed_loop", "闭环接管"),
        )
    ),
)

COLLECTIONS = (
    group(
        "open-lite",
        "开源评测集（简化版）",
        fixed("full500"),
        *original(50),
        fixed("sampled56"),
        *QUESTIONS,
        POINTING,
        planned(
            "ora-abc-lite",
            "Ora ABC · 简化抽样",
            "YAM 双臂跨本体评测，场景与连续控制执行器待接入。",
            29,
        ),
    ),
    group(
        "open-full",
        "开源评测集（完整版）",
        fixed("full500"),
        *original(50),
        PLUS,
        *QUESTIONS,
        POINTING,
        ABC,
        group(
            "open-extensions",
            "其他开源扩展",
            *EXTENSIONS,
            ref("robotwin", "official", "RoboTwin · XPolicyLab"),
            ref("erqa", "lmms_eval_0_7_4", "ERQA · lmms-eval 历史基线"),
        ),
    ),
    group(
        "own-suite",
        "自有评测集",
        CollectionNode("local", "本地题库", "catalog"),
        *INSPATIO,
        group(
            "track-b",
            "轨道 B · 统一语言空间",
            *TRACK_B,
            planned(
                "track-b-correction", "B2 · 自发纠错", "复用 v1 资产，待冻结纠错配对起点。", 64
            ),
            planned(
                "track-b-fast-think",
                "B2 · Fast / Think 对照",
                "复用 v1 资产，双模式对照待接入。",
                200,
            ),
            planned(
                "track-b-duplex",
                "B3 · Duplex 边执行边想",
                "复用 v1 资产，流式并发执行器待接入。",
                64,
            ),
        ),
    ),
)


def collection_requests(collection_id):
    if collection_id in ("lite", "full"):
        return collection_requests(f"open-{collection_id}") + collection_requests("track-b")

    def walk(nodes):
        for node in nodes:
            yield node
            yield from walk(node.children)

    groups = [n for n in walk(COLLECTIONS) if n.kind == "group" and n.id == collection_id]
    require(len(groups) == 1, "未知评测收录组")
    # Extensions require their own explicit suite request.
    children = (n for n in groups[0].children if n.id != "open-extensions")
    return [
        dict(benchmark=node.benchmark, protocol=node.protocol, **(node.preset or {}))
        for node in walk(children)
        if node.kind == "protocol"
    ]


def _validate():
    reached = set()
    presets = set()

    def visit(nodes):
        require(len({n.id for n in nodes}) == len(nodes), "同级收录 ID 重复")
        for node in nodes:
            if node.kind == "group":
                visit(node.children)
            elif node.kind == "protocol":
                p = registry.protocol(node.benchmark, node.protocol)
                require(set(p.env_ids) <= registry.ENV_INDEX.keys(), "环境未注册")
                preset = node.preset or {}
                if "config" in preset:
                    require(preset["config"] in p.configs, "配置未绑定协议")
                reached.add((node.benchmark, p.id))
                if "manifest" in preset:
                    key = preset["manifest"]
                    require(key in p.manifests, "清单未绑定协议")
                    presets.add(key)

    visit(COLLECTIONS)
    require(
        reached == {(b.id, p.id) for b in registry.SPECS for p in b.protocols},
        "存在不可达协议",
    )
    require(presets <= manifest.INDEX.keys(), "存在未注册清单")


_validate()


def directory():
    return wire(
        {
            "environments": registry.ENVIRONMENTS,
            "collections": COLLECTIONS,
            "manifests": manifest.MANIFESTS,
        }
    )
