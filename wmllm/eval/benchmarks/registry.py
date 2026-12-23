"""The catalog can be read before any adapter or runtime is available."""

from importlib import import_module

from .types import (
    BenchmarkError,
    BenchmarkSpec,
    EnvironmentSpec,
    NumberField,
    ProtocolSpec,
)

CLEAN = ("native", "rua-clean")
POLICY = ("task", "policy", "seed", "episodes")
QUESTIONS = ("question_id", "question_type")
ROBOTWIN_EPISODES = NumberField("episodes", "每任务局数", 100, 1, 100)
SEED = NumberField("seed", "起始种子", 42, 0, 2**31 - 1)
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


ENVIRONMENTS = (
    EnvironmentSpec("robotwin-2", "RoboTwin 2.0", "SAPIEN", "ALOHA 双臂", "物体、本体、背景纹理"),
    EnvironmentSpec("libero-original", "LIBERO", "MuJoCo", "Panda", "原版四套件、BDDL 与初始状态"),
    EnvironmentSpec("libero-plus", "LIBERO-Plus", "MuJoCo", "Panda", "扰动场景、BDDL 与初始状态"),
    EnvironmentSpec(
        "simpler",
        "SIMPLER",
        "ManiSkill2",
        "Google Robot / WidowX",
        "实景匹配与变体资产",
    ),
    EnvironmentSpec("erqa", "ERQA", "VQA", "静态图像", "共享测试题与图片"),
    EnvironmentSpec("cv-bench", "CV-Bench", "VQA", "静态图像", "2D / 3D 测试集"),
    EnvironmentSpec("mmmu", "MMMU", "VQA", "静态图像", "验证集"),
    EnvironmentSpec("inspatio-mujoco", "InSpatio Public", "MuJoCo", "PiPER", "公开布局"),
    EnvironmentSpec("inspatio-isaac62", "InSpatio Official", "Isaac Sim 6.2", "PiPER", "官方场景"),
    EnvironmentSpec("libero-max", "LIBERO-MAX", "MuJoCo", "Panda", "Plus 与 PRO 配对资产"),
    EnvironmentSpec("mail-bench", "MAIL-Bench", "RoboCasa365", "操作机器人", "协议清单与厨房场景"),
    EnvironmentSpec("roboquiz-vqa", "RoboQuiz VQA", "VQA", "静态图像", "v3 题库与标签"),
    EnvironmentSpec(
        "roboquiz-isaac51",
        "RoboQuiz",
        "Isaac Sim 5.1",
        "操作机器人",
        "Isaac Lab 与执行场景",
    ),
)
ENV_INDEX = {env.id: env for env in ENVIRONMENTS}


def vqa(env_id, id, name, version, count, evaluator):
    return ProtocolSpec(
        id,
        name,
        "vqa",
        version,
        count,
        env_id=env_id,
        selectors=QUESTIONS,
        evaluator=evaluator,
        unit="题",
    )


def libero(suite):
    plus = suite == "libero_plus"
    return ProtocolSpec(
        suite,
        "LIBERO-Plus" if plus else suite,
        "simulation",
        "4976dc30" if plus else "8f1084e3",
        10030 if plus else 10,
        ("model",),
        env_id="libero-plus" if plus else "libero-original",
        selectors=(*POLICY, "manifest") if plus else POLICY,
        manifests=("sampled56", "sampled140") if plus else (),
        numbers=(SEED,) if plus else (SEED, NumberField("episodes", "每任务局数", 1, 1, 50)),
        evaluator="LIBERO.step",
        execution_modes=(*CLEAN, "rua-sim"),
        budgets=("openvla-oft", "fastwam-long"),
    )


def track_b(key, title, count, unit, evaluator):
    takeover = key == "postgrasp"
    return ProtocolSpec(
        key,
        title,
        "simulation",
        "v1",
        count,
        ("model",),
        env_id="robotwin-2" if takeover else "inspatio-mujoco",
        additional_env_ids=() if takeover else ("robotwin-2",),
        selectors=("config", "policy") if takeover else ("policy",),
        configs=("offline1", "offline3", "closed_loop") if takeover else (),
        budgets=("standard45", "full_budget") if takeover else ("default",),
        evaluator="track_b." + evaluator,
        unit=unit,
        render_required=key == "language_idm",
        training_exposure=(
            "44 个适用抓持任务共 88 局（含 20 任务 40 局锚定切片），训练重叠未核验"
            if takeover
            else "PiPER 50 独立空间格与 RoboTwin 50/50 全任务独立种子池，训练重叠未核验"
        ),
    )


SPECS = (
    BenchmarkSpec(
        "robotwin",
        "RoboTwin 2.0",
        "RoboTwin-Platform/RoboTwin",
        (
            ProtocolSpec(
                "official",
                "XPolicyLab",
                "simulation",
                "2.0",
                50,
                ("model",),
                ("demo_clean", "demo_randomized"),
                env_id="robotwin-2",
                selectors=(*POLICY, "config"),
                numbers=(
                    NumberField("seed", "起始种子", 100000, 100000, 2**31 - 1, 100000),
                    ROBOTWIN_EPISODES,
                ),
                evaluator="eval_policy_xpolicylab.py",
                execution_modes=CLEAN,
                render_required=True,
            ),
            ProtocolSpec(
                "nanoastra",
                "nanoAstra · Randomized 50 任务（nanoAstra 使用）",
                "simulation",
                "2.0 · nanoAstra (calibrated)",
                50,
                ("model",),
                env_id="robotwin-2",
                configs=("paused", "blocking", "streaming"),
                selectors=("task", "policy", "episodes", "config", "manifest"),
                manifests=("sampled50", "sampled100", "full500"),
                numbers=(NumberField("episodes", "每任务局数", 10, 1, 20),),
                evaluator="nanoAstra/eval_robotwin.py (calibrated)",
                execution_modes=("native",),
                render_required=True,
                episode_defaults={"paused": 10, "blocking": 5, "streaming": 5},
            ),
        ),
        category="bimanual",
    ),
    BenchmarkSpec(
        "libero",
        "LIBERO / LIBERO-Plus",
        "Lifelong-Robot-Learning/LIBERO · sylvestf/LIBERO-plus",
        tuple(libero(s) for s in (*SUITES, "libero_plus")),
        category="single_arm",
    ),
    BenchmarkSpec(
        "simpler",
        "SIMPLER / SimplerEnv",
        "simpler-env/SimplerEnv",
        tuple(
            ProtocolSpec(
                key,
                title,
                "simulation",
                "ManiSkill2_real2sim",
                count,
                ("model",),
                selectors=POLICY,
                env_id="simpler",
                numbers=(
                    SEED,
                    NumberField("episodes", "每变体局数（留空按范围）", None, 1, 100),
                ),
                evaluator="maniskill2_evaluator",
                render_required=True,
            )
            for key, title, count in (
                ("visual_matching", "Visual Matching", 5),
                ("variant_aggregation", "Variant Aggregation", 4),
            )
        ),
        category="real2sim",
    ),
    BenchmarkSpec(
        "erqa",
        "ERQA",
        "embodiedreasoning/ERQA",
        (
            vqa(
                "erqa",
                "official",
                "Official · 图文交错",
                "FlagEval 6bf39325",
                400,
                "exact_match",
            ),
            vqa(
                "erqa",
                "lmms_eval_0_7_4",
                "lmms-eval · 历史基线",
                "0.7.4",
                400,
                "lmms_eval_0_7_4",
            ),
        ),
        category="vqa",
    ),
    BenchmarkSpec(
        "cv-bench",
        "CV-Bench",
        "nyu-visionx/CV-Bench",
        (
            vqa(
                "cv-bench",
                "test",
                "Test · 2D / 3D",
                "bc284db5",
                2638,
                "cv_bench_weighted",
            ),
        ),
        category="vqa",
    ),
    BenchmarkSpec(
        "mmmu",
        "MMMU",
        "lmms-lab-encoder/MMMU",
        (
            vqa(
                "mmmu",
                "validation",
                "Validation · 选择与开放题",
                "364f2e2e",
                900,
                "mmmu",
            ),
        ),
        category="vqa",
    ),
    BenchmarkSpec(
        "inspatio",
        "InSpatio-R2S2R",
        "inspatio/InSpatio-R2S2R",
        (
            ProtocolSpec(
                "public-mujoco",
                "Public MuJoCo · 开发集",
                "simulation",
                "4a076bbc",
                4,
                ("reference", "empty", "model"),
                env_id="inspatio-mujoco",
                selectors=("case", "seed", "policy"),
                evaluator="PiperRetailPickBinBackend.grade",
                execution_modes=CLEAN,
                unit="布局",
            ),
            ProtocolSpec(
                "official-isaac",
                "Official Isaac",
                "simulation",
                "Isaac Sim 6.2",
                env_id="inspatio-isaac62",
            ),
        ),
        group="local",
        category="bimanual",
    ),
    BenchmarkSpec(
        "track-b",
        "轨道 B · 统一语言空间",
        "wmLLM Track B MVP",
        (
            track_b("next_state", "B1 · 正向下一观测", 400, "对", "forward.next_state"),
            track_b(
                "counterfactual",
                "B1 · 反事实物理后果",
                100,
                "组",
                "forward.counterfactual",
            ),
            track_b("language_idm", "B1 · Language-IDM 物理回放", 400, "对", "idm.idm"),
            track_b("postgrasp", "B2 · 抓后接管", 88, "局", "takeover.postgrasp"),
        ),
        group="local",
        category="world_model",
    ),
    BenchmarkSpec(
        "libero-max",
        "LIBERO-MAX",
        "liberomax/LIBERO-MAX",
        (
            ProtocolSpec(
                "lite",
                "Lite · 800 对",
                "simulation",
                "3.0.0",
                800,
                env_id="libero-max",
                selectors=("event", "pairs", "policy", "seed"),
            ),
            ProtocolSpec(
                "max",
                "Max · 8000 对",
                "simulation",
                "Max",
                8000,
                env_id="libero-max",
                selectors=("event", "pairs", "policy", "seed"),
            ),
        ),
        group="extension",
    ),
    BenchmarkSpec(
        "mail-bench",
        "MAIL-Bench",
        "minglejiang/Mail-Bench",
        (
            ProtocolSpec(
                "protocol-core",
                "Protocol Core · 18 任务",
                "simulation",
                "mcr-policy-v1",
                900,
                env_id="mail-bench",
                selectors=POLICY,
            ),
            ProtocolSpec(
                "robocasa-full",
                "RoboCasa365 · 断流",
                "simulation",
                "a07e365c",
                900,
                env_id="mail-bench",
                selectors=POLICY,
            ),
        ),
        group="extension",
    ),
    BenchmarkSpec(
        "roboquiz",
        "RoboQuiz 1.0 / e²RUA",
        "roboquiz/roboquiz",
        (
            ProtocolSpec("vqa3", "VQA v3", "vqa", "3", env_id="roboquiz-vqa", selectors=QUESTIONS),
            ProtocolSpec(
                "t1",
                "T1",
                "simulation",
                "Isaac Sim 5.1",
                env_id="roboquiz-isaac51",
                selectors=("task", "seed", "episodes"),
            ),
            ProtocolSpec(
                "t3",
                "T3",
                "simulation",
                "Isaac Sim 5.1",
                env_id="roboquiz-isaac51",
                selectors=("task", "seed", "episodes"),
            ),
        ),
        group="extension",
    ),
)
INDEX = {spec.id: spec for spec in SPECS}


def spec(benchmark):
    if not isinstance(benchmark, str) or benchmark not in INDEX:
        raise BenchmarkError("未知基准", "UNKNOWN_BENCHMARK", 404)
    return INDEX[benchmark]


def protocol(benchmark, name=None):
    protocols = spec(benchmark).protocols
    if name is None:
        return protocols[0]
    for item in protocols:
        if item.id == name:
            return item
    raise BenchmarkError("未知协议", "UNSUPPORTED_SELECTION", 422)


def adapter(benchmark):
    module = spec(benchmark).id.replace("-", "_")
    mod = import_module(".adapters." + module, __package__)
    return getattr(mod, "ADAPTER", mod)
