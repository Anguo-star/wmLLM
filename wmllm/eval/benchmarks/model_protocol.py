"""Match the model's training interface to benchmark requests, independent of the task set."""

import json
from hashlib import sha256
from pathlib import Path

from .types import require

SPAR_PROTOCOLS = ("spar_steps_v1", "spar_actions_v3", "eef_delta_cm_rad_v1")
# BEGIN SPAR V5
SPAR_PROTOCOLS += ("eef_delta_cm_rad_v2",)
# BEGIN SPAR V6
SPAR_PROTOCOLS += ("eef_delta_cm_rad_v3",)
# BEGIN SPAR V7
SPAR_PROTOCOLS += ("eef_delta_cm_rad_v4",)
# END SPAR V7
# END SPAR V6
# END SPAR V5
# The 9B and 27B checkpoints use the same transformers model_type.
_FAMILIES = {
    "qwen3_5_9b": ("qwen3_5", 4096, 32),
    "qwen3_8_27b": ("qwen3_5", 5120, 64),
    "qwen4_35b_a3b": ("qwen4_moe", 2048, 40),
}


def reply_budget(model_protocol):
    # BEGIN SPAR V5
    # BEGIN SPAR V6
    # BEGIN SPAR V7
    if model_protocol == "eef_delta_cm_rad_v4":
        return 1536
    # END SPAR V7
    # END SPAR V6
    # END SPAR V5
    return 1536 if model_protocol == "spar_actions_v3" else 512


def training_protocol(datasets):
    found = set()
    if not isinstance(datasets, dict):
        return None
    for spec in datasets.get("train") or ():
        if not isinstance(spec, dict):
            continue
        kind = spec.get("type") or spec.get("name")
        if kind == "spar_v4":
            found.add("eef_delta_cm_rad_v1")
        # BEGIN SPAR V5
        elif kind == "spar_v5":
            found.add("eef_delta_cm_rad_v2")
        # BEGIN SPAR V6
        elif kind == "spar_v6":
            found.add("eef_delta_cm_rad_v3")
        # BEGIN SPAR V7
        elif kind in {"spar_v7", "wm_fast_v1"}:
            found.add("eef_delta_cm_rad_v4")
        # END SPAR V7
        # END SPAR V6
        # END SPAR V5
        elif kind == "spar":
            v3 = (spec.get("options") or {}).get("v3_root")
            found.add("spar_actions_v3" if v3 else "spar_steps_v1")
        elif kind == "chat_files":
            path = str(spec.get("path", ""))
            if spec.get("name") in ("fineart", "hy_umi") or any(
                name in path
                for name in (
                    "fineart",
                    "hy_umi",
                    "closed_loop",
                    "recovery",
                    "arm_frame",
                )
            ):
                found.add("native")
    require(len(found) <= 1, "训练数据含多种动作协议，无法确定统一的评测接口")
    return next(iter(found), None)


def check_requests(expected, requests):
    if not expected:
        return
    for request in requests:
        name = request.get("benchmark", request.get("task"))
        if name not in ("robotwin", "libero"):
            continue
        actual = request.get("model_protocol", "native")
        require(
            actual == expected,
            f"{name} 与训练不匹配，期望 model_protocol={expected}，实际为 {actual}",
        )


def check_plan(datasets, plan):
    tasks = [entry["request"] for entry in plan["periodic"]]
    tasks.extend((plan["after_train"] or {}).get("tasks", ()))
    if any(t.get("benchmark", t.get("task")) in ("robotwin", "libero") for t in tasks):
        check_requests(training_protocol(datasets), tasks)


def _record(folder):
    # Swift puts wm_launch.json in the run directory above checkpoint-N/hf.
    # Inspect the lexical location as well as the canonical target of exported HF symlinks.
    protocols = set()
    for root in {folder, folder.resolve()}:
        for parent in (root, *root.parents[:2]):
            record = parent / "wm_launch.json"
            if record.is_file():
                expected = training_protocol(
                    json.loads(record.read_text(encoding="utf-8")).get("datasets")
                )
                if expected:
                    protocols.add(expected)
                break
    require(len(protocols) <= 1, "权重与链接位置记录的动作协议冲突")
    return next(iter(protocols), None)


def check_checkpoint(location, family, items):
    requests = [request for request, _ in items]
    if not family and not any(
        r["benchmark"] in ("robotwin", "libero") for r in requests
    ):
        return None
    if not location:
        require(family is None, "model_family 需要指定已导出的 MODEL_DIR")
        return None
    folder = Path(location)
    expected = _record(folder)
    check_requests(expected, requests)
    if family is None:
        return None
    config = folder / "config.json"
    require(config.is_file(), f"MODEL_DIR 缺少 HF config.json，请指定导出目录 {folder}")
    data = json.loads(config.read_text(encoding="utf-8"))
    check_family(data, family)
    require(
        expected,
        "无法核对训练协议，请使用保留 wm_launch.json 的训练版本目录下的 HF 权重",
    )
    identity = f"{family}/{expected}/{folder.resolve()}"
    return f"{family}-{expected}-{sha256(identity.encode()).hexdigest()[:16]}"


def identify_family(data):
    text = data.get("text_config") or {}
    signature = (
        data.get("model_type"),
        text.get("hidden_size"),
        text.get("num_hidden_layers"),
    )
    return next(
        (name for name, expected in _FAMILIES.items() if expected == signature), None
    )


def check_family(data, family):
    require(isinstance(family, str) and family in _FAMILIES, "未知 model_family")
    require(
        identify_family(data) == family, f"MODEL_DIR 与 model_family={family} 不匹配"
    )


def policy_fingerprint(request):
    root = Path(__file__).resolve().parent
    protocols = root.parents[2] / "configs" / "protocols" / "action"
    files = [root / "models.py", root / "model_protocol.py"]
    if request.model_protocol == "eef_delta_cm_rad_v1":
        files.extend(
            [
                root / "delta_policy.py",
                root.parents[1] / "protocols/eef_delta/__init__.py",
                protocols / "eef_delta_cm_rad_v1/prompt.yaml",
            ]
        )
    # BEGIN SPAR V5
    elif request.model_protocol == "eef_delta_cm_rad_v2":
        files.extend(
            [
                root / "fast_delta_policy.py",
                root / "delta_policy.py",  # shared measurement formatting
                root.parents[1] / "protocols/eef_delta/__init__.py",
                root.parents[1] / "protocols/eef_delta/fast.py",
                protocols / "eef_delta_cm_rad_v2/prompt.yaml",
            ]
        )
    # BEGIN SPAR V6
    elif request.model_protocol == "eef_delta_cm_rad_v3":
        files.extend([
            root / "rollout_delta_policy.py",
            root / "fast_delta_policy.py",
            root / "delta_policy.py",
            root.parents[1] / "protocols/eef_delta/__init__.py",
            root.parents[1] / "protocols/eef_delta/fast.py",
            root.parents[1] / "protocols/eef_delta/rollout.py",
            protocols / "eef_delta_cm_rad_v2/prompt.yaml",
            protocols / "eef_delta_cm_rad_v3/prompt.yaml",
        ])
    # BEGIN SPAR V7
    elif request.model_protocol == "eef_delta_cm_rad_v4":
        files.extend([
            root / "unified_delta_policy.py",
            root / "fast_delta_policy.py",
            root / "delta_policy.py",
            root.parents[1] / "protocols/eef_delta/__init__.py",
            root.parents[1] / "protocols/eef_delta/fast.py",
            root.parents[1] / "protocols/eef_delta/rollout.py",
            root.parents[1] / "protocols/eef_delta/unified.py",
            protocols / "eef_delta_cm_rad_v2/prompt.yaml",
            protocols / "eef_delta_cm_rad_v4/prompt.yaml",
        ])
    # END SPAR V7
    # END SPAR V6
    # END SPAR V5
    else:
        files.extend(
            [
                root / "primitive_policy.py",
                root.parents[1] / "api/action_response.py",
                root.parents[1] / "protocols/robot_system_prompt.py",
                *sorted((protocols / "eef_primitives_v1").glob("*.*")),
            ]
        )
    files.extend(
        [
            root / f"{request.benchmark}_delta.py",
            root.parents[1] / "protocols/action_primitives.py",
        ]
    )
    digest = sha256(request.model_protocol.encode())
    for file in files:
        # BEGIN SPAR V5
        # BEGIN SPAR V6
        # BEGIN SPAR V7
        # A V7-only insertion also introduces its enclosing V5 and V6 markers.
        # Strip those together, preserving all pre-existing marker lines.
        if request.model_protocol in ("eef_delta_cm_rad_v2", "eef_delta_cm_rad_v3") and file.name in (
            "model_protocol.py", "libero_delta.py", "robotwin_delta.py"
        ):
            import re

            source, additions = re.subn(
                rb"(?ms)^ *# BEGIN SPAR V5\n *# BEGIN SPAR V6\n *# BEGIN SPAR V7\n"
                rb".*?^ *# END SPAR V7\n *# END SPAR V6\n *# END SPAR V5\n",
                b"", file.read_bytes(),
            )
            if request.model_protocol == "eef_delta_cm_rad_v3":
                digest.update(re.sub(
                    rb"(?ms)^ *# BEGIN SPAR V7\n.*?^ *# END SPAR V7\n", b"", source
                ))
                continue
            if additions:
                digest.update(re.sub(
                    rb"(?ms)^ *# BEGIN SPAR V6\n.*?^ *# END SPAR V6\n", b"", source
                ))
                continue
        # END SPAR V7
        # END SPAR V6
        # END SPAR V5
        # BEGIN SPAR V5
        # V4 hashes this module and the entire worker, including dispatch.
        # Exclude only additive V5 sections so existing evaluations can resume.
        if request.model_protocol == "eef_delta_cm_rad_v1" and file.name in (
            "model_protocol.py", "libero_delta.py", "robotwin_delta.py"
        ):
            import re

            digest.update(re.sub(
                rb"(?ms)^ *# BEGIN SPAR V5\n.*?^ *# END SPAR V5\n", b"", file.read_bytes()
            ))
            continue
        # BEGIN SPAR V6
        if request.model_protocol == "eef_delta_cm_rad_v2" and file.name in (
            "model_protocol.py", "libero_delta.py", "robotwin_delta.py"
        ):
            import re

            digest.update(re.sub(
                rb"(?ms)^ *# BEGIN SPAR V6\n.*?^ *# END SPAR V6\n", b"", file.read_bytes()
            ))
            continue
        # END SPAR V6
        # END SPAR V5
        digest.update(file.read_bytes())
    return digest.hexdigest()
