"""Track B registration and transport. The frozen bundle owns the complete selection."""

import base64
import os
import sys
from contextlib import ExitStack
from dataclasses import replace

from wmllm.paths import current_paths

from .. import registry, results
from ..availability import supported
from ..distributed import chunk_units
from ..models import api_base, models
from ..types import BenchmarkError, CatalogNode, CheckItem, require
from . import inspatio, robotwin


def root():
    return current_paths().track_b_bundle


def interpreter():
    return sys.executable


def worker_env(protocol, env):
    env["WM_TRACK_B_BUNDLE"] = str(root())


def environment_checks(env_id):
    probe = robotwin if env_id == "robotwin-2" else inspatio
    try:
        return probe.environment_checks(env_id)
    except (OSError, ImportError, ValueError) as exc:
        return (CheckItem(env_id, False, str(exc), "MISSING_RUNTIME"),)


def physical(protocol, config):
    return protocol == "language_idm" or (protocol == "postgrasp" and config == "closed_loop")


def _bundle(protocol, *, quick=False, shard=False):
    from ..track_b.replay import FrozenBundle

    bundle = FrozenBundle(root(), version="v1", metadata_only=quick or shard, defer_snapshots=shard)
    if protocol == "postgrasp" and not bundle.has_postgrasp:
        raise ValueError("仅有 B2 名单，缺少抓后证据")
    return bundle


def quick(protocol, shared=None, *, config=None):
    if shared is None:
        shared = tuple(
            replace(c, env_id=env_id)
            for env_id in registry.protocol("track-b", protocol).env_ids
            for c in environment_checks(env_id)
        )
    path = root() / "manifest.json"
    if not path.is_file():
        item = CheckItem("Track B", False, str(path), "MISSING_TRACK_B_MANIFEST")
    else:
        try:
            bundle = _bundle(protocol, quick=True)
            item = CheckItem("Track B", True, f"{path} · {bundle.manifest_sha256}")
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
            RecursionError,
        ) as exc:
            item = CheckItem("Track B", False, str(exc), "INVALID_TRACK_B_MANIFEST")
    required = physical(protocol, config)
    checks = [item, *(c if required else replace(c, required=False) for c in shared)]
    guidance = "运行 benchmark paths 查看目录，benchmark setup --asset track-b-v1 --check 检查冻结包，或设置 WM_TRACK_B_BUNDLE。"
    if item.ok:
        guidance = "物理回放需要就绪的仿真环境。" if required else "离线评测仅使用冻结包。"
    result = supported("track-b", protocol, checks, guidance)
    return replace(
        result,
        capabilities=tuple(c for c in result.capabilities if c != "preview"),
        environment_checks=shared,
    )


def _index(bundle, protocol):
    if protocol == "postgrasp":
        return bundle.postgrasp
    if protocol == "counterfactual":
        return bundle.branches
    return bundle.transitions


def nodes(protocol, parent):
    if parent:
        return []
    spec = registry.protocol("track-b", protocol)
    return [CatalogNode(protocol, spec.name, "protocol", spec.count, description="固定全量评测")]


def normalize(req):
    require(req.policy in (None, "model"), "轨道 B 仅支持模型策略")
    registered = models("track-b", req.protocol)
    model = req.model or next(iter(registered), None)
    require(model in registered, "需要注册模型")
    config = req.config or ("offline1" if req.protocol == "postgrasp" else None)
    bundle = _bundle(req.protocol, quick=True)
    return replace(req, policy="model", model=model, config=config, all=True), tuple(
        _index(bundle, req.protocol)
    )


def expected(req, selection):
    return registry.protocol("track-b", req.protocol).count


def fingerprint(req):
    from ..availability import digest

    return digest(root() / "manifest.json")


def predictor(model):
    from wmllm.agent.backends.openai_api import OpenAICompatiblePolicyClient
    from wmllm.api.types import CameraFrame, ThinkMode

    client = OpenAICompatiblePolicyClient(
        base_url=api_base(),
        model_name=model.removeprefix("local:"),
        api_key=os.getenv("OPENAI_API_KEY") or "EMPTY",
        think_mode=ThinkMode.FAST,
        temperature=0,
        stream=False,
        max_image_edge=None,
    )

    def predict(prompt):
        messages = [{"role": "system", "content": prompt.system}]
        frames = []
        for turn, response in (*prompt.history, (prompt, None)):
            messages.append({"role": "user", "content": turn.user})
            for image in turn.images:
                frames.append(
                    CameraFrame(
                        str(len(frames)),
                        image_base64=base64.b64encode(image).decode(),
                        mime_type="image/png",
                    )
                )
            if response is not None:
                messages.append({"role": "assistant", "content": response})
        return client(messages, frames, len(prompt.history))

    return predict


def backend(profile):
    if profile == "robotwin":
        from wmllm.env.robotwin import RoboTwinEnvBackend

        env = RoboTwinEnvBackend(
            python_executable=str(robotwin.interpreter()),
            robotwin_root=str(robotwin.root()),
        )
    else:
        from wmllm.env.inspatio import InSpatioEnvBackend

        env = InSpatioEnvBackend()
    # The job supervisor already owns a process group. Keep nested RPCs in it.
    env.start_new_session = False
    return env


def inspect(req, level):
    bundle = _bundle(req.protocol)
    checks = [CheckItem("完整冻结包", True, bundle.manifest_sha256)]
    if level == "smoke" and physical(req.protocol, req.config):
        from ..track_b.replay import restore_verified
        from ..track_b.takeover import _restore

        with ExitStack() as stack:
            if req.protocol == "postgrasp":
                case = next(
                    (
                        c
                        for c in bundle.postgrasp_cases()
                        if not c.judge["exclusion_reasons"]["closed_loop"]
                    ),
                    None,
                )
                require(case is not None, "无可接管快照")
                env = backend(case.profile)
                stack.callback(env.close)
                _restore(case, env)
            else:
                tested = set()
                for case in bundle.cases():
                    if case.profile not in tested:
                        env = backend(case.profile)
                        stack.callback(env.close)
                        restore_verified(env, case)
                        tested.add(case.profile)
                    if len(tested) == 2:
                        break
        checks.append(CheckItem("RPC", True, "已验证物理恢复和原图"))
    return checks


def _sample(bundle, protocol, row):
    if protocol == "postgrasp":
        return row
    key = row["id"]
    transition = bundle.branches[key]["transition_id"] if protocol == "counterfactual" else key
    group = bundle.transitions[transition]["trajectory_id"]
    seed = bundle.judge(transition)["reset"]["seed"]
    full = row.get("full", row)
    eligible = row.get("eligible", True)
    valid = eligible and full.get("valid", False)
    correct = full.get("reached", row.get("correct", False))
    value = row.get("pos_l2_mm") if protocol == "next_state" else int(correct) if eligible else None
    return {
        "id": key,
        "source_group": group,
        "seed": seed,
        "eligible": eligible,
        "valid": valid,
        "correct": correct,
        "value": value,
        "reason": full.get("reason") or ("invalid_prediction" if not valid else None),
        "metrics": {
            k: v
            for k, v in row.items()
            if k not in ("id", "eligible", "valid", "correct", "reason")
        },
    }


def work_units(plan):
    req = plan.request
    sizes = {
        "next_state": 16,
        "counterfactual": 8,
        "language_idm": 4,
        "postgrasp": 1 if req.config == "closed_loop" else 8,
    }
    return chunk_units(plan, "WM_BENCHMARK_TRACK_B_SHARD_SIZE", sizes[req.protocol])


def _env_for(stack, make_env):
    envs = {}

    def get(case):
        if case.profile not in envs:
            env = (make_env or backend)(case.profile)
            stack.callback(env.close)
            envs[case.profile] = env
        return envs[case.profile]

    return get


def _max_turns(req):
    from ..track_b import takeover

    return None if req.budget_profile == "full_budget" else takeover.STANDARD_MAX_TURNS


def _row(protocol, evidence):
    if protocol == "counterfactual":
        return evidence["full"]["row"]
    if protocol == "next_state":
        return evidence["row"]
    return evidence


def run_unit(req, selection, sink, unit, *, predict=None, make_env=None):
    from ..track_b import forward, idm, takeover

    bundle = _bundle(req.protocol, shard=True)
    if (
        bundle.manifest_sha256 != fingerprint(req)
        or not set(unit.selection) <= _index(bundle, req.protocol).keys()
    ):
        raise BenchmarkError("冻结包已变化", "PLAN_CHANGED", 409)
    predict = predict or predictor(req.model)
    evidences = []
    with ExitStack() as stack:
        env_for = _env_for(stack, make_env)
        for key in unit.selection:
            if req.protocol == "next_state":
                evidence = forward.evaluate_next_state_unit(bundle.case(key), predict)
            elif req.protocol == "counterfactual":
                evidence = forward.evaluate_counterfactual_unit(bundle.pair_for_eval(key), predict)
            elif req.protocol == "language_idm":
                evidence = idm.evaluate_idm_unit(bundle.case(key), predict, env_for)
            else:
                evidence = takeover.evaluate_postgrasp_unit(
                    bundle.postgrasp_case(key),
                    predict,
                    env_for,
                    config=req.config,
                    max_turns=_max_turns(req),
                )
            sink.sample(_sample(bundle, req.protocol, _row(req.protocol, evidence)))
            evidences.append(evidence)
    sink.raw(f"track_b_unit_{unit.ordinal:06d}", evidences)


def reduce_shards(plan, ordered_shards, sink):
    """Replay all metrics in selection order. Leave resumable shards intact."""
    from ..track_b import forward, idm, takeover

    req = plan.request
    bundle = _bundle(req.protocol)
    if bundle.manifest_sha256 != plan.fingerprint or tuple(_index(bundle, req.protocol)) != tuple(
        plan.selection
    ):
        raise BenchmarkError("冻结包已变化", "PLAN_CHANGED", 409)
    evidences = []
    for ordinal, shard in enumerate(ordered_shards):
        name = f"track_b_unit_{ordinal:06d}.json"
        evidences.extend(results.read(shard / "upstream" / name))
        (sink.upstream / name).unlink()
    if [_row(req.protocol, e)["id"] for e in evidences] != list(plan.selection):
        raise BenchmarkError("轨道 B 分片证据或顺序错误", "INCOMPLETE", 500)
    if req.protocol == "next_state":
        report = forward.reduce_next_state(evidences)
    elif req.protocol == "counterfactual":
        report = forward.reduce_counterfactual(bundle.pairs_for_eval(), evidences)
    elif req.protocol == "language_idm":
        report = idm.reduce_idm(evidences)
    else:
        report = takeover.reduce_postgrasp(
            bundle.postgrasp_cases(metadata_only=True), evidences, config=req.config
        )
    report.pop("rows")
    sink.raw("track_b", report)


def run(req, selection, files, *, predict=None, make_env=None):
    from ..track_b import forward, idm, takeover

    bundle = _bundle(req.protocol)
    if tuple(selection) != tuple(
        _index(bundle, req.protocol)
    ) or bundle.manifest_sha256 != fingerprint(req):
        raise BenchmarkError("冻结包已变化", "PLAN_CHANGED", 409)
    predict = predict or predictor(req.model)
    with ExitStack() as stack:
        env_for = _env_for(stack, make_env)
        if req.protocol == "next_state":
            report = forward.next_state(bundle.cases(), predict)
        elif req.protocol == "counterfactual":
            report = forward.counterfactual(bundle.pairs_for_eval(), predict)
        elif req.protocol == "language_idm":
            report = idm.idm(bundle.cases(), predict, env_for)
        else:
            report = takeover.postgrasp(
                bundle.postgrasp_cases(),
                predict,
                env_for,
                config=req.config,
                max_turns=_max_turns(req),
            )
        for row in report.pop("rows"):
            files.sample(_sample(bundle, req.protocol, row))
        files.raw("track_b", report)
