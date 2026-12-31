"""Deterministic projections of turns.jsonl. No simulator, teacher or external assets."""

from __future__ import annotations

import base64
import json
from collections import Counter, defaultdict
from html import escape
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

from wmllm.protocols.robot_profile import source_part_keys

from ..core.budget import extract_usage_metrics
from ..core.codec import file_sha256, iter_jsonl, sha256_hex, write_jsonl
from ..plan_checkpoint import PlanCheckpoint, compute_weighted_credits
from ..sft_assembly import adapt_generated, assemble_sft, posthoc_examples
from ..sim_adapters import DEFAULT_ENV, adapter_for, get_sim_adapter
from ..validation.generate import (
    CATEGORIES,
    GRASP_GUIDANCE,
    LEGACY,
    LEGACY_SLOW,
    LEGACY_V1,
    REASONING_VERSION,
    RECOVERIES,
    SLOW,
    STARTS,
    TEACHER_GUIDANCE,
    VERSION,
    build_rethink_request,
    classify_trajectory,
    compact,
    contains_private,
    correction_request,
    empty_receipt_claim,
    executed_prefix,
    feedback_for_next_turn,
    frame_hashes,
    manifest_version,
    measured_outcome,
    messages,
    natural_reply,
    parse_teacher_reply,
    public_request,
    request_identity,
    rethink_inputs,
    revision_identity,
    template_violations,
)

# Rounded historical figure published in docs/cot.html, Figure 1 (per recording).
POSTHOC_TOKENS = 3_410_000


def _images(observation, profile):
    frames = observation["frames"]
    if frames.keys() != profile.cameras.keys():
        raise ValueError("Camera views differ from the simulator profile")
    for name in profile.cameras:
        data = base64.b64decode(frames[name], validate=True)
        if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"):
            extension = ".jpg"
        elif (
            profile.env_id != DEFAULT_ENV
            and data.startswith(b"\x89PNG\r\n\x1a\n")
            and data.endswith(b"IEND\xaeB`\x82")
        ):
            extension = ".png"
        else:
            raise ValueError("Invalid image evidence")
        yield "images/" + sha256_hex(data) + extension, data


def _context(row, prior, job, settings, version, checkpoint):
    profile = adapter_for(settings)
    receipt = prior[-1]["execution"].get("feedback") if prior else None
    mode = job.get("next_mode", job["request_mode"]) if row["turn"] > 1 else job["request_mode"]
    if (
        row["request_mode"] != mode
        or row["max_steps_per_turn"] != settings["max_steps_per_turn"]
        or row["include_subtask"] is not settings["include_subtask"]
        or row["feedback_in"] != feedback_for_next_turn(receipt, profile=profile)
    ):
        raise ValueError("Unexpected public request settings or feedback")
    observation = row["observation"]
    if prior and prior[-1].get("stop_observation", observation) != observation:
        raise ValueError("Observation does not match previous stop")
    history = executed_prefix(prior, profile=profile)
    request, slow, fast = public_request(
        row["instruction"],
        observation,
        history,
        row["feedback_in"],
        mode=mode,
        limit=row["max_steps_per_turn"],
        effort=settings["effort"],
        include_subtask=row["include_subtask"],
        version=version,
        profile=profile,
    )
    for name, expected in (("messages", slow), ("fast_messages", fast)):
        if row[name] != expected or any(
            contains_private(m["content"].replace("<image>", "")) for m in expected
        ):
            raise ValueError("Unsafe supervision context")
    # The digest binds the actual camera bytes as well as text, schema and identity.
    if not row["calls"] or checkpoint.request_digest(request) != row["calls"][0]["request_digest"]:
        raise ValueError("Original request or camera evidence changed")
    list(_images(observation, profile))
    return history


def _verify_candidate_images(source, rows, *, strict=False):
    """If views already exist, follow only image paths derived from the verified input."""
    candidates = source / "candidates"
    views = [candidates / name for name in ("sft_cot.jsonl", "fast_measured_rollout.jsonl")]
    if not any(path.exists() for path in views):
        return
    if not all(path.is_file() for path in views):
        raise ValueError("Incomplete candidate views")
    selected = (row for row in rows if row["supervision"]["loss"])
    for row, slow, fast in zip(selected, *(iter_jsonl(path) for path in views), strict=True):
        frames = list(_images(row["observation"], adapter_for(row)))
        expected = [relative for relative, _ in frames]
        for sample in (slow, fast):
            if (
                sample["episode_id"] != row["episode_id"]
                or sample["turn"] != row["turn"]
                or sample["images"] != expected
            ):
                raise ValueError("Candidate images do not match the supervised turn")
        if strict and (
            slow != _candidate(row, expected, fast=False) or fast != _candidate(row, expected, fast=True)
        ):
            raise ValueError("Candidate content differs from verified messages")
        for relative, data in frames:
            path = candidates / relative
            if not path.is_file() or path.read_bytes() != data:
                raise ValueError("Exported image does not match the observed frame")


def _quality_flags(row):
    text = row["teacher_reply"]["raw_text"].partition("</think>")[0]
    issues = template_violations(text)
    systems = [row[k][0]["content"] for k in ("messages", "fast_messages")]
    return {
        "state_numbering": "state numbering" in issues,
        "segmented_transport": row["reasoning_version"] in (LEGACY, LEGACY_V1),
        "camera_narration": "camera narration" in issues,
        "empty_receipt": empty_receipt_claim(
            text,
            has_history="\nExecuted prefix (oldest first)\n" in row["messages"][1]["content"],
            has_feedback=bool(row["feedback_in"]),
        ),
        "teacher_rules": any(
            rule in system
            for system in systems
            for rule in (TEACHER_GUIDANCE, GRASP_GUIDANCE, SLOW, LEGACY_SLOW, "Starting at S0")
        ),
        "any_template": bool(issues),
    }


def _projection(source, legacy_controls=None):
    source = Path(source)
    path = source / "revision_manifest.json"
    if not path.exists():
        return _verified_collection(source, legacy_controls), None
    manifest = json.loads(path.read_bytes())
    rows = verify_reasoning_revisions(source, manifest)
    return rows, {
        k: manifest[k]
        for k in ("reasoning_version", "supervised_turns", "billing", "wall_seconds", "quota_telemetry")
        if k in manifest
    }


def _verified(source, legacy_controls=None):
    return _projection(source, legacy_controls)[0]


def revision_source(source):
    source = source.resolve()
    if (source / "revision_manifest.json").exists():
        raise ValueError("Expected an original collection, not another revision")
    binding = {
        "source": str(source),
        "source_manifest_sha256": file_sha256(source / "manifest.json"),
        "source_turns_sha256": file_sha256(source / "turns.jsonl"),
    }
    return binding, _verified_collection(source)


def revision_billing(revisions):
    calls = [c for rev in revisions for c in rev["calls"]]
    return {
        label: dict(
            calls=sum(c["attempts"] for c in subset),
            **{
                key: round(sum(c[key] for c in subset), 4)
                for key in (
                    "input_tokens",
                    "cached_input_tokens",
                    "output_tokens",
                    "total_tokens",
                    "weighted_credits",
                )
            },
        )
        for label, subset in (
            ("all", calls),
            ("live", [c for c in calls if not c["replayed"]]),
            ("replayed", [c for c in calls if c["replayed"]]),
        )
    }


def _verify_revision(source, manifest, row, inputs, revision):
    settings = manifest["settings"]
    backend = SimpleNamespace(mode="single_call", backend=manifest["backend"])
    checkpoint = PlanCheckpoint(backend, source, source, revision_identity(settings, row), None)
    request = build_rethink_request(**inputs, effort=settings["effort"])
    fixed = inputs["fixed_action_json"]
    if (
        (revision["episode_id"], revision["turn"]) != (row["episode_id"], row["turn"])
        or revision["request_digest"] != checkpoint.request_digest(request)
        or revision["image_sha256"] != frame_hashes(inputs["frames"], profile=inputs["profile"])
    ):
        raise ValueError("Revision identity, request digest or public images changed")
    if revision["fixed_action_json"] != fixed or revision["raw_text"].partition("</think>\n\n")[2] != fixed:
        raise ValueError("Fixed action JSON changed byte-for-byte")
    calls = revision["calls"]
    if not 1 <= len(calls) <= 3 or len(revision["rejections"]) != len(calls) - 1:
        raise ValueError("Invalid revision attempt count")
    current = request
    for index, call in enumerate(calls):
        if call["request_digest"] != checkpoint.request_digest(current):
            raise ValueError("Correction request digest changed")
        saved = checkpoint.try_replay(current, persist=False)
        if saved is None:
            raise ValueError("Missing revision response")
        incoming, outgoing, total, metered = extract_usage_metrics(saved.usage)
        if (
            not metered
            or call.get("unmetered")
            or (
                call["input_tokens"],
                call["cached_input_tokens"],
                call["output_tokens"],
                call["total_tokens"],
                call["weighted_credits"],
                call["attempts"],
            )
            != (
                incoming,
                saved.usage.cached_input_tokens or 0,
                outgoing,
                total,
                compute_weighted_credits(saved.usage),
                saved.attempts,
            )
        ):
            raise ValueError("Revision usage changed")
        try:
            reply = natural_reply(
                saved.data,
                mode=inputs["mode"],
                profile=inputs["profile"],
                limit=inputs["limit"],
                include_subtask=inputs["include_subtask"],
                fixed_action_json=fixed,
                has_history=bool(inputs["history"]),
                has_feedback=bool(inputs["feedback"]),
            )
        except (ValueError, TypeError, OverflowError) as exc:
            if index == len(calls) - 1 or str(exc) != revision["rejections"][index]:
                raise ValueError(f"Invalid revision: {exc}") from exc
            current = correction_request(request, str(exc), index + 1)
        else:
            if index != len(calls) - 1 or reply["raw_text"] != revision["raw_text"]:
                raise ValueError("Revised reasoning differs from the accepted response")
            return reply


def verify_reasoning_revisions(source, manifest=None):
    source = Path(source)
    if manifest is None:
        manifest = json.loads((source / "revision_manifest.json").read_bytes())
    binding, rows = revision_source(Path(manifest["source"]))
    if (
        manifest["complete"] is not True
        or manifest["reasoning_version"] != REASONING_VERSION
        or any(manifest[k] != v for k, v in binding.items())
    ):
        raise ValueError("Incomplete revision or source fingerprint mismatch")
    ledger = source / "reasoning_revisions.jsonl"
    revisions = list(iter_jsonl(ledger))
    if len(revisions) != manifest["supervised_turns"]:
        raise ValueError("Incomplete revision ledger")
    for (row, inputs), rev in zip(rethink_inputs(rows), revisions, strict=True):
        reply = _verify_revision(source, manifest, row, inputs, rev)
        row["quality_before"] = _quality_flags(row)
        args = (inputs["instruction"], inputs["state"], inputs["history"], inputs["feedback"])
        kwargs = {"limit": inputs["limit"], "include_subtask": inputs["include_subtask"]}
        profile = inputs["profile"]
        row.update(
            messages=messages(*args, inputs["mode"], profile=profile, **kwargs),
            fast_messages=messages(*args, "rollout", slow=False, profile=profile, **kwargs),
            teacher_reply=reply,
            reasoning_version=REASONING_VERSION,
            fixed_control_match=reply["raw_text"].partition("</think>\n\n")[2] == inputs["fixed_action_json"],
            matching_images=sum(
                a == b
                for a, b in zip(
                    rev["image_sha256"],
                    frame_hashes(inputs["frames"], profile=inputs["profile"]),
                    strict=True,
                )
            ),
        )
    if not revisions or file_sha256(ledger) != manifest["revisions_sha256"]:
        raise ValueError("Revision ledger fingerprint mismatch")
    billing = revision_billing(revisions)
    if (
        billing != manifest["billing"]
        or manifest["live_calls"] != billing["live"]["calls"]
        or manifest["replayed_calls"] != billing["replayed"]["calls"]
        or manifest["live_tokens"] != billing["live"]["total_tokens"]
        or manifest["replayed_tokens"] != billing["replayed"]["total_tokens"]
    ):
        raise ValueError("Revision billing mismatch")
    _verify_candidate_images(source, rows, strict=True)
    return rows


def _verified_collection(source, legacy_controls=None):
    manifest = json.loads((source / "manifest.json").read_bytes())
    version = manifest_version(manifest)
    settings = manifest["settings"]
    profile = adapter_for(settings)
    jobs = {job["id"]: job for job in settings["jobs"]}
    backend = SimpleNamespace(mode="single_call", backend=manifest["backend"])
    rows = list(iter_jsonl(source / "turns.jsonl"))
    seen = set()
    for episode, group in groupby(rows, lambda row: row["episode_id"]):
        if episode in seen or episode not in jobs:
            raise ValueError("Noncontiguous or unknown episode")
        seen.add(episode)
        job = jobs[episode]
        if job["start"] not in profile.supported_starts:
            raise ValueError("Unsupported start for simulator")
        turns = list(group)
        expected = turns[0]["start_state_hash"]
        layout = turns[0]["layout_hash"]
        identity = request_identity(settings, layout, episode, version)
        checkpoint = PlanCheckpoint(backend, source, None, identity, None)
        binding = profile.binding(job)
        if "batch" in binding:
            binding["layout_batch"] = binding.pop("batch")
        injected = job["start"] == "feedback_self_correction"
        for i, row in enumerate(turns):
            if (
                adapter_for(row) != profile
                or row["turn"] > job.get("max_turns", settings["max_turns"])
                or any(row.get(k) != v for k, v in binding.items())
                or row["layout_hash"] != layout
                or row["split_group_id"] != layout
                or row["instruction"] != turns[0]["instruction"]
                or row["start_state_hash"] != turns[0]["start_state_hash"]
                or row["injected_fault"] is not (injected and i == 0)
                or row["turn"] != i + int(not injected)
                or any(
                    row.get(k) != job.get(k)
                    for k in ("scenario", "seed", "start", "checkpoint", "intervention")
                )
            ):
                raise ValueError("Inconsistent episode or layout group")
            teacher, run = row["teacher_reply"], row["execution"]
            if not row["injected_fault"]:
                history = _context(row, turns[:i], job, settings, version, checkpoint)
            elif teacher or row["calls"] or row["feedback_in"]:
                raise ValueError("Invalid injected fault")
            if teacher:
                parsed = parse_teacher_reply(
                    teacher["raw_text"],
                    version=version,
                    profile=profile,
                    has_history=bool(history),
                    has_feedback=bool(row["feedback_in"]),
                    request_mode=row["request_mode"],
                    max_steps_per_turn=row["max_steps_per_turn"],
                    include_subtask=row["include_subtask"],
                )
                if parsed != teacher or teacher["raw_text"] != row["attempts"][-1]["raw_text"]:
                    raise ValueError("Teacher reply changed")
            if row.get("error"):
                if row is not turns[-1] or run.get("task_success"):
                    raise ValueError("Unexpected execution after error")
                continue
            if teacher:
                list(_images(row["stop_observation"], profile))
            steps, receipt = run["step_records"], run["feedback"]
            for step in steps:
                if step["start_state_hash"] != expected or type(step["advanced"]) is not bool:
                    raise ValueError("Noncontiguous physical trace")
                expected = step["end_state_hash"]
            if (
                run["stop_state_hash"] != expected
                or receipt.get("measured_outcome") != steps[-1]["measured_outcome"]
            ):
                raise ValueError("Stop point does not match receipt")
            pair = run.get("pair")
            if pair:
                scene = turns[0]["failure_scene"]
                if (
                    pair["R"]["end_state_hash"] != expected
                    or pair["f_hash"] != turns[0]["start_state_hash"]
                    or any(pair.get(key) != scene.get(key) for key in ("A", "B", "f_hash", "failure_code"))
                    or pair["failure_code"] != job["intervention"].upper()
                ):
                    raise ValueError("Mismatched recovery branch")
                c = pair.get("C")
                if version == LEGACY:
                    if "A" not in pair and legacy_controls:
                        control = legacy_controls[episode]
                        if control["f_hash"] != pair["f_hash"] or any(
                            control["B"].get(k) != v for k, v in pair["B"].items()
                        ):
                            raise ValueError("Legacy control verification failed")
                        pair["A"] = control["A"]
                    if c and c.get("mode") == "teacher_end_to_end":
                        c["remaining_plan_id"] = None
                    elif c and "mode" not in c:
                        c["mode"] = "paired_recovery"
                if c:
                    if row is not turns[-1] or run["task_success"] is not c["task_success"]:
                        raise ValueError("Unexpected execution after continuation")
                    if c["mode"] == "paired_recovery" and (version != LEGACY or "c_observation" in row):
                        if row.get("c_observation", {}).get("state_hash") != c["end_state_hash"]:
                            raise ValueError("Missing or mismatched final observation")
                        list(_images(row["c_observation"], profile))
            actual = [s["measured_outcome"] for s in steps if s["advanced"]]
            if (
                len(actual) != receipt["executed_steps"]
                or actual != run["measured_outcomes"]
                or any(
                    s["measured_outcome"] != measured_outcome(s["before_state"], s["after_state"])
                    for s in steps
                )
            ):
                raise ValueError("Execution disagrees with physical measurements")
            if teacher and (
                len(teacher["actions"]) != receipt["planned_steps"]
                or teacher["actions"][: len(steps)] != [s["action"] for s in steps]
                or steps[0]["before_state"] != row["observation"]["state"]
                or steps[0]["start_state_hash"] != row["observation"]["state_hash"]
                or steps[-1]["after_state"] != row["stop_observation"]["state"]
                or steps[-1]["end_state_hash"] != row["stop_observation"]["state_hash"]
                or (receipt["status"] == "ok" and not all(s["completed"] for s in steps))
            ):
                raise ValueError("Execution disagrees with original plan")
        original_masks = [r["supervision"]["loss"] for r in turns]
        classify_trajectory(turns)
        if any(
            mask is not row["supervision"]["loss"] for mask, row in zip(original_masks, turns, strict=True)
        ):
            raise ValueError("Supervision mask differs from verified execution")
    if not rows or seen != jobs.keys() or len(jobs) != len(settings["jobs"]):
        raise ValueError("Empty or incomplete ledger")
    for row in rows:
        if row["supervision"]["loss"]:
            row["reasoning_version"] = REASONING_VERSION if version == VERSION else version
    _verify_candidate_images(source, rows, strict=version != LEGACY)
    return rows


FAMILIES = {
    "dual_bin_sort": "双块分箱",
    "simultaneous_lift": "协同抬梁",
    "hold_and_pull": "按稳抽屉柜并拉开",
    "obstacle_deconfliction": "清障后入盘",
    "handover_reorient": "交接蓝杆入座",
}
BEHAVIORS = {
    CATEGORIES[0]: "自主完成",
    CATEGORIES[1]: "检查点接管完成",
    RECOVERIES[0]: "故障恢复成功",
    RECOVERIES[1]: "闭环自纠错成功",
    CATEGORIES[3]: "未通过隔离",
}
ORIGINS = dict(zip(STARTS, ("自主起步", "检查点接管", "物理故障", "异常回执")))
KINDS = ("action", "actions", "rollout")
MODES = {"paired_recovery": "同后缀严格因果配对", "teacher_end_to_end": "教师端到端完成"}


def _behavior(row):
    return row["trajectory_subcategory"] or row["trajectory_category"]


def distribution_summary(rows):
    episodes, matrix, origins, forms, modes = {}, Counter(), Counter(), Counter(), Counter()
    cube, counts, supervised = defaultdict(set), defaultdict(set), Counter()
    for row in rows:
        episode = row["episode_id"]
        episodes[episode] = row
        if row["teacher_reply"]:
            kind = row["teacher_reply"]["kind"]
            family, behavior = row["source_task_family"], _behavior(row)
            cube[family, behavior, kind].add(episode)
            forms[kind] += int(row["supervision"]["loss"])
            for dimension in (family, behavior):
                counts[dimension, kind].add(episode)
                supervised[dimension, kind] += int(row["supervision"]["loss"])
    for row in episodes.values():
        family = row["source_task_family"]
        matrix[family, row["trajectory_category"]] += 1
        if row["trajectory_subcategory"]:
            matrix[family, row["trajectory_subcategory"]] += 1
        origins[family, row["start"]] += 1
        if _behavior(row) == RECOVERIES[0]:
            modes[row["execution"]["pair"]["C"]["mode"]] += 1

    families = FAMILIES
    if episodes and adapter_for(next(iter(episodes.values()))).env_id != DEFAULT_ENV:
        families = sorted({r["source_task_family"] for r in episodes.values()})

    def by_kind(keys):
        return {
            key: {
                k: {"trajectories": len(counts[key, k]), "supervised_turns": supervised[key, k]}
                for k in KINDS
            }
            for key in keys
        }

    return {
        "trajectories": len(episodes),
        "unique_layouts": len({row["layout_hash"] for row in episodes.values() if "layout_hash" in row}),
        "physical_successes": sum(row["execution"]["task_success"] for row in episodes.values()),
        "accepted": sum(row["eligibility"]["accepted"] for row in episodes.values()),
        "recovery_modes": {k: modes[k] for k in MODES},
        "behaviors": {k: sum(matrix[f, k] for f in families) for k in BEHAVIORS},
        "distribution_matrix": {
            family: {key: matrix[family, key] for key in CATEGORIES + RECOVERIES} for family in families
        },
        "family_starts": {f: {k: origins[f, k] for k in ORIGINS} for f in families},
        "family_kinds": by_kind(families),
        "behavior_kinds": by_kind(BEHAVIORS),
        "by_family_behavior_kind": [
            {"source_task_family": f, "behavior": b, "kind": k, "trajectories": len(ids)}
            for (f, b, k), ids in sorted(cube.items())
        ],
        "supervised_turns": {k: forms[k] for k in KINDS},
    }


def _posthoc_comparison(amortized, batch):
    """Compare one accepted trajectory with one historical recording, including all failed attempts."""
    # Replaying even part of the batch saves time that a fresh collection would need.
    replayed = batch.get("stage") == "replay" or batch.get("replayed_calls", 0)
    seconds = None if replayed else amortized["wall_seconds"]
    tokens, credits = amortized["total_tokens"], amortized["weighted_credits"]

    def ratio(value, bounds):
        if value is None or bounds is None:
            return None
        return [round(value / end, 6) for end in reversed(bounds)]

    def baseline(label, token_range, time_range=None, credit_range=None):
        return {
            "label": label,
            "tokens_per_recording": token_range,
            "wall_seconds": time_range,
            "estimated_credit_range_full_to_zero_cache": credit_range,
            "tokens_ratio": ratio(tokens, token_range),
            "wall_seconds_ratio": ratio(seconds, time_range),
            "estimated_credits_ratio": ratio(credits, credit_range),
        }

    # Only the long recording has a known input/output split. Its cache share is unknown.
    inputs = POSTHOC_TOKENS * 0.9885
    outputs = POSTHOC_TOKENS - inputs
    long_video = baseline(
        "基线 B · 长视频历史精标",
        [POSTHOC_TOKENS, POSTHOC_TOKENS],
        credit_range=[round(inputs * cache_cost + 5 * outputs, 2) for cache_cost in (0.05, 1.0)],
    )
    long_video.update(source="docs/cot.html Fig. 1", sessions_per_recording=67, input_share=0.9885)
    return {
        "per_accepted_trajectory": {
            "total_tokens": tokens,
            "wall_seconds": seconds,
            "weighted_credits": credits,
        },
        "baselines": {
            "A": baseline(
                "基线 A · 短集单次初标（每 4 个动作合并为一单元，无多轮盲审）", [130_000, 260_000], [65, 70]
            ),
            "B_short": baseline("基线 B · 短集全审（多轮物理核查与盲审）", [350_000, 700_000]),
            "B_long": long_video,
        },
    }


# Frozen same-machine ledgers. Reference percentages are estimates, never account readings.
GENERATION_REFERENCE = (
    ("Pilot V3 + 补采", "11 局 / 5 合格 / 12 轮", 35, 220_055, 323_149.4, "≈ 0.041%"),
    ("Batch 1 首产", "60 局 / 38 合格 / 73 轮", 181, 1_019_406, 1_350_558, "≈ 0.190%"),
    (
        "正式试产两批汇总合计（Pilot + Batch 1）",
        "71 局 / 43 合格 / 85 轮",
        216,
        1_239_461,
        1_673_707.4,
        "≈ 0.231%",
    ),
    ("含本次 73 轮 rethink 重刷汇总合计", "重刷直采 24% → 24%", 289, 1_542_680, 2_030_865.6, "≈ 0.287%"),
    ("含早期两轮探索全磁盘历史总计", "pilot_v1 74,372 + pilot_v2 85,749", 333, 1_702_801, None, "≈ 0.317%"),
    ("等量 140 条合格轨迹横向折算", "Batch 1 全口径", None, 3_755_706, None, "≈ 0.70%"),
    ("Batch 1 · 全口径", "每合格局 · 15.52 秒", None, 26_826, None, "≈ 0.0050%"),
    ("Batch 1 · 直接均值", "每合格局", None, 11_034, None, "≈ 0.00206%"),
)


def _episode_reference():
    return [
        {
            "scope": scope,
            "attempts": attempts,
            "completed": completed,
            "total_tokens": tokens,
            "tokens_per_completed": round(tokens / completed),
            "weekly_reference": estimate,
        }
        for scope, attempts, completed, tokens, estimate in (
            ("非 FineART 短集", 140, 140, 29_901_381, "会话累计 ~7%（直接折算 ≈ 0.049%/集）"),
            ("FineART · 仅完成集直接消耗", 20, 20, 63_514_629, "—"),
            ("FineART · 含未完成", 34, 20, 98_624_331, "≈ 18.3%"),
            ("全批汇总合计 · 含未完成", 174, 160, 128_525_712, "≈ 23.8%"),
        )
    ]


def summarize(rows, revision=None):
    dist = distribution_summary(rows)
    batch = rows[-1]["batch"]
    seconds = batch["wall_seconds"]
    calls = [c for r in rows for c in r["calls"] if not c.get("blocked")]
    accepted = [r for r in rows if r["eligibility"]["accepted"]]
    stats = {}
    for name, subset in (
        ("all", calls),
        ("accepted", [c for row in accepted for c in row["calls"] if not c.get("blocked")]),
        ("live", [c for c in calls if not c.get("replayed")]),
        ("replayed", [c for c in calls if c.get("replayed")]),
    ):
        stats[name] = {
            key: round(sum(c.get(key, 0) for c in subset), 4)
            for key in (
                "input_tokens",
                "cached_input_tokens",
                "output_tokens",
                "total_tokens",
                "weighted_credits",
            )
        }
        stats[name]["calls"] = sum(c.get("attempts", 1) for c in subset)
    count = dist["accepted"]
    amortized = {
        k: round(v / count, 4) if count and not batch["unmetered_calls"] else None
        for k, v in {**stats["all"], "wall_seconds": seconds}.items()
    }
    durations = [row["episode_wall_seconds"] for row in accepted if "episode_wall_seconds" in row]
    direct = {k: round(v / count, 4) if count else None for k, v in stats["accepted"].items()}
    direct["wall_seconds"] = round(sum(durations) / count, 4) if count and len(durations) == count else None
    return {
        "distribution_summary": dist,
        "quota_telemetry": batch.get("quota_telemetry"),
        **({"rethink": revision} if revision else {}),
        "episode_pilot_200": _episode_reference(),
        "direct_per_accepted_trajectory": direct,
        "batch": batch,
        "billing": stats,
        "per_accepted_trajectory": amortized,
        "throughput": {
            "episodes_per_hour": round(3600 * dist["trajectories"] / seconds, 4),
            "accepted_per_hour": round(3600 * count / seconds, 4),
            "decisions_per_second": round(sum(not r["injected_fault"] for r in rows) / seconds, 4),
        },
        "posthoc_comparison": _posthoc_comparison(amortized, batch),
    }


def _view(row):
    run, teacher = row["execution"], row["teacher_reply"]
    steps = run.get("step_records", [])
    end = run.get("pair", {}).get("C")
    return {
        "reasoning_version": row.get("reasoning_version", "original"),
        "record_id": f"{row['episode_id']}/T{row['turn']:02}",
        "source": {
            "dataset_id": row.get("env_id", "Trossen"),
            "episode_id": row["episode_id"],
            "split_group_id": row["layout_hash"],
        },
        "task": row["instruction"],
        "subtask": teacher and teacher["subtask"],
        "state_before": steps[0]["before_state"] if steps else None,
        "action": [step["action"] for step in steps if step["advanced"]],
        "transition_reasoning": teacher["raw_text"].partition("</think>")[0].removeprefix("<think>")
        if teacher
        else None,
        "result": {
            "outcome": run.get("measured_outcomes"),
            "feedback": run.get("feedback"),
            "task_success": run.get("task_success"),
            "stop_state_hash": run.get("stop_state_hash"),
            **({"recovery_mode": end["mode"], "final_state_hash": end["end_state_hash"]} if end else {}),
            "state_after": steps[-1]["after_state"] if steps else None,
        },
        "provenance": {"pre_state_mode": "forward", "injected_fault": row["injected_fault"]},
        "loss": row["supervision"]["loss"],
    }


def _candidate(row, images, *, fast):
    sample = assemble_sft(adapt_generated(row, images), think_mode="fast" if fast else "cot")
    # Preserve the historical flat candidate schema and verified eligibility provenance.
    metadata = sample.pop("metadata")
    if row.get("reasoning_version") == LEGACY_V1:
        # The original generate_v1 ledgers serialized split_group_id before turn.
        metadata = {k: metadata[k] for k in ("episode_id", "split_group_id", "turn")}
    return {**sample, **metadata, "eligibility": row["eligibility"]}


def export(source, dest, *, mirror_html=None, legacy_controls=None):
    rows, revision = _projection(source, legacy_controls)
    audit, candidates = dest / "audit", dest / "candidates"
    audit.mkdir()
    (candidates / "images").mkdir(parents=True)
    slow, fast, rejected = [], [], []
    for row in rows:
        if not row["supervision"]["loss"]:
            rejected.append(row)
            continue
        images = []
        for relative, data in _images(row["observation"], adapter_for(row)):
            path = candidates / relative
            if not path.exists():
                path.write_bytes(data)
            if path.read_bytes() != data:
                raise ValueError("Exported image does not match the observed frame")
            images.append(relative)
        slow.append(_candidate(row, images, fast=False))
        fast.append(_candidate(row, images, fast=True))
    write_jsonl(candidates / "sft_cot.jsonl", slow)
    write_jsonl(candidates / "fast_measured_rollout.jsonl", fast)
    views = [_view(r) for r in rows]
    if revision:
        for view in views:
            view["reasoning_version"] = REASONING_VERSION
            view["provenance"]["revised"] = view["loss"]
    write_jsonl(audit / "episode_actions_view.jsonl", views)
    write_jsonl(audit / "rejected.jsonl", rejected)
    return _report(rows, dest, mirror_html, revision)


def report(source, dest, *, mirror_html=None, legacy_controls=None):
    rows, revision = _projection(source, legacy_controls)
    return _report(rows, dest, mirror_html, revision)


def _table(headers, records, *, bold_rows=()):
    def cells(tag, row, bold=False):
        values = (escape(str(x)) for x in row)
        if bold:
            values = (f"<strong>{value}</strong>" for value in values)
        return "<tr>" + "".join(f"<{tag}>{value}</{tag}>" for value in values) + "</tr>"

    return (
        '<div class="scroll"><table>'
        + cells("th", headers)
        + "".join(cells("td", row, i in bold_rows) for i, row in enumerate(records))
        + "</table></div>"
    )


_STYLE = """
*{box-sizing:border-box}html{scroll-padding-top:1rem}body{margin:0;color:#18384a;background:#f1f5f5;
font:16px/1.65 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
header{background:#123647;color:#fff;padding:2.3rem 0 1.6rem}
main,.wrap{max-width:1240px;margin:auto;padding:0 clamp(14px,3.3vw,46px)}
h1,h2,h3,h4,p{margin:.55em 0}h1{font-size:clamp(25px,4vw,42px);line-height:1.25}
h2{font-size:clamp(21px,3vw,28px);line-height:1.35;margin-bottom:1rem}
h3{font-size:19px;margin-top:1.25em}h4{font-size:16px}small,.note,figcaption{color:#506977;font-size:14px}
header small,nav a{color:#b8ece5}header small{letter-spacing:.16em}
nav{display:flex;flex-wrap:wrap;gap:.4em 1.4em;margin-top:1.2em}a,summary{color:#006b60;text-underline-offset:4px}
section{margin:2.5rem 0}section>h2:before{counter-increment:part;content:counter(part,decimal-leading-zero);
color:#00796e;font-weight:500;margin-right:.65em}main{counter-reset:part}
.panel,article,.tile,details.episode{background:white;border:1px solid #d7e3e4;border-radius:15px;
padding:clamp(12px,2vw,24px);min-width:0;overflow-wrap:anywhere}
.tiles,.columns,.views{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
.pairs{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.pairs>div{min-width:0}
.pairs pre{max-height:41rem}.columns{grid-template-columns:repeat(3,minmax(0,1fr))}.tile strong{display:block;font-size:clamp(20px,2.1vw,30px);
font-weight:650;line-height:1.5;color:#0c675e;overflow-wrap:anywhere}.tile{padding:16px 19px}
.tile.highlight{background:#06665d;color:white}.highlight strong,.highlight small{color:white}
.scroll{overflow:auto;border-radius:10px;background:white;margin:.75em 0}
table{border-collapse:collapse;width:100%;text-align:left;font-size:14px}
th,td{padding:.7rem .85rem;border-bottom:1px solid #deeaeb;vertical-align:top}
th{color:white;background:#20495b;font-weight:550;white-space:nowrap}
td{min-width:6rem;white-space:pre-wrap;overflow-wrap:anywhere}td:first-child{min-width:8rem;font-weight:550}
tr:nth-child(even){background:#f6f9fa}.steps td:first-child{min-width:4em}
.steps td:not(:first-child){min-width:11rem;font:14px/1.6 ui-monospace,monospace}
code,pre{font:14px/1.65 ui-monospace,monospace}
pre{white-space:pre-wrap;overflow-wrap:anywhere;padding:1em;background:#edf4f5;border-radius:10px;
max-height:34rem;overflow:auto;margin:.6rem 0}.think{font:16px/1.7 system-ui;white-space:pre-wrap;
border-left:3px solid #348579;background:#f1f8f5}.panel>h3:first-child,article>h3:first-child{margin-top:0}
article,details.episode{margin:1rem 0}summary{cursor:pointer;font-weight:600;padding:.45em 0}
details[open]>summary{margin-bottom:.6rem}.episode article{border-radius:0;border-width:1px 0 0;padding-inline:0}
.badge{display:inline-block;background:#dff4ef;color:#075e54;border-radius:6px;padding:.2em .6em;margin:0 .45em .25em 0;
font-size:14px}.bad{background:#ffeddd;color:#934516}.views{gap:6px}figure{margin:0;text-align:center}
.views svg{width:100%;height:auto;display:block;border-radius:7px;background:#edf4f5}
.flow{display:block;width:100%;min-width:830px}.flow text{font:15px system-ui;fill:#244657;text-anchor:middle}
.flow .heading{font-weight:650;font-size:18px;fill:#134c53}.flow path{fill:none;stroke:#258071;stroke-width:2}
.bar{height:12px;border-radius:4px;background:#dfebec;margin:.35em 0 .75em;overflow:hidden;display:flex}
.bar i{display:block;background:#128476}.bar i+ i{background:#7dbbb5}
.bar.warning i{background:#d0833d}.between{display:flex;justify-content:space-between;flex-wrap:wrap;gap:.4em}
.compare{background:#eef6f6;border-radius:10px;padding:1rem;margin:.8em 0}
.filters label{display:inline-block;cursor:pointer;margin:3px 6px 3px 0;padding:.4em .8em;
border-radius:8px;background:#fff;border:1px solid #c4d7da}.filters input{position:absolute;opacity:0}
.filters input:checked+label{background:#155467;color:white}.filters input:focus-visible+label{outline:3px solid #db8b35}
#pass:checked~.fail,#fail:checked~.pass{display:none}
@media(max-width:930px){.tiles,.views{grid-template-columns:repeat(2,minmax(0,1fr))}
.columns,.pairs{grid-template-columns:1fr}.tile{padding:12px}.views{gap:8px}}
@media(max-width:620px){body,.think{font-size:15px}.tiles{gap:6px}summary{font-size:15px}
small,.note{font-size:13px}td,th{padding:.5rem}header{padding:1.4rem 0}section{margin:1.6rem 0}}
"""


def _architecture(profile):
    nodes = [
        (20, 20, "多源双臂仿真场景", "自主起步 · 检查点接管", "物理故障 · 异常回执"),
        (380, 20, "当轮公开观测", "四路相机实时帧 · 双臂实测位姿", "夹爪开度 · 已执行动作 · 回执"),
        (740, 20, "教师模型", "自然具身推理与动作规划", "每轮只看当前与过去"),
        (740, 204, "MuJoCo 连续推进", "执行至计划末尾或异常停止", "保留每步物理实测变化"),
        (380, 204, "零额外模型调用", "0 Token 物理裁判 · 预测核验", "白名单重建 · 图像摘要校验"),
        (20, 204, "三套视图与隔离池", "慢思考训练 · 实测快分支 · 质检", "未通过的轨迹不参与训练"),
    ]
    if profile.env_id != DEFAULT_ENV:
        nodes[0] = (20, 20, profile.env_id, "自主起步", "独立训练场景")
        nodes[1] = (
            380,
            20,
            "当轮公开观测",
            f"{len(profile.cameras)} 路相机实时帧 · 实测位姿",
            "夹爪开度 · 已执行动作 · 回执",
        )
        nodes[3] = (740, 204, "物理仿真连续推进", *nodes[3][3:])
    blocks = []
    for x, y, title, line1, line2 in nodes:
        blocks.append(f"""<g transform="translate({x} {y})">
<rect width="300" height="112" rx="13" fill="#edf6f5" stroke="#9ccac5"/>
<text class="heading" x="150" y="32">{title}</text><text x="150" y="63">{line1}</text>
<text x="150" y="87">{line2}</text></g>""")
    return (
        """<div class="scroll"><svg class="flow" viewBox="0 0 1060 438" role="img"
aria-label="教师只接收当轮公开观测，物理裁判独立判定。">
<defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto">
<polygon points="0,0 6,3 0,6" fill="#258071"/></marker></defs>
<rect x="358" y="188" width="700" height="233" rx="17" fill="#fffaf1" stroke="#a06a2a" stroke-dasharray="7 5"/>
<g marker-end="url(#arrow)"><path d="M320 76H378"/><path d="M680 76H738"/>
<path d="M890 132V202"/><path d="M740 260H682"/><path d="M380 260H322"/>
<path d="M780 204V163H462V134"/></g>
<text x="610" y="155">未完成时更新公开观测</text>
<text x="708" y="355" class="heading">私有物理真值区 · 禁止流入模型输入</text>
<text x="708" y="388">场景编号、参考动作、物体归属、判定阈值、对照结果和未来图像只供核验</text>
"""
        + "".join(blocks)
        + """</svg></div>
<p class="note">只有任务指令、当轮画面与实测值、实际推进的历史动作和合法异常回执进入下一轮。
冻结后缀的终点图仅供审核。窄屏可横向查看流程和表格。</p>"""
    )


def _format_guide(limit, include_subtask, profile):
    side = profile.arms[0]
    arm, gripper = source_part_keys(side)
    content = _table(
        ["具身五维信息标准", "按现场需要组织为一至三段连贯英文，可合并、调整顺序"],
        [
            ("前序进展与回执", "有已执行前缀才核对进展。有异常时指出受阻动作、停滞臂或中断位置。"),
            ("物体与支撑关系", "直接描述物体、容器和桌面的方位、承重与间隙，避免镜头旁白。"),
            (
                "夹爪接触与不确定性",
                "用位姿和开度区分对准、接触、夹持与按压。闭爪后还要验证离地，遮挡处保留不确定性。",
            ),
            ("定量动作演进", "串起动作意图与配合，合并同向微步，说明距离、开度和必要的高度裕量。"),
            ("物理约束与预期判据", "解释先后顺序如何防滑、防倾覆或防带出，指出下一次可验证的变化。"),
        ],
    )
    step = {gripper: {"width": 4.4}}
    moves = [step, {arm: {"z": 6}}]
    examples = [
        ("单步 action", "打开夹爪", "action", step),
        ("子任务序列 actions", "释放并抬腕", "actions", moves),
        ("逐步预测 rollout", "释放并抬腕", "rollout", [{"action": a, "outcome": a} for a in moves]),
    ]
    examples_html = []
    for title, subtask, kind, value in examples:
        body = {"subtask": subtask} if include_subtask else {}
        body[kind] = value
        examples_html.append(f'<div class="panel"><b>{title}</b><pre>{escape(compact(body))}</pre></div>')
    feedback = compact(
        {
            "status": "error",
            "planned_steps": 2,
            "executed_steps": 1,
            "skipped_steps": 1,
            "failed_arms": [side],
            "measured_outcome": {},
        }
    )
    return f"""<p>内层 <code>&lt;think&gt;…&lt;/think&gt;</code> 记录可核对的物理推演。
空思考短输出没有这段推演。一次思考可以规划完整子任务（subtask）的 1 至 {limit} 步。</p>
{content}<p>外层紧接 <code>&lt;/think&gt;</code>、一个空行和一行紧凑 JSON。以下为格式示例。
平移与夹爪全开度增量用 cm，角度用 rad。正数开爪，负数闭合，空动作保持一拍。</p>
<div class="columns">{"".join(examples_html)}</div>
<h3>异常回执示例</h3><pre>Feedback: {escape(feedback)}</pre>
<p class="note">计划两步，第一步已执行，第二步机械臂报错。下一轮仅保留已推进的动作，并核对新画面。</p>"""


def _sft_preview(sample):
    return "".join(
        f"<h4>[{m['role']}]</h4>" + _pre(m["content"], "think" if m["role"] == "assistant" else "")
        for m in sample["messages"]
    )


def _posthoc_panel(rows):
    table = _table(
        ["事后标注字段", "前向推理如何使用", "隔离内容"],
        [
            (
                "prior_memory",
                "只取起点前或当时已经确认的进展，分开核对步号与帧号。",
                "未确认、无时间依据和未来记忆",
            ),
            (
                "state_before",
                "把物体、支撑面和方位写成场景。用夹爪实测值与接触证据限定判断。",
                "后续画面与遮挡处的猜测",
            ),
            (
                "action",
                "从名称、阶段、描述及双臂运动中提取意图，用当轮控制量说明过程。",
                "超出本轮的动作和执行后测量",
            ),
            (
                "transition_reasoning",
                "把事后解释改写为物理机制与可检验的预期，例如抬起时物体应随爪移动。",
                "已发生的位移和成功结论",
            ),
            ("result", "只在左侧原始标注中展示，供审核。", "结果、终态与本轮新增记忆全部排除"),
        ],
    )
    parts = [
        "<p><b>事后打标字段拼接对照示例 · 仅供格式对齐展示，不混入本批仿真训练集</b></p>",
        (
            "<p>两条路线共用 v4 消息格式与自然推理标准。下方保留原始字段，动作意图、物理机制和验证判据按当轮证据改写。"
            "相机占位符与机器人对应，RoboDojo 为三路，FineART 为四路。RoboDojo 开度沿用数据集的 0–8.8 cm 映射，未另行标定。示例只展示消息。</p>"
        ),
        table,
    ]
    selected = [r for r in rows if r["supervision"]["loss"] is True]
    online = next(
        (r for r in selected if r["teacher_reply"]["kind"] == "actions"), next(iter(selected), None)
    )
    examples = list(posthoc_examples())
    for index, (label, source, raw, sample) in enumerate(examples):
        parts.append(
            f'<details class="episode"{" open" if index == 1 else ""}><summary>{escape(label)}</summary>'
            f'<p class="note">{escape(source)}</p><div class="pairs">'
            "<div><h3>ljx · 原始结构化字段</h3>"
            + _pre(json.dumps(raw, ensure_ascii=False, indent=2))
            + "</div><div><h3>前向拼接 · eef_delta_cm_rad_v4</h3>"
            + _sft_preview(sample)
            + "</div></div></details>"
        )
    if online:
        left = examples[1][-1]
        sample = _candidate(
            online, [p for p, _ in _images(online["observation"], adapter_for(online))], fast=False
        )
        parts.append(
            '<h3>同构对照 · 完整训练消息</h3><div class="pairs">'
            '<div class="panel"><b>事后打标 · RoboDojo 试抬</b>'
            + _sft_preview(left)
            + f'</div><div class="panel"><b>本批在线仿真 · {escape(FAMILIES.get(online["scenario"], online["scenario"]))} · 第 {online["turn"]} 轮</b>'
            + _sft_preview(sample)
            + "</div></div>"
        )
    return "".join(parts)


def _quality_table(rows):
    accepted = [r for r in rows if r["supervision"]["loss"] is True]
    if not accepted:
        return "<p>没有合格监督轮次。</p>"
    n = len(accepted)
    revised = "quality_before" in accepted[0]
    before = [r["quality_before"] for r in accepted] if revised else []
    after = [_quality_flags(r) for r in accepted]
    metrics = []
    for key, label in (
        ("state_numbering", "S0..SK 状态编号"),
        ("segmented_transport", "固定四段填空传输"),
        ("camera_narration", "镜头旁白腔"),
        ("empty_receipt", "无历史无回执空报无故障"),
        ("teacher_rules", "教师采集规则混入训练 system"),
        ("any_template", "任一模板黑话"),
    ):
        metrics.append(
            [
                label,
                f"{sum(m[key] for m in before)}/{n}" if revised else "—",
                f"{sum(m[key] for m in after)}/{n}",
            ]
        )
    if revised:
        metrics.extend(
            [
                [
                    "固定控制 JSON 逐字节一致",
                    "原始对照",
                    f"{sum(r['fixed_control_match'] for r in accepted)}/{n}",
                ],
                [
                    "公开观测图像一致",
                    "原始对照",
                    f"{sum(r['matching_images'] for r in accepted)}/{n * len(adapter_for(accepted[0]).cameras)}",
                ],
            ]
        )
    note = (
        "逐轮对照原始采集，图像按公开帧的 SHA-256 核验。"
        if revised
        else "当前为直接采集记录，未执行固定动作刷新。"
    )
    return (
        _table(["自然推理反模板质量核验表", "清洗前", "清洗后" if revised else "当前批次"], metrics)
        + f'<p class="note">{note}模板项统计命中数，传输按采集协议统计。物理判断仍需结合图像审核。</p>'
    )


def _aligned_views(rows):
    accepted = [row for row in rows if row["supervision"]["loss"]]
    if not accepted:
        return "<p>本批没有合格监督轮次，未生成训练样本。</p>"
    row = next((r for r in accepted if r["teacher_reply"]["kind"] == "rollout"), accepted[0])
    images = [relative for relative, _ in _images(row["observation"], adapter_for(row))]
    views = [
        ("慢思考训练", "candidates/sft_cot.jsonl", _candidate(row, images, fast=False)),
        ("实测快分支", "candidates/fast_measured_rollout.jsonl", _candidate(row, images, fast=True)),
        ("逐轮质检", "audit/episode_actions_view.jsonl", _view(row)),
    ]
    result = [
        f"""<p>取自同一条 <code>turns.jsonl</code> 主记录，{escape(FAMILIES.get(row["scenario"], row["scenario"]))} · 第 {row["turn"]} 轮。
两套训练样本引用相同的 {len(images)} 帧输入。慢分支展示当前通过核验的推理与原控制，快分支用物理实测变化填写 outcome，
质检视图按事后打标字段对齐。</p><div class="columns">"""
    ]
    for title, path, record in views:
        sample = record["messages"][-1]["content"] if "messages" in record else compact(record["result"])
        result.append(f"""<div class="panel"><b>{title}</b><br><code>{path}</code>
<pre>{escape(sample)}</pre><details><summary>查看完整记录</summary>
<pre>{escape(compact(record))}</pre></details></div>""")
    return "".join(result) + "</div>"


def _number(value):
    if value is None:
        return "—"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def _overview(summary):
    dist = summary["distribution_summary"]
    total, passed = dist["trajectories"], dist["accepted"]
    batch = summary["batch"]
    bill = summary["billing"]["all"]
    full, direct = summary["per_accepted_trajectory"], summary["direct_per_accepted_trajectory"]
    tiles = [
        ("生成总局数", str(total), f"{dist['unique_layouts']} 个独立场景布局"),
        ("物理成功", str(dist["physical_successes"]), "按最终物理状态判定"),
        ("监督合格入库", f"{passed} / {total}", f"合格率 {passed / total:.1%}"),
        ("有效慢思考监督", f"{sum(dist['supervised_turns'].values())} 轮", "排除拒绝和未通过轮次"),
        (
            "总墙钟耗时",
            _number(batch["wall_seconds"]) + " 秒",
            f"每小时合格 {_number(summary['throughput']['accepted_per_hour'])} 局",
        ),
        ("总 Token", _number(bill["total_tokens"]), f"加权额度 {_number(bill['weighted_credits'])}"),
        (
            "每条合格轨迹 · 全口径",
            _number(full["total_tokens"]),
            f"Token · 加权额度 {_number(full['weighted_credits'])}",
        ),
        (
            "合格局直接均值",
            _number(direct["total_tokens"]),
            f"Token · 加权额度 {_number(direct['weighted_credits'])}",
        ),
    ]
    cards = "".join(
        f'<div class="tile{" highlight" if i == 2 else ""}">{label}<strong>{value}</strong><small>{note}</small></div>'
        for i, (label, value, note) in enumerate(tiles)
    )
    info = "上方耗时与词元仅计原始物理采集，推理刷新在成本对比中单列。" if "rethink" in summary else ""
    if batch.get("stage") == "replay" or batch.get("replayed_calls"):
        info += "本批包含重放，速度仅反映本地处理，词元沿用原调用账单。"
    if batch["unmetered_calls"]:
        info += "存在未计量的调用，已知总量仅为下限，全口径均值不作估算。"
    return f'<div class="tiles">{cards}</div><p>{info}</p>'


def _bar(label, value, low, high=None, warning=False):
    extra = f'<i style="width:{high - low:.5f}%"></i>' if high is not None else ""
    return (
        f'<div class="between"><b>{label}</b><span>{value}</span></div>'
        f'<div class="bar{" warning" if warning else ""}"><i style="width:{low:.5f}%"></i>{extra}</div>'
    )


def _distribution(dist):
    families = {f: FAMILIES.get(f, f) for f in dist["distribution_matrix"]}
    definitions = [
        "从初始画面独立完成任务。",
        "从已执行一段动作的现场继续完成。",
        "识别并修复物理故障，从同一故障状态直接继续会失败。",
        "收到异常回执后，根据实测偏差调整动作并完成。",
        "物理任务失败，或物理成功但预测、回执或证据未通过，整局 loss=False。",
    ]
    result = ['<div class="panel">']
    for (key, label), note in zip(BEHAVIORS.items(), definitions):
        count = dist["behaviors"][key]
        percent = 100 * count / dist["trajectories"]
        result.append(_bar(label, f"{count} 局 · {percent:.1f}%", percent, warning=key == CATEGORIES[3]))
        result.append(f'<p class="note">{note}</p>')
    modes = dist["recovery_modes"]
    result.append(
        "</div><p>合格故障恢复中，"
        + "，".join(f"<b>{label}</b> {modes[k]} 局" for k, label in MODES.items())
        + "。五类行为按最终判定互斥计数，任务起点按初始条件独立统计。</p>"
    )
    for title, key, cols in [
        ("任务族 × 最终行为", "distribution_matrix", BEHAVIORS),
        ("任务族 × 任务起点", "family_starts", ORIGINS),
    ]:
        result.append(
            f"<h3>{title}（局）</h3>"
            + _table(
                ["任务族", *cols.values()],
                [[label, *(dist[key][f][c] for c in cols)] for f, label in families.items()],
            )
        )
    result.append(
        "<p>输出形式按实际答复统计。每格为“出现过该形式的局数 / 有效监督轮次”，同一局可含多种形式。</p>"
    )
    for label, key, groups in [
        ("任务族", "family_kinds", families),
        ("最终行为", "behavior_kinds", BEHAVIORS),
    ]:
        result.append(
            f"<h3>{label} × 输出形式</h3>"
            + _table(
                [label, *KINDS],
                [
                    [
                        name,
                        *(
                            f"{cell['trajectories']} / {cell['supervised_turns']}"
                            for cell in dist[key][k].values()
                        ),
                    ]
                    for k, name in groups.items()
                ],
            )
        )
    return "".join(result)


def _quota_panel(summary):
    records = []
    notes = []
    sources = [("原始采集", summary)]
    if summary.get("rethink"):
        sources.append(("rethink", summary["rethink"]))
    for label, source in sources:
        telemetry = source.get("quota_telemetry") or {}
        before, after = telemetry.get("before"), telemetry.get("after")
        if not (before or after):
            notes.append(
                "采集时未采样官方额度计数器，按词元账单与同机参考基准折算。"
                if label == "原始采集"
                else "rethink 未取得官方额度快照。"
            )
            continue
        counter = before or after
        delta = telemetry.get("used_percent_delta")
        records.append(
            [
                label,
                counter["plan_type"] or "—",
                _number(counter["window_minutes"]),
                f"{before['used_percent']}%" if before else "—",
                f"{after['used_percent']}%" if after else "—",
                f"{delta:+.4g} 个百分点" if delta is not None else "不可比",
            ]
        )
    table = (
        _table(["阶段", "计划", "窗口（分钟）", "开始前", "结束后", "账户用量变化"], records)
        if records
        else ""
    )
    return f"""<div class="panel"><h3>官方账户额度直采 · account/rateLimits/read</h3>
{table}<p>{" ".join(notes)}</p>
<small>promax 的 7 天窗口以整数 1% 为粒度。小批量消耗低于 1% 时可能未跨整点，差值为零仍可能产生消耗。
计数器反映整个账户，可能包含并发使用。缺少快照或窗口切换时不计算差值。</small></div>"""


def _billing_table(stats, scopes):
    records = []
    for key, label in scopes:
        bill = stats[key]
        inputs, cached = bill["input_tokens"], bill["cached_input_tokens"]
        records.append(
            [
                label,
                _number(bill["calls"]),
                _number(inputs),
                _number(cached),
                f"{cached / inputs:.2%}" if inputs else "—",
                _number(bill["output_tokens"]),
                _number(bill["total_tokens"]),
                _number(bill["weighted_credits"]),
            ]
        )
    return _table(["范围", "调用", "输入", "缓存输入", "缓存命中率", "输出", "总词元", "加权额度 W"], records)


def _cost_reference(episodes):
    rows = [
        [label, scope, _number(tokens), estimate, _number(calls), _number(credits), "—"]
        for label, scope, calls, tokens, credits, estimate in GENERATION_REFERENCE
    ]
    rows.extend(
        [
            "ljx 事后打标 · " + row["scope"],
            f"{row['attempts']} 尝试 / {row['completed']} 完成",
            _number(row["total_tokens"]),
            row["weekly_reference"],
            "—",
            "—",
            _number(row["tokens_per_completed"]),
        ]
        for row in episodes
    )
    return (
        "<h3>轨迹生成 · 全部批次汇总合计与 ljx 事后打标 · episode_pilot_200 对比</h3>"
        "<p><strong>轨迹生成全历史共 333 次在线调用，1,702,801 tokens，约占周额度 0.317%，不到 1/3 个百分点。</strong>"
        "生成侧各累计行已包含前序批次，请勿相加。</p>"
        + _table(
            [
                "批次 / 口径",
                "范围",
                "词元（tokens）",
                "参考周额度",
                "在线调用",
                "加权额度 W",
                "词元 / 完成集",
            ],
            rows,
            bold_rows={2, 3, 4, 5, 8, 11},
        )
        + "<p>按 Batch 1 全口径每合格局约 26,826 tokens 折算（1,019,406 ÷ 38 × 140），"
        "<strong>生成 140 条合格轨迹约占周额度 0.70%，约为 ljx 140 短集会话累计用量（~7%）的 1/10。</strong>"
        "等量折算未计入历史总计。除会话累计和直采读数外，周额度均为参考估算。</p>"
    )


def _cost(summary):
    scopes = [("live", "在线"), ("replayed", "断点重用"), ("all", "合计")]
    parts = [
        _quota_panel(summary),
        "<h3>本批采集账单</h3>",
        _billing_table(summary["billing"], [*scopes, ("accepted", "合格局")]),
        _table(
            ["本批每合格局", "词元", "秒", "加权额度 W"],
            [
                [
                    label,
                    *(_number(summary[key][k]) for k in ("total_tokens", "wall_seconds", "weighted_credits")),
                ]
                for key, label in (
                    ("per_accepted_trajectory", "全口径"),
                    ("direct_per_accepted_trajectory", "直接均值"),
                )
            ],
        ),
        """<p>全口径将失败、重试与整批墙钟时间分摊到合格局。直接均值只计合格局，单局时长可能并发重叠。
加权额度 W = 未缓存输入 + 0.05 × 缓存输入 + 5 × 输出。断点重用列为历史账单，不计入本次在线消耗。</p>""",
    ]
    if revision := summary.get("rethink"):
        parts.extend(
            [
                f"<h3>rethink 独立账单 · {_number(revision['supervised_turns'])} 轮 · {_number(revision['wall_seconds'])} 秒</h3>",
                _billing_table(revision["billing"], scopes),
            ]
        )
    parts.extend(
        [
            _cost_reference(summary["episode_pilot_200"]),
            """<p>Batch 1 全口径为 26,826 词元 / 合格局，约为事后打标全批均值的 1/30、
短集均值的 1/8、FineART 全口径均值的 1/184。录像长度、动作密度与任务形态不同，
每完成集和每合格局只作量级比较。</p>""",
            "<h3>已启用的额度优化与质量保障核查</h3>",
            _table(
                ["机制", "保留的证据与核验"],
                [
                    ("常驻 single_call", "单轮结构化回复，无工具调用，按调用次数轮换连接。"),
                    (
                        "新版跨模式、跨阶段 1,208-token 静态前缀",
                        "逐字节复用以利缓存，阶段规则独立传递，信息零删减。",
                    ),
                    ("紧凑 v4 增量 JSON", "省略无变化项，协议解析并核对控制字节。"),
                    ("断点摘要重用", "匹配请求与图像摘要，在线和重用分别计量。"),
                    ("预算熔断", "调用数与词元双限，异常停止保留账单。"),
                    ("rethink 仅重刷合格轮次", "固定控制与原图，只刷新推理，不重跑物理仿真。"),
                ],
            ),
        ]
    )
    return "".join(parts)


def _frames(observation, title, gallery, profile=None):
    if observation is None:
        return ""
    views = []
    profile = profile or get_sim_adapter()
    labels = {
        "cam_high": "高位全景",
        "cam_low": "低位全景",
        "cam_left_wrist": "左腕",
        "cam_right_wrist": "右腕",
    }
    for name in profile.cameras:
        label = labels.get(name, name)
        data = observation["frames"][name]
        key = "frame-" + sha256_hex(data)
        gallery.setdefault(key, data)
        views.append(
            f'<figure><svg viewBox="0 0 640 360" role="img" aria-label="{title} · {label}">'
            f'<use href="#{key}"/></svg><figcaption>{label}</figcaption></figure>'
        )
    return f'<h4>{title}</h4><div class="views">{"".join(views)}</div>'


def _pre(value, style=""):
    text = value if isinstance(value, str) else compact(value)
    return f'<pre class="{style}">{escape(text)}</pre>'


def _steps(row):
    teacher, run = row["teacher_reply"], row["execution"]
    records = run.get("step_records", [])
    actions = teacher["actions"] if teacher else [r["action"] for r in records]
    predicted = teacher and teacher["predicted_outcomes"]
    table = []
    for i, action in enumerate(actions):
        measured = "未执行"
        if i < len(records):
            record = records[i]
            measured = compact(record["measured_outcome"])
            if not record["completed"]:
                measured += "（停滞）" if record["advanced"] else "（拒绝）"
        table.append([i + 1, compact(action), compact(predicted[i]) if predicted else "无预测", measured])
    return (
        '<div class="steps">' + _table(["步", "动作命令", "模型预测变化", "物理实测变化"], table) + "</div>"
    )


_FAULTS = {
    "retained_grasp": "蓝块已到盒内，左爪仍未松开",
    "unsupported_placement": "蓝块提前释放，尚未得到盒底支撑",
    "underclosed_grasp": "双爪未夹紧横梁两端",
    "unbraced_handle_grasp": "右爪已夹住把手，左手未按稳柜顶",
    "underclosed_green_grasp": "红障已移开，左爪未夹紧绿块",
    "retained_socket_grasp": "蓝杆已降到插座内，右爪仍未松开",
}


def _recovery(turns, gallery, *, show_start=False):
    first, last = turns[0], turns[-1]
    pair = last["execution"].get("pair", first.get("failure_scene"))
    if not pair:
        return ""
    b, r, c = pair["B"], pair["R"], pair.get("C")
    mode = MODES.get(c and c.get("mode"), "尚未完成恢复")
    negative = "任务失败" if b["task_success"] is False else "任务完成"
    if b["error_code"] is not None:
        negative = "执行被拒绝，无法验证"
    stage = "已达到修复目标" if r.get("stage_goal_met") else "未确认修复目标"
    verdict = "任务完成" if c and c["task_success"] else "未完成"
    matched = b["start_state_hash"] == pair["f_hash"] == r["start_state_hash"]
    origin = "B 和 R 从相同的物理状态出发" if matched else "起点不一致，无法配对"
    result = [f'<div class="compare"><b>恢复对照 · {mode}</b>']
    if show_start:
        result.append(_frames(first.get("observation"), "故障现场 F", gallery))
    result.append(
        f"<p>F · {_FAULTS[first['intervention']]}。{origin}。</p>"
        f"<p>不修复 → B · {negative}。</p><p>教师修复 → R · {stage}。终态 C · {verdict}。</p>"
    )
    if c and c["mode"] == "paired_recovery":
        if c["remaining_plan_id"] == b["remaining_plan_id"] and c["remaining_plan_id"]:
            result.append("<p>修复后实际执行了与 B 完全相同的后续动作。下图记录继续执行后的终点。</p>")
        else:
            result.append("<p>后续动作不一致，不能作为严格因果对照。</p>")
        result.append(
            _frames(last.get("c_observation"), "冻结后缀终态 C", gallery)
            or "<p>历史记录未采集 C 终点图像。</p>"
        )
    elif c:
        result.append("<p>教师亲自完成任务，未追加冻结动作。最后一轮停止点即为终态。</p>")
        result.append(_frames(last.get("stop_observation"), "教师完成终态", gallery))
    return "".join(result) + "</div>"


def _turn(row, gallery):
    teacher, run = row["teacher_reply"], row["execution"]
    subtask = teacher and teacher.get("subtask")
    heading = "注入的异常回执" if row["injected_fault"] else f"第 {row['turn']} 轮"
    if teacher:
        heading += " · " + teacher["kind"]
    status = "监督入选" if row["supervision"]["loss"] else "未纳入训练 · 原始采集记录"
    tokens = sum(call.get("total_tokens", 0) for call in row["calls"])
    content = [
        (
            f'<div class="between"><b>{heading} · {status}</b>'
            f"<small>{tokens:,} Token · {_number(row['wall_seconds'])} 秒</small></div>"
        )
    ]
    if subtask:
        content.append(f"<p>子任务 · {escape(subtask)}</p>")
    profile = adapter_for(row)
    count = len(profile.cameras)
    content.append(_frames(row.get("observation"), f"执行前 {count} 视角", gallery, profile))
    content.append(_frames(row.get("stop_observation"), f"本轮停止点 {count} 视角", gallery, profile))
    if row["feedback_in"]:
        content.append("<h4>收到的异常回执</h4>" + _pre(row["feedback_in"]))
    if teacher:
        reason, _, control = teacher["raw_text"].partition("</think>\n\n")
        think = _pre(reason + "</think>", "think")
        if row["supervision"]["loss"]:
            content.append("<h4>慢思考原文</h4>" + think)
        else:
            content.append("<details><summary>查看原始推理（未纳入训练）</summary>" + think + "</details>")
        content.append("<h4>紧凑控制 JSON</h4>" + _pre(control))
    elif row.get("error"):
        content.append("<p>本轮未得到可执行答复，已停止。</p>")
    if run.get("step_records"):
        content.append(_steps(row))
    if row["prediction_metrics"]:
        metrics = row["prediction_metrics"]
        check = "通过" if metrics["tolerant_match"] else "未通过"
        content.append(f"<p>预测核验{check}，最大偏差 {_number(metrics['max_abs_error_cm'])} cm。</p>")
    if run.get("feedback"):
        content.append("<details><summary>执行回执与实测状态</summary>" + _pre(run["feedback"]))
        if row.get("stop_observation"):
            content.append(_pre(row["stop_observation"]["state"]))
        content.append("</details>")
    if row.get("messages"):
        content.append(
            "<details><summary>查看当轮公开输入</summary>"
            + "".join(_pre(m["content"]) for m in row["messages"])
            + "</details>"
        )
    return "".join(content)


def _representatives(episodes):
    # Greedily cover all observed margins, then distinct pairs and triples.
    candidates = [
        (i, r)
        for i, turns in enumerate(episodes)
        for r in turns
        if r["supervision"]["loss"] is True and r["teacher_reply"]
    ]
    seen, chosen, selected = set(), set(), []
    while candidates and len(selected) < 10:

        def features(item):
            i, row = item
            f, b, k = row["scenario"], _behavior(row), row["teacher_reply"]["kind"]
            mode = episodes[i][-1]["execution"].get("pair", {}).get("C", {}).get("mode")
            return {(f,), (b,), (k,), (f, b), (b, k), (f, k), (f, b, k), (mode,)}

        def score(item):
            i, row = item
            return (
                i not in chosen,
                sum({1: 10, 2: 2, 3: 1}[len(x)] for x in features(item) - seen),
                row["supervision"]["loss"],
                len(row["teacher_reply"]["actions"]),
            )

        best = max(candidates, key=score)
        candidates.remove(best)
        chosen.add(best[0])
        selected.append(best)
        seen.update(features(best))
        if len(chosen) == len(episodes) and len(selected) >= 8:
            break
    return selected


def _episode_label(i, turns):
    last = turns[-1]
    tokens = sum(c.get("total_tokens", 0) for r in turns for c in r["calls"])
    elapsed = _number(last["episode_wall_seconds"])
    behavior = BEHAVIORS[_behavior(last)]
    family = escape(FAMILIES.get(last["scenario"], last["scenario"]))
    return f"{i + 1:02} · {family} · {behavior} · {tokens:,} Token · {elapsed} 秒"


def _episode_intro(turns):
    first, last = turns[0], turns[-1]
    physical = "物理成功" if last["execution"]["task_success"] else "物理未通过"
    origin = ORIGINS[first["start"]]
    accepted = last["eligibility"]["accepted"]
    badge = (
        '<span class="badge">合格入选</span>'
        if accepted
        else '<span class="badge bad">隔离 · loss=False</span>'
    )
    return (
        f'<span class="badge">{origin}</span><span class="badge">{physical}</span>{badge}'
        f"<p>任务 · {escape(first['instruction'])}</p>"
    )


def _showcase(episodes, gallery):
    result = [
        "<p>仅从合格监督轮次中，优先覆盖不同任务族、行为和输出形式。标题列出整局用量，卡片展示所选轮次。</p>"
    ]
    for i, row in _representatives(episodes):
        turns = episodes[i]
        result.append(f"<article><h3>{_episode_label(i, turns)}</h3>" + _episode_intro(turns))
        result.append(_turn(row, gallery))
        result.append(_recovery(turns, gallery, show_start=row is not turns[0]))
        result.append('<a href="#cases">查看全量轨迹</a></article>')
    return "".join(result) if len(result) > 1 else "<p>本批没有可展示的教师答复。</p>"


def _filters(episodes, gallery):
    result = ['<div class="filters"><p>两组条件同时生效，展开一局可查看每一轮。若无匹配，请切换至全部。</p>']
    for name, options in [
        ("filter", [("all", "全部"), ("pass", "合格入选"), ("fail", "未通过隔离")]),
        (
            "behavior",
            [("any", "全部行为"), *((f"b{i}", label) for i, label in enumerate(BEHAVIORS.values()))],
        ),
    ]:
        for i, (key, label) in enumerate(options):
            checked = " checked" if i == 0 else ""
            result.append(
                f'<input type="radio" name="{name}" id="{key}"{checked}><label for="{key}">{label}</label>'
            )
        result.append("<br>")
    for i, turns in enumerate(episodes):
        status = "pass" if turns[-1]["eligibility"]["accepted"] else "fail"
        behavior = list(BEHAVIORS).index(_behavior(turns[-1]))
        result.append(
            f'<details class="episode {status} b{behavior}" id="episode-{i + 1}">'
            f"<summary>{_episode_label(i, turns)}</summary>" + _episode_intro(turns)
        )
        for row in turns:
            result.append("<article>" + _turn(row, gallery) + "</article>")
        result.append(_recovery(turns, gallery) + "</details>")
    return "".join(result) + "</div>"


def _report(rows, dest, mirror_html, revision):
    summary = summarize(rows, revision)
    dist = summary["distribution_summary"]
    episodes = [list(group) for _, group in groupby(rows, key=lambda r: r["episode_id"])]
    gallery = {}
    profile = adapter_for(rows[0])
    label = "双臂控制" if len(profile.arms) == 2 else "单臂控制"
    engine = "MuJoCo" if profile.env_id == DEFAULT_ENV else profile.env_id
    sections = [
        ("overview", "核心指标", _overview(summary)),
        ("architecture", "在线慢思考轨迹生成与防泄漏边界", _architecture(profile)),
        (
            "format",
            "双层慢思考与三种紧凑输出",
            _format_guide(rows[0]["max_steps_per_turn"], rows[0]["include_subtask"], profile)
            + "<h3>自然推理反模板质量核验表</h3>"
            + _quality_table(rows),
        ),
        (
            "alignment",
            "事后打标（ljx）字段拼接 SFT 示例 vs 在线仿真生成同构对照",
            _posthoc_panel(rows) + "<h3>一条主记录 · 三套对齐视图</h3>" + _aligned_views(rows),
        ),
        ("data", "数据来源与五类轨迹行为分布", _distribution(dist)),
        ("showcase", "代表性真实生成样本", _showcase(episodes, gallery)),
        ("cost", "成本与额度 · 在线生成与事后打标对比", _cost(summary)),
        ("cases", "全量逐轮样本查看器", _filters(episodes, gallery)),
    ]
    links = "".join(
        f'<a href="#{key}">{label}</a>'
        for (key, _, _), label in zip(
            sections,
            ("指标", "生成流程", "推理与核验", "双线对照", "分布", "样本展厅", "成本对比", "逐轮查看"),
            strict=True,
        )
    )
    filters = "".join(f"#b{i}:checked~.episode:not(.b{i}){{display:none}}" for i in range(len(BEHAVIORS)))
    page = [
        f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{label} · 慢思考轨迹生成报告</title><style>{_STYLE}{filters}</style></head>
<body><header id="top"><div class="wrap"><small>{label}　/　{engine} 物理验证</small>
<h1>慢思考轨迹生成报告</h1><nav>{links}</nav>
<noscript><a style="color:white" href="#cases">跳转到逐轮样本</a></noscript></div></header>
<svg width="0" height="0" aria-hidden="true" style="position:absolute"><defs>"""
    ]
    for key, frame in gallery.items():
        mime = "image/png" if frame.startswith("iVBORw0KGgo") else "image/jpeg"
        page.append(f'<image id="{key}" width="640" height="360" href="data:{mime};base64,{escape(frame)}"/>')
    page.append("</defs></svg><main>")
    for key, title, content in sections:
        page.append(f'<section id="{key}"><h2>{title}</h2>{content}<a href="#top">返回顶部 ↑</a></section>')
    page.append("</main></body></html>\n")
    (dest / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    html = "\n".join(page).encode("utf8")
    (dest / "report.html").write_bytes(html)
    if mirror_html:
        mirror = Path(mirror_html)
        mirror.parent.mkdir(parents=True, exist_ok=True)
        mirror.write_bytes(html)
    return summary
