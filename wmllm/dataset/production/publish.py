"""Two-pass split isolation, portable evidence, forward-only views and review binding."""

from __future__ import annotations

import copy
import html
import os
import shutil
import sqlite3
import time
from collections import Counter
from pathlib import Path

from .contract import DataError, ROOT, digest, encode, file_digest, inside, loads, read_rows, validate
from .store import SplitGroups, atomic_json, job_path


def projection(row):
    """Only these named fields can enter a training prompt. No whole-record dump."""
    from wmllm.api.protocol import FineARTEeDeltaProtocol
    from wmllm.api.types import ArmState, ThinkMode

    kind = row["sample_type"]
    before = row["observations"]["before"]
    frames = before + row["observations"]["after"] if kind == "compare" else before
    images = [f["asset_ref"] for f in frames]
    if not images:
        raise DataError("no_images_for_robotic_training_view")
    state = row["observations"]["proprio"]
    converted = {k: ArmState.from_dict(v).to_payload_dict("cm") for k, v in (state or {}).items()}
    user = {"task": row["task"]["episode_goal"], "state": converted, "state_frame_id": row["robot"]["state_frame_id"],
            "camera_order": [f["view_id"] for f in frames]}
    action = row["action"]
    if kind in ("fast_continuation", "slow_start_plan", "slow_perturbation_replan"):
        if not action or action["representation"] != "eef_primitives":
            raise DataError("no_verified_eef_imitation_target")
        payload = action["payload"]
        if not 1 <= len(payload["steps"]) <= 4:
            raise DataError("imitation_window_exceeds_four_steps")
        protocol = FineARTEeDeltaProtocol(position_unit="cm", robot_prompt=(ROOT / "configs/protocols/action/ee_delta_mm_deg_v3/fineart_trossen/system_prompt.txt").read_text())
        protocol.parse_response(encode(payload))
        system = protocol.render_system(think_mode=ThinkMode.FAST)
        user["control"] = {"position_unit": "cm", "grip_unit": "mm", "step_ticks": action["step_ticks"], "source_fps": row["extensions"].get("source_fps")}
        answer = encode(payload)
        if row["cot_style"] != "none":
            # An explicitly programmatic public plan, not an invented operator thought trace.
            plan = f"Execute this {len(payload['steps'])}-step synchronized command block, then inspect the new observations before continuing."
            if row["cot_style"] == "sim":
                plan += "\n<sim>" + encode({"horizon": "next_command_block", "predicted_after_state": row["extensions"].get("measured_after_state")}) + "</sim>"
            answer = "<think>" + plan + "</think>\n" + answer
            system += "\nFor this SLOW example, give a brief public plan before the JSON."
    elif kind == "counterfactual_predict":
        if not action or action["representation"] != "eef_primitives":
            raise DataError("missing_executed_candidate_action")
        system = "Given current views, robot state and one candidate action, predict its actual resulting state and task result. Use null for unknown facts. Do not infer a physical failure cause from an unsuccessful task alone."
        user.update(candidate_action=action["payload"], position_unit="cm", horizon=row["extensions"]["horizon"])
        answer = encode({"after_state": row["extensions"]["measured_after_state"], "task_success": row["extensions"]["task_success"],
                         "execution_error": row["extensions"].get("execution_error"), "failure_cause": None})
    elif kind == "compare":
        system = "Compare the BEFORE and AFTER camera groups and report the measured after state. A controller request or a changed arm pose does not prove grasping or task success."
        user.update(before_view_count=len(before), recorded_action=action["payload"] if action else None)
        answer = encode({"after_state": row["extensions"].get("measured_after_state", row["extensions"].get("target_state")),
                         "task_success": row["extensions"].get("task_success"), "execution_error": row["extensions"].get("execution_error")})
    else:
        raise DataError("training_projection_not_registered:" + kind)
    if len(answer) > 14000:
        raise DataError("completion_character_budget_exceeded")
    return {"record_id": row["record_id"], "messages": [{"role": "system", "content": system},
             {"role": "user", "content": "<image>\n" * len(images) + encode(user)}, {"role": "assistant", "content": answer}], "images": images}


def _reviews(paths):
    reviews = {}
    for path in paths:
        for row in read_rows(path):
            if set(row) != {"record_id", "record_digest", "reviewer_id", "verdict", "evidence_refs"} or row["verdict"] not in ("approved", "rejected"):
                raise DataError("invalid_review_manifest")
            if row["record_id"] in reviews:
                raise DataError("duplicate_review_record")
            if not isinstance(row["reviewer_id"], str) or not row["reviewer_id"].strip() or not row["evidence_refs"]:
                raise DataError("missing_independent_reviewer_or_evidence")
            reviews[row["record_id"]] = row
    return reviews


def publish(root, ledger, *, reserved=(), reviews=()):
    from .pipeline import code_revision

    root = Path(root)
    completed = list(ledger.completed())
    publisher_revision = code_revision()
    release_id = digest([[(j["id"], j["manifest_hash"]) for j in completed],
                         [(str(p), file_digest(p)) for p in reserved], [(str(p), file_digest(p)) for p in reviews], publisher_revision])
    release_index = root / "releases" / (release_id + ".json")
    if release_index.is_file():
        from .store import verify

        try:
            reference = loads(release_index.read_text())
            relative = Path(reference["path"])
            destination = root / relative
            if relative.is_absolute() or ".." in relative.parts or not destination.resolve().is_relative_to(root.resolve()):
                raise DataError("invalid_release_reference")
            verify(destination)
            atomic_json(root / "current_release.json", reference)
            return loads((destination / "summary.json").read_text())
        except (OSError, ValueError, KeyError) as exc:
            (root / "quarantine").mkdir(exist_ok=True)
            atomic_json(root / "quarantine" / ("release-" + release_id + "." + str(time.time_ns()) + ".json"),
                        {"reason": str(exc), "retention": "original_release_kept_in_place"})
    # Only the final reference exposes this immutable directory to consumers.
    stage = root / "releases" / (release_id + "." + str(time.time_ns()))
    destination = stage
    stage.mkdir(parents=True)
    (stage / "assets").mkdir()
    splits = SplitGroups(stage / "split_groups.sqlite3")
    seen = sqlite3.connect(stage / "record_ids.sqlite3")
    seen.execute("CREATE TABLE records(id TEXT PRIMARY KEY,digest TEXT,conflict INTEGER DEFAULT 0,published INTEGER DEFAULT 0)")
    incoming = _reviews(reviews)
    applied_reviews = set()
    counts = Counter()
    details = Counter()

    def aliases(row):
        # The source group always participates, even if a manifest omits its aliases.
        return [row["split"]["group_id"], *row["split"]["aliases"], *row["source"]["parent_unit_ids"]]

    try:
        for path in reserved:
            for row in read_rows(path):
                if "before_state" in row and "scenario_name" in row:
                    geometry = [row["scenario_name"], sorted((x["name"], *x["pos_cm"]) for x in row["before_state"]["objects"])]
                    splits.add(["sim-layout:" + digest(geometry)], "reserved")
                else:
                    splits.add(aliases(row), "reserved")
        # No output row is released until every transitive group and ID conflict is known.
        for job in completed:
            folder = job_path(root, job["id"])
            for row in read_rows(folder / "records.jsonl"):
                validate(row, assets=folder)
                splits.add(aliases(row), row["split"]["name"])
                checksum = digest(row)
                seen.execute("INSERT INTO records(id,digest) VALUES(?,?) ON CONFLICT(id) DO UPDATE SET conflict=conflict OR digest<>excluded.digest",
                             (row["record_id"], checksum))
        splits.db.commit()
        seen.commit()
        html_rows = []

        def copy_asset(folder, name):
            source = inside(folder, name)
            relative = "assets/" + file_digest(source) + source.suffix.lower()
            target = stage / relative
            if not target.exists():
                try:
                    os.link(source, target)
                except OSError:
                    shutil.copyfile(source, target)
            return relative

        with (stage / "records.jsonl").open("x") as records, (stage / "sft_candidates.jsonl").open("x") as candidates, \
                (stage / "sft_train.jsonl").open("x") as train, (stage / "evaluation_candidates.jsonl").open("x") as evaluation, \
                (stage / "sealed_candidates.jsonl").open("x") as sealed, (stage / "review_only_candidates.jsonl").open("x") as unassigned, \
                (stage / "quarantine.jsonl").open("x") as rejected:
            for job in completed:
                folder = job_path(root, job["id"])
                for original in read_rows(folder / "records.jsonl"):
                    key = original["record_id"]
                    group, conflict = splits.state(aliases(original)[0])
                    id_conflict, already_published = seen.execute("SELECT conflict,published FROM records WHERE id=?", (key,)).fetchone()
                    reason = "cross_split_or_reserved_layout" if conflict else "conflicting_record_id" if id_conflict else None
                    if reason:
                        rejected.write(encode({"record_id": key, "job": job["id"], "reason": reason}) + "\n")
                        counts["quarantined_records"] += 1
                        details[reason] += 1
                        continue
                    if already_published:
                        counts["duplicate_records_removed"] += 1
                        continue
                    seen.execute("UPDATE records SET published=1 WHERE id=?", (key,))
                    checksum = digest(original)
                    row = copy.deepcopy(original)
                    for phase in ("before", "after"):
                        for frame in row["observations"][phase]:
                            frame["asset_ref"] = copy_asset(folder, frame["asset_ref"])
                    for field, value in list(row["labels"].items()):
                        if field.endswith("_ref") and value:
                            row["labels"][field] = copy_asset(folder, value)
                    if row.get("fork"):
                        row["fork"]["segments_ref"] = copy_asset(folder, row["fork"]["segments_ref"])
                    row["extensions"]["audit_record_digest"] = checksum
                    row["extensions"]["source_job_id"] = job["id"]
                    approval = incoming.get(key)
                    if approval:
                        applied_reviews.add(key)
                        if approval["record_digest"] != checksum or approval["reviewer_id"] == row["review"]["author_id"]:
                            raise DataError("stale_or_self_review:" + key)
                        row["review"].update(status=approval["verdict"], reviewer_id=approval["reviewer_id"], evidence_refs=approval["evidence_refs"])
                    projected = None
                    try:
                        projected = projection(row)
                        if row["review"]["status"] == "approved" and row["split"]["name"] == "train":
                            target_name = "assets/" + digest(projected["messages"][-1]) + ".json"
                            if not (stage / target_name).exists():
                                atomic_json(stage / target_name, projected["messages"][-1])
                            row["labels"]["approved_target_ref"] = target_name
                            row["training_export_allowed"] = True
                    except DataError as exc:
                        details[str(exc)] += 1
                    validate(row, assets=stage)
                    records.write(encode(row) + "\n")
                    counts["records"] += 1
                    counts["domain:" + row["observations"]["domain"]] += 1
                    counts["type:" + row["sample_type"]] += 1
                    counts["split:" + row["split"]["name"]] += 1
                    if row["eligibility"]["counterfactual"] == "blocked":
                        counts["counterfactual_blocked"] += 1
                    if projected and row["review"]["status"] != "rejected":
                        partition = row["split"]["name"]
                        target, count_name = {"train": (candidates, "training_candidates"), "sealed": (sealed, "sealed_candidates"),
                                              "unassigned": (unassigned, "review_only_candidates")}.get(partition, (evaluation, "evaluation_candidates"))
                        target.write(encode(projected) + "\n")
                        counts[count_name] += 1
                        if row["training_export_allowed"]:
                            train.write(encode(projected) + "\n")
                            counts["training_released"] += 1
                    if row["split"]["name"] != "sealed" and len(html_rows) < 250:
                        frames = row["observations"]["before"] + row["observations"]["after"]
                        pictures = "".join('<figure><img loading="lazy" src="' + html.escape(f["asset_ref"], quote=True) + '"><figcaption>' + html.escape(f["view_id"]) + '</figcaption></figure>' for f in frames)
                        prompt = encode(projected["messages"]) if projected else "No registered training projection"
                        html_rows.append('<details><summary>' + html.escape(f'{key} · {row["observations"]["domain"]} · {row["split"]["name"]} · {row["sample_type"]}') + '</summary><p>First camera group: BEFORE; second: AFTER. ' + html.escape(str(row["eligibility"])) + '</p><div class="frames">' + pictures + '</div><pre>' + html.escape(prompt) + '</pre><p>Review digest: ' + checksum + '</p></details>')
        if set(incoming) - applied_reviews:
            raise DataError("unknown_or_quarantined_review_record")
        for name in ("records", "training_candidates", "training_released", "evaluation_candidates", "quarantined_records"):
            counts.setdefault(name, 0)
        report = {"release_id": release_id, "publisher_revision": publisher_revision, "relative_path": str(destination.relative_to(root)), "counts": dict(counts),
                  "quality_details": dict(details), "review_required": counts["records"] - counts["training_released"],
                  "completion_tokens": "not_measured; character_cap_only", "real_sim_equivalence_claims": 0,
                  "html_preview_limit": 250, "successful_job_count": len(completed)}
        atomic_json(stage / "summary.json", report)
        (stage / "review.html").write_text('<!doctype html><meta charset="utf-8"><title>wmLLM production review</title><style>body{font:16px system-ui;max-width:1400px;margin:24px auto;padding:16px}summary{cursor:pointer;padding:12px;background:#eef3f7}details{margin:12px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere}.frames{display:grid;grid-template-columns:repeat(4,minmax(0,1fr))}figure{margin:4px}img{width:100%}@media(max-width:700px){.frames{grid-template-columns:repeat(2,minmax(0,1fr))}}</style><h1>Actual recorded and executed samples</h1><p>Real demonstrations and simulated executions have separate domains. Samples await semantic review. Forward prompts omit AFTER images. The review page shows both groups as evidence.</p><pre>' + html.escape(encode(report)) + '</pre>' + ''.join(html_rows), encoding="utf-8")
    finally:
        splits.close()
        seen.commit()
        seen.close()
    from .store import seal

    seal(stage)
    reference = {"release_id": release_id, "path": str(destination.relative_to(root)),
                 "summary_sha256": file_digest(destination / "summary.json")}
    atomic_json(release_index, reference)
    atomic_json(root / "current_release.json", reference)
    return report
