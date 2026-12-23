"""Compile SPAR Qwen3.5 packs to auditable Fast windows with zero-copy JPEG references.

Run as PYTHONPATH=.:../nanoAstra python -m tools.data.build_spar_fast --help.
"""

import argparse
import hashlib
import io
import json
import re
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from tools.data.audit_spar_packs import documents
from wmllm.dataset.spar import KIND_VIEWS, compact, fast_files, windows
from wmllm.protocols.action_primitives import (
    RPY,
    compose_rotation,
    exact,
    finite,
    grounding_points,
    parse_step,
    strict_json,
)
from wmllm.protocols.action_primitives import (
    rotation as orientation,
)
from wmllm.protocols.robot_profile import (
    ARMS,
    SINGLE,
    TASK_KINDS,
    checked_profile,
    conversion_signature,
    quality_policy,
    robot_profiles,
    source_embodiment_policy,
    source_part_keys,
)

XYZ = ("x", "y", "z")
MEDIA = re.compile(r"\[([\w:.-]+)\]<\|vision_start\|><\|image_pad\|><\|vision_end\|>")


class Reject(ValueError):
    """Unsupported data, kept in the rejection ledger. Corrupt packs abort the shard."""


def vector(values, keys):
    result = [values[k] for k in keys]
    if not all(finite(v) for v in result):
        raise Reject("invalid_number")
    return np.array(result, dtype=float)


def parts(values, arms):
    keys = [source_part_keys(side) for side in arms]
    if (arms not in (ARMS, SINGLE) or not isinstance(values, dict)
            or set(values) != {key for pair in keys for key in pair}):
        raise Reject("unsupported_parts")
    for side, (pose_key, grip_key) in zip(arms, keys):
        pose, gripper = values[pose_key], values[grip_key]
        if (not isinstance(pose, dict) or set(pose) != set(XYZ + RPY)
                or not isinstance(gripper, dict) or set(gripper) != {"width"}):
            raise Reject("unsupported_quantities")
        yield side, pose, vector(gripper, ["width"])[0]


def normalized(state, width, arms=None):
    if arms is None:
        arms = SINGLE if "arm" in state else ARMS
    output = {}
    for side, pose, measured in parts(state, tuple(arms)):
        opening = measured / width
        if not 0 <= opening <= 1:
            raise Reject("measured_width_out_of_range")
        output[side] = {"position_cm": vector(pose, XYZ).tolist(),
                        "rpy_deg": np.rad2deg(vector(pose, RPY)).round(5).tolist(),
                        "measured_opening": round(float(opening), 5)}
    return output


def cross_check_dual(step, commands):
    try:
        from nanoastra.steps import DONE, Invalid, parse_steps
    except ModuleNotFoundError as exc:
        if exc.name not in ("nanoastra", "nanoastra.steps"):
            raise
        return
    parsed, = parse_steps({"steps": [step]})
    if parsed == DONE or isinstance(parsed, Invalid):
        raise RuntimeError(f"Fast parser rejected generated step {step}: {parsed}")
    for side, items in commands.items():
        arm = getattr(parsed, side)
        # nanoAstra reports cm, the native command contract reports mm.
        motions = [(c.kind, c.axis, c.value * (10 if c.kind == "move" else 1))
                   for c in (arm.motions if arm else ())]
        expected = [(c.kind, c.axis, c.value) for c in items if c.kind in ("move", "rotate")]
        grip = next((c.value for c in items if c.kind == "gripper"), None)
        if motions != expected or grip != (arm.gripper if arm else None):
            raise RuntimeError("Fast parsers disagree")


def convert_step(state, delta, width, arms=None):
    """Preserve the source EEF reference and compose in fixed axes. Reparse every emitted step."""
    arms = tuple(arms) if arms is not None else (SINGLE if "arm" in state else ARMS)
    if set(state) != set(arms):
        raise Reject("unsupported_parts")
    step, targets = {}, {}
    for side, pose, change in parts(delta, arms):
        moves = vector(pose, XYZ)
        rpy = state[side]["rpy_deg"]
        current = orientation(rpy)
        target = orientation(np.array(rpy) + np.rad2deg(vector(pose, RPY)))
        relative = target * current.inv()
        if np.max(np.abs(moves)) > 30 or np.rad2deg(relative.magnitude()) > 90:
            raise Reject("motion_limit")
        if abs(relative.as_matrix()[2, 0]) > 1 - 1e-10:
            raise Reject("xyz_singularity")
        angles = relative.as_euler("xyz", degrees=True).round(1)
        if np.max(np.abs(angles)) > 90:
            raise Reject("rotation_limit")
        items = [f"rotate {axis} {a:+.1f}" for axis, a in zip(RPY, angles) if a]
        items += [f"move {axis} {m:+.1f}" for axis, m in zip(XYZ, moves.round(1)) if m]
        opening = None
        if change:
            opening = state[side]["measured_opening"] + change / width
            if not -0.00001 <= opening <= 1.00001:
                raise Reject("command_width_out_of_range")
            value = round(float(opening), 3)
            word = {0: "close", 1: "open"}.get(value, f"{value:.3f}")
            items.append(f"gripper {word}")
        step[side] = items or ["wait"]
        targets[side] = (moves, target, opening)
    if all(items == ["wait"] for items in step.values()):
        raise Reject("empty_step")
    try:
        parsed = parse_step(step, arms)
    except ValueError as exc:
        raise Reject("invalid_fast_step") from exc
    if arms == ARMS:
        cross_check_dual(step, parsed)
    errors = Counter()
    for side, commands in parsed.items():
        moves, target, opening = targets[side]
        rot = compose_rotation(commands, orientation(state[side]["rpy_deg"]))
        pos_mm = np.zeros(3)
        grip = None
        for cmd in commands:
            if cmd.kind == "move":
                pos_mm[XYZ.index(cmd.axis)] += cmd.value
            elif cmd.kind == "gripper":
                grip = cmd.value
        if (grip is None) != (opening is None):
            raise RuntimeError("Lost or invented gripper command")
        errors |= Counter(mm=float(np.linalg.norm(pos_mm - moves * 10)),
                          deg=float(np.rad2deg((rot * target.inv()).magnitude())),
                          opening=float(abs(grip - opening)) if grip is not None else 0.0)
    if errors["mm"] > 1 or errors["deg"] > 0.2 or errors["opening"] > 0.01:
        raise Reject("roundtrip_tolerance")
    return step, errors


FRAME_TEXT = {
    "shared_base": "Dual-arm robot sharing one base frame (lengths in cm, angles in rad). "
                   "left_arm and right_arm share the same frame",
    "parallel_bases": "Dual-arm robot with parallel arm base frames (lengths in cm, angles in rad). "
                      "left_arm and right_arm share identical axis orientations",
    "single_base": "Single-arm robot in its base frame (lengths in cm, angles in rad)",
}


def profile(system, kind, embodiment):
    intro, _, env = system.partition("## ENVIRONMENT\n")
    env, _, task = env.partition("## TASK\n")
    body, _, views = env.partition("Cameras:\n")
    match = re.fullmatch(
        r"Robot and frame:\n- (.+), with \+z pointing upward\.\n"
        r"- Gripper width is in cm \(0 closed, ([0-9]+(?:\.[0-9]+)?) open\); "
        r"a positive width change opens the gripper and a negative width change closes it\.",
        body.strip(),
    )
    if not match:
        raise Reject("unrecognized_profile")
    width = float(match[2])
    cameras = views.partition("\n\n")[0].strip()
    try:
        robot = checked_profile(embodiment, width, cameras)
    except ValueError as exc:
        raise Reject(str(exc)) from exc
    if match[1] != FRAME_TEXT[robot["frame_kind"]]:
        raise Reject("frame_kind_mismatch")
    if kind == "grounding_2d3d" and "normalized to [0, 1000] in [x, y] image coordinates" not in intro:
        raise Reject("invalid_grounding_coordinates")
    if (kind != "idm" and not task.strip()) or any(x in cameras + task for x in ("<|", "<image>", "<think>")):
        raise Reject("invalid_task_or_camera_text")
    return width, cameras, task.strip(), [cam["name"] for cam in robot["cameras"]]


def source_messages(text, ids, mask, tokenizer):
    """Recover roles and source supervision without carrying token IDs into the new dataset."""
    starts = np.flatnonzero(ids == tokenizer.token_to_id("<|im_start|>"))
    pieces = text.split("<|im_start|>")[1:]
    if not len(ids) or ids[-1] != -1:
        raise Reject("missing_document_end")
    if len(starts) != len(pieces) or len(pieces) < 3 or len(pieces) % 2 == 0:
        raise Reject("bad_conversation")
    for i, (piece, start) in enumerate(zip(pieces, starts)):
        role, _, content = piece.partition("\n")
        expected = "system" if i == 0 else ("user" if i % 2 else "assistant")
        if role != expected:
            raise Reject("bad_role")
        end = starts[i + 1] if i + 1 < len(starts) else len(ids)
        active = mask[start:end] == 32
        if i + 1 < len(pieces) and not content.endswith("<|im_end|>\n"):
            raise Reject("missing_message_end")
        content = content.removesuffix("<|im_end|>\n")
        if role != "assistant" and active.any():
            raise Reject("supervised_context")
        yield role, content, ids[start:end], active


def extract(text, ids, mask, tokenizer):
    """Use source mask boundaries, never infer a label from an empty Think."""
    turns = []
    for role, content, span, active in source_messages(text, ids, mask, tokenizer):
        if role == "system":
            system = content
        elif role == "user":
            user = content
        else:
            _, fence, answer = content.rpartition("```json")
            answer = answer.strip()
            if not fence or not answer.endswith("```"):
                raise Reject("bad_action_block")
            raw = answer[:-3].strip()
            if active.any():
                supervised = tokenizer.decode(span[active & (span >= 0)].tolist(), skip_special_tokens=False)
                if not raw or not supervised.split("<|im_end|>")[0].rstrip().endswith(raw + "\n```"):
                    raise Reject("partially_supervised_action")
            turns.append((user, raw, bool(active.any())))
    return system, turns


def jpeg(stream, frame):
    if frame["bin_path"] != "part-0000_frames.bin" or frame["is_video"]:
        raise ValueError("Unexpected SPAR media")
    offset, length = frame["offset"], frame["length"]
    if offset < 0 or not 0 < length <= 32 * 1024 * 1024:
        raise ValueError("Invalid image span")
    stream.seek(offset)
    data = stream.read(length)
    if len(data) != length:
        raise ValueError("Truncated JPEG")
    with Image.open(io.BytesIO(data)) as im:
        if im.format != "JPEG" or im.size != (frame["width"], frame["height"]):
            raise ValueError("Image format or size mismatch")
        im.load()
    return [offset, length, hashlib.sha256(data).hexdigest()]


def discontinuity(prev, current):
    for side in prev["state"]:
        a, b = prev["state"][side], current["state"][side]
        delta = prev["delta"][source_part_keys(side)[0]]
        predicted = np.array(a["position_cm"]) + vector(delta, XYZ)
        rot = orientation(np.array(a["rpy_deg"]) + np.rad2deg(vector(delta, RPY)))
        if (np.linalg.norm(predicted - b["position_cm"]) > 10 or
                np.rad2deg((rot * orientation(b["rpy_deg"]).inv()).magnitude()) > 30):
            return True
    return False


def _quality_failure(source, turns, arms):
    """Scan raw, unrounded source angles before yielding any segment or reading any JPEG."""
    rules = quality_policy(source["source"], source["embodiment"], source["shard"])
    limits = rules["rotation"]
    audited = [source["row"], source["doc"]] in rules["audited_rotation_artifact"]
    if not limits and not audited:
        return None
    peak = None
    for index, (user, raw, _) in enumerate(turns):
        try:
            measured = strict_json(user.removeprefix("Initial state:\n").partition("\n")[0])
            delta = strict_json(raw)
            for arm in arms:
                key, _ = source_part_keys(arm)
                rpy = vector(measured[key], RPY)
                target = Rotation.from_euler("xyz", rpy + vector(delta[key], RPY))
                relative = target * Rotation.from_euler("xyz", rpy).inv()
                angle = round(float(np.rad2deg(relative.magnitude())), 10)
                distance = float(np.linalg.norm(vector(delta[key], XYZ)))
                evidence = {"turn": index, "arm": arm, "rotation_deg": angle, "translation_cm": distance}
                if audited:
                    if peak is None or angle > peak["rotation_deg"]:
                        peak = evidence
                elif angle > limits["max_deg"]:
                    return dict(reason="rotation_limit", **evidence)
                elif angle >= limits["suspect_deg"] and distance <= limits["max_translation_cm"]:
                    return dict(reason="rotation_with_small_translation", **evidence)
        except (ValueError, TypeError, KeyError, OverflowError):
            if not audited:
                return {"reason": "invalid_rotation_evidence", "turn": index}
    return dict(reason="audited_rotation_artifact", **(peak or {})) if audited else None


def compile_document(source, packed, tokenizer, images, reject, stats):
    task_type, text, frames, ids, mask = packed
    embodiment = source["embodiment"]
    if task_type not in source_embodiment_policy(source["source"], embodiment):
        raise Reject("missing_intermediate_states" if task_type == "multistep_waypoints" else "unsupported_task")
    kind = TASK_KINDS[task_type]
    system, turns = extract(text, ids, mask, tokenizer)
    stats["input_turns"] += len(turns)
    arms = tuple(robot_profiles()[embodiment]["arms"])
    if failure := _quality_failure(source, turns, arms):
        reject(scope="document", **failure)
        return
    width, cameras, task, names = profile(system, kind, embodiment)
    if kind == "idm":
        if len(turns) != 1:
            raise Reject("unexpected_idm_turns")
        names = [f"{phase}:{cam}" for phase in ("before", "after") for cam in names]
    if kind == "grounding_2d3d":
        if len(turns) != 1 or len(frames) != 1:
            raise Reject("unexpected_grounding_turns_or_images")
        user = turns[0][0]
        names = MEDIA.findall(user)
        lines = user.splitlines()
        if (names not in (["ext1"], ["ext2"]) or len(lines) != 3 or lines[0] != "Current state:"
                or MEDIA.sub("", lines[2]) != "Output JSON with keys current_point_2d, target_point_2d, and action."
                or not MEDIA.match(lines[2])):
            raise Reject("invalid_grounding_input")
    if len(frames) != len(turns) * len(names) or any(MEDIA.findall(u) != names for u, _, _ in turns):
        raise Reject("camera_order")
    base = dict(**source, kind=kind, width_cm=width, cameras=cameras, task=task)
    segment = []
    for i, (user, raw, supervise) in enumerate(turns):
        try:
            prefix = "Current state:\n" if kind == "grounding_2d3d" else "Initial state:\n"
            measured = strict_json(user.removeprefix(prefix).partition("\n")[0])
            state = normalized(measured, width, arms)
            delta = strict_json(raw)
            points = {}
            if kind == "grounding_2d3d":
                exact(delta, "current_point_2d", "target_point_2d", "action")
                points = grounding_points(delta)
                delta = delta["action"]
            step, errors = convert_step(state, delta, width, arms)
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            reject(str(exc) if isinstance(exc, Reject) else "invalid_state_or_action", i)
            if segment:
                yield dict(**base, turns=segment)
                segment = []
            continue
        for name in ("mm", "deg", "opening"):
            key = f"max_{name}"
            stats[key] = max(stats[key], errors[name])
        media = frames[i * len(names):(i + 1) * len(names)]
        refs = [jpeg(images, f) for f in media]
        current = {"index": i, "state": state, "delta": delta, "step": step, "supervise": supervise,
                       "names": names, "frames": refs, **points}
        if segment and discontinuity(segment[-1], current):
            stats["pose_breaks"] += 1
            yield dict(**base, turns=segment)
            segment = []
        segment.append(current)
        stats["checked_jpegs"] += len(refs)
        stats["accepted_turns"] += 1
        stats["masked_turns"] += int(not supervise)
    if segment:
        yield dict(**base, turns=segment)


def build(shard, tokenizer, output, rows, *, on_document=None):
    prefix = shard / "part-0000"
    tokens = np.load(f"{prefix}_tokens.data.npy", mmap_mode="r")
    types = np.load(f"{prefix}_token_types.data.npy", mmap_mode="r")
    if tokens.shape != types.shape or not len(tokens):
        raise ValueError("Invalid token arrays")
    selected = set(np.linspace(0, len(tokens) - 1, min(rows or len(tokens), len(tokens)), dtype=int))
    dest = output / shard.name
    dest.mkdir(parents=True, exist_ok=False)
    counts, stats, segments, reasons, views = (Counter() for _ in range(5))
    with ExitStack() as stack:
        metadata = stack.enter_context(open(f"{prefix}_metas.data", encoding="utf-8"))
        images = stack.enter_context(open(f"{prefix}_frames.bin", "rb"))
        files = {}
        for index, line in enumerate(metadata):
            if index >= len(tokens):
                raise ValueError("Extra metadata")
            if index not in selected:
                continue
            stats["rows"] += 1
            meta = strict_json(line)
            pair = meta["source"], meta["embodiment_tag"]
            if not files:
                source, embodiment = pair
                files = {Path(name).stem: stack.enter_context((dest / name).open("x", encoding="utf-8"))
                         for name in fast_files(*pair)}
            elif pair != (source, embodiment):
                raise ValueError("Mixed SPAR source/embodiment in shard")
            for j, packed in enumerate(documents(tokens[index], types[index], meta, tokenizer)):
                key = {"shard": shard.name, "row": index, "doc": j, "source": meta["source"],
                           "embodiment": meta["embodiment_tag"], "task_type": packed[0]}
                counts[packed[0]] += 1
                if on_document is not None:
                    on_document(key, packed)

                def reject(reason, turn=None, *, key=key, ledger=files["rejected"], **details):
                    reasons[reason] += 1
                    print(compact(dict(**key, turn=turn, reason=reason, **details)), file=ledger)

                try:
                    for doc in compile_document(key, packed, tokenizer, images, reject, stats):
                        kind = doc["kind"]
                        if not any(t["supervise"] for t in doc["turns"]):
                            reject("fully_masked_segment", doc["turns"][0]["index"])
                            continue
                        segments[kind] += 1
                        print(compact(doc), file=files[kind])
                        for view in KIND_VIEWS[kind]:
                            views[f"{kind}/{view}"] += sum(1 for _ in windows(doc, view, 4, 3))
                except Reject as exc:
                    reject(str(exc))
    if stats["rows"] != len(selected) or not segments:
        raise ValueError(f"Missing metadata or no usable samples: {reasons}")
    hashes = {}
    for name in fast_files(source, embodiment):
        with (dest / name).open("rb") as file:
            hashes[name] = hashlib.file_digest(file, "sha256").hexdigest()
    report = {"source": source, "embodiment": embodiment, "sha256": hashes,
              "conversion": conversion_signature(source, embodiment, shard.name),
              "format": "spar-fast-v1", "shard": shard.name, "total_rows": len(tokens),
                  "source_documents": counts, "stats": stats,
                  "segments": segments, "rejected": reasons, "views_at_4_turns_horizon_3": views}
    temp = dest / "summary.part"
    temp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.rename(dest / "summary.json")
    return report


if __name__ == "__main__":
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", nargs="+", type=Path)
    parser.add_argument("--tokenizer", required=True, help="Original Qwen3.5 tokenizer.json")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rows", type=int, default=64, help="Evenly spaced rows per shard, 0 for all")
    args = parser.parse_args()
    if args.rows < 0:
        parser.error("--rows must be nonnegative")
    decoder = Tokenizer.from_file(args.tokenizer)
    for path in args.shards:
        print(compact(build(path, decoder, args.output, args.rows)), flush=True)
