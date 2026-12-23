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
from wmllm.dataset.spar import compact, windows
from wmllm.protocols.robot_profile import ARMS, checked_profile

KINDS = {"subtask_multiturn": "control", "rot_multiturn": "rotation", "idm": "idm"}
RPY = ("roll", "pitch", "yaw")
XYZ = ("x", "y", "z")
MEDIA = re.compile(r"\[([\w:.-]+)\]<\|vision_start\|><\|image_pad\|><\|vision_end\|>")


class Reject(ValueError):
    """Unsupported data, kept in the rejection ledger. Corrupt packs abort the shard."""


def vector(values, keys):
    result = [values[k] for k in keys]
    if not all(type(v) in (float, int) and np.isfinite(v) for v in result):
        raise Reject("invalid_number")
    return np.array(result, dtype=float)


def normalized(state, width):
    output = {}
    if set(state) != {s + suffix for s in ARMS for suffix in ("_arm", "_gripper")}:
        raise Reject("unsupported_parts")
    for side in ARMS:
        pose = state[side + "_arm"]
        gripper = state[side + "_gripper"]
        if set(pose) != set(XYZ + RPY) or set(gripper) != {"width"}:
            raise Reject("unsupported_quantities")
        opening = vector(gripper, ["width"])[0] / width
        if not 0 <= opening <= 1:
            raise Reject("measured_width_out_of_range")
        output[side] = {"position_cm": vector(pose, XYZ).tolist(),
                            "rpy_deg": np.rad2deg(vector(pose, RPY)).round(5).tolist(),
                            "measured_opening": round(float(opening), 5)}
    return output


def orientation(rpy_deg):
    return Rotation.from_euler("xyz", rpy_deg, degrees=True)


def convert_step(state, delta, width):
    """Preserve the source EEF reference and compose in fixed axes. Reparse every emitted step."""
    from nanoastra.steps import DONE, Invalid, parse_steps

    if set(delta) != {s + suffix for s in ARMS for suffix in ("_arm", "_gripper")}:
        raise Reject("unsupported_parts")
    step, targets = {}, {}
    for side in ARMS:
        pose = delta[side + "_arm"]
        gripper = delta[side + "_gripper"]
        if set(pose) != set(XYZ + RPY) or set(gripper) != {"width"}:
            raise Reject("unsupported_quantities")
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
        change = vector(gripper, ["width"])[0]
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
    parsed, = parse_steps({"steps": [step]})
    if parsed == DONE or isinstance(parsed, Invalid):
        raise ValueError(f"Fast parser rejected generated step {step}: {parsed}")
    if not parsed.arms:
        raise Reject("empty_step")
    errors = Counter()
    for side in ARMS:
        moves, target, opening = targets[side]
        actual = getattr(parsed, side)
        rot = orientation(state[side]["rpy_deg"])
        pos = np.zeros(3)
        for cmd in actual.motions if actual else ():
            if cmd.kind == "rotate":
                rot = Rotation.from_euler(XYZ[RPY.index(cmd.axis)], cmd.value, degrees=True) * rot
            else:
                pos[XYZ.index(cmd.axis)] += cmd.value
        grip = actual.gripper if actual else None
        if (grip is None) != (opening is None):
            raise ValueError("Lost or invented gripper command")
        errors |= Counter(mm=float(np.linalg.norm(pos - moves) * 10),
                          deg=float(np.rad2deg((rot * target.inv()).magnitude())),
                          opening=float(abs(grip - opening)) if grip is not None else 0.0)
    if errors["mm"] > 1 or errors["deg"] > 0.2 or errors["opening"] > 0.01:
        raise Reject("roundtrip_tolerance")
    return step, errors


def profile(system, kind, embodiment):
    env = system.split("## ENVIRONMENT\n", 1)[-1]
    env, _, task = env.partition("## TASK\n")
    match = re.search(r"Gripper width is in cm \(0 closed, ([0-9.]+) open\)", env)
    if not match or "Dual-arm robot sharing one base frame" not in env or "+z pointing upward" not in env:
        raise Reject("unrecognized_profile")
    width = float(match[1])
    cameras = env.partition("Cameras:\n")[2].partition("\n\n")[0].strip()
    try:
        robot = checked_profile(embodiment, width, cameras)
    except ValueError as exc:
        raise Reject(str(exc)) from exc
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
    for side in ARMS:
        a, b = prev["state"][side], current["state"][side]
        delta = prev["delta"][side + "_arm"]
        predicted = np.array(a["position_cm"]) + vector(delta, XYZ)
        rot = orientation(np.array(a["rpy_deg"]) + np.rad2deg(vector(delta, RPY)))
        if (np.linalg.norm(predicted - b["position_cm"]) > 10 or
                np.rad2deg((rot * orientation(b["rpy_deg"]).inv()).magnitude()) > 30):
            return True
    return False


def compile_document(source, packed, tokenizer, images, reject, stats):
    task_type, text, frames, ids, mask = packed
    if task_type not in KINDS:
        raise Reject("missing_intermediate_states" if task_type == "multistep_waypoints" else "unsupported_task")
    kind = KINDS[task_type]
    system, turns = extract(text, ids, mask, tokenizer)
    width, cameras, task, names = profile(system, kind, source["embodiment"])
    if kind == "idm":
        if len(turns) != 1:
            raise Reject("unexpected_idm_turns")
        names = [f"{phase}:{cam}" for phase in ("before", "after") for cam in names]
    if len(frames) != len(turns) * len(names) or any(MEDIA.findall(u) != names for u, _, _ in turns):
        raise Reject("camera_order")
    base = dict(**source, kind=kind, width_cm=width, cameras=cameras, task=task)
    segment = []
    for i, (user, raw, supervise) in enumerate(turns):
        stats["input_turns"] += 1
        try:
            measured = json.loads(user.removeprefix("Initial state:\n").splitlines()[0])
            state = normalized(measured, width)
            delta = json.loads(raw)
            step, errors = convert_step(state, delta, width)
        except (Reject, json.JSONDecodeError, TypeError, KeyError) as exc:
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
                       "names": names, "frames": refs}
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
        files = {name: stack.enter_context((dest / f"{name}.jsonl").open("x", encoding="utf-8"))
                 for name in (*KINDS.values(), "rejected")}
        for index, line in enumerate(metadata):
            if index >= len(tokens):
                raise ValueError("Extra metadata")
            if index not in selected:
                continue
            stats["rows"] += 1
            meta = json.loads(line)
            for j, packed in enumerate(documents(tokens[index], types[index], meta, tokenizer)):
                key = {"shard": shard.name, "row": index, "doc": j, "source": meta["source"],
                           "embodiment": meta["embodiment_tag"], "task_type": packed[0]}
                counts[packed[0]] += 1
                if on_document is not None:
                    on_document(key, packed)

                def reject(reason, turn=None, *, key=key):
                    reasons[reason] += 1
                    print(compact(dict(**key, turn=turn, reason=reason)), file=files["rejected"])

                try:
                    for doc in compile_document(key, packed, tokenizer, images, reject, stats):
                        kind = doc["kind"]
                        if not any(t["supervise"] for t in doc["turns"]):
                            reject("fully_masked_segment", doc["turns"][0]["index"])
                            continue
                        segments[kind] += 1
                        print(compact(doc), file=files[kind])
                        tasks = ["idm"] if kind == "idm" else ["control", "future_action", "next_state", "transition_idm"]
                        for view in tasks:
                            views[f"{kind}/{view}"] += sum(1 for _ in windows(doc, view, 4, 3))
                except Reject as exc:
                    reject(str(exc))
    if stats["rows"] != len(selected) or not segments:
        raise ValueError(f"Missing metadata or no usable samples: {reasons}")
    report = {"format": "spar-fast-v1", "shard": shard.name, "total_rows": len(tokens),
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
