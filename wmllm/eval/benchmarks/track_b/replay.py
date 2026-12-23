"""Track B v1 evidence, strict package reader and verified deterministic replay."""

from __future__ import annotations

import base64
import io
import json
import math
import re
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from wmllm.api.physical_facts import PhysicalFacts
from wmllm.api.types import TaskSpec
from wmllm.protocols.robot_profile import ARMS
from wmllm.protocols.robot_system_prompt import prompt_revision

from .action_adapter import (
    CONFIG,
    _commands,
    arm_errors,
    decode_action,
    encode_state,
    exact,
    finite,
    profile_config,
    strict_json,
    to_native,
    validate_state,
)
from .prompting import PublicObservation, _text

SCHEMA = "track_b_v1"
INDEXES = ("trajectory", "transitions", "branches", "postgrasp")
QUOTAS = {"trajectory": 100, "transitions": 400, "branches": 100, "postgrasp": 88}
NON_GRASP_TASKS = frozenset(
    {
        "click_alarmclock",
        "click_bell",
        "press_stapler",
        "turn_switch",
        "open_laptop",
        "open_microwave",
    }
)
KINDS = ("grasp_timing", "release_position")
EVENTS = ("slipped", "released")


def anchored40_tasks():
    from .. import manifest

    return frozenset(manifest.load("sampled100")["anchored40"])


def postgrasp_roster():
    """Keep the B2 roster independent of B1. Seeds resolve via the pinned sampled100 manifest."""
    from .. import manifest

    return [
        {
            "id": f"postgrasp.{r['round']}.{r['task']}",
            **r,
        }
        for r in manifest.expand("sampled100")
        if r["task"] not in NON_GRASP_TASKS
    ]


def digest(data):
    return sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _plain(value):
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_plain(x) for x in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


def _quat(q, xyzw=False):
    if len(q) != 4 or not all(finite(v) for v in q) or not any(q):
        raise ValueError("invalid quaternion")
    order = [q[-1], *q[:3]] if xyzw else q
    return [-v for v in q] if next(v for v in order if v) < 0 else q


def _normalize(value, key=""):
    if isinstance(value, dict):
        obj = {k: _normalize(v, k) for k, v in value.items()}
        for index in obj.get("free_quaternions", []):
            obj["qpos"][index : index + 4] = _quat(obj["qpos"][index : index + 4])
        return obj
    if isinstance(value, list):
        items = [_normalize(x) for x in value]
        if key in (
            "quaternion_wxyz",
            "quat_wxyz",
            "quaternion_xyzw",
            "quat_xyzw",
            "quat",
            "quaternion",
        ):
            return _quat(items, key.endswith("xyzw"))
        if key in ("objects", "entities", "actors"):
            items.sort(key=canonical)
        return items
    if isinstance(value, float):
        number = round(value, 8)
        return int(number) if number.is_integer() else number
    return value


def state_digest(state):
    """Do not trust a hash supplied by a worker in place of its actual physical state."""
    payload = {k: v for k, v in state.items() if k != "state_hash"}
    return digest(canonical(_normalize(_plain(payload))))


def physical_record(**fields):
    record = _plain(fields)
    return dict(record, state_hash=state_digest(record))


def _thresholds(values):
    exact(values, "position_mm", "rotation_deg", "opening")
    if (
        not all(finite(x) and x >= 0 for x in values.values())
        or values["rotation_deg"] > 180
        or values["opening"] > 1
    ):
        raise ValueError("invalid reach thresholds")
    return values


def _facts_match(actual, expected, tol):
    if expected is None:
        return True
    if actual is None:
        return False
    actual = PhysicalFacts.from_dict(actual).to_dict()
    expected = PhysicalFacts.from_dict(expected).to_dict()
    if "stage_goal_met" in expected and expected["stage_goal_met"] != actual.get("stage_goal_met"):
        return False
    for name, obj in expected["objects"].items():
        found = actual["objects"].get(name, {})
        for key, value in obj.items():
            if key == "pos_cm":
                if key not in found or 10 * math.dist(found[key], value) > tol:
                    return False
            elif found.get(key) != value:
                return False
    return True


def evaluate_reach(actual, target, thresholds, facts=None):
    """Both arms must pass. Optional facts are a pair (measured, required)."""
    _thresholds(thresholds)
    validate_state(actual)
    validate_state(target)
    for side in ARMS:
        err = arm_errors(actual[side], target[side])
        for field, limit in (
            ("pos_l2_mm", "position_mm"),
            ("rot_deg", "rotation_deg"),
            ("opening_mae", "opening"),
        ):
            if not math.isfinite(err[field]) or err[field] > thresholds[limit] + 1e-10:
                return False
    return facts is None or _facts_match(*facts, thresholds["position_mm"])


def identifier(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", name):
        raise ValueError("invalid identifier or path")
    return name


def _hash(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("invalid SHA256")
    return value


def safe_root(path):
    root = Path(path).absolute()
    if ".." in Path(path).parts or any(p.is_symlink() for p in [root, *root.parents]):
        raise ValueError("unsafe root or symlink")
    return root


def inventory(root):
    """Only allow flat, relative image/snapshot names and the four indexes."""
    root = safe_root(root)
    if not root.is_dir():
        raise ValueError("missing package")
    allowed = {
        "manifest.json",
        "audit.json",
        "images",
        "snapshots",
        *(k + ".jsonl" for k in INDEXES),
    }
    files = {}
    for p in root.iterdir():
        if p.name not in allowed or p.is_symlink():
            raise ValueError("unexpected package entry or symlink")
        if p.name in ("images", "snapshots"):
            if not p.is_dir():
                raise ValueError("missing evidence directory")
            for child in p.iterdir():
                identifier(child.name)
                if child.is_symlink() or not child.is_file():
                    raise ValueError("invalid evidence file or symlink")
                files[child.relative_to(root).as_posix()] = digest(child.read_bytes())
        elif not p.is_file():
            raise ValueError("expected file")
        elif p.name not in ("manifest.json", "audit.json"):
            files[p.name] = digest(p.read_bytes())
    return files


def _steps(steps, *, metadata_only=False):
    if type(steps) is not list or not 1 <= len(steps) <= 24:
        raise ValueError("expected steps")
    if metadata_only:
        # Check the wire syntax. Numerical rotation composition belongs to the full audit.
        for step in steps:
            for commands in exact(step, *ARMS).values():
                _commands(commands, compose=False)
        return None
    return decode_action(json.dumps({"steps": steps}), horizon=len(steps))


def _target(row, alternative=False):
    exact(row, "step", "state", "digest", "facts", *(["images"] if alternative else []))
    _steps([row["step"]])
    validate_state(row["state"])
    _hash(row["digest"])
    if row["facts"] is not None:
        PhysicalFacts.from_dict(row["facts"])


def _validate_reset(reset, profile):
    required = {"task_id", "seed", "layout_index"}
    allowed = required
    if profile == "piper":
        allowed = required | {"batch_sha256", "scene_ref", "cell_key", "product", "side"}
    if type(reset) is not dict or not required <= reset.keys() <= allowed:
        raise ValueError("invalid reset fields")
    identifier(reset["task_id"])
    if any(type(reset[k]) is not int or reset[k] < 0 for k in ("seed", "layout_index")):
        raise ValueError("invalid reset")
    if "batch_sha256" in reset:
        _hash(reset["batch_sha256"])
    if "scene_ref" in reset:
        identifier(reset["scene_ref"])
    if "side" in reset and reset["side"] not in ARMS:
        raise ValueError("invalid PiPER side")
    for key in ("cell_key", "product"):
        if key in reset:
            value = reset[key]
            if (
                not isinstance(value, str)
                or not re.fullmatch(r"[\w.,:=+-]{1,128}", value)
                or ".." in value
            ):
                raise ValueError(f"invalid PiPER {key}")


def _evidence(obj, version, key, has_pair, profile):
    exact(
        obj,
        "schema_version",
        "version",
        "transition_id",
        "reset",
        "prefix",
        "before_digest",
        "reference",
        "alternative",
        "outcomes",
    )
    if (obj["schema_version"], obj["version"], obj["transition_id"]) != (
        SCHEMA,
        version,
        key,
    ):
        raise ValueError("snapshot version or ID mismatch")
    _hash(obj["before_digest"])
    _validate_reset(obj["reset"], profile)
    if type(obj["prefix"]) is not list:
        raise ValueError("invalid prefix")
    for step in obj["prefix"]:
        _steps([step])
    _target(obj["reference"])
    if obj["alternative"] is not None:
        _target(obj["alternative"], True)
    if type(obj["outcomes"]) is not list or len(obj["outcomes"]) != (2 if has_pair else 0):
        raise ValueError("branch outcome count")
    for result in obj["outcomes"]:
        exact(result, "physical_facts", "events")
        if PhysicalFacts.from_dict(result["physical_facts"]).stage_goal_met is None:
            raise ValueError("unlabeled branch")
        events = result["events"]
        if (
            type(events) is not dict
            or set(events) - set(EVENTS)
            or any(type(v) is not bool for v in events.values())
        ):
            raise ValueError("invalid events")


@dataclass(frozen=True)
class Transition:
    id: str
    trajectory_id: str
    task: str
    before: PublicObservation
    after_images: dict
    judge: dict
    thresholds: dict
    version: str
    alternative_images: dict | None = None
    source: FrozenBundle | None = None

    @property
    def profile(self):
        return self.before.profile

    @property
    def reference(self):
        return self.judge["reference"]


class FrozenBundle:
    """Public inputs exclude reference actions, future state and judge labels.
    The pinned B2 roster also carries seed metadata, never projected to a prompt.

    Private records are read and checked independently. Manifest keys are compared
    with an enumerated inventory before they can be used to access any file.
    """

    def __init__(
        self, root, *, version=None, staged=False, metadata_only=False, defer_snapshots=False
    ):
        self.root = safe_root(root)
        for name in ("manifest.json", "audit.json"):
            if (self.root / name).is_symlink():
                raise ValueError("unsafe package metadata")
        files = None if metadata_only else inventory(self.root)
        raw = (self.root / "manifest.json").read_bytes()
        self.manifest_sha256 = digest(raw)
        manifest = strict_json(raw)
        exact(
            manifest,
            "schema_version",
            "version",
            "prompt_revision",
            "robots_sha256",
            "thresholds",
            "shuffle_seed",
            "files",
        )
        self.version = identifier(manifest["version"])
        if (
            manifest["schema_version"] != SCHEMA
            or (version is not None and version != self.version)
            or manifest["prompt_revision"] != prompt_revision()
            or manifest["robots_sha256"] != digest(CONFIG.read_bytes())
        ):
            raise ValueError("package version mismatch")
        if metadata_only:
            files = manifest["files"]
            if type(files) is not dict:
                raise ValueError("invalid inventory")
            for directory in ("images", "snapshots"):
                path = self.root / directory
                if not path.is_dir() or path.is_symlink():
                    raise ValueError("missing or unsafe evidence directory")
            indexes = {k + ".jsonl" for k in INDEXES}
            for name, checksum in files.items():
                _hash(checksum)
                if name not in indexes and not re.fullmatch(
                    r"(?:images|snapshots)/[A-Za-z0-9][\w.-]*", name
                ):
                    raise ValueError("invalid inventory path")
        if files != manifest["files"]:
            raise ValueError("package inventory or hash mismatch")
        self.files = files
        self.thresholds = _thresholds(manifest["thresholds"])
        self.shuffle_seed = manifest["shuffle_seed"]
        if type(self.shuffle_seed) is not int:
            raise ValueError("invalid shuffle seed")
        self._used = set()
        self._ids = set()
        self.trajectories = self._index("trajectory", "profile", "task")
        self.transitions = self._index(
            "transitions",
            "trajectory_id",
            "before_state",
            "before_images",
            "after_images",
            "judge_ref",
        )
        self.branches = self._index("branches", "transition_id", "kind", "candidates")
        self.roster = {r["id"]: r for r in postgrasp_roster()}
        self.postgrasp = self._index("postgrasp")
        self.has_postgrasp = "judge_ref" in next(iter(self.postgrasp.values()))
        self._check_roster()
        self._check_public(metadata_only)
        if not staged:
            audit = strict_json((self.root / "audit.json").read_bytes())
            if metadata_only:
                if (
                    audit["manifest_sha256"] != self.manifest_sha256
                    or audit["version"] != self.version
                    or audit["schema_version"] != SCHEMA
                    or audit["counts"] != QUOTAS
                    or audit["blind_gate"]["status"] != "pass"
                ):
                    raise ValueError("invalid audit metadata")
                # Shard workers verify only their own snapshots. Rank zero audits the full package.
                if defer_snapshots:
                    return
                for transition in self.transitions.values():
                    self._read(f"snapshots/{transition['judge_ref']}.json")
                if self.has_postgrasp:
                    from .takeover import audit as audit_b2

                    if canonical(audit["postgrasp"]) != canonical(
                        audit_b2(self.postgrasp_cases(metadata_only=True))
                    ):
                        raise ValueError("invalid postgrasp audit")
            elif canonical(audit) != canonical(self.audit()):
                raise ValueError("frozen audit mismatch")

    def _read(self, name):
        if name not in self.files:
            raise ValueError("dangling evidence reference")
        path = self.root / name
        if path.is_symlink() or path.parent.is_symlink() or self.root.is_symlink():
            raise ValueError("symlink")
        data = path.read_bytes()
        if digest(data) != self.files[name]:
            raise ValueError("evidence hash mismatch")
        self._used.add(name)
        return data

    def _index(self, name, *fields):
        rows = {}
        for line in self._read(name + ".jsonl").splitlines():
            row = strict_json(line)
            if name != "postgrasp":
                exact(row, "id", *fields)
            key = identifier(row["id"])
            if key in self._ids:
                raise ValueError("duplicate ID")
            rows[key] = row
            self._ids.add(key)
        if len(rows) != QUOTAS[name]:
            raise ValueError(f"{name} quota")
        return rows

    def _check_roster(self):
        refs = {r["judge_ref"] for r in self.transitions.values()}
        for row, pinned in zip(self.postgrasp.values(), self.roster.values(), strict=True):
            if not self.has_postgrasp:
                # Wave B1 published roster-only indexes before seeds were materialized.
                legacy = {k: pinned[k] for k in ("id", "task", "round", "episode")}
                if canonical(row) not in (canonical(pinned), canonical(legacy)):
                    raise ValueError("postgrasp roster mismatch")
                continue
            exact(row, *pinned, "before", "judge_ref")
            if canonical({k: row[k] for k in pinned}) != canonical(pinned):
                raise ValueError("postgrasp roster mismatch")
            ref = identifier(row["judge_ref"])
            if ref in refs or f"snapshots/{ref}.json" not in self.files:
                raise ValueError("duplicate or dangling postgrasp judge_ref")
            refs.add(ref)
            if row["before"] is not None:
                before = row["before"]
                if "instruction" in before:
                    exact(before, "state", "images", "instruction")
                    _text(before["instruction"])
                else:
                    exact(before, "state", "images")
                validate_state(before["state"])
                self._image_names(before["images"], "robotwin")

    def postgrasp_cases(self, *, metadata_only=False):
        return (self.postgrasp_case(k, metadata_only=metadata_only) for k in self.postgrasp)

    def postgrasp_case(self, key, *, metadata_only=False):
        from .takeover import Postgrasp, validate_judge

        if not self.has_postgrasp:
            raise ValueError("missing postgrasp captures")
        row = self.postgrasp[key]
        judge = strict_json(self._read(f"snapshots/{identifier(row['judge_ref'])}.json"))
        validate_judge(row, judge, self.version, metadata_only=metadata_only)
        before = row["before"]
        if before is not None and not metadata_only:
            before = PublicObservation(
                "robotwin",
                self._images(before["images"], "robotwin"),
                deepcopy(before["state"]),
            )
        instruction = (row["before"] or {}).get("instruction")
        return Postgrasp(
            self.roster[key].copy(),
            before,
            judge,
            self.thresholds.copy(),
            instruction,
        )

    def _check_public(self, metadata_only):
        if Counter(t["profile"] for t in self.trajectories.values()) != {
            "piper": 50,
            "robotwin": 50,
        }:
            raise ValueError("embodiment quota")
        for t in self.trajectories.values():
            _text(t["task"])
        if Counter(t["trajectory_id"] for t in self.transitions.values()) != dict.fromkeys(
            self.trajectories, 4
        ):
            raise ValueError("trajectory coverage")
        refs = set()
        for t in self.transitions.values():
            ref = identifier(t["judge_ref"])
            if ref in refs or f"snapshots/{ref}.json" not in self.files:
                raise ValueError("duplicate or dangling judge_ref")
            refs.add(ref)
            validate_state(t["before_state"])
            for k in ("before_images", "after_images"):
                self._image_names(t[k], self.trajectories[t["trajectory_id"]]["profile"])
        self.pairs = {b["transition_id"]: b for b in self.branches.values()}
        if (
            len(self.pairs) != len(self.branches)
            or not self.pairs.keys() <= self.transitions.keys()
        ):
            raise ValueError("invalid or duplicate transition reference")
        cells = Counter(
            (self.trajectories[self.transitions[key]["trajectory_id"]]["profile"], b["kind"])
            for key, b in self.pairs.items()
        )
        if cells != {(p, k): 25 for p in ("piper", "robotwin") for k in KINDS}:
            raise ValueError("intervention quota")
        for b in self.branches.values():
            candidates = b["candidates"]
            if (
                type(candidates) is not list
                or len(candidates) != 2
                or candidates[0] == candidates[1]
            ):
                raise ValueError("expected two different candidates")
            for steps in candidates:
                _steps(steps, metadata_only=metadata_only)

    def _image_names(self, images, profile):
        if type(images) is not dict or list(images) != profile_config(profile)["cameras"]:
            raise ValueError("camera order mismatch")
        for name in images.values():
            if not isinstance(name, str) or not re.fullmatch(
                r"images/[A-Za-z0-9][\w.-]*\.png", name
            ):
                raise ValueError("invalid image path")
            if name not in self.files:
                raise ValueError("dangling image reference")

    def _images(self, images, profile):
        from PIL import Image

        self._image_names(images, profile)
        result = {}
        for camera, name in images.items():
            data = self._read(name)
            with Image.open(io.BytesIO(data), formats=["PNG"]) as img:
                if img.mode != "RGB":
                    raise ValueError("expected raw RGB")
                img.verify()
            result[camera] = data
        return result

    def judge(self, key):
        ref = identifier(self.transitions[key]["judge_ref"])
        obj = strict_json(self._read(f"snapshots/{ref}.json"))
        profile = self.trajectories[self.transitions[key]["trajectory_id"]]["profile"]
        _evidence(obj, self.version, key, key in self.pairs, profile)
        return obj

    def case(self, key):
        row = self.transitions[key]
        t = self.trajectories[row["trajectory_id"]]
        profile = t["profile"]
        before = PublicObservation(
            profile,
            self._images(row["before_images"], profile),
            deepcopy(row["before_state"]),
        )
        after = self._images(row["after_images"], profile)
        judge = self.judge(key)
        alt = judge["alternative"]
        images = self._images(alt["images"], profile) if alt else None
        if alt and not distinguishable(judge["reference"], alt, after, images, self.thresholds):
            raise ValueError("indistinguishable alternative")
        return Transition(
            key,
            t["id"],
            t["task"],
            before,
            after,
            judge,
            self.thresholds.copy(),
            self.version,
            images,
            self,
        )

    def cases(self):
        return (self.case(k) for k in self.transitions)

    def pairs_for_eval(self):
        return (self.pair_for_eval(k) for k in self.branches)

    def pair_for_eval(self, branch_id):
        from .forward import Pair

        branch = self.branches[branch_id]
        return Pair.shuffled(self.case(branch["transition_id"]), branch, self.shuffle_seed)

    def audit(self):
        from .forward import blind_gate

        parents = {}
        starts = set()
        for case in self.cases():
            parent = (case.profile, case.judge["reset"])
            if parents.setdefault(case.trajectory_id, parent) != parent:
                raise ValueError("inconsistent trajectory reset")
            start = case.trajectory_id, case.judge["before_digest"]
            if start in starts:
                raise ValueError("duplicate physical start")
            starts.add(start)
        _audit_distribution(parents.values())
        extra = {}
        if self.has_postgrasp:
            from .takeover import audit

            extra["postgrasp"] = audit(self.postgrasp_cases())
        if self._used != self.files.keys():
            raise ValueError("orphan evidence")
        gate = blind_gate(list(self.pairs_for_eval()))
        if gate["status"] != "pass":
            raise ValueError(f"blind_gate: {gate['status']}")
        return {
            "schema_version": SCHEMA,
            "version": self.version,
            "counts": QUOTAS.copy(),
            "manifest_sha256": self.manifest_sha256,
            "blind_gate": gate,
            **extra,
        }


def _audit_distribution(parents):
    from .. import manifest

    tasks = {row["task"] for row in manifest.expand("sampled50")}
    reserved = {(row["task"], row["seed"]) for row in manifest.expand("full500")}
    robotwin = Counter()
    cells = set()
    products = Counter()
    for profile, reset in parents:
        task = reset["task_id"]
        if profile == "robotwin":
            if (task, reset["seed"]) in reserved:
                raise ValueError("RoboTwin seed overlaps full500")
            robotwin[task] += 1
            continue
        cell = (reset.get("batch_sha256"), reset.get("cell_key", reset["layout_index"]))
        if cell in cells:
            raise ValueError("duplicate PiPER spatial cell")
        cells.add(cell)
        match = re.match(r"^(obj_\d+)-(left|right)\b", task)
        product = reset.get("product", match[1] if match else None)
        side = reset.get("side", match[2] if match else None)
        if not product or not side or (match and match.groups() != (product, side)):
            raise ValueError("missing or inconsistent PiPER product/side")
        products[product, side] += 1
    if robotwin != dict.fromkeys(tasks, 1):
        raise ValueError("RoboTwin task coverage")
    names = {product for product, _ in products}
    if len(names) != 5 or products != {(name, side): 5 for name in names for side in ARMS}:
        raise ValueError("PiPER product/side balance")


def distinguishable(ref, alt, after, images, thresholds):
    return (
        ref["step"] != alt["step"]
        and images != after
        and not evaluate_reach(alt["state"], ref["state"], thresholds, (alt["facts"], ref["facts"]))
        and not evaluate_reach(ref["state"], alt["state"], thresholds, (ref["facts"], alt["facts"]))
    )


class ReplayMismatch(RuntimeError):
    """Quarantine this transition. Never count simulator drift as a model error."""


def _raw_images(obs):
    if len({f.camera for f in obs.frames}) != len(obs.frames):
        raise ValueError("duplicate camera")
    return {f.camera: base64.b64decode(f.image_base64, validate=True) for f in obs.frames}


def _rebuild(env, case):
    reset = case.judge["reset"]
    if case.profile == "piper":
        from wmllm.env.inspatio import (
            SCENES,
            case_tasks,
            layouts,
            public_tasks,
            scene_config,
        )

        views = profile_config("piper")["cameras"]
        batch = reset.get("batch_sha256")
        try:
            if batch:
                data = strict_json(layouts.batch_path(batch).read_bytes())
                if layouts.digest(data) != batch:
                    raise ReplayMismatch("restore_version_mismatch")
                scene_ref = reset.get("scene_ref")
                cfg = scene_config(SCENES / f"{scene_ref}.yaml") if scene_ref else scene_config()
                tasks = case_tasks(cfg, data["cases"], views=views, batch=batch)
            else:
                tasks = public_tasks(views=views)
            task = tasks[reset["layout_index"]]
        except (IndexError, KeyError, ValueError, TypeError, OSError) as exc:
            raise ReplayMismatch("restore_version_mismatch") from exc
        if task.seed != reset["seed"] or task.task_id != reset["task_id"]:
            raise ReplayMismatch("restore_version_mismatch")
    elif case.profile == "robotwin" and reset["task_id"].isidentifier():
        task = TaskSpec(
            **reset,
            env_name="robotwin",
            instruction=case.task,
            init_kwargs={"interactive": True, "task_config": "demo_randomized"},
        )
    else:
        raise ReplayMismatch("unsupported_reset")
    env.reset(task)
    for step in case.judge["prefix"]:
        _execute(env, case.profile, env.raw_observation(), _steps([step]))
    return env.snapshot()


def _execute(env, profile, obs, batch):
    result = env.step(to_native(batch, obs, profile))
    if result.executed_steps < 1 or result.execution_error or result.intervened:
        raise ValueError("execution failed")
    return env.raw_observation()


def _physical(env):
    physical = env.physical_state()
    actual = state_digest(physical)
    if not physical or physical.get("state_hash", actual) != actual:
        raise ReplayMismatch("restore_state_mismatch")
    return actual, physical


@dataclass
class VerifiedReplay:
    env: object
    case: Transition
    snapshot_id: str
    read_facts: object = None

    def restore(self):
        try:
            restored = self.env.restore(self.snapshot_id, drop=False)
            if restored is False or isinstance(restored, dict) and not restored.get("restored"):
                raise ReplayMismatch("restore_failed")
            actual, _ = _physical(self.env)
            snapshot = self.case.judge.get("snapshot") or self.case.judge
            if actual != snapshot["before_digest"]:
                raise ReplayMismatch("restore_state_mismatch")
            obs = self.env.raw_observation()
            if state_digest(encode_state(obs, self.case.profile)) != state_digest(
                self.case.before.state
            ):
                raise ReplayMismatch("restore_measurement_mismatch")
            images = _raw_images(obs)
            if list(images.items()) != list(self.case.before.images.items()):
                raise ReplayMismatch("restore_image_mismatch")
            return obs
        except ReplayMismatch:
            raise
        except Exception as exc:
            raise ReplayMismatch("restore_failed") from exc

    def run(self, batch, *, reference=None, images=None):
        obs = self.restore()
        try:
            after = _execute(self.env, self.case.profile, obs, batch)
            state = encode_state(after, self.case.profile)
            actual, physical = _physical(self.env)
            facts = self.read_facts(self.env) if self.read_facts else physical.get("physical_facts")
            if isinstance(facts, PhysicalFacts):
                facts = facts.to_dict()
            if reference is not None and (
                actual != reference["digest"]
                or state_digest(state) != state_digest(reference["state"])
                or list(_raw_images(after).items()) != list(images.items())
                or not _facts_match(facts, reference["facts"], 0)
            ):
                raise ReplayMismatch("reference_replay_mismatch")
            return state, facts
        except Exception as exc:
            if reference is not None:
                raise ReplayMismatch("reference_replay_mismatch") from exc
            raise


def restore_verified(env, case, *, snapshot_id=None, read_facts=None):
    """Use a live worker checkpoint or reconstruct it from the registered reset and prefix."""
    if case.source is not None:
        try:
            path = case.source.root / "manifest.json"
            if (
                path.is_symlink()
                or digest(path.read_bytes()) != case.source.manifest_sha256
                or case.source.case(case.id) != case
            ):
                raise ReplayMismatch("snapshot_evidence_mismatch")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise ReplayMismatch("snapshot_evidence_mismatch") from exc
    try:
        _evidence(case.judge, case.version, case.id, bool(case.judge["outcomes"]), case.profile)
        _thresholds(case.thresholds)
    except (ValueError, TypeError, KeyError) as exc:
        raise ReplayMismatch("restore_version_mismatch") from exc
    try:
        key = snapshot_id if snapshot_id is not None else _rebuild(env, case)
    except ReplayMismatch:
        raise
    except Exception as exc:
        raise ReplayMismatch("restore_failed") from exc
    replay = VerifiedReplay(env, case, key, read_facts)
    replay.run(
        _steps([case.reference["step"]]),
        reference=case.reference,
        images=case.after_images,
    )
    replay.restore()
    return replay
