"""Wire format, Swift image placeholders and batch quarantine behavior."""

import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/data"))
from export_fineart_fast_jsonl import export_batch, swift_record
from fineart_action_protocol import (
    decode_carriage,
    format_command,
    parse_arm,
    parse_command,
    parse_response,
    serialize_response,
    validate_context,
)
from robot_profile import (
    DEFAULT_GEOMETRY_LOCK_PATH,
    DEFAULT_PROFILE,
    DEFAULT_PROFILE_PATH,
    matches_profile_digest,
    profile_identity,
    profile_payload,
    validate_profile,
)


def test_action_protocol_configuration_move_preserves_existing_export_and_queue_hashes():
    assert DEFAULT_GEOMETRY_LOCK_PATH.is_file()
    assert matches_profile_digest(
        DEFAULT_PROFILE_PATH.read_bytes(),
        "9371ceb37b15413eeab4b89bcf20dc94f7fae2e74f0e4784e884df1bc0094fea",
    )
    assert matches_profile_digest(
        DEFAULT_PROFILE_PATH.read_bytes(),
        "187c4892c665887fc75c991749218f0f70dfb35a4f4d56385a0012d15c62d1b0",
    )
    assert matches_profile_digest(
        profile_payload(DEFAULT_PROFILE),
        "3c7fd45a51d6f919fe9431168e289ce882fa181e1584b2ea002b696e782714e7",
    )
    assert matches_profile_digest(
        profile_payload(DEFAULT_PROFILE),
        "fc1a178ec0425fc05fcfb8e1a1a65da6d0b0a3a5b9cac168a90771b0408f22b7",
    )
    assert not matches_profile_digest(
        profile_payload(DEFAULT_PROFILE).replace(b'"quantum":"0.1"', b'"quantum":"0.2"', 1),
        "3c7fd45a51d6f919fe9431168e289ce882fa181e1584b2ea002b696e782714e7",
    )


def response():
    return {
        "progress": "放置积木\n保持观察",
        "steps": [{"left": ["wait"], "right": ["rotate yaw -1.7", "move x -29.4"]}],
    }


def example():
    return {
        "system": "FAST",
        "assistant": response(),
        "image_paths": ["a.jpg"] * 4,
        "user": {
            "action_profile": profile_identity(),
            "task": "task",
            "current_images": dict.fromkeys(["high", "low", "left", "right"]),
            "state": {arm: {"carriage_mm": 0.0} for arm in ("left", "right")},
            "control": {"source_fps": 30, "step_ticks": [6]},
            "history": {},
        },
    }


class ProtocolTests(unittest.TestCase):
    def test_non_decimal_grid_and_new_effector_profile(self):
        profile = deepcopy(DEFAULT_PROFILE)
        profile["profile_id"] = "test_single_arm_v1"
        profile["encoding_profile_id"] = "quarter_mm_v1"
        profile["actions"]["move"] = {"unit": "mm", "quantum": "0.25", "decimals": 2}
        profile["effectors"] = {"tool": profile["effectors"]["right"]}
        validate_profile(profile)
        self.assertEqual(parse_command("move x +0.50", profile), ("move", "x", 0.5))
        with self.assertRaises(ValueError):
            parse_command("move x +0.30", profile)
        self.assertEqual(format_command("move", "x", 0.375, profile), "move x +0.50")
        self.assertEqual(format_command("move", "x", -0.375, profile), "move x -0.50")
        value = {"progress": None, "steps": [{"tool": ["move x +0.50"]}]}
        self.assertEqual(
            parse_response(serialize_response(value, profile), profile), value
        )
        profile["effectors"]["tool"]["commands"] = ["move", "wait"]
        with self.assertRaises(ValueError):
            serialize_response(
                {"progress": None, "steps": [{"tool": ["grip +1.00"]}]}, profile
            )

    def test_profile_limits_and_version_are_not_global_constants(self):
        profile = deepcopy(DEFAULT_PROFILE)
        profile["profile_id"] = "wide_gripper_v1"
        profile["effectors"]["right"]["gripper"]["range_mm"] = [0, 80]
        validate_profile(profile)
        self.assertEqual(decode_carriage(44, ["grip +1.00"], profile, "right"), 45)
        with self.assertRaises(ValueError):
            decode_carriage(44, ["grip +1.00"])
        ex = example()
        ex["user"]["action_profile"]["protocol_id"] = "fineart_ee_gripper_v2_candidate"
        with self.assertRaises(ValueError):
            validate_context(ex["assistant"], ex["user"])
        profile["actions"]["move"]["unit"] = "cm"
        with self.assertRaises(ValueError):
            validate_profile(profile)

    def test_half_even_and_no_signed_zero(self):
        self.assertIsNone(format_command("move", "x", 0.05))
        self.assertIsNone(format_command("move", "x", -0.05))
        self.assertEqual(format_command("move", "x", 0.15), "move x +0.2")
        self.assertEqual(format_command("move", "x", -0.15), "move x -0.2")

    def test_unicode_and_embedded_newline_roundtrip_to_one_jsonl_line(self):
        text = serialize_response(response())
        self.assertNotIn("\n", text)
        self.assertEqual(parse_response(text), response())
        self.assertEqual(serialize_response(parse_response(text)), text)

    def test_reject_duplicate_keys_extra_fields_and_template_wrappers(self):
        text = serialize_response(response())
        invalid = [
            text.replace('"progress":', '"progress":null,"progress":', 1),
            text.replace('"left":', '"left":["wait"],"left":', 1),
            text.replace('"steps":', '"success":true,"steps":', 1),
            text + "{}",
            "<think></think>" + text,
            "```json\n" + text + "\n```",
            text.replace('"progress":', '"invalid":NaN,"progress":', 1),
        ]
        for payload in invalid:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_response(payload)

    def test_reject_noncanonical_commands_and_ambiguous_order(self):
        for commands in [
            ["move x +1.00"],
            ["rotate yaw +1.00"],
            ["move x +01.00"],
            ["move x -0.00"],
            ["move x +0.00"],
            ["move x 1.00"],
            ["move x +1e2"],
            ["move x +1.0", "move x +2.0"],
            ["move x +1.0", "rotate yaw +1.0"],
            ["wait", "move x +1.0"],
            ["gripper close"],
            ["grip +0.00"],
            ["grip +1.0"],
            ["grip +1.00", "grip -1.00"],
            ["grip +1.00", "move x +1.0"],
            ["wait", "grip +1.00"],
            ["grip +١.٠٠"],
            [],
            "wait",
            [None],
        ]:
            with self.subTest(commands=commands), self.assertRaises(ValueError):
                parse_arm(commands)

    def test_require_both_arms_and_nonempty_steps(self):
        for steps in [
            [],
            [{"left": ["wait"]}],
            [{"left": ["wait"], "right": None}],
            "done",
        ]:
            obj = response()
            obj["steps"] = steps
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                serialize_response(obj)

    def test_swift_has_exact_image_tokens_no_future_or_audit_payload(self):
        ex = example()
        ex["future_evidence"] = {"secret": "future"}
        row = swift_record(ex)
        self.assertEqual(set(row), {"messages", "images"})
        self.assertEqual(
            [m["role"] for m in row["messages"]], ["system", "user", "assistant"]
        )
        self.assertEqual(row["messages"][1]["content"].count("<image>"), 4)
        self.assertNotIn("<IMAGE_", row["messages"][1]["content"])
        self.assertNotIn("future", json.dumps(row))
        self.assertEqual(parse_response(row["messages"][-1]["content"]), response())

    def test_relative_grip_open_close_and_context_limits(self):
        self.assertEqual(decode_carriage(5.0, ["grip +1.23"]), 6.23)
        self.assertEqual(decode_carriage(6.23, ["grip -6.23"]), 0.0)
        for current, command in [
            (0.0, "grip -0.01"),
            (44.0, "grip +0.01"),
            (0.001, "wait"),
        ]:
            with self.assertRaises(ValueError):
                decode_carriage(current, [command])
        ex = example()
        ex["assistant"]["steps"][0]["right"] = ["grip +1.23"]
        validate_context(ex["assistant"], ex["user"])
        ex["user"]["control"]["step_ticks"] = [3, 3]
        with self.assertRaises(ValueError):
            validate_context(ex["assistant"], ex["user"])

    def test_batch_separates_quality_failures_and_duplicate_rows(self):
        rows = [
            {
                "sample_id": str(i),
                "action_profile": profile_identity(),
                "task": "task",
                "episode_index": 1,
                "frame_index": i,
                "current_images": [{"path": "a.jpg"}] * 4,
            }
            for i in (1, 2, 1)
        ]

        def converted(sample, *_):
            error = 0.01 if sample["frame_index"] == 1 else 2.0
            audit = {
                "errors_by_arm": {
                    arm: {
                        "max_position_mm": 0.2,
                        "max_rotation_deg": 0.1,
                        "max_carriage_mm": error,
                    }
                    for arm in ("left", "right")
                },
            }
            return deepcopy(example()), audit

        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.jsonl"
            manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
            out = Path(directory) / "out"
            with (
                patch("export_fineart_fast_jsonl.validate_sample"),
                patch("export_fineart_fast_jsonl.verify_source", return_value={}),
                patch(
                    "export_fineart_fast_jsonl.convert_sample", side_effect=converted
                ),
                patch(
                    "export_fineart_fast_jsonl.cv2.imread",
                    return_value=np.zeros((360, 640, 3)),
                ),
            ):
                summary = export_batch(
                    manifest,
                    out,
                    None,
                    {},
                    [6],
                    {"position_mm": 3.0, "rotation_deg": 1.0, "carriage_mm": 0.1},
                )
            self.assertEqual(summary["counts"]["exported"], 1)
            self.assertEqual(summary["counts"]["quality_rejected"], 1)
            self.assertEqual(summary["counts"]["invalid"], 1)
            self.assertEqual(
                len((out / "candidates.jsonl").read_text().splitlines()), 1
            )
            self.assertEqual(len((out / "rejected.jsonl").read_text().splitlines()), 2)
            self.assertFalse(list(out.glob("*.partial")))
            with self.assertRaises(FileExistsError):
                export_batch(manifest, out, None, {}, [6], {"position_mm": 1.0})


if __name__ == "__main__":
    unittest.main()
