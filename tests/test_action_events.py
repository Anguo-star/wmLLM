"""Regression tests for variable-length, contact-aligned action labels."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/data"))
from action_events import (
    ARMS,
    TRAVEL_MM,
    align_grippers,
    aperture,
    candidate,
    decisions,
    encode,
    transitions,
)


class ActionEventsTest(unittest.TestCase):
    def setUp(self):
        self.poses = {a: np.tile(np.eye(4), (101, 1, 1)) for a in ARMS}
        self.grip = {a: np.full(101, float(TRAVEL_MM)) for a in ARMS}

    def test_reach_close_lift(self):
        hand = self.poses["left"]
        hand[:, 0, 3] = np.minimum(np.arange(101), 60) * 0.002
        hand[80:, 2, 3] = np.arange(21) * 0.002
        self.grip["left"][60:81] = np.linspace(TRAVEL_MM, 0, 21)
        self.grip["left"][81:] = 0
        windows = list(decisions(self.poses, self.grip, np.arange(101)))
        start, end, event, _ = windows[0]
        self.assertEqual(start, 0)
        self.assertLessEqual(event[0], 60)
        self.assertGreaterEqual(event[1], 80)
        label = candidate(self.poses, self.grip, start, end, event)
        self.assertLessEqual(len(label["steps"]), 4)
        self.assertEqual(label["hands"], ["left"])
        self.assertTrue(all(s["right"] == ["wait"] for s in label["steps"]))
        closing = label["knots"].index(event[1] - start)
        self.assertIn("gripper close", label["steps"][closing]["left"])
        self.assertNotIn("gripper close", label["steps"][0]["left"])
        self.assertTrue(
            any(
                "move z" in cmd
                for s in label["steps"][closing + 1 :]
                for cmd in s["left"]
            )
        )

    def test_stroke_before_lift(self):
        t = np.arange(101)
        hand = self.poses["left"]
        hand[:, 0, 3] = np.minimum(t, 15) * 0.0005
        hand[:, 2, 3] = np.maximum(t - 15, 0) * 0.003
        for widths, target in [([1, 0.05, 0], "close"), ([0, 0.95, 1], "open")]:
            with self.subTest(target=target):
                self.grip["left"] = np.interp(t, [0, 10, 50], widths) * TRAVEL_MM
                args = (self.poses, self.grip, 0, 50, (0, 50))
                old = encode(*args)
                aligned = encode(*args, align=True)
                self.assertEqual(old["knots"], [15, 50])
                self.assertEqual(old["steps"][1]["left"].pop(), "gripper " + target)
                old["steps"][0]["left"].append("gripper " + target)
                self.assertEqual(aligned, old)

    def test_keep_ambiguous_strokes(self):
        for reason in ("approach", "rebound", "previous event", "standalone", "hold"):
            with self.subTest(reason=reason):
                self.poses["left"][:, 0, 3] = 0
                self.grip["left"] = np.where(np.arange(101) < 10, TRAVEL_MM, 0)
                event = (0, 50)
                steps = [
                    {"left": ["wait"], "right": ["move x +1.0"]},
                    {"left": ["move z +10.0", "gripper close"], "right": ["wait"]},
                ]
                if reason == "approach":
                    self.poses["left"][10:, 0, 3] = 0.10
                elif reason == "rebound":
                    self.grip["left"][16:21] = TRAVEL_MM
                elif reason == "previous event":
                    event = (20, 50)
                elif reason == "standalone":
                    steps[1]["left"] = ["gripper close"]
                else:
                    self.grip["left"][:35] = TRAVEL_MM
                knots = [40 if reason == "hold" else 15, 50]
                self.assertFalse(
                    align_grippers(steps, knots, self.poses, self.grip, 0, event)
                )
                self.assertEqual(steps[1]["left"][-1], "gripper close")

    def test_no_padding_no_empty_reply(self):
        self.assertIsNone(encode(self.poses, self.grip, 0, 100))
        self.poses["right"][:, 1, 3] = np.arange(101) * 0.001
        self.assertEqual(
            encode(self.poses, self.grip, 0, 100)["steps"],
            [{"left": ["wait"], "right": ["move y +10.0"]}],
        )

    def test_do_not_invent_contact(self):
        self.assertEqual(aperture(0.9, 0.1), "close")
        self.assertEqual(aperture(0.2, 0.9), "open")
        self.assertEqual(aperture(0.95, 0.65), "0.65")
        self.assertIsNone(aperture(0.1, 0.11))
        self.assertEqual(list(transitions(np.zeros((5, 2)))), [])
        self.grip["left"][20:45] = 0
        self.grip["left"][45:] = 0.6 * TRAVEL_MM
        self.assertIsNone(candidate(self.poses, self.grip, 0, 70, (15, 50)))
        with self.assertRaises(ValueError):
            encode(self.poses, self.grip, 0, 25, (15, 50))
