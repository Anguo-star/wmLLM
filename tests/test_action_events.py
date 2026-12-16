"""Regression tests for variable-length, contact-aligned action labels."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/data"))
from action_events import (
    ARMS,
    TRAVEL_MM,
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
