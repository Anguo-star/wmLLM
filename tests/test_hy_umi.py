"""HY-UMI source conventions and boundaries. No Lance or real robot data required."""

import importlib.util
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/data"))
from build_hy_umi import replace_repeated_images
from hy_umi import encode, messages, segments, stable_opening, trajectory, windows


class HyUmiTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((31, 2, 8))
        self.x[:, :, 6] = 1

    def test_axes_centimetres_and_absolute_opening(self):
        self.x[:, 0, 0] = np.linspace(0, .12, 31)
        self.x[:, 0, 7] = np.linspace(0, 90, 31)
        self.x[:, 1, 6] = -1
        poses, grip = trajectory(self.x)
        for path in poses.values():
            np.testing.assert_array_equal(path[0, :3, :3], np.eye(3)[:, [2, 0, 1]])
        result = encode(poses, grip, 0, 30)
        self.assertEqual(result["steps"], [{"left": ["move x +12.00", "gripper 0.000"], "right": ["wait"]}])
        self.assertEqual(result["progress"], "Close the left gripper.")

    def test_no_bridge_across_bad_frames_or_task_changes(self):
        frames = np.arange(len(self.x))
        tags = np.zeros_like(frames)
        tags[8:] = 1
        tags[15] = -1
        self.x[23, 0, 6] = 0
        self.assertEqual(list(segments(self.x, tags, frames, frames / 30, -1)),
                         [(0, 8), (8, 15), (16, 23), (24, 31)])
        self.assertEqual(list(segments(self.x, tags, frames, frames / 10, -1)), [])
        self.assertEqual(list(segments(self.x, tags, frames * 2, frames / 30, -1)), [])

    def test_stability_ignores_task_reset_but_respects_episode_start(self):
        self.x[9, 0, 7] = 50
        self.assertFalse(stable_opening(self.x, row=11, frame=11))
        self.assertTrue(stable_opening(self.x, row=11, frame=1))

    def test_repeated_images_preserve_validation_and_use_same_split_reserve(self):
        def row(i):
            return {"table": "table_000", "row": i}

        train, test = [row(0), row(1)], [row(2)]
        plans = [(train, iter([row(3)])), (test, iter([]))]
        seen = {("table_000", i): digest for i, digest in enumerate(["a", "b", "a"])}
        self.assertEqual(replace_repeated_images(plans, seen), [row(3)])
        self.assertEqual((train, test), ([row(3), row(1)], [row(2)]))

    def test_still_and_unstable_grippers(self):
        self.assertFalse(list(windows(self.x, np.random.default_rng(42))))
        self.x[:, 1, 7] = np.maximum(0, 90 - np.arange(len(self.x)) * 5)
        sample = next(windows(self.x, np.random.default_rng(42)))
        self.assertEqual(sample["start"], 0)
        self.assertEqual(sample["progress"], "Open the right gripper.")

    @unittest.skipUnless(importlib.util.find_spec("nanoastra"), "nanoAstra is optional")
    def test_history_does_not_claim_execution_success(self):
        self.x[:, 1, 2] = np.linspace(0, .15, 31)
        paths = trajectory(self.x)
        window = encode(*paths, 12, 30)
        window["previous"] = encode(*paths, 0, 12)
        chat = messages("抬起杯子", self.x, window)
        self.assertIs(chat[2]["loss"], False)
        self.assertNotIn("RESULT OF YOUR LAST TURN", chat[-2]["content"])
        self.assertEqual(chat[-2]["content"].count("<image>"), 3)
        self.assertIn("commanded opening = unavailable", chat[-2]["content"])
        self.assertEqual(json.loads(chat[-1]["content"])["progress"], "Move the right gripper up.")


if __name__ == "__main__":
    unittest.main()
