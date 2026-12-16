"""Regression checks for FineART semantic window selection and action serialization."""

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/data"))
from build_fineart_semantic import RESET, order, placement_instruction, stale_progress
from fineart_semantic import ARM_FRAMES, CAMERAS, candidates, chat, commands


class SemanticTests(unittest.TestCase):
    def setUp(self):
        self.poses = {arm: np.repeat(np.eye(4)[None], 31, axis=0) for arm in ("left", "right")}
        self.grip = {arm: np.zeros(31) for arm in self.poses}

    def test_centimetres_absolute_gripper_and_stationary_arm(self):
        self.assertIsNone(commands(self.poses, self.grip))
        self.poses["left"][:, 0, 3] = np.linspace(0, .12, 31)
        self.grip["left"] = np.linspace(11, 22, 31)
        knots, steps, _ = commands(self.poses, self.grip)
        self.assertEqual(knots, [30])
        self.assertEqual(steps, [{"left": ["move x +12.00", "gripper 0.500"], "right": ["wait"]}])

    def test_arm_frames_preserve_geometry_and_encode_forward_motion(self):
        for arm, frame in ARM_FRAMES.items():
            with self.subTest(arm=arm):
                rotation = frame[:3, :3]
                np.testing.assert_allclose(rotation.T @ rotation, np.eye(3))
                self.assertAlmostEqual(np.linalg.det(rotation), 1)
                sign = 1 if arm == "right" else -1
                np.testing.assert_array_equal(rotation @ [0, sign, 0], [1, 0, 0])
                poses = {a: x.copy() for a, x in self.poses.items()}
                poses["left"][:, 1, 3] = .915
                poses[arm][:, 1, 3] += sign * np.linspace(0, .12, 31)
                local = {a: frame @ x for a, x in poses.items()}
                np.testing.assert_allclose(local[arm][0, :3, 3], [.30, -.30 * sign, .75])
                _, steps, _ = commands(local, self.grip, sparse=True)
                self.assertEqual(steps[0][arm], ["move x +12.00"])

    @unittest.skipUnless(importlib.util.find_spec("nanoastra"), "requires nanoAstra prompt")
    def test_arm_frame_prompt_uses_both_actual_bases(self):
        for arm, y in (("left", 30), ("right", -30)):
            frame = ARM_FRAMES[arm]
            local = {a: frame @ x for a, x in self.poses.items()}
            steps = [{"left": ["wait"], "right": ["move x +2.00"]}]
            args = ("pick cup", local, self.grip, "reach", steps, CAMERAS)
            system = chat(*args, forward=arm)[0]["content"]
            self.assertIn(f"(30, {y}, 75) facing +x", system)
            self.assertIn(f"(121.5, {y}, 75) facing -x", system)
            with self.assertRaises(ValueError):
                chat(*args, shifted=True, forward=arm)

    def test_turning_point_and_subtask_boundary(self):
        self.poses["left"][:, 0, 3] = np.interp(np.arange(31), [0, 15, 30], [0, .06, 0])
        knots, _, _ = commands(self.poses, self.grip)
        self.assertEqual(knots, [15, 30])
        spans = list(candidates(np.array([0, 15]), np.array([15, 30]), self.poses, self.grip,
                                2, np.random.default_rng(42)))
        self.assertEqual(spans, [(0, 0, 15), (1, 15, 30)])

    def test_recovery_prefers_a_moving_start_in_the_same_bin(self):
        poses = {arm: np.repeat(np.eye(4)[None], 91, axis=0) for arm in self.poses}
        poses["left"][:, 0, 3] = np.linspace(0, .3, 91) ** 2
        grip = {arm: np.zeros(91) for arm in poses}
        args = np.array([0, 20, 60]), np.array([0, 90]), poses, grip, 1
        normal = list(candidates(*args, np.random.default_rng(11)))
        recovery = list(candidates(*args, np.random.default_rng(11), prefer_starts=True))
        self.assertCountEqual(normal, recovery)
        self.assertEqual(normal[0][1], 60)
        self.assertEqual(recovery[0][1], 20)

    def test_stale_progress_never_uses_future_subtasks(self):
        timeline = [dict(style="subtask", timestamp=i, content=s)
                    for i, s in enumerate(["reach", "lift", "release"])]
        rng = np.random.default_rng(42)
        texts = {stale_progress(timeline, 1, "lift", rng) for _ in range(64)}
        self.assertEqual(texts, {"reach", "lift", "Return to Home Position"})
        self.assertTrue(RESET.search("Return To home Position"))
        self.assertFalse(RESET.search("Fold the homemade towel"))

    def test_placement_wording_keeps_objects_destination_and_qualifier(self):
        rng = np.random.default_rng(42)
        task = "Pick & place bottles onto shelf by color"
        variants = {placement_instruction(task, rng) for _ in range(64)}
        self.assertEqual(variants, {task, "Place the bottles onto shelf by color",
                                    "Put the bottles onto shelf by color", "Set the bottles onto shelf by color"})
        self.assertEqual(placement_instruction("Set up tray", rng), "Set up tray")

    @unittest.skipUnless(importlib.util.find_spec("nanoastra"), "requires nanoAstra prompt")
    def test_history_is_context_only_and_origin_does_not_change_actions(self):
        steps = [{"left": ["move x +2.00"], "right": ["wait"]}]
        current = ("pick cup", self.poses, self.grip, "reach", steps, CAMERAS)
        single = chat(*current)
        prior = (self.poses, self.grip, "open", [{"left": ["gripper 0.500"], "right": ["wait"]}])
        messages = chat(*current, previous=prior, shifted=True)
        system, before, answer, user, target = messages
        self.assertIn("right arm base is at (50, -45.75, 75)", system["content"])
        for turn in (before, user):
            self.assertIn("grasp point = (50.0, -45.8, 75.0) cm", turn["content"])
        self.assertNotIn("<image>", before["content"])
        self.assertIs(answer["loss"], False)
        self.assertTrue(user["content"].startswith("<image>" * 4 + "TASK: pick cup"))
        self.assertIn("TURN 2.", user["content"])
        self.assertIn("RESULT OF YOUR LAST TURN:", user["content"])
        self.assertIn("commanded opening = 0.50", user["content"])
        self.assertEqual(target, single[-1])
        self.assertEqual(chat(*current), single)

    def test_sparse_carries_residual_and_preserves_final_pose(self):
        self.poses["right"][:, 1, 3] = np.interp(np.arange(31), [0, 10, 20, 30], [0, .04, 0, .04])
        left = self.poses["left"]
        left[:, 0, 3] = np.linspace(0, .0036, 31)
        angle = np.deg2rad(np.linspace(0, 1.8, 31))
        left[:, 0, 0] = left[:, 1, 1] = np.cos(angle)
        left[:, 0, 1] = -np.sin(angle)
        left[:, 1, 0] = np.sin(angle)
        knots, steps, _ = commands(self.poses, self.grip, sparse=True)
        self.assertEqual(knots, [10, 20, 30])
        self.assertEqual([step["left"] for step in steps], [
            ["wait"], ["rotate yaw +1.2", "move x +0.24"], ["rotate yaw +0.6", "move x +0.12"],
        ])

        # A gripper change from 10 to 20 protects both knots of the left arm.
        self.grip["left"] = np.interp(np.arange(31), [10, 20], [0, 11])
        self.assertEqual(commands(self.poses, self.grip, sparse=True), commands(self.poses, self.grip))

    def test_sparse_reverts_whole_window_on_idle_step_or_excess_drift(self):
        x = self.poses["left"][:, 0, 3]
        x[:] = np.interp(np.arange(31), [0, 10, 30], [0, .001, .06])
        dense = commands(self.poses, self.grip)
        self.assertEqual(dense[0], [10, 30])
        self.assertEqual(commands(self.poses, self.grip, sparse=True), dense)

        # At frame 5, skipping the 1.8 mm target would raise drift from 5.9 to 6.8 mm.
        x[:] = np.interp(np.arange(31), [0, 5, 10, 30], [0, .0068, .0018, .06])
        self.poses["right"][:, 1, 3] = np.linspace(0, .06, 31)
        dense = commands(self.poses, self.grip)
        self.assertAlmostEqual(dense[2]["position_mm"], 5.9)
        self.assertEqual(commands(self.poses, self.grip, sparse=True), dense)

    def test_balance_without_repeating_rare_examples(self):
        groups = {"a": [0], "b": list(range(1, 10)), "c": list(range(10, 40))}
        train = order(groups, 17, False)
        np.testing.assert_array_equal(train, order(groups, 17, False))
        labels = np.searchsorted([0, 9, 39], train)
        self.assertEqual(set(labels[:3]), {0, 1, 2})
        self.assertEqual(np.bincount(labels).tolist(), [1, 8, 8])
        self.assertEqual(len(set(train)), 17)
        self.assertEqual(set(order(groups, 3, True)), set(train[:3]))
        with self.assertRaises(ValueError):
            order(groups, 41, False)
