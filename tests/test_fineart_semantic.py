"""Regression checks for FineART semantic window selection and action serialization."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/data"))
from build_fineart_semantic import order
from fineart_semantic import candidates, commands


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

    def test_turning_point_and_subtask_boundary(self):
        self.poses["left"][:, 0, 3] = np.interp(np.arange(31), [0, 15, 30], [0, .06, 0])
        knots, _, _ = commands(self.poses, self.grip)
        self.assertEqual(knots, [15, 30])
        spans = list(candidates(np.array([0, 15]), np.array([15, 30]), self.poses, self.grip,
                                2, np.random.default_rng(42)))
        self.assertEqual(spans, [(0, 0, 15), (1, 15, 30)])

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
