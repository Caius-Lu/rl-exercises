"""Offline checks for the maze policy; neither Tk nor TensorFlow is needed."""

import unittest

import numpy as np

from car_qlearning.q_learning import QLearning


class QLearningTests(unittest.TestCase):
    def setUp(self):
        self.agent = QLearning(actions=[0, 1], learning_rate=0.5, discount_factor=0.75, e_greedy=0)

    def test_first_visit_creates_one_zero_row(self):
        self.assertIn(self.agent.choose_action("start"), [0, 1])
        table = self.agent.q_table
        self.assertEqual(list(table.index), ["start"])
        self.assertEqual(list(table.columns), [0, 1])
        np.testing.assert_array_equal(table.loc["start"].values, [0, 0])

    def test_revisiting_does_not_reset_learned_values(self):
        self.agent.check_state_exist("start")
        self.agent.learn("start", 1, 2, "terminal")
        self.assertEqual(self.agent.choose_action("start"), 1)
        self.assertAlmostEqual(self.agent.q_table.loc["start", 1], 1.0)
        self.assertEqual(list(self.agent.q_table.index).count("start"), 1)

    def test_nonterminal_update_uses_discounted_best_action(self):
        self.agent.check_state_exist("start")
        self.agent.check_state_exist("next")
        self.agent.learn("next", 0, 4, "terminal")
        self.agent.learn("start", 1, 1, "next")
        self.assertAlmostEqual(self.agent.q_table.loc["start", 1], 0.5 * (1 + 0.75 * 2))
        self.assertAlmostEqual(self.agent.q_table.loc["start", 0], 0.0)
