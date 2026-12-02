import unittest
from xml.etree import ElementTree

from move_tree import build_move_tree, make_nim_policy, render_svg


class MoveTreeTests(unittest.TestCase):
    def test_equal_positions_from_different_paths_remain_distinct(self):
        tree = build_move_tree(3)
        terminals = [position for position in tree.positions if position.terminal]
        self.assertEqual(len(terminals), 3)  # 1+1+1, 1+2, 2+1.
        self.assertFalse(tree.positions[0].winning)
        self.assertFalse(tree.truncated)

    def test_optimal_probabilities_keep_legal_zero_probability_branch(self):
        policy = make_nim_policy(None, 1, "optimal")
        tree = build_move_tree(5, policy=policy, max_depth=1)
        self.assertEqual({move.removal: move.probability for move in tree.moves},
                         {1: 0.0, 2: 1.0})
        self.assertFalse(tree.positions[2].winning)
        self.assertTrue(tree.truncated)
        svg = render_svg(tree, player_labels=("Optimal & sûr", "Agent"))
        self.assertIn("−1 · 0,0%", svg)
        self.assertIn("−2 · 100,0%", svg)
        ElementTree.fromstring(svg)

    def test_node_budget_preserves_complete_distribution_at_each_expansion(self):
        tree = build_move_tree(10_000, removals=(1, 3, 4), max_nodes=5)
        self.assertTrue(tree.truncated)
        self.assertEqual(len(tree.positions), 4)
        self.assertEqual(len(tree.moves), 3)
        self.assertTrue(all(move.probability is None for move in tree.moves))

    def test_rejects_distribution_that_omits_a_legal_move(self):
        with self.assertRaises(ValueError):
            build_move_tree(2, policy=lambda player, matches, actions: {1: 1.0})
