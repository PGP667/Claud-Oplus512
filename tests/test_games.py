import unittest
from random import Random

from agents.reinforce import Decision, ReinforceAgent
from games.rules import ChompRules, NimRules, TicTacToeRules
from move_tree import build_game_tree
from play_session import play_game


class ScriptedAgent(ReinforceAgent):
    def __init__(self, actions):
        super().__init__()
        self.planned = iter(actions)
        self.updates = []

    def choose(self, state, actions, rng):
        action = next(self.planned)
        return Decision(state, actions, tuple(float(a == action) for a in actions), action)

    def learn(self, episode, reward):
        self.updates.append(([decision.action for decision in episode], reward))


class GameTests(unittest.TestCase):
    def test_chomp_removes_rectangle_and_poison_loses(self):
        rules = ChompRules(3, 4)
        cropped = rules.apply(rules.initial_state(), (1, 2), 0)
        self.assertEqual(cropped, (4, 2, 2))
        end = rules.apply(cropped, (0, 0), 1)
        self.assertEqual(rules.outcome(end, 0).winner, 0)
        self.assertFalse(rules.legal_actions(end))

    def test_morpion_draw_and_both_agents_receive_their_own_decisions(self):
        one = ScriptedAgent([0, 2, 3, 7, 8])
        two = ScriptedAgent([1, 4, 5, 6])
        outcome, _, turns, _ = play_game(TicTacToeRules(), (one, two), Random(0), learn=True)
        self.assertEqual(turns, 9)
        self.assertIsNone(outcome.winner)
        self.assertEqual(one.updates, [([0, 2, 3, 7, 8], 0)])
        self.assertEqual(two.updates, [([1, 4, 5, 6], 0)])

    def test_morpion_winning_line_stops_the_tree(self):
        rules = TicTacToeRules()
        state = tuple("XXXOO....")
        self.assertEqual(rules.outcome(state, 1).winner, 0)
        self.assertFalse(build_game_tree(rules, state, current_player=1).moves)
        with self.assertRaises(ValueError):
            rules.apply(state, 5, 1)

    def test_custom_nim_rewards_use_the_winning_side(self):
        rules = NimRules(6, (1, 3, 4))
        self.assertEqual(rules.legal_actions(rules.initial_state()), (1, 3, 4))
        one = ScriptedAgent([4, 1])
        two = ScriptedAgent([1])
        outcome, _, _, _ = play_game(rules, (one, two), Random(0), learn=True)
        self.assertEqual(outcome.winner, 0)
        self.assertEqual(one.updates, [([4, 1], 1)])
        self.assertEqual(two.updates, [([1], -1)])
