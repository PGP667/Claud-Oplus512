import copy
import math
import unittest

from agents.reinforce import Decision, ReinforceAgent
from games.nim import Nim
from training import evaluate, policy_quality, solve_nim, train


class ReinforceTests(unittest.TestCase):
    def test_softmax_stable_and_legal(self):
        agent = ReinforceAgent()
        agent.scores[5] = {1: 1000.0, 2: 1001.0}
        p = agent.probabilities(5, [1, 2])
        self.assertAlmostEqual(sum(p.values()), 1)
        self.assertAlmostEqual(p[2], math.e / (1 + math.e))
        self.assertEqual(agent.probabilities(1, [1]), {1: 1.0})
        self.assertEqual(agent.probabilities(5, [1]), {1: 1.0})

    def test_gradient_matches_numerical_derivative(self):
        agent = ReinforceAgent(learning_rate=0.1)
        agent.scores[5] = {1: -0.2, 2: 0.4}
        p = agent.probabilities(5, [1, 2])
        before = agent.scores[5].copy()
        derivative = {}
        for action in (1, 2):
            step = 1e-6
            agent.scores[5][action] = before[action] + step
            plus = math.log(agent.probabilities(5, [1, 2])[2])
            agent.scores[5][action] = before[action] - step
            minus = math.log(agent.probabilities(5, [1, 2])[2])
            agent.scores[5][action] = before[action]
            derivative[action] = (plus - minus) / (2 * step)
        agent.learn([Decision(5, (1, 2), tuple(p.values()), 2)], 1)
        for action in (1, 2):
            self.assertAlmostEqual((agent.scores[5][action] - before[action]) / 0.1,
                                   derivative[action], places=7)

    def test_reward_sign_and_repeated_state(self):
        decision = Decision(5, (1, 2), (0.5, 0.5), 2)
        positive = ReinforceAgent()
        negative = ReinforceAgent()
        positive.learn([decision, decision], 1)
        negative.learn([decision], -1)
        self.assertAlmostEqual(positive.scores[5][2], 0.1)
        self.assertLess(negative.probabilities(5, [1, 2])[2], 0.5)
        self.assertEqual(positive.visits[5], 2)

    def test_evaluation_does_not_change_agent(self):
        agent = ReinforceAgent()
        before = copy.deepcopy(agent.__dict__)
        evaluate(agent, matches=8, episodes=30)
        self.assertEqual(agent.scores, before['scores'])
        self.assertEqual(agent.visits, before['visits'])
        self.assertEqual(agent.rng.getstate(), before['rng'].getstate())

    def test_reproducibility_and_learning(self):
        agents = [ReinforceAgent(seed=0), ReinforceAgent(seed=0)]
        before = evaluate(agents[0], opponent="optimal")
        for agent in agents:
            train(agent, episodes=5000)
        self.assertEqual(agents[0].scores, agents[1].scores)
        after = evaluate(agents[0], opponent="optimal")
        self.assertGreater(after, before + 0.5)
        self.assertGreater(after, 0.95)
        # 7 est inaccessible au joueur qui commence à 8 : ne pas masquer ce fait.
        self.assertNotIn(7, agents[0].visits)
        self.assertLess(policy_quality(agents[0], 8), 0.95)

    def test_seats_terminal_reward_and_losing_position(self):
        agent = ReinforceAgent()
        self.assertEqual(evaluate(agent, matches=1, episodes=5, agent_player=0), 1)
        self.assertEqual(evaluate(agent, matches=1, episodes=5, agent_player=1), 0)
        train(agent, matches=1, episodes=5, agent_player=1)
        self.assertEqual(agent.scores, {})  # Aucun coup de l'IA : aucun gradient.
        self.assertEqual(evaluate(agent, matches=6, episodes=50, opponent="optimal"), 0)
        # Quand l'IA joue en second, les décisions du premier joueur ne sont pas apprises.
        train(agent, matches=8, episodes=50, agent_player=1)
        self.assertNotIn(8, agent.scores)

    def test_reference_and_game(self):
        reference = solve_nim(100)
        for n, actions in enumerate(reference):
            self.assertEqual(bool(actions), n % 3 != 0)
        game = Nim(2)
        with self.assertRaises(ValueError):
            game.play(3)
        game.play(2)
        self.assertTrue(game.is_over)
        self.assertEqual(game.winner, 0)
        with self.assertRaises(ValueError):
            game.play(1)

    def test_large_game_smoke(self):
        agent = ReinforceAgent()
        train(agent, matches=10000, episodes=1)
        self.assertTrue(agent.scores)
        self.assertTrue(all(math.isfinite(score)
                            for row in agent.scores.values() for score in row.values()))


if __name__ == '__main__':
    unittest.main()
