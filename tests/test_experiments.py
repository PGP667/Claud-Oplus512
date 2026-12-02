import csv
import json
import tempfile
import unittest
from unittest.mock import patch

from agents.reinforce import ReinforceAgent
from experiments import run_comparison
from training import train


class ExperimentTests(unittest.TestCase):
    def test_alternation_and_reward_use_actual_seat(self):
        agent = ReinforceAgent()
        players = []
        def fake_episode(agent,
                         matches,
                         opponent,
                         player,
                         rng,
                         reference):
            players.append(player)
            return player, []  # L'IA gagne, quelle que soit sa place.
        with patch('training.play_episode', side_effect=fake_episode), \
                patch.object(agent, 'learn') as learn:
            train(agent, episodes=5, alternate=True)
        self.assertEqual(players, [0, 1, 0, 1, 0])
        self.assertTrue(all(call.args[1] == 1 for call in learn.call_args_list))
        players.clear()
        with patch('training.play_episode', side_effect=fake_episode):
            train(agent, episodes=3, agent_player=1, alternate=True)
        self.assertEqual(players, [1, 0, 1])

    def test_alternation_reaches_seven_and_is_reproducible(self):
        agents = [ReinforceAgent(seed=4), ReinforceAgent(seed=4)]
        for agent in agents:
            train(agent, episodes=100, alternate=True)
        self.assertIn(7, agents[0].visits)
        self.assertEqual(agents[0].scores, agents[1].scores)

    def test_saved_results_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            params = dict(episodes=3, eval_episodes=5, runs=1, output_dir=directory)
            folder = run_comparison(**params)
            with (folder / 'measurements.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 16)
            for row in rows:
                self.assertEqual(float(row['win_rate']), int(row['wins']) / 5)
                if row['mode'] == 'alternate' and row['phase'] == 'after':
                    self.assertEqual(int(row['training_first']), 2)
                    self.assertEqual(int(row['training_second']), 1)
            metadata = json.loads((folder / 'metadata.json').read_text())
            self.assertEqual(metadata['status'], 'complete')
            self.assertTrue((folder / 'source/agents/reinforce.py').is_file())
            before = [r for r in rows if r['phase'] == 'before']
            for player in ('0', '1'):
                for adversary in ('random', 'optimal'):
                    pair = [r['win_rate'] for r in before if
                            (r['evaluation_player'], r['evaluation_opponent']) == (player, adversary)]
                    self.assertEqual(pair[0], pair[1])
            second = run_comparison(**params)
            self.assertNotEqual(folder, second)
            self.assertTrue((folder / 'measurements.csv').exists())


if __name__ == '__main__':
    unittest.main()
