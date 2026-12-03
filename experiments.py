"""Compare training roles reproducibly and save results with their parameters.

Example: ``python experiments.py --runs 10 --episodes 5000``.
Each run is written to a new subdirectory of ``results/``.
"""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
from uuid import uuid4

from agents.reinforce import ReinforceAgent
from move_tree import build_move_tree, make_nim_policy, write_svg
from training import evaluate, policy_quality, solve_nim, train, validate

ROOT = Path(__file__).resolve().parent


def write_csv(path,
              rows):
    """Write dictionaries with a shared schema to a UTF-8 CSV file.

    Args:
        path: Destination path for the CSV file.
        rows: Non-empty sequence of dictionaries to serialize.
    """
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))

        writer.writeheader()
        writer.writerows(rows)


def run_comparison(matches=8,
                   episodes=5000,
                   eval_episodes=1000,
                   learning_rate=0.1,
                   runs=10,
                   seed=0,
                   opponent="random",
                   output_dir=None,
                   progress_interval=100):
    """Train and evaluate fixed-role and alternating-role agents repeatedly.

    Each run is saved in a uniquely named directory with its configuration,
    source snapshot, per-policy measurements, and aggregated summary.

    Args:
        matches: Initial number of matches in each game.
        episodes: Training games per run and training mode.
        eval_episodes: Games used for each evaluation condition.
        learning_rate: Positive step size used by the REINFORCE agents.
        runs: Number of independently seeded repetitions.
        seed: Base seed; each repetition uses the next integer seed.
        opponent: Training opponent, either ``"random"`` or ``"optimal"``.
        output_dir: Parent directory for results; defaults to the project results folder.
        progress_interval: Number of training games per progress measurement.

    Returns:
        Path to the directory containing this comparison's outputs.

    Raises:
        ValueError: If the game, episode, opponent, agent, or run parameters are invalid.
    """
    validate(matches, episodes, opponent, 0)
    validate(matches, eval_episodes, opponent, 0)

    if type(runs) is not int or runs < 1:
        raise ValueError("Le nombre de répétitions doit être positif.")
    if type(progress_interval) is not int or progress_interval < 1:
        raise ValueError("L'intervalle de suivi doit être un entier positif.")

    ReinforceAgent(learning_rate, seed)  # Vérifier avant de créer les fichiers.
    created = datetime.now(timezone.utc)
    run_id = created.strftime('%Y%m%dT%H%M%S_%fZ') + '_' + uuid4().hex[:8]
    folder = Path(output_dir) if output_dir is not None else ROOT / 'results'
    folder = folder / run_id
    folder.mkdir(parents=True, exist_ok=False)

    config = dict(matches=matches, episodes=episodes, eval_episodes=eval_episodes,
                  learning_rate=learning_rate, runs=runs, seed=seed, opponent=opponent,
                  progress_interval=progress_interval)

    metadata = {
        'run_id': run_id, 'created_at_utc': created.isoformat(),
        'status': 'running', 'parameters': config,
        'algorithm': 'tabular REINFORCE, softmax, terminal reward, gamma=1, no baseline',
        'rewards': {'win': 1, 'loss': -1}, 'legal_removals': [1, 2],
        'training_modes': {'fixed': 'IA toujours première',
                           'alternate': 'IA première aux indices pairs, seconde aux impairs'},
        'evaluation': 'politique stochastique figée, RNG séparé, 2 rôles x 2 adversaires',
        'evaluation_seed_rule': 'training_seed + 1000000',
        'training_progress': {
            'file': 'progress.csv',
            'interval_episodes': progress_interval,
            'metrics': 'winrate sur la tranche et cumul depuis le début de l’entraînement',
        },
        'quality': 'moyenne uniforme de P(coup gagnant) sur les états gagnants 1..N',
        'dispersion': 'écart-type échantillonnal entre graines, pas intervalle de confiance',
        'python_version': platform.python_version(),
        'platform': platform.platform(),
        'trees': {'directory': 'trees', 'agent_player': 0, 'max_depth': 8, 'max_nodes': 255,
                  'opponent': opponent, 'phase': 'after'},
    }
    try:
        metadata['git_head'] = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        metadata['git_status'] = subprocess.check_output(
            ['git', 'status', '--short'], cwd=ROOT, text=True)
    except (OSError, subprocess.CalledProcessError):
        metadata['git_head'] = None

    # La révision Git ne suffit pas pour des fichiers modifiés/non suivis.
    # Une copie exacte du code exécuté accompagne les données du rapport.
    snapshot = folder / 'source'
    files = ['agents/reinforce.py', 'games/nim.py', 'games/rules.py',
             'training.py', 'experiments.py', 'move_tree.py']
    metadata['source_sha256'] = {}
    for name in files:
        data = (ROOT / name).read_bytes()
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        metadata['source_sha256'][name] = hashlib.sha256(data).hexdigest()

    meta_path = folder / 'metadata.json'
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + '\n')

    measurements, policies, progress = [], [], []
    reference = solve_nim(matches)

    for repetition in range(runs):
        training_seed = seed + repetition

        for mode in ('fixed', 'alternate'):
            agent = ReinforceAgent(learning_rate, training_seed)

            for phase in ('before', 'after'):
                elapsed = 0.0

                if phase == 'after':
                    start = perf_counter()
                    window = {'start': 1, 'wins': 0, 'cumulative_wins': 0}

                    def record_progress(completed, player, winner, _reward):
                        window['wins'] += winner == player
                        if completed % progress_interval and completed != episodes:
                            return

                        window_episodes = completed - window['start'] + 1
                        window['cumulative_wins'] += window['wins']
                        progress.append(dict(
                            run_id=run_id, seed=training_seed, mode=mode,
                            matches=matches, training_opponent=opponent,
                            training_episodes=episodes, episodes_completed=completed,
                            window_start=window['start'], window_end=completed,
                            window_episodes=window_episodes, window_wins=window['wins'],
                            window_win_rate=window['wins'] / window_episodes,
                            cumulative_wins=window['cumulative_wins'],
                            cumulative_win_rate=window['cumulative_wins'] / completed,
                            training_first=(completed if mode == 'fixed'
                                            else (completed + 1) // 2),
                            training_second=(0 if mode == 'fixed' else completed // 2),
                        ))
                        window['start'] = completed + 1
                        window['wins'] = 0
                        write_csv(folder / 'progress.csv', progress)

                    train(agent, matches, episodes, opponent, 0,
                          alternate=mode == 'alternate', on_result=record_progress)
                    elapsed = perf_counter() - start
                    policy = make_nim_policy(agent, 0, opponent, reference)
                    tree = build_move_tree(matches, policy=policy)
                    label = "Optimal" if opponent == "optimal" else "Aléatoire"
                    write_svg(folder / 'trees' / f'{mode}_seed_{training_seed}.svg',
                              tree, player_labels=("Agent", label))
                quality = policy_quality(agent, matches)

                for player in (0, 1):
                    for evaluation_opponent in ('random', 'optimal'):
                        evaluation_seed = training_seed + 1000000
                        rate = evaluate(agent, matches, eval_episodes,
                                        evaluation_opponent, player, evaluation_seed)
                        measurements.append(dict(
                            run_id=run_id, seed=training_seed, mode=mode, phase=phase,
                            matches=matches, learning_rate=learning_rate,
                            training_opponent=opponent,
                            training_episodes=episodes if phase == 'after' else 0,
                            training_first=(episodes if mode == 'fixed' else (episodes + 1) // 2)
                            if phase == 'after' else 0,
                            training_second=(episodes // 2 if mode == 'alternate' else 0)
                            if phase == 'after' else 0,
                            evaluation_player=player, evaluation_opponent=evaluation_opponent,
                            evaluation_seed=evaluation_seed, evaluation_episodes=eval_episodes,
                            wins=round(rate * eval_episodes), win_rate=rate,
                            policy_quality=quality, training_seconds=elapsed))

                if phase == 'after':
                    for n in range(1, matches + 1):
                        probabilities = agent.probabilities(n, [a for a in (1, 2) if a <= n])
                        for action, probability in probabilities.items():
                            policies.append(dict(
                                run_id=run_id, seed=training_seed, mode=mode,
                                state=n, action=action, probability=probability,
                                score=agent.scores.get(n, {}).get(action, 0.0),
                                visits=agent.visits.get(n, 0),
                                winning_state=bool(reference[n]),
                                winning_action=action in reference[n]))

            # Sauvegarde après chaque agent, même si un essai ultérieur est interrompu.
            write_csv(folder / 'measurements.csv', measurements)
            write_csv(folder / 'policies.csv', policies)

        print(f"Répétition {repetition + 1}/{runs} terminée (graine {training_seed}).", flush=True)

    summaries = []

    for mode in ('fixed', 'alternate'):
        for phase in ('before', 'after'):
            for player in (0, 1):
                for adversary in ('random', 'optimal'):
                    selected = [row for row in measurements
                                if (row['mode'], row['phase'], row['evaluation_player'],
                                    row['evaluation_opponent']) == (mode, phase, player, adversary)]
                    rates = [row['win_rate'] for row in selected]
                    summaries.append(dict(
                        mode=mode, phase=phase, evaluation_player=player,
                        evaluation_opponent=adversary, runs=runs,
                        mean_win_rate=mean(rates),
                        std_win_rate=stdev(rates) if runs > 1 else '',
                        mean_policy_quality=mean(row['policy_quality'] for row in selected)))

    write_csv(folder / 'summary.csv', summaries)
    metadata['status'] = 'complete'
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + '\n')

    print('\nMoyennes après entraînement (victoires ; rôles séparés) :')
    for row in summaries:
        if row['phase'] == 'after':
            print(f"  {row['mode']:9s} | IA joueur {row['evaluation_player']} | "
                  f"{row['evaluation_opponent']:7s} : {row['mean_win_rate']:.1%}")
    print(f'\nRésultats conservés dans : {folder}')
    return folder


def main():
    """Parse experiment options and run the requested comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matches', type=int, default=8)
    parser.add_argument('--episodes', type=int, default=5000)
    parser.add_argument('--eval-episodes', type=int, default=1000)
    parser.add_argument('--learning-rate', type=float, default=0.1)
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--opponent', choices=('random', 'optimal'), default='random')
    parser.add_argument('--progress-interval', type=int, default=100,
                        help='Nombre de parties entre deux mesures du winrate')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    try:
        run_comparison(**vars(args))
    except ValueError as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
