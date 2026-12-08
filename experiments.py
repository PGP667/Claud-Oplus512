"""Compare trois méthodes REINFORCE sur une place fixe au jeu de Nim."""

import argparse
import csv
from copy import deepcopy
import json
import platform
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from random import Random
from uuid import uuid4

from agents.reinforce import ReinforceAgent
from games.nim import Nim
from games.rules import NimRules
from move_tree import build_move_tree, make_nim_policy, write_svg
from training import solve_nim, train, validate
from training_manager import save_training


ROOT = Path(__file__).resolve().parent
METHODS = ("random", "optimal", "self-play")


def write_csv(path, rows):
    """Écrit une séquence de dictionnaires dans un CSV UTF-8."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def append_csv(path, rows):
    """Ajoute les résultats d'une graine au CSV de progression."""
    if not rows:
        return
    path = Path(path)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def train_self_play(agent, matches, episodes, agent_player, seed, removals=(1, 2), on_result=None):
    """Entraîne une place face à une copie de la politique courante."""
    rng = Random(seed)
    wins = 0
    for index in range(episodes):
        opponent = deepcopy(agent)
        game = Nim(matches, removals)
        episode = []
        while not game.is_over:
            _, state, _, actions = game.get_state()
            if game.current_player == agent_player:
                decision = agent.choose(state, actions, rng)
                episode.append(decision)
                action = decision.action
            else:
                action = opponent.choose(state, actions, rng).action
            game.play(action)

        reward = 1.0 if game.winner == agent_player else -1.0
        agent.learn(episode, reward)
        wins += reward > 0
        if on_result is not None:
            on_result(index + 1, agent_player, game.winner, reward)
    return wins / episodes


def run_comparison(matches=8, episodes=5000, learning_rate=0.1, runs=10,
                   seed=0, training_players=(0, 1), name="Nim",
                   output_dir=None, methods=METHODS, max_removal=2):
    """Train three methods in selected seats and save only learning data."""
    if not training_players or any(player not in (0, 1) for player in training_players):
        raise ValueError("Il faut selectionner J1, J2 ou les deux.")
    if not methods or any(method not in METHODS for method in methods):
        raise ValueError("Methode attendue : random, optimal ou self-play.")
    for training_player in training_players:
        validate(matches, episodes, "random", training_player)
    if type(runs) is not int or runs < 1:
        raise ValueError("Le nombre de repetitions doit etre positif.")
    ReinforceAgent(learning_rate, seed)
    if type(max_removal) is not int or max_removal < 1:
        raise ValueError("Le retrait maximal doit être un entier positif.")
    removals = tuple(range(1, max_removal + 1))

    created = datetime.now(timezone.utc)
    run_id = created.strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid4().hex[:8]
    parent = Path(output_dir) if output_dir is not None else ROOT / "results"
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip(".-_")
    folder = parent / (f"{safe_name}_{run_id}" if safe_name else run_id)
    folder.mkdir(parents=True, exist_ok=False)
    config = dict(name=name, matches=matches, episodes=episodes,
                  learning_rate=learning_rate, runs=runs, seed=seed,
                  methods=list(methods), training_players=list(training_players),
                  progress_resolution="one row per training episode", max_removal=max_removal)
    metadata = {
        "run_id": run_id,
        "created_at_utc": created.isoformat(),
        "status": "running",
        "parameters": config,
        "algorithm": "tabular REINFORCE, softmax, terminal reward, gamma=1, no baseline",
        "rewards": {"win": 1, "loss": -1},
        "legal_removals": list(removals),
        "training_methods": {
            "random": "agent trained against a random opponent",
            "optimal": "agent trained against the perfect Nim strategy",
            "self-play": "agent trained against a frozen copy at each game start",
        },
        "training_players": list(training_players),
        "dataset_files": ["progress.csv", "policies.csv"],
        "agent_checkpoint_pattern": "agents/seed_<seed>.json",
        "agent_tree_pattern": "agents/seed_<seed>_tree.svg",
        "training_progress": {
            "file": "progress.csv",
            "resolution": "one row per training episode",
            "metrics": "episode result and cumulative win rate for the trained seat",
        },
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    try:
        metadata["git_head"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        metadata["git_status"] = subprocess.check_output(
            ["git", "status", "--short"], cwd=ROOT, text=True)
    except (OSError, subprocess.CalledProcessError):
        metadata["git_head"] = None

    metadata_path = folder / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    reference = solve_nim(matches, removals)
    policies_by_model = {}
    checkpoints_by_model = {}
    datasets = {}
    for player in training_players:
        for method in methods:
            model = (method, player)
            dataset = folder / "datasets" / f"J{player + 1}_{method}"
            agents_dir = dataset / "agents"
            agents_dir.mkdir(parents=True, exist_ok=True)
            datasets[model] = dataset
            policies_by_model[model] = []
            checkpoints_by_model[model] = []

    for repetition in range(runs):
        training_seed = seed + repetition
        for training_player in training_players:
            for method in methods:
                model = (method, training_player)
                dataset = datasets[model]
                agent = ReinforceAgent(learning_rate, training_seed)
                progress_rows = []
                cumulative_wins = 0

                def record_progress(completed, player, winner, _reward):
                    nonlocal cumulative_wins
                    won = int(winner == player)
                    cumulative_wins += won
                    progress_rows.append(dict(
                        run_id=run_id, seed=training_seed, method=method,
                        matches=matches, training_episodes=episodes,
                        episodes_completed=completed,
                        window_start=completed, window_end=completed,
                        window_episodes=1, window_wins=won,
                        window_win_rate=won,
                        cumulative_wins=cumulative_wins,
                        cumulative_win_rate=cumulative_wins / completed,
                        training_player=training_player))

                if method == "self-play":
                    train_self_play(agent, matches, episodes, training_player,
                                    training_seed + 500000, removals, record_progress)
                else:
                    train(agent, matches, episodes, method, training_player,
                          removals=removals,
                          on_result=record_progress)

                append_csv(dataset / "progress.csv", progress_rows)

                for state in range(1, matches + 1):
                    actions = [action for action in removals if action <= state]
                    for action, probability in agent.probabilities(state, actions).items():
                        policies_by_model[model].append(dict(
                            run_id=run_id, seed=training_seed, method=method,
                            training_player=training_player, state=state,
                            action=action, probability=probability,
                            score=agent.scores.get(state, {}).get(action, 0.0),
                            visits=agent.visits.get(state, 0),
                            winning_state=bool(reference[state]),
                            winning_action=action in reference[state]))
                write_csv(dataset / "policies.csv", policies_by_model[model])

                agent_file = dataset / "agents" / f"seed_{training_seed}.json"
                save_training(agent, agent_file, NimRules(matches, removals),
                              games_played=episodes)
                # L'arbre montre la politique apprise à la place entraînée.
                # Les réponses de l'autre joueur restent des possibilités sans probabilité.
                policy = make_nim_policy(agent, training_player, "human")
                tree = build_move_tree(matches, removals=removals, policy=policy, max_depth=8,
                                       max_nodes=255)
                labels = ("IA", "Adversaire") if training_player == 0 else ("Adversaire", "IA")
                write_svg(agents_dir / f"seed_{training_seed}_tree.svg", tree,
                          player_labels=labels)
                checkpoints_by_model[model].append(f"agents/{agent_file.name}")
                print(f"J{training_player + 1} / {method} / graine {training_seed} termine.",
                      flush=True)

    for model, dataset in datasets.items():
        method, player = model
        (dataset / "metadata.json").write_text(json.dumps({
            "name": name,
            "method": method,
            "training_player": f"J{player + 1}",
            "agent_checkpoints": checkpoints_by_model[model],
            "agent_trees": [path.replace(".json", "_tree.svg")
                            for path in checkpoints_by_model[model]],
            "parameters": config,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    metadata["status"] = "complete"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    print(f"\nDatasets et sauvegardes conserves dans : {folder}")
    return folder

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=int, default=8)
    parser.add_argument("--max-removal", type=int, default=2)
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", "--session-name", dest="name", default="Nim",
                        help="Nom de l’expérience")
    parser.add_argument("--training-player", choices=("J1", "J2", "BOTH"),
                        default="BOTH", help="Place(s) à entraîner")
    parser.add_argument("--method", choices=("random", "perfect", "self"), default=None,
                        help="Méthode seule à entraîner")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        training_players = {"J1": (0,), "J2": (1,), "BOTH": (0, 1)}[
            args.training_player]
        run_comparison(matches=args.matches, episodes=args.episodes,
                       learning_rate=args.learning_rate, runs=args.runs,
                       seed=args.seed, name=args.name,
                       training_players=training_players,
                       max_removal=args.max_removal,
                       output_dir=args.output_dir,
                       methods={None: METHODS, "random": ("random",),
                                "perfect": ("optimal",), "self": ("self-play",)}[args.method])
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
