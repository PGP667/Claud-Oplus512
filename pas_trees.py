"""Génère les arbres complets des IA de l'expérience des pas."""

import json
from copy import deepcopy
from pathlib import Path

from agents.reinforce import ReinforceAgent
from experiments import train_self_play
from move_tree import build_move_tree, make_nim_policy, render_svg, winning_moves
from training import train


DESTINATION = Path(__file__).resolve().parent / "results" / "pas_trees"
METHODS = ("random", "optimal", "self-play")
RATES = (0.1, 0.01, 1.0)
MATCHES = (8, 16)
SEED = 900


class PlateauReached(Exception):
    pass


def probabilities(agent, matches):
    return tuple(value for n in range(1, matches + 1)
                 for value in agent.probabilities(n, (1,) if n == 1 else (1, 2)).values())


def snapshots(matches, rate, method, seat):
    agent = ReinforceAgent(rate, SEED)
    saved = {}
    previous = None
    stable_intervals = 0
    plateau = None

    def observe(completed, _player, _winner, _reward):
        nonlocal previous, stable_intervals, plateau
        if completed == 100:
            saved[completed] = deepcopy(agent)
        if completed % 1000:
            return
        current = probabilities(agent, matches)
        if previous is not None:
            drift = sum(abs(a - b) for a, b in zip(current, previous)) / len(current)
            stable_intervals = stable_intervals + 1 if drift < 0.005 else 0
        previous = current
        if stable_intervals == 3:
            plateau = completed
            saved[completed] = deepcopy(agent)
            raise PlateauReached

    try:
        if method == "self-play":
            train_self_play(agent, matches, 15000, seat, SEED + 500000,
                            (1, 2), observe)
        else:
            train(agent, matches, 15000, method, seat, on_result=observe)
    except PlateauReached:
        pass
    if plateau is None:
        saved[15000] = deepcopy(agent)
    return saved, plateau


def generate():
    DESTINATION.mkdir(parents=True, exist_ok=True)
    manifest = []
    for matches in MATCHES:
        reference = winning_moves(matches)
        for rate in RATES:
            for method in METHODS:
                for seat in (0, 1):
                    saved, plateau = snapshots(matches, rate, method, seat)
                    stages = []
                    for completed, agent in saved.items():
                        if method == "self-play":
                            policy = lambda player, state, actions, a=agent: a.probabilities(state, actions)
                            opponent = "Copie IA"
                        else:
                            policy = make_nim_policy(agent, seat, method, reference)
                            opponent = {"random": "Hasard", "optimal": "Optimal"}[method]
                        labels = ("IA", opponent) if seat == 0 else (opponent, "IA")
                        arbre = build_move_tree(matches, policy=policy,
                                                max_depth=matches,
                                                max_nodes=100000)
                        assert not arbre.truncated
                        svg = render_svg(arbre, player_labels=labels)
                        name = (f"n{matches}_a{str(rate).replace('.', 'p')}_"
                                f"{method}_j{seat + 1}_p{completed}.svg")
                        (DESTINATION / name).write_text(svg, encoding="utf-8")
                        stages.append({"parties": completed, "file": name})
                    manifest.append({"allumettes": matches, "pas": rate, "methode": method,
                                     "joueur": seat + 1, "palier": plateau, "etapes": stages})
                    print(matches, rate, method, seat + 1, plateau, flush=True)
    (DESTINATION / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    generate()
