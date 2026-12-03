"""Run a reproducible Nim REINFORCE experiment from the command line."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from agents.reinforce import ReinforceAgent
from human_play import play_against_human
from move_tree import LiveTree, build_move_tree, make_nim_policy, write_svg
from training import evaluate, play_episode, policy_quality, solve_nim, train


def main():
    """Parse command-line options and run Nim training or interactive play.

    Command-line options:
        --matches: Starting number of matches in each Nim game.
        --episodes: Number of training games. Set to zero with ``--human`` to
            start a new agent without automatic training.
        --eval-episodes: Number of games per opponent and player position in
            each evaluation report.
        --learning-rate: Positive step size used for policy updates.
        --seed: Random seed used to initialize the agent and evaluations.
        --opponent: Training opponent, either ``random`` or ``optimal``.
        --agent-player: Agent's player position: 0 to start, or 1 to play second.
        --alternate: Alternate the agent's starting position across training
            games.
        --human: Start interactive games against a human after optional training.
        --learn-human: Update the agent after each human game; requires
            ``--human``.
    """
    if sys.argv[1:2] == ["play"]:
        from play_session import main as play
        play(sys.argv[2:])
        return

    parser = argparse.ArgumentParser(description="REINFORCE tabulaire pour Nim",
                                     epilog="Mode multi-jeux : python main.py play --help")
    parser.add_argument("--matches", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--eval-episodes", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--opponent", choices=("random", "optimal"), default="random")
    parser.add_argument("--agent-player", type=int, choices=(0, 1), default=0,
                        help="0 : l'IA commence ; 1 : l'adversaire commence")
    parser.add_argument("--alternate", action="store_true",
                        help="Alterner le rôle de l'IA pendant l'entraînement")
    parser.add_argument("--human", action="store_true",
                        help="Jouer contre l'IA après l'entraînement automatique")
    parser.add_argument("--learn-human", action="store_true",
                        help="Mettre à jour l'IA après chaque partie humaine")
    parser.add_argument("--log-dir", type=Path,
                        default=Path(__file__).resolve().parent / "results" / "sessions",
                        help="Dossier parent des sessions (journal et arbres)")
    parser.add_argument("--tree-depth", type=int, default=8,
                        help="Nombre de coups affichés en profondeur dans l'arbre")
    parser.add_argument("--watch", action="store_true",
                        help="Mettre en pause les coups automatiques pour lire l'arbre")
    args = parser.parse_args()

    if args.learn_human and not args.human:
        parser.error("--learn-human s'utilise avec --human.")
    if args.tree_depth < 0:
        parser.error("--tree-depth doit être positif ou nul.")
    if args.matches < 1 or args.eval_episodes < 1 or args.episodes < (0 if args.human else 1):
        parser.error("Allumettes et nombres de parties doivent être positifs. "
                     "Utilise --human --episodes 0 pour jouer avec un agent neuf.")

    try:
        agent = ReinforceAgent(args.learning_rate, args.seed)
    except ValueError as error:
        parser.error(str(error))

    started_at = datetime.now(timezone.utc)
    session_id = f"{started_at:%Y%m%dT%H%M%SZ}_{uuid4().hex}"
    folder = args.log_dir / session_id
    folder.mkdir(parents=True, exist_ok=False)
    log_path = folder / "session.jsonl"
    print(f"Journal de session : {log_path}")
    opponent = "human" if args.human else args.opponent
    reference = solve_nim(args.matches)
    policy = make_nim_policy(agent, args.agent_player, opponent, reference)
    opponent_label = {"human": "Humain", "random": "Aléatoire", "optimal": "Optimal"}[opponent]
    labels = [opponent_label, opponent_label]
    labels[args.agent_player] = "Agent"
    view = LiveTree(folder / "arbre-en-direct.html", policy, labels, args.tree_depth)

    def save_tree(name):
        tree = build_move_tree(args.matches, policy=policy, max_depth=args.tree_depth)
        write_svg(folder / name, tree, player_labels=labels)

    # Une ligne par événement, écrite immédiatement pour garder les parties terminées.
    with log_path.open("x", encoding="utf-8", buffering=1) as stream:
        def record(event, **data):
            entry = dict(event=event, session_id=session_id, **data)
            print(json.dumps(entry, ensure_ascii=False), file=stream)

        config = {name: value for name, value in vars(args).items() if name != "log_dir"}
        record("session_start", schema_version=1, started_at=started_at.isoformat(),
               mode="human" if args.human else "computer", config=config,
               algorithm="tabular REINFORCE", legal_removals=[1, 2],
               evaluation_seed=None if args.human else args.seed + 100,
               tree_files={"initial": "arbre-initial.svg", "final": "arbre-final.svg",
                           "live": view.path.name if args.human or args.watch else None})
        status = "failed"
        try:
            save_tree("arbre-initial.svg")
            status = run_session(args, agent, record, view, reference)
        except (KeyboardInterrupt, EOFError):
            status = "interrupted"
            print("\nSession terminée.")
        finally:
            try:
                view.close()
                save_tree("arbre-final.svg")
            finally:
                record("session_end", status=status,
                       ended_at=datetime.now(timezone.utc).isoformat())


def run_session(args, agent, record, view, reference):
    def game_logger(phase, opponent):
        def log_game(number, player, winner, reward):
            record("game", phase=phase, opponent=opponent, game=number,
                   agent_player=player, winner=winner, agent_won=winner == player,
                   reward=reward)
        return log_game

    def train_agent():
        rate = train(agent, args.matches, args.episodes, args.opponent,
                     args.agent_player, alternate=args.alternate,
                     on_result=game_logger("training", args.opponent))
        record("training_summary", opponent=args.opponent, games=args.episodes,
               win_rate=rate)

    if args.human:
        if args.episodes:
            print(f"Entraînement initial de l'IA sur {args.episodes} parties.")
            train_agent()
        print(f"Arbre en direct (à ouvrir dans le navigateur) : {view.path}")
        return play_against_human(agent, args.matches, args.agent_player,
                                  args.learn_human, record=record, live_tree=view,
                                  pause_agent=args.watch)

    def report(label, phase):
        """Print evaluation results and policy quality under each setup."""
        print(f"\n{label} (politique stochastique, {args.eval_episodes} parties/adversaire/rôle)")
        for player in (0, 1):
            for opponent in ("random", "optimal"):
                rate = evaluate(agent, args.matches, args.eval_episodes, opponent,
                                player, args.seed + 100,
                                on_result=game_logger(phase, opponent))
                record("evaluation_summary", phase=phase, opponent=opponent,
                       agent_player=player, games=args.eval_episodes, win_rate=rate)
                print(f"  IA joueur {player}, contre {opponent:7s} : {rate:.1%}")
        quality = policy_quality(agent, args.matches)
        record("policy_quality", phase=phase, probability=quality)
        print(f"  P(coup gagnant), moyenne sur les états gagnants : {quality:.1%}")

    print(f"Nim : {args.matches} allumettes, retraits 1 ou 2, dernière prise gagnante.")
    print(f"IA joueur {args.agent_player}, entraînement contre {args.opponent}.")
    print("Depuis une position perdante, aucune victoire n'est garantie.")
    print("Mode :", "alternance" if args.alternate else "rôle fixe")
    report("Avant entraînement", "evaluation_before")
    train_agent()
    report(f"Après {args.episodes} parties d'entraînement", "evaluation_after")
    print("\nPremiers états : probabilités, coups gagnants, visites d'entraînement")
    for n in range(1, min(args.matches, 15) + 1):
        probabilities = agent.probabilities(n, [a for a in (1, 2) if a <= n])
        formatted = ", ".join(f"retirer {a}: {p:.1%}" for a, p in probabilities.items())
        print(f"  n={n:2d} | {formatted} | {reference[n] or 'position perdante'}"
              f" | visites={agent.visits.get(n, 0)}")
    if args.watch:
        print(f"Arbre en direct (à ouvrir dans le navigateur) : {view.path}")
        watch_game(args, agent, record, view, reference)
    return "complete"


def watch_game(args, agent, record, view, reference):
    """Observe une partie avec la politique entraînée, sans la modifier."""
    from random import Random

    def pause(player, remaining):
        turn = "À l’agent de jouer." if player == args.agent_player else "À l’adversaire de jouer."
        view.update(remaining, player, "Partie de démonstration", turn)
        input(f"{remaining} allumette(s). {turn} Entrée pour jouer le coup. ")

    def show_move(player, remaining, action):
        print(f"Le joueur {player + 1} retire {action}.")

    winner, _ = play_episode(agent, args.matches, args.opponent, args.agent_player,
                             Random(args.seed + 101), reference,
                             before_turn=pause, on_move=show_move)
    outcome = f"Le joueur {winner + 1} a gagné."
    view.update(0, 1 - winner, "Partie de démonstration terminée", outcome)
    print(outcome)
    record("game", phase="watch", opponent=args.opponent, game=1,
           seed=args.seed + 101, agent_player=args.agent_player, winner=winner,
           agent_won=winner == args.agent_player, reward=None)


if __name__ == "__main__":
    main()
