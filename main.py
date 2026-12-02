"""Run a reproducible Nim REINFORCE experiment from the command line."""

import argparse
from agents.reinforce import ReinforceAgent
from human_play import play_against_human
from training import evaluate, policy_quality, solve_nim, train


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
    parser = argparse.ArgumentParser(description="REINFORCE tabulaire pour Nim")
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

    args = parser.parse_args()

    if args.learn_human and not args.human:
        parser.error("--learn-human s'utilise avec --human.")
    if args.matches < 1 or args.eval_episodes < 1 or args.episodes < (0 if args.human else 1):
        parser.error("Allumettes et nombres de parties doivent être positifs. "
                     "Utilise --human --episodes 0 pour jouer avec un agent neuf.")

    try:
        agent = ReinforceAgent(args.learning_rate, args.seed)
    except ValueError as error:
        parser.error(str(error))

    if args.human:
        if args.episodes:
            print(f"Entraînement initial de l'IA sur {args.episodes} parties.")
            train(agent, args.matches, args.episodes, args.opponent,
                  args.agent_player, alternate=args.alternate)
        play_against_human(agent, args.matches, args.agent_player, args.learn_human)
        return

    def report(label):
        """Print evaluation results and policy quality under each setup."""
        print(f"\n{label} (politique stochastique, {args.eval_episodes} parties/adversaire/rôle)")
        for player in (0, 1):
            for opponent in ("random", "optimal"):
                rate = evaluate(agent, args.matches, args.eval_episodes, opponent,
                                player, args.seed + 100)
                print(f"  IA joueur {player}, contre {opponent:7s} : {rate:.1%}")

        print(f"  P(coup gagnant), moyenne sur les états gagnants : "
              f"{policy_quality(agent, args.matches):.1%}")

    print(f"Nim : {args.matches} allumettes, retraits 1 ou 2, dernière prise gagnante.")
    print(f"IA joueur {args.agent_player}, entraînement contre {args.opponent}.")
    print("Depuis une position perdante, aucune victoire n'est garantie.")
    print("Mode :", "alternance" if args.alternate else "rôle fixe")

    report("Avant entraînement")

    train(agent, args.matches, args.episodes, args.opponent, args.agent_player,
          alternate=args.alternate)
    report(f"Après {args.episodes} parties d'entraînement")

    reference = solve_nim(args.matches)
    print("\nPremiers états : probabilités, coups gagnants, visites d'entraînement")
    for n in range(1, min(args.matches, 15) + 1):
        probabilities = agent.probabilities(n, [a for a in (1, 2) if a <= n])
        formatted = ", ".join(f"retirer {a}: {p:.1%}" for a, p in probabilities.items())
        print(f"  n={n:2d} | {formatted} | {reference[n] or 'position perdante'}"
              f" | visites={agent.visits.get(n, 0)}")


if __name__ == "__main__":
    main()
