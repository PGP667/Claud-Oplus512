"""Sessions et évaluations pour les jeux à deux joueurs du projet."""

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from random import Random
from uuid import uuid4

from agents.reinforce import ReinforceAgent
from games.rules import ChompRules, Game, NimRules, TicTacToeRules
from move_tree import build_game_tree, winning_moves, write_live_view, write_tree_comparison


class RandomPlayer:
    name = "Aléatoire"

    def probabilities(self, state, actions):
        return {action: 1 / len(actions) for action in actions}


class OptimalNimPlayer:
    name = "Optimal"

    def __init__(self, reference):
        self.reference = reference

    def probabilities(self, state, actions):
        best = self.reference[state] or actions
        return {action: 1 / len(best) if action in best else 0.0 for action in actions}


class HumanPlayer:
    name = "Humain"

    def probabilities(self, state, actions):
        return None

    def choose(self, game, state, actions):
        print(game.describe(state))
        choices = ", ".join(map(game.format_action, actions))
        while True:
            try:
                action = game.parse_action(input(f"Coup ({choices}) : "))
            except ValueError:
                print("Saisie invalide.")
                continue
            if action in actions:
                return action
            print("Coup interdit.")


def player_name(player, names):
    return names[player] if isinstance(player, ReinforceAgent) else player.name


def play_game(game: Game, players: tuple, rng: Random, *, learn=False,
              observe=None, record_moves=False):
    """Joue une partie complète. Chaque agent apprend de ses propres coups."""
    state = game.initial_state()
    player = 0
    histories = [[], []]
    moves = []
    turns = 0
    while (outcome := game.outcome(state, player)) is None:
        controller = players[player]
        actions = game.legal_actions(state)
        if observe is not None:
            observe(state, player, turns, moves)
        if isinstance(controller, ReinforceAgent):
            decision = controller.choose(state, actions, rng)
            action = decision.action
            if learn:
                histories[player].append(decision)
            probabilities = zip(decision.actions, decision.probabilities)
        elif isinstance(controller, HumanPlayer):
            action = controller.choose(game, state, actions)
            probabilities = None
        else:
            distribution = controller.probabilities(state, actions)
            action = rng.choices(actions, weights=[distribution[a] for a in actions])[0]
            probabilities = distribution.items()
        if record_moves:
            moves.append(dict(player=player, state=state, action=action,
                              probabilities=list(probabilities) if probabilities is not None else None))
        state = game.apply(state, action, player)
        player = 1 - player
        turns += 1
    if learn:
        for index, controller in enumerate(players):
            if isinstance(controller, ReinforceAgent):
                controller.learn(histories[index], outcome.reward(index))
    return outcome, state, turns, moves


def evaluate_against_random(game, agent, games, seed):
    """Évalue une politique figée des deux côtés face au même adversaire fixe."""
    random_player = RandomPlayer()
    for seat in (0, 1):
        players = (agent, random_player) if seat == 0 else (random_player, agent)
        rng = Random(seed + seat)
        counts = Counter()
        for _ in range(games):
            outcome, *_ = play_game(game, players, rng)
            counts[outcome.reward(seat)] += 1
        yield dict(seat=seat, games=games, wins=counts[1],
                   draws=counts[0], losses=counts[-1], win_rate=counts[1] / games)


def game_from_args(args):
    if args.game == "nim":
        if args.rows is not None or args.columns is not None:
            raise ValueError("--rows et --columns sont réservés à Chomp.")
        removals = (1, 2) if args.removals is None else tuple(args.removals)
        return NimRules(8 if args.matches is None else args.matches, removals)
    if args.matches is not None or args.removals is not None:
        raise ValueError("--matches et --removals sont réservés à Nim.")
    if args.game == "chomp":
        return ChompRules(2 if args.rows is None else args.rows,
                          3 if args.columns is None else args.columns)
    if args.rows is not None or args.columns is not None:
        raise ValueError("Le morpion utilise une grille de 3 × 3.")
    return TicTacToeRules()


def run(args, game):
    agent = ReinforceAgent(args.learning_rate, args.seed)
    reference = winning_moves(game.matches, game.removals) if isinstance(game, NimRules) else None
    if args.mode == "self-play":
        opponent = ReinforceAgent(args.learning_rate, args.seed + 1)
    elif args.mode == "human":
        opponent = HumanPlayer()
    elif args.mode == "optimal":
        if reference is None:
            raise ValueError("Le mode optimal est disponible pour Nim.")
        opponent = OptimalNimPlayer(reference)
    else:
        opponent = RandomPlayer()

    output = args.output_dir / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                                + "_" + uuid4().hex)
    output.mkdir(parents=True, exist_ok=False)
    print(f"Dossier de session : {output}")
    names = {agent: "Agent A", opponent: "Agent B"}
    rng = Random(args.seed)
    ordered_players = (agent, opponent) if args.agent_player == 0 else (opponent, agent)
    winning = (lambda state: bool(reference[state])) if reference is not None else None

    def make_tree(state, player, players):
        def policy(seat, position, actions):
            return players[seat].probabilities(position, actions)
        return build_game_tree(
            game, state, current_player=player, policy=policy, winning=winning,
            max_depth=args.tree_depth, max_nodes=args.tree_nodes,
        )

    def labels(players):
        return tuple(player_name(player, names) for player in players)

    page = output / "arbre-en-direct.html"
    last_view = None

    def update_view(state, player, players, title, detail, refresh=True):
        nonlocal last_view
        last_view = (make_tree(state, player, players), title, detail, labels(players))
        tree, title, detail, player_labels = last_view
        write_live_view(page, tree, title=title, detail=detail,
                        player_labels=player_labels, refresh=refresh)

    archive = output / "arbre.html"

    with (output / "session.jsonl").open("x", encoding="utf-8", buffering=1) as journal:
        def record(event, **details):
            journal.write(json.dumps(dict(event=event, **details), ensure_ascii=False) + "\n")

        config = {key: value for key, value in vars(args).items() if key != "output_dir"}
        record("session_start", schema_version=1, config=config, rules=vars(game),
               game=game.name, session_id=output.name, rewards={"win": 1, "loss": -1, "draw": 0},
               evaluation_seed=args.seed + 100 if args.eval_games else None,
               tree_file=archive.name)
        status = "failed"
        totals = Counter()
        initial_tree = make_tree(game.initial_state(), 0, ordered_players)
        try:
            if args.pretrain:
                baseline = RandomPlayer()
                for index in range(args.pretrain):
                    pair = (agent, baseline) if index % 2 == 0 else (baseline, agent)
                    result, _, turns, _ = play_game(game, pair, rng, learn=True)
                    record("game", phase="pretraining", number=index + 1, turns=turns,
                           players=labels(pair), winner=result.winner, rewards=rewards(result))
            if args.eval_games:
                agents = (agent, opponent) if args.mode == "self-play" else (agent,)
                for controller in agents:
                    for values in evaluate_against_random(game, controller, args.eval_games, args.seed + 100):
                        record("evaluation", phase="before", agent=names[controller], **values)
            if args.mode == "human" or args.watch:
                print(f"Arbre en direct : {page}")
            for index in range(args.rounds):
                players = ordered_players if not (args.alternate and index % 2) else ordered_players[::-1]
                display = args.mode == "human" or (args.watch and index + 1 == args.rounds)
                learn = args.mode != "human" or args.learn_human

                def observe(state, player, turn, history):
                    name = player_name(players[player], names)
                    title = f"{game.name.capitalize()} · Partie {index + 1}, coup {turn + 1}"
                    detail = f"{name} au trait.\n{game.describe(state)}"
                    if history and history[-1]["probabilities"]:
                        recent = history[-1]
                        distribution = ", ".join(
                            f"{game.format_action(action)} à {chance:.1%}"
                            for action, chance in recent["probabilities"]
                        )
                        detail += f"\nDernier coup : {game.format_action(recent['action'])} ({distribution})."
                    update_view(state, player, players, title, detail)
                    if args.watch and not isinstance(players[player], HumanPlayer):
                        print(game.describe(state))
                        input(f"{name} au trait. Entrée pour jouer. ")

                outcome, state, turns, moves = play_game(
                    game, players, rng, learn=learn, record_moves=display,
                    observe=observe if display else None,
                )
                winner = "Nul" if outcome.winner is None else labels(players)[outcome.winner]
                totals[winner] += 1
                record("game", phase="session", number=index + 1, turns=turns,
                       players=labels(players), winner=outcome.winner, rewards=rewards(outcome),
                       learning=learn, moves=moves if display else None)
                if display:
                    update_view(state, turns % 2, players, "Partie terminée",
                                f"Résultat : {winner}.\n{game.describe(state)}")
                    print(f"Résultat : {winner}.")
            if args.eval_games:
                for controller in agents:
                    for values in evaluate_against_random(game, controller, args.eval_games, args.seed + 100):
                        record("evaluation", phase="after", agent=names[controller], **values)
            status = "complete"
            print("Résultats :", dict(totals))
        except (KeyboardInterrupt, EOFError):
            status = "interrupted"
            print("\nSession interrompue.")
        finally:
            try:
                if last_view:
                    tree, title, detail, player_labels = last_view
                    write_live_view(page, tree, title=title, detail=detail,
                                    player_labels=player_labels, refresh=False)
                final_tree = make_tree(game.initial_state(), 0, ordered_players)
                write_tree_comparison(archive, initial_tree, final_tree,
                                      player_labels=labels(ordered_players))
                print(f"Arbre de la session : {archive}")
            finally:
                record("session_end", status=status, results=dict(totals))
    return output


def rewards(outcome):
    return [outcome.reward(player) for player in (0, 1)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, prog="main.py play")
    parser.add_argument("--game", choices=("nim", "chomp", "morpion"), default="nim")
    parser.add_argument("--mode", choices=("human", "self-play", "random", "optimal"), default="self-play")
    parser.add_argument("--matches", type=int)
    parser.add_argument("--removals", type=int, nargs="+")
    parser.add_argument("--rows", type=int)
    parser.add_argument("--columns", type=int)
    parser.add_argument("--rounds", type=int, help="1 en mode humain, 1 000 sinon par défaut")
    parser.add_argument("--agent-player", type=int, choices=(0, 1), default=0)
    parser.add_argument("--alternate", action="store_true")
    parser.add_argument("--learn-human", action="store_true")
    parser.add_argument("--pretrain", type=int, default=0, help="Parties préalables contre le hasard en mode humain")
    parser.add_argument("--eval-games", type=int, default=0, help="Parties d’évaluation par rôle et par agent")
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--watch", action="store_true", help="Met en pause les coups automatiques de la dernière partie (toutes en mode humain)")
    parser.add_argument("--tree-depth", type=int, default=4,
                        help="Nombre de coups affichés en profondeur (4 par défaut)")
    parser.add_argument("--tree-nodes", type=int, default=255)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "results" / "sessions")
    args = parser.parse_args(argv)
    if args.rounds is None:
        args.rounds = 1 if args.mode == "human" else 1000
    if min(args.rounds, args.tree_nodes) < 1 or min(args.pretrain, args.eval_games, args.tree_depth) < 0:
        parser.error("Nombre de parties ou limites d’arbre invalides.")
    if args.mode != "human" and (args.learn_human or args.pretrain):
        parser.error("--learn-human et --pretrain sont réservés au mode humain.")
    try:
        game = game_from_args(args)
        run(args, game)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
