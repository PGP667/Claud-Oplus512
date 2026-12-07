"""Sessions et évaluations pour les jeux à deux joueurs du projet."""

import argparse
import csv
from copy import deepcopy
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from random import Random
from uuid import uuid4
import re

from agents.reinforce import ReinforceAgent
from games.rules import ChompRules, Game, NimRules, TicTacToeRules
from move_tree import build_game_tree, winning_moves, write_live_view, write_tree_comparison
from training_manager import (latest_session_training, load_training,
                              resolve_training_path, save_training)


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
              learning_players=None, observe=None, record_moves=False):
    """Joue une partie ; ``learning_players`` choisit les places qui apprennent."""
    state = game.initial_state()
    player = 0
    histories = [[], []]
    learning_players = set((0, 1) if learning_players is None else learning_players)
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
            if learn and player in learning_players:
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
            if index in learning_players and isinstance(controller, ReinforceAgent):
                controller.learn(histories[index], outcome.reward(index))
    return outcome, state, turns, moves


def evaluate_against_random(game, agent, games, seed, agent_player=0):
    """Évalue une politique figée depuis une seule place contre le hasard."""
    random_player = RandomPlayer()
    players = (agent, random_player) if agent_player == 0 else (random_player, agent)
    rng = Random(seed + agent_player)
    counts = Counter()
    for _ in range(games):
        outcome, *_ = play_game(game, players, rng)
        counts[outcome.reward(agent_player)] += 1
    yield dict(seat=agent_player, games=games, wins=counts[1],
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
    if args.mode == "duel" and (not args.load_agent or not args.opponent_agent):
        raise ValueError("Le mode duel exige --load-agent et --opponent-agent.")
    default_checkpoint = resolve_training_path(f"{game.name}-latest")
    latest_session = latest_session_training(args.output_dir, game)
    checkpoint = (resolve_training_path(args.load_agent) if args.load_agent else
                  None if args.fresh_agent else latest_session or default_checkpoint)
    if checkpoint is not None and checkpoint.exists():
        agent = load_training(checkpoint, game, seed=args.seed,
                              learning_rate=args.learning_rate)
        print(f"Entraînement chargé : {checkpoint} ({agent.games_played} parties cumulées).")
    elif checkpoint is not None and args.load_agent is not None:
        raise ValueError(f"Entraînement introuvable : {checkpoint}")
    else:
        agent = ReinforceAgent(args.learning_rate, args.seed)
        agent.games_played = 0
        if not args.fresh_agent:
            print(f"Nouvelle politique ; elle sera conservée dans {default_checkpoint}.")
    reference = winning_moves(game.matches, game.removals) if isinstance(game, NimRules) else None
    if args.mode == "self-play":
        # Une seule place apprend ; elle affronte une copie figée du début de partie.
        opponent = deepcopy(agent)
    elif args.mode == "human":
        opponent = HumanPlayer()
    elif args.mode == "optimal":
        if reference is None:
            raise ValueError("Le mode optimal est disponible pour Nim.")
        opponent = OptimalNimPlayer(reference)
    elif args.mode == "duel":
        opponent_checkpoint = resolve_training_path(args.opponent_agent)
        opponent = load_training(opponent_checkpoint, game, seed=args.seed + 1)
        print(f"Deuxième entraînement chargé : {opponent_checkpoint} "
              f"({opponent.games_played} parties cumulées).")
    else:
        opponent = RandomPlayer()

    session_id = (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                  + "_" + uuid4().hex)
    session_name = getattr(args, "session_name", None)
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", session_name.strip()).strip(".-_") if session_name else ""
    output = args.output_dir / (f"{safe_name}_{session_id}" if safe_name else session_id)
    output.mkdir(parents=True, exist_ok=False)
    print(f"Dossier de session : {output}")
    if args.mode == "duel":
        names = {agent: f"IA A ({checkpoint.stem})",
                 opponent: f"IA B ({opponent_checkpoint.stem})"}
    else:
        names = {agent: "IA entraînée", opponent: "Copie figée" if args.mode == "self-play" else
                 "Agent B"}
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
    matches_file = None
    matches_writer = None
    if args.mode == "duel":
        matches_file = (output / "matches.csv").open(
            "x", encoding="utf-8-sig", newline="")
        matches_writer = csv.DictWriter(matches_file, fieldnames=(
            "match", "first_player", "winner", "winner_name", "turns", "draw", "moves"))
        matches_writer.writeheader()

    with (output / "session.jsonl").open("x", encoding="utf-8", buffering=1) as journal:
        def record(event, **details):
            journal.write(json.dumps(dict(event=event, **details), ensure_ascii=False) + "\n")

        config = {key: str(value) if isinstance(value, Path) else value
                  for key, value in vars(args).items()
                  if key not in ("output_dir", "load_agent", "save_agent")}
        record("session_start", schema_version=1, config=config, rules=vars(game),
               game=game.name, session_id=output.name, session_name=session_name,
               training_player=args.agent_player + 1,
               rewards={"win": 1, "loss": -1, "draw": 0},
                training_file=str(checkpoint) if checkpoint else None,
                opponent_training_file=(str(opponent_checkpoint)
                                        if args.mode == "duel" else None),
               evaluation_seed=args.seed + 100 if args.eval_games else None,
               tree_file=archive.name)
        status = "failed"
        totals = Counter()
        initial_tree = make_tree(game.initial_state(), 0, ordered_players)
        try:
            if args.pretrain:
                baseline = RandomPlayer()
                for index in range(args.pretrain):
                    pair = ((agent, baseline) if args.agent_player == 0
                            else (baseline, agent))
                    result, _, turns, _ = play_game(game, pair, rng, learn=True)
                    record("game", phase="pretraining", number=index + 1, turns=turns,
                           players=labels(pair), winner=result.winner, rewards=rewards(result))
                agent.games_played += args.pretrain
            if args.eval_games:
                agents = (agent,)
                for controller in agents:
                    for values in evaluate_against_random(
                            game, controller, args.eval_games, args.seed + 100,
                            args.agent_player):
                        record("evaluation", phase="before", agent=names[controller], **values)
            if args.mode == "human" or args.watch:
                print(f"Arbre en direct : {page}")
            for index in range(args.rounds):
                if args.mode == "self-play":
                    frozen_opponent = deepcopy(agent)
                    names[frozen_opponent] = "Copie figée"
                    players = ((agent, frozen_opponent) if args.agent_player == 0
                               else (frozen_opponent, agent))
                    ordered_players = players
                elif args.mode == "duel":
                    # Chaque politique commence une fois sur deux pour neutraliser
                    # l’avantage éventuel du premier coup.
                    first_player = (args.agent_player + index) % 2
                    players = ((agent, opponent) if first_player == 0
                               else (opponent, agent))
                    ordered_players = players
                else:
                    players = ordered_players
                display = args.mode == "human" or (args.watch and index + 1 == args.rounds)
                learn = (args.mode not in ("human", "duel") or args.learn_human) and not args.no_learning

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
                    game, players, rng, learn=learn,
                    learning_players=(args.agent_player,) if args.mode == "self-play" else None,
                    record_moves=display or args.mode == "duel",
                    observe=observe if display else None,
                )
                winner = "Nul" if outcome.winner is None else labels(players)[outcome.winner]
                if learn:
                    agent.games_played += 1
                totals[winner] += 1
                agent_player = players.index(agent)
                record("game", phase="session", number=index + 1, turns=turns,
                       players=labels(players), winner=outcome.winner, rewards=rewards(outcome),
                       agent_player=agent_player,
                       agent_won=outcome.reward(agent_player) == 1,
                       learning=learn, moves=moves if display else None)
                if matches_writer is not None:
                    matches_writer.writerow({
                        "match": index + 1,
                        "first_player": labels(players)[0],
                        "winner": outcome.winner,
                        "winner_name": winner,
                        "turns": turns,
                        "draw": outcome.winner is None,
                        "moves": json.dumps(
                            [{"player": labels(players)[move["player"]],
                              "state": move["state"], "action": move["action"]}
                             for move in moves], ensure_ascii=False),
                    })
                    matches_file.flush()
                if display:
                    update_view(state, turns % 2, players, "Partie terminée",
                                f"Résultat : {winner}.\n{game.describe(state)}")
                    print(f"Résultat : {winner}.")
            if args.eval_games:
                for controller in agents:
                    for values in evaluate_against_random(
                            game, controller, args.eval_games, args.seed + 100,
                            args.agent_player):
                        record("evaluation", phase="after", agent=names[controller], **values)
            status = "complete"
            print("Résultats :", dict(totals))
        except (KeyboardInterrupt, EOFError):
            status = "interrupted"
            print("\nSession interrompue.")
        finally:
            try:
                if matches_file is not None:
                    matches_file.close()
                if last_view:
                    tree, title, detail, player_labels = last_view
                    write_live_view(page, tree, title=title, detail=detail,
                                    player_labels=player_labels, refresh=False)
                if args.mode == "self-play":
                    frozen_opponent = deepcopy(agent)
                    names[frozen_opponent] = "Copie figée"
                    ordered_players = ((agent, frozen_opponent) if args.agent_player == 0
                                       else (frozen_opponent, agent))
                final_tree = make_tree(game.initial_state(), 0, ordered_players)
                write_tree_comparison(archive, initial_tree, final_tree,
                                      player_labels=labels(ordered_players))
                print(f"Arbre de la session : {archive}")
            finally:
                try:
                    if args.mode != "duel":
                        session_checkpoint = output / "training.json"
                        save_training(agent, session_checkpoint, game)
                        print(f"Entraînement sauvegardé dans la session : {session_checkpoint}")
                        if args.save_agent:
                            external_checkpoint = resolve_training_path(args.save_agent)
                            if external_checkpoint.resolve() != session_checkpoint.resolve():
                                save_training(agent, external_checkpoint, game)
                                print(f"Copie demandée : {external_checkpoint}")
                    else:
                        local_agents = output / "agents"
                        local_agents.mkdir(exist_ok=True)
                        local_agent_a = local_agents / "agent_a.json"
                        local_agent_b = local_agents / "agent_b.json"
                        shutil.copy2(checkpoint, local_agent_a)
                        shutil.copy2(opponent_checkpoint, local_agent_b)
                        summary = {
                            "game": game.name,
                            "games_recorded": sum(totals.values()),
                            "status": status,
                            "agents": {
                                "A": {"file": "agents/agent_a.json", "source": str(checkpoint)},
                                "B": {"file": "agents/agent_b.json", "source": str(opponent_checkpoint)},
                            },
                            "wins": {name: totals.get(name, 0) for name in names.values()},
                            "draws": totals.get("Nul", 0),
                            "first_player_alternated": True,
                            "matches_file": "matches.csv",
                        }
                        (output / "summary.json").write_text(
                            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
                        print(f"Détail des parties : {output / 'matches.csv'}")
                        print(f"Bilan du duel : {output / 'summary.json'}")
                finally:
                    record("session_end", status=status, results=dict(totals),
                           games_played=agent.games_played)
    return output


def rewards(outcome):
    return [outcome.reward(player) for player in (0, 1)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, prog="main.py play")
    parser.add_argument("--game", choices=("nim", "chomp", "morpion"), default="nim")
    parser.add_argument("--mode", choices=("human", "self-play", "random", "optimal", "duel"), default="self-play")
    parser.add_argument("--load-agent", type=Path,
                        help="Charger un entraînement (sinon dernière session compatible, puis storage/<jeu>-latest.json)")
    parser.add_argument("--opponent-agent", type=Path,
                        help="Deuxième fichier d’entraînement, requis avec --mode duel")
    parser.add_argument("--save-agent", type=Path,
                        help="Copie supplémentaire de l’agent hors du dossier de session")
    parser.add_argument("--fresh-agent", action="store_true",
                        help="Ignorer la sauvegarde automatique existante et repartir de zéro")
    parser.add_argument("--matches", type=int)
    parser.add_argument("--removals", type=int, nargs="+")
    parser.add_argument("--rows", type=int)
    parser.add_argument("--columns", type=int)
    parser.add_argument("--rounds", type=int, help="1 en mode humain, 1 000 sinon par défaut")
    parser.add_argument("--agent-player", type=int, choices=(0, 1), default=0)
    parser.add_argument("--training-player", choices=("J1", "J2"),
                        help="Place du joueur entraîné (remplace --agent-player)")
    parser.add_argument("--session-name", "--name", dest="session_name",
                        help="Nom facultatif ajouté au dossier et au journal de session")
    parser.add_argument("--learn-human", action="store_true")
    parser.add_argument("--no-learning", action="store_true",
                        help="Jouer avec la politique chargée sans la modifier")
    parser.add_argument("--pretrain", type=int, default=0, help="Parties préalables contre le hasard en mode humain")
    parser.add_argument("--eval-games", type=int, default=0,
                        help="Parties d’évaluation depuis la place choisie")
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--watch", action="store_true", help="Met en pause les coups automatiques de la dernière partie (toutes en mode humain)")
    parser.add_argument("--tree-depth", type=int, default=4,
                        help="Nombre de coups affichés en profondeur (4 par défaut)")
    parser.add_argument("--tree-nodes", type=int, default=255)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "results" / "sessions")
    args = parser.parse_args(argv)
    if args.training_player:
        args.agent_player = int(args.training_player[1]) - 1
    if args.rounds is None:
        args.rounds = 1 if args.mode == "human" else 1000
    if min(args.rounds, args.tree_nodes) < 1 or min(args.pretrain, args.eval_games, args.tree_depth) < 0:
        parser.error("Nombre de parties ou limites d’arbre invalides.")
    if args.mode != "human" and (args.learn_human or args.pretrain):
        parser.error("--learn-human et --pretrain sont réservés au mode humain.")
    if args.no_learning and args.pretrain:
        parser.error("--no-learning est incompatible avec --pretrain.")
    if args.fresh_agent and args.load_agent:
        parser.error("--fresh-agent et --load-agent ne peuvent pas être utilisés ensemble.")
    try:
        game = game_from_args(args)
        run(args, game)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
