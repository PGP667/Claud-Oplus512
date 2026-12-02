"""Entraînement et évaluation de REINFORCE sur le moteur Nim existant."""

from random import Random
from games.nim import Nim
from move_tree import winning_moves


def solve_nim(matches):
    """Résolution exacte par récurrence, indépendante de l'agent.

    winning_actions[n] contient les coups vers une position perdante.
    Les états dont la liste est vide (dont 0) constituent le noyau du graphe.
    Cette référence correspond aux retraits 1 ou 2 du moteur actuel.
    """
    return winning_moves(matches)


def play_episode(agent, matches, opponent, agent_player, rng, reference, *,
                 human_move=None, show_agent_move=None, on_move=None, before_turn=None):
    """Retourne le vainqueur et les seules décisions de l'agent.

    Aucun score n'est modifié pendant la partie. Les probabilités sont
    conservées pour calculer ensuite le gradient de la politique qui a joué.
    """
    game = Nim(matches)
    episode = []
    while not game.is_over:
        _, n, _, actions = game.get_state()
        player = game.current_player
        if before_turn is not None:
            before_turn(player, n)
        if player == agent_player:
            decision = agent.choose(n, actions, rng)
            episode.append(decision)
            action = decision.action
            if show_agent_move is not None:
                show_agent_move(n, action)
        elif human_move is not None:
            action = human_move(n, actions)
        else:
            choices = reference[n] if opponent == "optimal" else []
            action = rng.choice(choices or actions)
        game.play(action)
        if on_move is not None:
            on_move(player, n, action)
    return game.winner, episode


def validate(matches, episodes, opponent, agent_player):
    if type(matches) is not int or matches < 1:
        raise ValueError("Le nombre d'allumettes doit être un entier positif.")
    if type(episodes) is not int or episodes < 1:
        raise ValueError("Le nombre de parties doit être un entier positif.")
    if opponent not in ("random", "optimal"):
        raise ValueError("Adversaire attendu : random ou optimal.")
    if agent_player not in (0, 1):
        raise ValueError("Le joueur de l'IA doit être 0 ou 1.")


def train(agent, matches=8, episodes=5000, opponent="random", agent_player=0,
          alternate=False, *, on_result=None):
    validate(matches, episodes, opponent, agent_player)
    reference = solve_nim(matches)
    wins = 0
    # L’alternance recommence à agent_player à chaque appel de train.
    for index in range(episodes):
        player = (agent_player + index) % 2 if alternate else agent_player
        winner, episode = play_episode(
            agent, matches, opponent, player, agent.rng, reference)
        won = winner == player
        reward = 1.0 if won else -1.0
        agent.learn(episode, reward)
        if on_result is not None:
            on_result(index + 1, player, winner, reward)
        wins += won
    return wins / episodes


def evaluate(agent, matches=8, episodes=1000, opponent="random",
             agent_player=0, seed=100, *, on_result=None):
    """Politique stochastique figée et RNG séparé de l'entraînement.

    Même les états inconnus restent absents de la table après cette fonction.
    Le taux mesuré dépend de l'adversaire, de N et de qui commence.
    """
    validate(matches, episodes, opponent, agent_player)
    rng = Random(seed)
    reference = solve_nim(matches)
    wins = 0
    for index in range(episodes):
        winner, _ = play_episode(
            agent, matches, opponent, agent_player, rng, reference)
        wins += winner == agent_player
        if on_result is not None:
            on_result(index + 1, agent_player, winner, None)
    return wins / episodes


def policy_quality(agent, matches):
    """Moyenne uniforme de P(coup gagnant) sur les positions gagnantes.

    Inclut les états jamais visités (politique uniforme). Exclut les positions
    perdantes, où aucun coup ne garantit la victoire contre un joueur parfait.
    """
    reference = solve_nim(matches)
    values = []
    for n in range(1, matches + 1):
        if reference[n]:
            probabilities = agent.probabilities(n, [a for a in (1, 2) if a <= n])
            values.append(sum(probabilities[a] for a in reference[n]))
    return sum(values) / len(values)
