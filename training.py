"""Train and evaluate REINFORCE agents with the Nim game engine."""

from random import Random
from games.nim import Nim
from move_tree import winning_moves


def solve_nim(matches, removals=(1, 2)):
    """Compute winning moves for every match count using dynamic programming.

    A move is winning when it leads to a state with no winning response.
    Empty lists identify losing states, including the terminal state at zero.

    Args:
        matches: Largest match count to include; must be non-negative.

    Returns:
        A list indexed by match count. Each entry contains the winning legal
        removals for that state under the game's 1-or-2 removal rules.
    """
    return winning_moves(matches, removals)


def play_episode(agent, matches, opponent, agent_player, rng, reference, *, removals=(1, 2),
                 human_move=None, show_agent_move=None, on_move=None, before_turn=None):
    """Play one game and collect the agent's sampled decisions.

    The agent's scores are not changed during play. Probabilities are retained
    in each decision so learning can use the policy that generated the action.

    Args:
        agent: Agent that chooses moves on its turns.
        matches: Initial number of matches.
        opponent: ``"random"`` or ``"optimal"`` when no human callback is used.
        agent_player: Player index (0 or 1) controlled by the agent.
        rng: Random number generator used for sampled moves.
        reference: Winning-move table, typically returned by ``solve_nim``.
        human_move: Optional callback receiving the state and legal moves.
        show_agent_move: Optional callback receiving the state and chosen move.
        on_move: Optional callback receiving player, matches, and removal.
        before_turn: Optional callback receiving player and matches before each turn.

    Returns:
        A pair containing the winning player index and the agent's decisions.
    """
    game = Nim(matches, removals)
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


def validate(matches,
             episodes,
             opponent,
             agent_player):
    """Raise ``ValueError`` when core training or evaluation options are invalid."""
    if type(matches) is not int or matches < 1:
        raise ValueError("Le nombre d'allumettes doit être un entier positif.")
    if type(episodes) is not int or episodes < 1:
        raise ValueError("Le nombre de parties doit être un entier positif.")
    if opponent not in ("random", "optimal"):
        raise ValueError("Adversaire attendu : random ou optimal.")
    if agent_player not in (0, 1):
        raise ValueError("Le joueur de l'IA doit être 0 ou 1.")


def train(agent, matches=8, episodes=5000, opponent="random", agent_player=0,
          alternate=False, *, removals=(1, 2), on_result=None):
    """Train an agent on sampled games and return its training win rate.

    If ``alternate`` is true, the agent switches starting position each game,
    beginning with ``agent_player`` on the first game of this call.

    Args:
        agent: Agent whose policy is updated after every game.
        matches: Initial number of matches in each game.
        episodes: Number of games to play.
        opponent: Training opponent, either ``"random"`` or ``"optimal"``.
        agent_player: Player index (0 or 1) when roles are fixed.
        alternate: Whether to alternate the agent's player index by game.
        on_result: Optional callback receiving game number, player, winner, reward.

    Returns:
        Fraction of training games won by the agent.
    """
    validate(matches, episodes, opponent, agent_player)
    reference = solve_nim(matches, removals)
    wins = 0

    # L’alternance recommence à agent_player à chaque appel de train.
    for index in range(episodes):
        player = (agent_player + index) % 2 if alternate else agent_player
        winner, episode = play_episode(
            agent, matches, opponent, player, agent.rng, reference, removals=removals)

        won = winner == player
        reward = 1.0 if won else -1.0
        agent.learn(episode, reward)
        if on_result is not None:
            on_result(index + 1, player, winner, reward)
        wins += won
    return wins / episodes


def evaluate(agent, matches=8, episodes=1000, opponent="random",
             agent_player=0, seed=100, *, removals=(1, 2), on_result=None):
    """Measure the frozen policy using a separate random stream.

    Evaluation does not update scores or add previously unseen states to the
    agent's table. Results depend on the opponent, match count, and player role.

    Args:
        agent: Agent whose current policy is evaluated without learning.
        matches: Initial number of matches in each game.
        episodes: Number of evaluation games.
        opponent: Opponent type, either ``"random"`` or ``"optimal"``.
        agent_player: Player index (0 or 1) assigned to the agent.
        seed: Seed for the evaluation-only random number generator.
        on_result: Optional callback receiving game number, player, winner, reward.

    Returns:
        Fraction of evaluation games won by the agent.
    """
    validate(matches, episodes, opponent, agent_player)
    rng = Random(seed)
    reference = solve_nim(matches, removals)
    wins = 0
    for index in range(episodes):
        winner, _ = play_episode(
            agent, matches, opponent, agent_player, rng, reference, removals=removals)
        wins += winner == agent_player
        if on_result is not None:
            on_result(index + 1, agent_player, winner, None)
    return wins / episodes


def policy_quality(agent, matches, removals=(1, 2)):
    """Average the policy's winning-move probability over winning states.

    Unvisited states are included and use the agent's default uniform policy.
    Losing states are excluded because no move guarantees a win against a
    perfect opponent.

    Args:
        agent: Agent whose action probabilities are measured.
        matches: Largest match count included in the calculation.

    Returns:
        Mean probability of selecting a winning move across winning states.
    """
    reference = solve_nim(matches, removals)
    values = []

    for n in range(1, matches + 1):
        if reference[n]:
            probabilities = agent.probabilities(n, [a for a in removals if a <= n])
            values.append(sum(probabilities[a] for a in reference[n]))
    return sum(values) / len(values)
