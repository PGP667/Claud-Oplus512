"""Interactive Nim games against a REINFORCE agent."""

from training import play_episode


def ask_move(matches,
             actions):
    """Prompt until the human enters one of the currently legal moves.

    Args:
        matches: Number of matches remaining in the game.
        actions: Legal numbers of matches that can be removed.

    Returns:
        The selected legal move as an integer.
    """
    allowed = " ou ".join(str(action) for action in actions)
    while True:
        answer = input(f"Il reste {matches} allumette(s). Ton retrait ({allowed}) : ")
        try:
            action = int(answer)
        except ValueError:
            action = None

        if action in actions:
            return action

        print(f"Coup invalide. Saisis {allowed}.")


def show_move(matches,
              action):
    """Display an agent move and the number of matches before it is played."""
    print(f"Il reste {matches} allumette(s). L'IA en retire {action}.")


def play_against_human(agent, matches, agent_player, learn=False, *, record=None,
                       live_tree=None, pause_agent=False, removals=(1, 2)):
    """Play repeated games against the agent, with optional learning and recording.

    Args:
        agent: The REINFORCE agent used for every game in the session.
        matches: Initial number of matches in each game.
        agent_player: Player index (0 or 1) assigned to the agent.
        learn: Whether to update the agent after each completed game.
        record: Optional callback receiving completed game details.
        live_tree: Optional live game tree view to update during play.
        pause_agent: Whether to wait before each agent turn.
    """
    print(f"Nim à {matches} allumettes. Celui qui prend la dernière gagne.")
    print("L'IA commence." if agent_player == 0 else "Tu commences.")

    game_number = 0
    try:
        while True:
            moves = []

            def save_move(player, remaining, removal):
                move = dict(player=player, matches_before=remaining, removal=removal)
                if player == agent_player:
                    actions = [action for action in removals if action <= remaining]
                    move["probabilities"] = agent.probabilities(remaining, actions)
                moves.append(move)

            def last_agent_move():
                for move in reversed(moves):
                    if move["player"] == agent_player:
                        distribution = ", ".join(
                            f"−{action} à {probability:.1%}"
                            for action, probability in move["probabilities"].items()
                        )
                        return f" Dernier coup de l’agent : −{move['removal']} ({distribution})."
                return ""

            def show_position(player, remaining):
                turn = "L’agent joue." if player == agent_player else "À vous de jouer."
                live_tree.update(remaining, player, f"Partie {game_number + 1}",
                                 turn + last_agent_move())
                if pause_agent and player == agent_player:
                    input("Entrée pour laisser l’agent jouer. ")

            winner, episode = play_episode(
                agent, matches, "human", agent_player, agent.rng, None,
                human_move=ask_move, show_agent_move=show_move, on_move=save_move,
                removals=removals,
                before_turn=show_position if live_tree is not None else None)
            game_number += 1
            agent_won = winner == agent_player
            print("L'IA a gagné." if agent_won else "Tu as gagné !")
            if live_tree is not None:
                outcome = "L’agent a gagné." if agent_won else "Vous avez gagné."
                live_tree.update(0, 1 - winner, f"Partie {game_number} terminée",
                                 outcome + last_agent_move())
            reward = None
            if learn and episode:
                reward = 1.0 if agent_won else -1.0
                agent.learn(episode, reward)
                agent.games_played = getattr(agent, "games_played", 0) + 1
                print(f"L'IA a appris de cette partie, récompense {reward:+.0f}.")
            if record is not None:
                record("game", phase="human", opponent="human", game=game_number,
                       agent_player=agent_player, winner=winner, agent_won=agent_won,
                       reward=reward, moves=moves)
            if input("Rejouer ? (o/N) ").strip().lower() not in ("o", "oui"):
                return "complete"
    except (EOFError, KeyboardInterrupt):
        print("\nSession terminée.")
        return "interrupted"
