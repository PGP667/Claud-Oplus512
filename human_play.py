"""Parties interactives contre l'agent REINFORCE."""

from training import play_episode


def ask_move(matches, actions):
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


def show_move(matches, action):
    print(f"Il reste {matches} allumette(s). L'IA en retire {action}.")


def play_against_human(agent, matches, agent_player, learn=False):
    """Conserve le même agent d'une partie à l'autre pendant la session."""
    print(f"Nim à {matches} allumettes. Celui qui prend la dernière gagne.")
    print("L'IA commence." if agent_player == 0 else "Tu commences.")
    try:
        while True:
            winner, episode = play_episode(
                agent, matches, "human", agent_player, agent.rng, None,
                human_move=ask_move, show_agent_move=show_move)
            agent_won = winner == agent_player
            print("L'IA a gagné." if agent_won else "Tu as gagné !")
            if learn and episode:
                reward = 1.0 if agent_won else -1.0
                agent.learn(episode, reward)
                print(f"L'IA a appris de cette partie, récompense {reward:+.0f}.")
            if input("Rejouer ? (o/N) ").strip().lower() not in ("o", "oui"):
                return
    except (EOFError, KeyboardInterrupt):
        print("\nSession terminée.")
