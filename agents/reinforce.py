"""REINFORCE tabulaire : scores -> softmax -> action -> récompense -> gradient.

L'agent ne connaît aucune règle de Nim. Les états et actions doivent être
hachables (entiers, tuples...). Une table neuve est nécessaire pour chaque jeu.
"""

from dataclasses import dataclass
from math import exp, isfinite
from random import Random
from typing import Hashable, Sequence


@dataclass(frozen=True)
class Decision:
    """Immutable record of one sampled policy decision.

    Attributes:
        state: Hashable state key used by the policy table.
        actions: Legal actions considered for this decision.
        probabilities: Sampling probabilities aligned with ``actions``.
        action: The action sampled from those probabilities.
    """

    state: Hashable
    actions: tuple
    probabilities: tuple
    action: Hashable


class ReinforceAgent:
    """Tabular REINFORCE policy with a softmax distribution per state."""

    def __init__(self,
                 learning_rate: float = 0.1,
                 seed: int = 0):
        """Create an agent with empty score and visit tables.

        Args:
            learning_rate: Positive finite step size for policy updates.
            seed: Graine aléatoire : initialise le générateur de nombres
                pseudo-aléatoires de l'agent. À configuration identique,
                reprendre la même graine reproduit les mêmes tirages ; changer
                la graine donne une autre expérience.

        Raises:
            ValueError: If ``learning_rate`` is not positive and finite.
        """
        if not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Le taux d'apprentissage doit être positif et fini.")

        self.learning_rate = learning_rate
        self.rng = Random(seed)
        self.scores = {}
        self.visits = {}

    def probabilities(self,
                      state: Hashable,
                      actions: Sequence) -> dict:
        """Softmax sur les seules actions légales, sans modifier la table.

        Subtracting the maximum avoids overflow without changing the resulting
        distribution. An unseen state has zero scores and a uniform policy.

        Args:
            state: Hashable key for the state being queried.
            actions: Non-empty sequence of distinct legal actions.

        Returns:
            A mapping from each legal action to its softmax probability.

        Raises:
            ValueError: If the action sequence is empty or contains duplicates.
        """
        actions = tuple(actions)
        if not actions or len(set(actions)) != len(actions):
            raise ValueError("Il faut des actions légales, distinctes et non vides.")

        row = self.scores.get(state, {})
        scores = [row.get(action, 0.0) for action in actions]
        maximum = max(scores)
        weights = [exp(score - maximum) for score in scores]
        total = sum(weights)

        return dict(zip(actions, (weight / total for weight in weights)))

    def choose(self,
               state: Hashable,
               actions: Sequence,
               rng=None) -> Decision:
        """Sample a legal action and retain the probabilities used.

        Args:
            state: Hashable key for the current state.
            actions: Non-empty sequence of distinct legal actions.
            rng: Optional random number generator overriding the agent's RNG.

        Returns:
            A decision record containing the state, policy distribution, and
            sampled action.
        """
        probabilities = self.probabilities(state, actions)
        actions = tuple(probabilities)
        values = tuple(probabilities.values())

        action = (rng if rng is not None else self.rng).choices(actions, values)[0]
        return Decision(state, actions, values, action)

    def learn(self,
              episode: Sequence[Decision],
              reward: float) -> None:
        """Apply one terminal-reward REINFORCE update to an agent episode.

        With no baseline and gamma equal to one, every decision receives the
        same return. Gradients are accumulated before scores are updated.

        Args:
            episode: Decisions sampled by this agent during one game.
            reward: Finite terminal return, commonly +1 for a win and -1 for
                a loss.

        Raises:
            ValueError: If ``reward`` is not finite.
        """
        if not isfinite(reward):
            raise ValueError("La récompense doit être finie.")

        gradients = {}
        for decision in episode:
            row = gradients.setdefault(decision.state, {})
            for action, probability in zip(decision.actions, decision.probabilities):
                gradient = float(action == decision.action) - probability
                row[action] = row.get(action, 0.0) + gradient
            self.visits[decision.state] = self.visits.get(decision.state, 0) + 1

        for state, gradients_row in gradients.items():
            scores = self.scores.setdefault(state, {})
            for action, gradient in gradients_row.items():
                scores[action] = (scores.get(action, 0.0)
                                  + self.learning_rate * reward * gradient)
