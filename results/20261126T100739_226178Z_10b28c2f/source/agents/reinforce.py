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
    state: Hashable
    actions: tuple
    probabilities: tuple
    action: Hashable


class ReinforceAgent:
    def __init__(self, learning_rate: float = 0.1, seed: int = 0):
        if not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Le taux d'apprentissage doit être positif et fini.")
        self.learning_rate = learning_rate
        self.rng = Random(seed)
        self.scores = {}
        self.visits = {}

    def probabilities(self, state: Hashable, actions: Sequence) -> dict:
        """Softmax sur les seules actions légales, sans modifier la table.

        Soustraire le maximum évite exp(1000), tout en conservant les mêmes
        probabilités. Un état inconnu a des scores nuls, donc un choix uniforme.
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

    def choose(self, state: Hashable, actions: Sequence, rng=None) -> Decision:
        """Mémorise les probabilités utilisées, avant tout apprentissage."""
        probabilities = self.probabilities(state, actions)
        actions = tuple(probabilities)
        values = tuple(probabilities.values())
        action = (rng if rng is not None else self.rng).choices(actions, values)[0]
        return Decision(state, actions, values, action)

    def learn(self, episode: Sequence[Decision], reward: float) -> None:
        """Met à jour uniquement les décisions de l'agent, après une partie.

        Récompense terminale, gamma = 1, sans baseline : tous les coups de
        l'agent reçoivent le même retour G (+1 victoire, -1 défaite).
        gradient log pi(a|s), pour chaque action b : 1[b=a] - pi(b|s).
        On additionne les gradients avant de modifier les scores.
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
