"""Contrat des jeux à deux joueurs et implémentations sans état mutable.

Les états et les coups sont hachables. Chaque transition renvoie un nouvel
état. Le joueur au trait est numéroté 0 ou 1, et alterne après chaque coup.
"""

from dataclasses import dataclass
from typing import Optional, Protocol


def subtraction_actions(state: int, removals: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(action for action in removals if action <= state)


@dataclass(frozen=True)
class Outcome:
    winner: Optional[int]  # None pour un match nul.

    def reward(self, player: int) -> int:
        if self.winner is None:
            return 0
        return 1 if self.winner == player else -1


class Game(Protocol):
    name: str

    def initial_state(self): ...
    def legal_actions(self, state) -> tuple: ...
    def apply(self, state, action, player: int): ...
    def outcome(self, state, player: int) -> Optional[Outcome]: ...
    def describe(self, state) -> str: ...
    def label(self, state) -> str: ...
    def format_action(self, action) -> str: ...
    def parse_action(self, text: str): ...


@dataclass(frozen=True)
class NimRules:
    matches: int = 8
    removals: tuple[int, ...] = (1, 2)
    name = "nim"

    def __post_init__(self):
        if type(self.matches) is not int or self.matches < 1:
            raise ValueError("Le nombre d’allumettes doit être un entier positif.")
        if not self.removals or any(type(a) is not int or a < 1 for a in self.removals):
            raise ValueError("Les retraits doivent être des entiers strictement positifs.")
        object.__setattr__(self, "removals", tuple(sorted(set(self.removals))))

    def initial_state(self):
        return self.matches

    def legal_actions(self, state):
        return subtraction_actions(state, self.removals)

    def apply(self, state, action, player):
        if action not in self.legal_actions(state):
            raise ValueError("Retrait non autorisé.")
        return state - action

    def outcome(self, state, player):
        return None if self.legal_actions(state) else Outcome(1 - player)

    def describe(self, state):
        return f"{state} allumette(s)."

    def label(self, state):
        return str(state)

    def format_action(self, action):
        return f"−{action}"

    def parse_action(self, text):
        return int(text)


@dataclass(frozen=True)
class ChompRules:
    rows: int = 2
    columns: int = 3
    name = "chomp"

    def __post_init__(self):
        if any(type(size) is not int or size < 1 for size in (self.rows, self.columns)):
            raise ValueError("Les dimensions de Chomp doivent être des entiers positifs.")

    def initial_state(self):
        return (self.columns,) * self.rows

    def legal_actions(self, state):
        return tuple((row, col) for row, width in enumerate(state)
                     for col in range(width))

    def apply(self, state, action, player):
        if (not isinstance(action, tuple) or len(action) != 2
                or not all(type(value) is int for value in action)):
            raise ValueError("Une case doit être donnée sous forme (ligne, colonne).")
        row, col = action
        if not (0 <= row < len(state) and 0 <= col < state[row]):
            raise ValueError("Case indisponible.")
        return tuple(width if index < row else min(width, col)
                     for index, width in enumerate(state))

    def outcome(self, state, player):
        # La case (0, 0) est empoisonnée. Celui qui l'a jouée perd.
        return Outcome(player) if not any(state) else None

    def describe(self, state):
        if not any(state):
            return "Tablette vide."
        return "\n".join(
            " ".join("⚠" if (row, column) == (0, 0) else "■" if column < width else "·"
                     for column in range(self.columns))
            for row, width in enumerate(state)
        )

    def label(self, state):
        return "/".join(map(str, state))

    def format_action(self, action):
        row, col = action
        return f"L{row + 1} C{col + 1}"

    def parse_action(self, text):
        row, column = map(int, text.split())
        return row - 1, column - 1


@dataclass(frozen=True)
class TicTacToeRules:
    name = "morpion"
    lines = (
        (0, 1, 2), (3, 4, 5), (6, 7, 8),
        (0, 3, 6), (1, 4, 7), (2, 5, 8),
        (0, 4, 8), (2, 4, 6),
    )

    def initial_state(self):
        return (".",) * 9

    def legal_actions(self, state):
        return tuple(index for index, cell in enumerate(state) if cell == ".")

    def apply(self, state, action, player):
        if self.outcome(state, player) is not None or action not in self.legal_actions(state):
            raise ValueError("Case indisponible.")
        return state[:action] + ("XO"[player],) + state[action + 1:]

    def outcome(self, state, player):
        for a, b, c in self.lines:
            if state[a] != "." and state[a] == state[b] == state[c]:
                return Outcome("XO".index(state[a]))
        return None if "." in state else Outcome(None)

    def describe(self, state):
        return "\n".join(" ".join(state[index:index + 3]) for index in (0, 3, 6))

    def label(self, state):
        return "/".join("".join(state[index:index + 3]) for index in (0, 3, 6))

    def format_action(self, action):
        return f"L{action // 3 + 1} C{action % 3 + 1}"

    def parse_action(self, text):
        row, column = map(int, text.split())
        if not (1 <= row <= 3 and 1 <= column <= 3):
            raise ValueError("Ligne et colonne doivent être comprises entre 1 et 3.")
        return (row - 1) * 3 + column - 1
