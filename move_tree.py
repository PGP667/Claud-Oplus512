"""Construction et export d'un arbre de jeu de Nim, utilisables sans interface."""

import argparse
from base64 import b64encode
from dataclasses import dataclass
from html import escape
from math import isclose, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable, Hashable, Mapping, Optional, Sequence

from games.rules import Game, NimRules, subtraction_actions

Policy = Callable[[int, Hashable, tuple], Optional[Mapping[Hashable, float]]]


@dataclass(frozen=True)
class Position:
    state: Hashable
    player: int
    depth: int
    winning: Optional[bool]
    terminal: bool
    label: str

    @property
    def matches(self):
        return self.state


@dataclass(frozen=True)
class Move:
    parent: int
    child: int
    removal: Hashable
    probability: Optional[float]
    label: str


@dataclass(frozen=True)
class MoveTree:
    positions: tuple[Position, ...]
    moves: tuple[Move, ...]
    truncated: bool
    game_name: str = "nim"


def winning_moves(matches: int, removals: Sequence[int] = (1, 2)) -> list[list[int]]:
    """Résout le graphe des états en remontant depuis les positions terminales."""
    reference = [[] for _ in range(matches + 1)]
    for remaining in range(1, matches + 1):
        reference[remaining] = [
            removal for removal in subtraction_actions(remaining, removals)
            if not reference[remaining - removal]
        ]
    return reference


def build_move_tree(
    matches: int,
    *,
    removals: Sequence[int] = (1, 2),
    current_player: int = 0,
    policy: Optional[Policy] = None,
    max_depth: int = 8,
    max_nodes: int = 255,
) -> MoveTree:
    """Déplie les suites de coups depuis la position donnée.

    Deux chemins vers la même position donnent deux sommets distincts.
    `policy(joueur, allumettes, actions)` renvoie une distribution conditionnelle
    sur les actions légales, ou None lorsque leurs probabilités sont inconnues.
    Quand aucun retrait n'est possible, le joueur au trait perd. Les limites
    d'affichage coupent des branches entières sans changer leur statut optimal.
    """
    if type(matches) is not int or matches < 0:
        raise ValueError("Le nombre d'allumettes doit être un entier positif ou nul.")
    rules = NimRules(max(matches, 1), tuple(removals))
    reference = winning_moves(matches, rules.removals)
    return build_game_tree(
        rules, matches, current_player=current_player, policy=policy,
        max_depth=max_depth, max_nodes=max_nodes,
        winning=lambda state: bool(reference[state]),
    )


def build_game_tree(
    game: Game, state, *, current_player: int = 0, policy: Optional[Policy] = None,
    max_depth: int = 8, max_nodes: int = 255,
    winning: Optional[Callable[[Hashable], bool]] = None,
) -> MoveTree:
    """Déplie un jeu compatible avec Game. Sans résolution exacte, la couleur est neutre."""
    if type(current_player) is not int or current_player not in (0, 1):
        raise ValueError("Le joueur courant doit être 0 ou 1.")
    if type(max_depth) is not int or max_depth < 0:
        raise ValueError("La profondeur doit être un entier positif ou nul.")
    if type(max_nodes) is not int or max_nodes < 1:
        raise ValueError("Le nombre maximal de sommets doit être un entier positif.")

    def make_position(state, player, depth):
        terminal = game.outcome(state, player) is not None
        return Position(state, player, depth, winning(state) if winning else None,
                        terminal, game.label(state))

    positions = [make_position(state, current_player, 0)]
    moves = []
    truncated = False
    # Parcours en largeur pour privilégier les premiers niveaux.
    for index, position in enumerate(positions):
        if position.terminal:
            continue
        actions = game.legal_actions(position.state)
        if position.depth >= max_depth or len(positions) + len(actions) > max_nodes:
            truncated = True
            continue
        probabilities = policy(position.player, position.state, actions) if policy else None
        if probabilities is not None and (
            set(probabilities) != set(actions)
            or any(not isfinite(p) or not 0 <= p <= 1 for p in probabilities.values())
            or not isclose(sum(probabilities.values()), 1, abs_tol=1e-9)
        ):
            raise ValueError("La politique doit donner une distribution sur les coups légaux.")
        for action in actions:
            next_state = game.apply(position.state, action, position.player)
            probability = None if probabilities is None else probabilities[action]
            moves.append(Move(index, len(positions), action, probability, game.format_action(action)))
            positions.append(make_position(next_state, 1 - position.player, position.depth + 1))
    return MoveTree(tuple(positions), tuple(moves), truncated, game.name)


def make_nim_policy(agent, agent_player: int, opponent: str, reference=()) -> Policy:
    """Adapte l'agent et le véritable adversaire du programme à l'arbre."""
    if opponent not in ("human", "random", "optimal"):
        raise ValueError("Adversaire attendu : human, random ou optimal.")

    def probabilities(player, matches, actions):
        if player == agent_player:
            return agent.probabilities(matches, actions)
        if opponent == "human":
            return None
        if opponent == "optimal":
            preferred = reference[matches] if matches < len(reference) else winning_moves(matches)[matches]
            choices = preferred or actions
        else:
            choices = actions
        return {action: (1 / len(choices) if action in choices else 0.0) for action in actions}

    return probabilities


def render_svg(tree: MoveTree, *, player_labels: Sequence[str] = ("J1", "J2")) -> str:
    """Produit un SVG autonome, avec la racine en haut et les coups vers le bas."""
    children = [[] for _ in tree.positions]
    for move in tree.moves:
        children[move.parent].append(move.child)

    coordinates = {}
    next_leaf = 0
    stack = [(0, False)]
    while stack:
        index, visited = stack.pop()
        if not children[index]:
            coordinates[index] = next_leaf
            next_leaf += 1
        elif visited:
            first, last = children[index][0], children[index][-1]
            coordinates[index] = (coordinates[first] + coordinates[last]) / 2
        else:
            stack.append((index, True))
            stack.extend((child, False) for child in reversed(children[index]))

    span_width = 140 + 155 * (next_leaf - 1)
    width = max(550, span_width)
    height = 130 + 140 * max(position.depth for position in tree.positions)

    def point(index):
        return (
            (width - span_width) / 2 + 70 + 155 * coordinates[index],
            65 + 140 * tree.positions[index].depth,
        )
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="Arbre des coups">',
        '<defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3" '
        'orient="auto"><path d="M0 0L6 3L0 6Z" fill="#627489"/></marker></defs>',
        '<style>text{font:13px system-ui,sans-serif;fill:#162638} '
        '.label{font-weight:600;paint-order:stroke;stroke:#fff;stroke-width:4px}</style>',
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<desc>Vert : position gagnante. Rouge : position perdante. '
        f'Point d’interrogation : probabilité inconnue. Arbre partiel : '
        f'{"oui" if tree.truncated else "non"}.</desc>',
        '<text x="13" y="24">Vert : gagnante · Rouge : perdante · Gris : non évaluée · ? : probabilité inconnue'
        f'{" · Pointillés : suite masquée" if tree.truncated else ""}</text>',
    ]
    edges = []
    labels = []
    for move in tree.moves:
        x0, y0 = point(move.parent)
        x1, y1 = point(move.child)
        start, end = y0 + 14, y1 - 14
        middle = (start + end) / 2
        percent = f"{move.probability:.1%}".replace(".", ",") if move.probability is not None else "?"
        edges.append(
            f'<path d="M {x0} {start} C {x0} {middle} {x1} {middle} {x1} {end}" '
            'fill="none" stroke="#627489" stroke-width="1.25" marker-end="url(#arrow)"/>'
        )
        labels.append(
            f'<text class="label" x="{(x0 + 2 * x1) / 3}" y="{(start + 2 * end) / 3 - 4}" '
            f'text-anchor="middle">{escape(move.label)} · {percent}</text>'
        )
    parts.extend(edges)
    parts.extend(labels)
    for index, position in enumerate(tree.positions):
        x, y = point(index)
        color = "#edf2f7"
        if position.winning is not None:
            color = "#deefe5" if position.winning else "#f9e3dd"
        player = escape(player_labels[position.player])
        label = escape(position.label)
        status = "Fin" if position.terminal else player
        if tree.game_name == "nim":
            label = f"{label} · {status}"
        border = ' stroke-dasharray="4 3"' if not position.terminal and not children[index] else ""
        parts.append(
            f'<rect x="{x - 51}" y="{y - 14}" width="102" height="28" rx="8" '
            f'fill="{color}" stroke="#52647a"{border}/>'
            f'<text x="{x}" y="{y + (4 if tree.game_name == "nim" else -1)}" '
            f'text-anchor="middle">{label}</text>'
        )
        if tree.game_name != "nim":
            parts.append(
                f'<text x="{x}" y="{y + 11}" text-anchor="middle" '
                f'style="font-size:10px">{status}</text>'
            )
    parts.append("</svg>")
    return "\n".join(parts)


def write_svg(path: Path, tree: MoveTree, **options) -> Path:
    """Enregistre le dessin en SVG et renvoie le chemin."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_svg(tree, **options), encoding="utf-8")
    return path


def write_tree_comparison(path: Path, before: MoveTree, after: MoveTree, *,
                          player_labels: Sequence[str]) -> Path:
    """Enregistre les deux vues dans une page autonome, sans dépendance web."""
    panels = []
    for key, tree, title in (
        ("initial", before, "Avant l’entraînement"),
        ("final", after, "Fin de session"),
    ):
        svg = render_svg(tree, player_labels=player_labels)
        uri = "data:image/svg+xml;base64," + b64encode(svg.encode("utf-8")).decode("ascii")
        panels.append(
            f'<section class="{key}"><h2>{title}</h2>'
            f'<a href="{uri}" download="arbre-{key}.svg">Télécharger le SVG</a>'
            f'<div class="tree"><img src="{uri}" alt="{title} : arbre des coups"></div></section>'
        )
    html = (
        '<!doctype html><html lang="fr"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Arbre des coups</title><style>'
        'body{font:16px system-ui;color:#162638;margin:1.2rem}'
        'h2{font-size:1.15rem;margin-bottom:.3rem}'
        '.tree{overflow:auto;border:1px solid #d6dee6;margin-top:.7rem}'
        '.tree img{display:block;max-width:100%;max-height:70vh;margin:auto}'
        'section{display:none}'
        '#before:checked~.initial,#after:checked~.final{display:block}'
        '#actual-size:checked~section img{max-width:none;max-height:none;margin:0}'
        'label{margin-right:1rem}'
        '</style></head><body><h1>Arbre des coups</h1>'
        '<input type="radio" name="phase" id="after" checked><label for="after">Après</label>'
        '<input type="radio" name="phase" id="before"><label for="before">Avant</label>'
        '<input type="checkbox" id="actual-size"><label for="actual-size">Taille réelle</label>'
        + "".join(panels) + '</body></html>'
    )
    path = Path(path)
    path.write_text(html, encoding="utf-8")
    return path


def write_live_view(path: Path, tree: MoveTree, *, title: str, detail: str,
                    player_labels: Sequence[str], refresh: bool) -> None:
    """Actualise la page locale par remplacement atomique du fichier."""
    reload_tag = '<meta http-equiv="refresh" content="1">' if refresh else ""
    truncated = " L’arbre est limité en profondeur ou en nombre de sommets." if tree.truncated else ""
    html = (
        '<!doctype html><html lang="fr"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'{reload_tag}<title>Arbre des coups</title>'
        '<style>body{font:16px system-ui;margin:1.2rem;color:#162638}'
        '.tree{overflow:auto;border:1px solid #d6dee6}.detail{white-space:pre-line}</style>'
        f'<h1>{escape(title)}</h1><p class="detail">{escape(detail)}</p>'
        '<p>Vert : position gagnante. Rouge : position perdante. Gris : position non évaluée. '
        'Les probabilités sont conditionnelles au tour courant. '
        f'« ? » indique un choix sans probabilité connue.{truncated}</p>'
        f'<div class="tree">{render_svg(tree, player_labels=player_labels)}</div></html>'
    )
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(html)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


class LiveTree:
    """Page locale réactualisée à chaque position d'une partie."""

    def __init__(self, path: Path, policy: Policy, labels: Sequence[str], max_depth: int,
                 removals=(1, 2)):
        self.path = path
        self.policy = policy
        self.labels = labels
        self.max_depth = max_depth
        self.removals = tuple(removals)
        self.last_view = None

    def update(self, matches: int, player: int, title: str, detail: str) -> None:
        tree = build_move_tree(matches, removals=self.removals, current_player=player, policy=self.policy,
                               max_depth=self.max_depth)
        self.last_view = (tree, title, detail)
        write_live_view(self.path, tree, title=title, detail=detail,
                        player_labels=self.labels, refresh=True)

    def close(self) -> None:
        if self.last_view is not None:
            tree, title, detail = self.last_view
            write_live_view(self.path, tree, title=title, detail=detail,
                            player_labels=self.labels, refresh=False)


def main():
    parser = argparse.ArgumentParser(description="Générer un arbre SVG du jeu de Nim.")
    parser.add_argument("--matches", type=int, default=8)
    parser.add_argument("--removals", type=int, nargs="+", default=(1, 2))
    parser.add_argument("--current-player", type=int, choices=(0, 1), default=0)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--max-nodes", type=int, default=255)
    parser.add_argument("--output", type=Path, default=Path("arbre-nim.svg"))
    args = parser.parse_args()
    try:
        tree = build_move_tree(args.matches, removals=args.removals,
                               current_player=args.current_player,
                               max_depth=args.depth, max_nodes=args.max_nodes)
    except ValueError as error:
        parser.error(str(error))
    print(write_svg(args.output, tree))
    if tree.truncated:
        print("Arbre partiel : augmente --depth ou --max-nodes pour explorer plus loin.")


if __name__ == "__main__":
    main()
