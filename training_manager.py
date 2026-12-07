"""Chargement, sauvegarde et inventaire des politiques entraînées."""

import json
import math
import os
from pathlib import Path
from uuid import uuid4

from games.rules import ChompRules, NimRules, TicTacToeRules


ROOT = Path(__file__).resolve().parent
DEFAULT_TRAINING_DIR = ROOT / "storage"
FORMAT = "claud-oplus512-training"
SCHEMA_VERSION = 1


def _game_signature(game):
    if isinstance(game, NimRules):
        return {"name": game.name, "removals": list(game.removals)}
    if isinstance(game, ChompRules):
        return {"name": game.name, "rows": game.rows, "columns": game.columns}
    if isinstance(game, TicTacToeRules):
        return {"name": game.name, "rows": 3, "columns": 3}
    raise ValueError(f"Jeu non pris en charge pour la sauvegarde : {game!r}")


def _encode(value):
    if value is None or type(value) in (str, int, float, bool):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("La politique contient une valeur numérique non finie.")
        return value
    if isinstance(value, tuple):
        return {"tuple": [_encode(item) for item in value]}
    raise ValueError(f"Valeur d’état ou action non sérialisable : {value!r}")


def _decode(value):
    if isinstance(value, dict) and set(value) == {"tuple"}:
        return tuple(_decode(item) for item in value["tuple"])
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise ValueError("Fichier d’entraînement invalide : valeur encodée inconnue.")


def resolve_training_path(path, *, default_dir=DEFAULT_TRAINING_DIR):
    """Résout un nom court dans ``storage/`` et ajoute l’extension JSON."""
    path = Path(path)
    if not path.is_absolute() and path.parent == Path("."):
        path = Path(default_dir) / path
    if not path.suffix:
        path = path.with_suffix(".json")
    return path


def latest_session_training(directory, game):
    """Retourne la sauvegarde compatible la plus récente dans les sessions."""
    directory = Path(directory)
    signature = _game_signature(game)
    try:
        candidates = sorted(directory.glob("*/training.json"),
                           key=lambda path: path.stat().st_mtime, reverse=True)
    except OSError:
        return None
    for candidate in candidates:
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if (isinstance(payload, dict) and payload.get("format") == FORMAT
                and payload.get("schema_version") == SCHEMA_VERSION
                and payload.get("game") == signature):
            return candidate
    return None


def save_training(agent, path, game, *, games_played=None):
    """Enregistre une politique et ses visites en JSON, de façon atomique."""
    if games_played is None:
        games_played = getattr(agent, "games_played", 0)
    if type(games_played) is not int or games_played < 0:
        raise ValueError("Le nombre de parties enregistrées doit être positif ou nul.")
    destination = resolve_training_path(path)
    rows = []
    for state, actions in agent.scores.items():
        encoded_scores = []
        for action, score in actions.items():
            if not isinstance(score, (int, float)) or not math.isfinite(score):
                raise ValueError("La politique contient un score non fini ou invalide.")
            encoded_scores.append([_encode(action), score])
        rows.append({"state": _encode(state), "scores": encoded_scores,
                     "visits": agent.visits.get(state, 0)})
    # Preserve visits for states that currently have no score entries.
    known = set(agent.scores)
    rows.extend({"state": _encode(state), "scores": [], "visits": count}
                for state, count in agent.visits.items() if state not in known)
    payload = {
        "format": FORMAT,
        "schema_version": SCHEMA_VERSION,
        "game": _game_signature(game),
        "learning_rate": agent.learning_rate,
        "games_played": games_played,
        "states": rows,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + "." + uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


def load_training(path, game, *, seed=0, learning_rate=None):
    """Charge une politique dans un nouvel agent compatible avec ``game``."""
    from agents.reinforce import ReinforceAgent

    source = resolve_training_path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"Entraînement introuvable : {source}") from error
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Impossible de lire l’entraînement {source} : {error}") from error

    if not isinstance(payload, dict):
        raise ValueError("Fichier d’entraînement mal formé : un objet JSON était attendu.")
    if payload.get("format") != FORMAT or payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Format ou version de fichier d’entraînement non pris en charge.")
    if payload.get("game") != _game_signature(game):
        raise ValueError("Cet entraînement a été créé pour un autre jeu ou des règles différentes.")
    rate = payload.get("learning_rate") if learning_rate is None else learning_rate
    agent = ReinforceAgent(rate, seed)
    agent.games_played = payload.get("games_played", 0)
    if type(agent.games_played) is not int or agent.games_played < 0:
        raise ValueError("Nombre de parties enregistrées invalide.")
    try:
        if not isinstance(payload["states"], list):
            raise ValueError("Table des états invalide.")
        for row in payload["states"]:
            state = _decode(row["state"])
            visits = row["visits"]
            if type(visits) is not int or visits < 0:
                raise ValueError("Nombre de visites invalide.")
            scores = {}
            for encoded_action, score in row["scores"]:
                action = _decode(encoded_action)
                if not isinstance(score, (int, float)) or not math.isfinite(score):
                    raise ValueError("Score de politique invalide.")
                scores[action] = float(score)
            if scores:
                agent.scores[state] = scores
            if visits:
                agent.visits[state] = visits
    except (KeyError, TypeError) as error:
        raise ValueError("Fichier d’entraînement incomplet ou mal formé.") from error
    return agent


def list_trainings(directory=DEFAULT_TRAINING_DIR):
    """Retourne les fichiers d’entraînement JSON présents dans un dossier."""
    directory = Path(directory)
    if not directory.exists():
        return []
    return sorted(path for path in directory.glob("*.json") if path.is_file())
