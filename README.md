# Claud-Oplus512 — IA pour le jeu de Nim

Agent **REINFORCE tabulaire** pour Nim, Chomp et le morpion. L’agent et les
sessions fonctionnent avec Python 3.9 ou plus récent et sa bibliothèque standard.
Le notebook utilise également Pillow et un noyau Jupyter.

## Choisir un jeu et un mode

```bash
python main.py play --game nim --matches 25 --removals 1 2 3 --mode self-play --alternate --rounds 5000 --eval-games 200
python main.py play --game chomp --rows 2 --columns 3 --mode self-play --alternate --rounds 5000 --eval-games 200
python main.py play --game morpion --mode self-play --alternate --rounds 5000 --eval-games 200
python main.py play --game chomp --mode human --agent-player 1 --rounds 3 --pretrain 1000 --learn-human --watch
```

Le mode `self-play` entraîne deux agents distincts. Avec `--alternate`, ils
échangent leurs places à chaque partie. Le mode `random` entraîne un seul
agent contre un adversaire uniforme. Le mode `optimal` utilise le calcul
exact des coups gagnants pour Nim, y compris avec des retraits personnalisés.
En mode `human`, `--pretrain` lance un entraînement préalable contre le
hasard et `--learn-human` active la mise à jour après les parties humaines.
Au morpion et à Chomp, les coups humains sont saisis sous la forme
`ligne colonne`, en commençant à 1. À Chomp, la case (1, 1) est empoisonnée.
À Nim, le joueur qui ne peut plus effectuer de retrait légal perd.

Les agents reçoivent +1 pour une victoire, −1 pour une défaite et 0 pour un
match nul. Ils apprennent chacun à partir de leurs propres décisions. Une
nouvelle session initialise de nouvelles tables, adaptées au jeu et à sa
configuration.

`--eval-games` mesure chaque agent avant et après les parties de la session
contre un adversaire aléatoire fixe, dans les deux rôles et avec une politique
figée. En mode humain, l'évaluation « avant » intervient après le préentraînement
éventuel. Les victoires, les nuls et les défaites sont écrits séparément dans
le journal. Pour comparer plusieurs configurations, conserver les mêmes
paramètres d'évaluation et répéter avec les mêmes graines.

Chaque exécution conserve `session.jsonl` et `arbre.html` sous
`results/sessions/`. La page affiche la politique finale et permet de revenir
à la vue initiale ou de télécharger le SVG affiché. L'arbre montre quatre
coups en profondeur par défaut. Utilise `--tree-depth 8` pour voir plus loin
et active « Taille réelle » pour lire un arbre dense. En mode humain, la page
`arbre-en-direct.html` suit les parties. `--watch` met en pause les coups
automatiques pour lire l'arbre. En mode automatique, cette option suit la
dernière partie de la session. Les positions de Chomp et du morpion sont
affichées en gris dans l'arbre, car la référence exacte du projet porte sur Nim.

### Organisation du code

- `games/rules.py` décrit les états, les coups, les transitions et les résultats de chaque jeu.
- `agents/reinforce.py` apprend sur des états et des coups hachables, indépendamment du jeu.
- `play_session.py` gère les agents, les adversaires, les récompenses, l'évaluation et les journaux.
- `move_tree.py` expose `build_game_tree(jeu, état, policy=...)` et `write_svg` pour visualiser tout jeu qui suit le contrat `Game`.

Les commandes historiques de Nim et `experiments.py` restent disponibles
pour reproduire la comparaison déjà utilisée dans le rapport.

## Lancer une expérience

Depuis la racine du projet :

```bash
python main.py
python main.py --matches 30 --episodes 10000 --learning-rate 0.05 --seed 1
python main.py --matches 8 --opponent optimal --agent-player 1
python -m unittest discover -s tests -v
```

Si nécessaire, remplacer `python` par `python3` ou `.venv/bin/python`.
Chaque lancement crée un agent neuf. Les scores ne sont pas encore sauvegardés.
Par défaut, l'IA joue toujours le joueur indiqué (0 commence, 1 joue en second).
Avec `--alternate`, elle change de rôle à chaque partie, en commençant au rôle
indiqué. Pour un nombre impair de parties, ce rôle a une partie de plus.
L'adversaire d'entraînement est fixe : aléatoire par défaut, optimal en option.
L'évaluation avant/après utilise les deux adversaires et les deux rôles,
séparément, sans modifier l'agent.

Un essai technique à grande taille est possible :

```bash
python main.py --matches 10000 --episodes 10 --eval-episodes 10
```

Cet essai vérifie l'exécution, pas la qualité de l'apprentissage. Une partie à
10 000 allumettes contient entre 5 000 et 10 000 coups au total. Augmenter les
nombres de parties à cette taille peut coûter beaucoup de temps.

## Jouer contre l'IA

Ce mode couvre l'apprentissage contre un humain prévu dans le sujet. Depuis
la racine du projet, lance l'une des deux commandes selon ce que tu veux observer.

**Jouer contre une IA préentraînée**

```bash
.venv/bin/python main.py --human --agent-player 1
```

Tu commences contre une IA entraînée sur 5 000 parties contre un adversaire
aléatoire. Ses scores restent fixes pendant tes parties.

**Entraîner une IA en jouant contre elle**

```bash
.venv/bin/python main.py --human --agent-player 1 --learn-human --episodes 0
```

`--episodes 0` démarre avec une IA neuve. Avec `--learn-human`, REINFORCE met
à jour les scores après chaque partie complète où l'IA a joué. La récompense
vaut +1 si l'IA gagne et −1 si elle perd.

Dans les deux modes, saisis `1` ou `2` selon les coups proposés. Prendre la
dernière allumette fait gagner. Réponds `o` pour rejouer avec le même agent,
ou appuie sur Entrée pour quitter. Utilise `--agent-player 0` pour que l'IA
commence et `--matches 15` pour essayer avec 15 allumettes. Si tu n'utilises pas
l'environnement virtuel du projet, remplace `.venv/bin/python` par `python3`.

Les progrès du mode humain restent en mémoire jusqu'à la fermeture du programme.
Pour le rapport, il reste à relever quelques parties, en indiquant qui commence,
la position initiale, les coups et le résultat.

## Journaux de session

Chaque lancement valide de `main.py` crée son propre dossier sous
`results/sessions/`. Le chemin de `session.jsonl` s'affiche au démarrage.
L'option `--log-dir` permet de choisir le dossier parent.

- `session_start` contient le mode, les paramètres (allumettes, parties,
  adversaire, rôles, taux d'apprentissage et graines) et l'heure de départ.
- `game` indique le vainqueur, la place de l'IA et la récompense appliquée
  pour chaque partie terminée. En mode humain, `moves` contient aussi les
  coups des deux joueurs dans l'ordre. En mode automatique, `phase` distingue
  l'entraînement des évaluations avant et après. Le champ `reward` vaut
  `null` lorsqu'aucune récompense n'est appliquée.
- Les événements de synthèse donnent les taux de victoire et la qualité de
  la politique pour les évaluations automatiques. `session_end` indique
  l'état à la fermeture. Les parties terminées sont écrites au fil de l'eau.

Pour lire un fichier dans le notebook, utilise `json.loads(ligne)` pour
chaque ligne ou `pandas.read_json(chemin, lines=True)` si pandas est installé.
Les comparaisons multi-graines lancées par `experiments.py` produisent leurs
propres CSV et métadonnées dans `results/`.

## Visualiser l'arbre des coups

```bash
python main.py --human --agent-player 1 --watch
python main.py --opponent optimal --watch
```

Avec les commandes Nim sans le sous-programme `play`, le dossier de chaque
session contient `arbre-initial.svg` et
`arbre-final.svg`. Les deux partent de la position de départ et représentent
la politique à l'ouverture et à la fin de la session. En mode humain, ou
avec `--watch` contre un adversaire automatique, ouvre aussi
`arbre-en-direct.html` dans un navigateur. La page affiche l'arbre depuis
la position courante et se rafraîchit chaque seconde pendant la partie.
`--watch` permet d'attendre avant les coups automatiques. Sans cette option,
le mode humain affiche les probabilités du dernier coup de l'agent au tour suivant.
Ces probabilités sont aussi conservées dans le journal des parties humaines.

Chaque flèche indique le retrait et sa probabilité **conditionnelle à la
position et au joueur indiqués**. Une branche à 0 % reste un coup légal.
Le signe `?` indique une probabilité inconnue, par exemple pour un choix
humain. Les couleurs indiquent si la position est gagnante ou perdante en jeu
optimal pour le joueur au trait. Une bordure en pointillés signale une suite
masquée. Par défaut, on affiche au plus 8 coups en profondeur et 255 sommets.
`--tree-depth` modifie la profondeur en session.

Le module s'utilise aussi seul. Le SVG contient les coups légaux même sans
politique fournie.

```bash
python move_tree.py --matches 10 --removals 1 3 4 --depth 5 --output arbre.svg
```

```python
from pathlib import Path

from move_tree import build_move_tree, write_svg


def politique_uniforme(joueur, allumettes, actions):
    return {action: 1 / len(actions) for action in actions}


arbre = build_move_tree(
    8, removals=(1, 2), current_player=0, policy=politique_uniforme,
    max_depth=8, max_nodes=255,
)
write_svg(Path("arbre.svg"), arbre)
```

La fonction de politique reçoit le joueur au trait (0 ou 1), le nombre
d'allumettes et les retraits légaux. Elle renvoie une distribution sur ces
retraits ou `None` si la politique est inconnue. Les données de l'arbre
sont aussi accessibles via `arbre.positions` et `arbre.moves`. Des suites
différentes peuvent mener à la même position, qui apparaît alors plusieurs
fois dans l'arbre.

## Dans quel ordre lire le code ?

1. `games/nim.py` : ton moteur existant (retraits de 1 ou 2, dernière prise gagnante).
2. `agents/reinforce.py`, méthode `probabilities` : transforme les scores en probabilités.
3. `choose` : tire un coup et mémorise les probabilités utilisées.
4. `learn` : calcule le gradient et ajuste les scores après le résultat final.
5. `training.py` : fait jouer l'agent et distingue entraînement et évaluation.
6. `human_play.py` gère les coups saisis au terminal et les parties successives.
7. `main.py` lance les expériences ou le mode humain.

Le dossier `claud-O` est conservé. `agents` est utilisé pour les modules Python,
car le tiret du premier nom ne convient pas à un import Python ordinaire.

## Mathématiques de cette version

Pour un état `s` (nombre d'allumettes), on conserve un score `theta[s][a]` par
action légale. Les scores initiaux sont nuls, donc les actions équiprobables.

```text
pi(a | s) = exp(theta[s][a]) / somme_b exp(theta[s][b])
```

Le code soustrait le score maximal avant l'exponentielle pour la stabilité
numérique. Cela ne change pas le résultat mathématique.

Après une partie, pour chaque décision de l'IA et chaque action légale b :

```text
gradient[b] = (1 si b est l'action choisie, sinon 0) - pi(b | s)
theta[s][b] += learning_rate * reward * gradient[b]
```

`reward` vaut +1 si l'IA gagne et -1 si elle perd. Nous utilisons une récompense
uniquement terminale, gamma = 1 et aucune baseline. Les probabilités mémorisées
sont celles de la politique pendant la partie ; toutes les mises à jour arrivent
après la partie. Les coups de l'adversaire ne sont jamais renforcés par erreur.
L'algorithme maximise l'espérance de récompense, avec une estimation bruitée du
gradient à chaque partie. Une victoire peut donc renforcer un mauvais coup.

L'agent ne reçoit ni la formule des multiples de 3 ni le noyau du graphe.
`solve_nim` calcule séparément la référence exacte par récurrence pour l'adversaire
optimal et les mesures. La liste des positions sans coup gagnant est le noyau.
La démonstration et la représentation du graphe restent à rédiger dans le notebook.

## Lire les résultats sans les surinterpréter

- Les taux de victoire concernent une taille, un adversaire et une place précis.
- L'évaluation conserve le tirage stochastique : elle ne choisit pas systématiquement
  le maximum. Son générateur aléatoire est séparé de celui de l'entraînement.
- Une position perdante ne permet pas de battre un adversaire parfait.
- La qualité de politique est la moyenne de la probabilité d'un coup gagnant sur
  tous les états gagnants de 1 à N, avec le même poids pour chaque état. Elle inclut
  les états non visités et les états triviaux à un seul coup légal.
- Depuis 8, le joueur qui commence ne rencontre jamais 7 à son propre tour : cet
  état reste uniforme, même avec un excellent taux de victoire depuis 8.
- Les valeurs d'une seule graine ne suffisent pas à conclure : répéter les expériences.
- Une table sur 8 allumettes ne généralise pas aux états supérieurs : ils sont inconnus.

## Suite du projet

Voir `plan.md`. Restent notamment : départs variés, séries multi-graines,
graphiques, sauvegarde et rechargement de l'agent, auto-jeu, retraits
paramétrables, Chomp et morpion, et rédaction du notebook. L'agent accepte des
états et actions hachables, mais les boucles actuelles sont spécifiques à Nim.
Les autres jeux devront avoir leurs propres règles, états, récompenses et tables.

Sources :
- Sujet du cours, diapositive 56 : apprentissage par renforcement et comparaison au noyau.
- [Ressource de départ : machine à billes pour Nim](https://culturesciencesphysique.ens-lyon.fr/ressource/IA-Nim-1.xml).
- [REINFORCE et dérivation du gradient](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html).

La méthode des billes est une inspiration pédagogique ; l'algorithme implémenté
ici est REINFORCE avec softmax, pas la règle d'ajout/retrait de billes.

## Comparer les rôles et conserver les résultats du rapport

```bash
python main.py --alternate
python experiments.py --matches 8 --episodes 5000 --runs 10 --eval-episodes 1000
```

`main.py` reste une démonstration affichée à l'écran. **`experiments.py` enregistre
les résultats** : un agent neuf pour chaque mode et chaque graine, avec le même
budget de parties, le même taux d'apprentissage et le même adversaire. Le mode
`fixed` commence toujours ; `alternate` commence une partie sur deux. Dix graines
signifient vingt agents entraînés. L'évaluation reste stochastique et séparée pour
chaque rôle et chaque adversaire. À 8 allumettes, perdre en second contre un
adversaire parfait est attendu, même pour une IA parfaite.

Chaque exécution crée un dossier unique dans `results/` (non ignoré par Git),
sans remplacer les résultats précédents :

- `measurements.csv` : mesures avant/après pour chaque graine, mode, rôle et
  adversaire, paramètres, nombre de victoires, qualité de politique et durée.
- `policies.csv` : scores et probabilités finaux de chaque action, visites et
  comparaison à la référence exacte pour chaque état, mode et graine.
- `summary.csv` : moyennes et écarts-types entre graines. Un écart-type n'est
  pas un intervalle de confiance ; il est laissé vide pour une seule graine.
- `metadata.json` : paramètres, conventions, environnement, état Git et empreintes
  du code ; `status=complete` indique que la série est terminée.
- `source/` : copie du code exécuté, car les changements locaux ne sont pas
  nécessairement enregistrés dans un commit.
- `trees/` contient un SVG par mode et par graine après entraînement, avec
  l'agent en première position face à son adversaire d'entraînement.

Les taux sont entre 0 et 1 (0.95 = 95 %), les durées en secondes. Le nom du dossier
et l'horodatage utilisent UTC. Les fichiers de mesures sont réécrits après chaque
agent terminé pour conserver les progrès en cas d'interruption. La qualité de
politique et la durée sont répétées sur les quatre lignes d'évaluation d'un agent :
ne pas traiter ces lignes comme quatre entraînements indépendants.

Les graines identiques rendent les essais reproductibles, mais les trajectoires
peuvent différer entre modes. Le budget est égal en parties, pas nécessairement en
coups ou en secondes. Ces résultats comparent uniquement les configurations testées.
