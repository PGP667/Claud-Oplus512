# Claud-Oplus512 — IA pour le jeu de Nim

Première version de **REINFORCE tabulaire**, sans réseau de neurones et sans
bibliothèque externe. Python 3.9 ou plus récent suffit.

## Lancer une expérience

Depuis la racine du projet :

```bash
python main.py
python main.py --matches 30 --episodes 10000 --learning-rate 0.05 --seed 1
python main.py --matches 8 --opponent optimal --agent-player 1
python -m unittest discover -s tests -v
```

Si nécessaire, remplacer `python` par `python3` ou `.venv/bin/python`.
Le lancement reprend automatiquement le dernier entraînement compatible dans
`results/sessions/`, puis utilise `storage/nim-latest.json` s’il n’y a pas encore
de sauvegarde de session. La politique mise à jour est enregistrée dans le dossier
de résultats de la session, avec une copie supplémentaire à l’emplacement demandé
par `--save-agent`, si fourni.
Ajoute `--fresh-agent` pour repartir de zéro ou `--load-agent storage/ma-politique.json`
pour charger une autre sauvegarde.
Par défaut, l'IA joue toujours le joueur indiqué (0 commence, 1 joue en second).
L'adversaire d'entraînement est fixe : aléatoire par défaut, optimal en option.
L'évaluation avant/après utilise les deux adversaires depuis cette même place,
sans modifier l'agent.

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

Les progrès du mode humain sont sauvegardés dans la politique Nim à la fermeture.
Pour le rapport, il reste à relever quelques parties, en indiquant qui commence,
la position initiale, les coups et le résultat.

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
analyse des graphiques, collecte de sessions humaines, auto-jeu, retraits
paramétrables, Chomp et morpion, et rédaction du notebook. L'agent accepte des
états et actions hachables, mais les boucles actuelles sont spécifiques à Nim.
Les autres jeux devront avoir leurs propres règles, états, récompenses et tables.

Sources :
- Sujet du cours, diapositive 56 : apprentissage par renforcement et comparaison au noyau.
- [Ressource de départ : machine à billes pour Nim](https://culturesciencesphysique.ens-lyon.fr/ressource/IA-Nim-1.xml).
- [REINFORCE et dérivation du gradient](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html).

La méthode des billes est une inspiration pédagogique ; l'algorithme implémenté
ici est REINFORCE avec softmax, pas la règle d'ajout/retrait de billes.

## Comparer les six entraînements et leurs duels

```bash
python main.py experiment --name "Test Nim" --training-player BOTH --matches 8 --episodes 2000 --runs 5 --seed 900
```

La commande entraîne trois méthodes (contre hasard, joueur optimal et auto-jeu) en J1 puis en J2. `--training-player J1` et `--training-player J2` permettent de ne générer qu'une place. La variante courte `python main.py --name "Test Nim" --training-player J2` lance ces trois méthodes sur J2 avec les paramètres par défaut.

`Main.ipynb` charge les douze datasets de progression (six pour 8 allumettes et six pour 16), trace l'évolution de l'entraînement et lit le CSV des duels à 16 allumettes. Les agents sont restés figés pendant ces duels. Chaque sous-dossier de modèle contient aussi un JSON rechargeable par graine, dans `agents/`.

Chaque exécution crée un dossier horodaté dans `results/`, avec six sous-dossiers sous `datasets/` (`J1_random`, `J1_optimal`, `J1_self-play`, puis leurs équivalents J2). Chaque sous-dossier contient les deux CSV :

- `progress.csv` : résultat de chaque partie, winrate cumulé, méthode, place et graine (une ligne par partie).
- `policies.csv` : probabilités et scores finaux par état, action, méthode, place et graine.
- `agents/seed_<seed>.json` : politique finale rechargeable pour chaque répétition.
- `agents/seed_<seed>_tree.svg` : arbre de décisions final de chaque politique, limité à huit coups pour rester lisible.
- `metadata.json` : paramètres du dataset et liste des sauvegardes.

Le dossier principal contient les paramètres. Les courbes et les duels sont agrégés à la demande dans le notebook.

Le notebook affiche aussi les 1 000 premières parties en coupant les CSV complets, compare la probabilité des coups gagnants par état et montre les arbres de Perfect J1 et Self-play J1. Leurs branches adverses indiquent les coups possibles, sans supposer de stratégie adverse.

Les séries à plusieurs graines montrent la variabilité entre entraînements. Le winrate J2 contre le joueur optimal peut rester à 0 % lorsque celui-ci commence sur une position gagnante, même si l'agent apprend à bien jouer depuis d'autres positions.

## Reprendre un entraînement ou lancer l’auto-jeu

Le gestionnaire `training_manager.py` conserve les scores, les visites, le taux
d’apprentissage, le jeu et le nombre de parties dans un fichier JSON versionné.
Les sessions multi-jeux reprennent par défaut la sauvegarde compatible la plus
récente dans `results/sessions/`, puis utilisent `storage/<jeu>-latest.json` en
repli. Elles enregistrent l’agent obtenu dans leur propre dossier de résultats.
`--save-agent` demande aussi une copie à un chemin supplémentaire.

```bash
python main.py play --game nim --mode self-play --rounds 1000
python main.py play --game morpion --mode random --rounds 5000 --eval-games 100
python main.py play --game nim --mode optimal --load-agent storage/nim-latest.json --no-learning --rounds 20
python main.py play --game chomp --fresh-agent --save-agent storage/chomp-v1.json
```

En mode `self-play`, l’IA joue à la place choisie contre une copie de sa politique
figée au début de la partie ; seule la place entraînée apprend. Les modes `random`
et `optimal` entraînent contre l’adversaire aléatoire
ou, pour Nim, contre la stratégie parfaite. Le mode `human` reste sans
apprentissage sauf avec `--learn-human`. `--no-learning` permet de faire jouer
un entraînement chargé sans le modifier contre ces adversaires ou en auto-jeu.
Un entraînement ne se charge qu’avec le
même jeu et les mêmes règles (le nombre de départ de Nim peut changer). Les
fonctions `load_training`, `save_training` et `list_trainings` sont réutilisables
depuis les autres modules Python.

## Faire s’affronter deux entraînements

Le mode `duel` charge deux politiques enregistrées pour le même jeu et les mêmes
règles. Les agents jouent sans apprendre pendant la série ; ils échangent la
place de départ à chaque partie. Les fichiers d’entraînement ne sont pas modifiés.

```bash
python main.py play --game nim --mode duel --load-agent storage/nim-hasard.json --opponent-agent storage/nim-optimal.json --matches 8 --rounds 100
```

Chaque lancement crée un dossier daté dans `results/sessions/`. `matches.csv`
contient le vainqueur, le premier joueur, le nombre de coups et la liste des
mouvements de chaque partie. `summary.json` donne le total des victoires et nuls,
le statut de la série et les deux fichiers comparés. Les deux fichiers JSON des
agents sont copiés sous `agents/`, pour garder les politiques avec le résultat du
duel. `session.jsonl` conserve aussi les événements détaillés de la session.
