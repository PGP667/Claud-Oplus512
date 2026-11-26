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
graphiques, sauvegarde des sessions humaines, auto-jeu, retraits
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

Les taux sont entre 0 et 1 (0.95 = 95 %), les durées en secondes. Le nom du dossier
et l'horodatage utilisent UTC. Les fichiers de mesures sont réécrits après chaque
agent terminé pour conserver les progrès en cas d'interruption. La qualité de
politique et la durée sont répétées sur les quatre lignes d'évaluation d'un agent :
ne pas traiter ces lignes comme quatre entraînements indépendants.

Les graines identiques rendent les essais reproductibles, mais les trajectoires
peuvent différer entre modes. Le budget est égal en parties, pas nécessairement en
coups ou en secondes. Ces résultats comparent uniquement les configurations testées.
