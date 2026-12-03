# Plan de travail — Apprentissage par renforcement au jeu de Nim

## 1. But du projet

**Problématique proposée : dans quelles conditions un agent apprenant par récompenses et pénalités retrouve-t-il une stratégie optimale au jeu de Nim ?**

L'objectif est de relier trois éléments : une analyse mathématique du jeu, une implémentation Python et des expériences permettant de comparer la stratégie apprise à une référence exacte.

Ce document est un plan de travail proposé. Les cases servent à suivre l'avancement ; elles ne constituent pas une grille officielle de notation.

## 2. Ce que demande le professeur

Source : `Presentation_modelisation.pdf`, diapositives numérotées 3–4, 56 et 58–60. La diapositive 56 se trouve à la page 60 du fichier PDF.

### Cadre général indiqué dans le support

- Projet de groupe mêlant mathématiques et implémentation.
- Sujet à faire valider par l'enseignant ; groupes essentiellement de quatre étudiants du même TD et au plus deux groupes sur un même sujet dans un TD.
- Implémentation en **Python**.
- Rapport sous forme de **Jupyter Notebook**.
- Soutenance avec support visuel et démonstration, d'une durée de **15 minutes**.
- Rapport et soutenance évaluables indépendamment : chacun doit être compréhensible sans consulter l'autre.
- Présentation du raisonnement, des difficultés, des solutions et d'une analyse critique des résultats.
- Investissement continu pendant le projet.
- Enveloppe annoncée : **20 heures**, dont 12 heures encadrées et 8 heures en autonomie.
- Soutenance indiquée au **14 décembre** ; rapport à remettre quelques jours avant. Confirmer les dates exactes et modalités sur AMeTICE.

### Axes indiqués pour le sujet Nim

- Apprentissage par renforcement avec paramètres variables.
- Apprentissage contre un humain.
- Apprentissage contre une machine.
- Comparaison avec la recherche du noyau du graphe.
- Application à d'autres jeux, par exemple morpion ou Chomp.

**À valider avec l'enseignant :** traiter les trois premiers modes/comparaisons sur Nim comme cœur du projet, et considérer l'application à un autre jeu comme une extension. Le support mentionne cette dernière, sans préciser si tous les axes sont obligatoires.

## 3. Périmètre proposé

### Version de départ

- Un seul tas contenant initialement 8 allumettes.
- Deux joueurs jouent alternativement.
- À chaque tour, on retire 1 ou 2 allumettes, sans dépasser le nombre restant.
- Le joueur qui prend la dernière allumette gagne.
- L'agent apprend par REINFORCE tabulaire, avec une politique softmax, sans réseau de neurones. La méthode des billes reste une référence pédagogique.

### Paramètres à rendre modifiables

- Nombre initial d'allumettes, noté N.
- Ensemble des retraits autorisés, noté S, par exemple {1, 2} ou {1, 2, 3}.
- Scores initiaux, taux d'apprentissage et récompenses terminales.
- Type d'adversaire, nombre de parties et joueur qui commence.
- Graine aléatoire, pour reproduire une expérience.

Pour garder les règles simples, les ensembles S étudiés contiendront 1. On conserve la règle « prendre la dernière fait gagner » pendant toute l'étude principale.

### À garder pour la fin

Un autre jeu, une interface graphique élaborée, un second algorithme d'apprentissage ou une variante où prendre la dernière fait perdre. Ces ajouts ne doivent pas retarder l'analyse mathématique et les expériences.

## 4. Étape 1 — Comprendre et formaliser le jeu

- [ ] Lire la ressource et jouer quelques parties à la main.
- [ ] Écrire les règles exactes, y compris les coups interdits et la fin de partie.
- [ ] Définir l'état n et les actions légales A(n) = {a dans S : a ≤ n}.
- [ ] Expliquer la transition n → n − a, puis le changement de joueur.
- [ ] Distinguer jeu déterministe et choix aléatoires de l'agent.
- [ ] Définir une stratégie et ce que signifie « jouer optimalement ».

**Résultat attendu :** une section courte du notebook, avec un exemple de partie et des notations cohérentes.

## 5. Étape 2 — Construire la référence mathématique

### Positions gagnantes et perdantes

On se place toujours du point de vue du joueur dont c'est le tour. La position terminale 0 est perdante pour ce joueur.

- Une position est gagnante s'il existe un coup menant à une position perdante.
- Une position est perdante si tous les coups légaux mènent à des positions gagnantes.

En notant G(n) le caractère gagnant de la position :

```text
G(0) = faux
G(n) = il existe a dans A(n) tel que G(n − a) = faux
```

- [ ] Établir à la main le tableau des positions de 0 à 8.
- [ ] Démontrer que, pour S = {1, 2}, les positions perdantes sont les multiples de 3.
- [ ] Expliquer pourquoi partir d'une position gagnante ne suffit pas : il faut ensuite choisir les bons coups.
- [x] Programmer le calcul des positions par ordre croissant de n.
- [x] Pour chaque position gagnante, conserver les actions menant à une position perdante.
- [ ] Si le temps le permet, démontrer la généralisation aux retraits de 1 à k : multiples de k + 1.

### Graphe et noyau

Construire le graphe orienté dont les sommets sont les états de 0 à N et les arcs les coups légaux. Il est sans cycle, car le nombre d'allumettes diminue strictement.

Pour l'orientation « position actuelle → position suivante », le noyau K vérifie :

1. Aucun arc ne relie deux sommets de K.
2. Tout sommet hors de K possède au moins un arc vers K.

- [ ] Dessiner le graphe pour N = 8.
- [ ] Identifier K comme l'ensemble des positions perdantes, incluant 0.
- [ ] Justifier les deux propriétés à partir de la définition gagnante/perdante.
- [ ] Expliquer comment le noyau permet de choisir un coup optimal.
- [ ] Distinguer le graphe des états de l'arbre des parties : plusieurs chemins peuvent atteindre le même état.
- [ ] Donner le coût du calcul : O(N × |S|) en temps et O(N) en mémoire pour les seuls statuts gagnant/perdant.

**Résultat attendu :** une démonstration comprise par tous les membres, un graphe lisible et un adversaire de référence exact.

## 6. Étape 3 — Modéliser l'apprentissage

### Choix retenu le 26 novembre : REINFORCE tabulaire

On conserve des scores réels theta(n, a), transformés en probabilités par softmax :

```text
pi(a | n) = exp(theta(n, a)) / somme_b exp(theta(n, b))
```

À la fin de chaque partie, pour les seules décisions de l'IA, on applique :

```text
theta(n, b) += alpha * G * (1[b = action choisie] - pi(b | n))
```

G vaut +1 pour une victoire et -1 pour une défaite. Première version :
récompense terminale, gamma = 1, sans baseline. Les probabilités sont mémorisées
pendant la partie, puis les gradients sont additionnés avant la mise à jour.

- [x] Initialiser les scores à zéro : politique uniforme sur les actions légales.
- [x] Implémenter un softmax stable numériquement.
- [x] Mémoriser état, actions légales, probabilités et action choisie.
- [x] Mettre à jour avec le gradient après le résultat final.
- [x] Vérifier le gradient par comparaison à une dérivée numérique.
- [ ] Expliquer et démontrer la formule dans le notebook.
- [ ] Étudier l'effet du taux d'apprentissage et de la taille du jeu.
- [ ] Si nécessaire, étudier une baseline pour réduire la variance, après la version simple.

### Points à discuter

- Une victoire peut renforcer un mauvais coup si l'adversaire commet une erreur.
- Le résultat terminal ne permet pas d'identifier parfaitement la responsabilité de chaque coup.
- Les états peu visités restent mal appris, les états inconnus restent uniformes.
- Des probabilités très faibles peuvent limiter l'exploration.
- Une série d'expériences ne constitue pas une preuve générale de convergence.
- Un entraînement à 8 allumettes ne généralise pas automatiquement à 10 000.

Ne pas ajouter un tirage epsilon-greedy à cette mise à jour sans revoir sa
justification : REINFORCE utilise les probabilités de la politique qui joue.

**Résultat attendu :** un algorithme explicable avec un exemple numérique et
une dérivation mathématique, complétés par une analyse expérimentale.

## 7. Étape 4 — Implémenter et vérifier

### Composants à séparer

- Moteur du jeu : actions légales, transition et vainqueur.
- Joueur humain : saisie et validation des coups.
- Joueur aléatoire : tirage uniforme parmi les coups légaux.
- Joueur optimal : choix d'un coup vers le noyau quand c'est possible ; sinon choix légal documenté.
- Agent apprenant : scores, softmax, tirage, historique et gradient.
- Entraînement : parties et mises à jour.
- Évaluation : parties sans mise à jour des poids.
- Collecte des mesures et graphiques.

### Vérifications utiles

- [ ] À n = 1, seul le retrait de 1 est autorisé.
- [ ] Un coup ne rend jamais n négatif et une partie finit toujours.
- [ ] Le dernier joueur à retirer une allumette est bien déclaré gagnant.
- [ ] La référence retrouve les multiples de 3 pour S = {1, 2}.
- [x] Les probabilités sont valides et leur somme vaut 1.
- [x] Le signe des récompenses et le calcul du gradient sont vérifiés.
- [x] Les scores nuls donnent une politique uniforme, et les grands scores sont traités sans débordement de l’exponentielle.
- [x] L'évaluation laisse les scores, les visites et le générateur d'entraînement inchangés.
- [x] Une même configuration avec la même graine reproduit les résultats.

Pour l'apprentissage contre une autre machine apprenante, commencer par deux agents distincts et mettre à jour chacun selon son résultat. Laisser la variante avec une table partagée pour une éventuelle extension.

## 8. Étape 5 — Réaliser les expériences

### Protocole commun

- [ ] Définir la configuration de référence avant de comparer les variantes.
- [ ] Réinitialiser l'agent au début de chaque entraînement indépendant.
- [ ] Enregistrer les performances à plusieurs étapes de l'entraînement.
- [ ] À chaque étape, figer les scores pendant l'évaluation.
- [ ] Évaluer contre les mêmes adversaires fixes pour comparer équitablement les agents.
- [ ] Répéter avec plusieurs graines : commencer par 20 entraînements indépendants, puis ajuster au temps disponible.
- [ ] Présenter moyenne et dispersion entre entraînements, en précisant ce que représentent les bandes des graphiques.
- [ ] Noter qui commence et si la position initiale est gagnante ou perdante.

### Expériences prioritaires

| Expérience | Question | Comparaison proposée |
|---|---|---|
| Apprentissage initial | L'agent progresse-t-il ? | Avant/après entraînement contre un joueur aléatoire |
| Adversaire d'entraînement | Contre qui apprend-il le mieux ? | Aléatoire, optimal, autre agent apprenant |
| Pas du gradient | Quel effet a le taux d’apprentissage ? | Quelques valeurs de alpha, les autres paramètres étant fixés |
| Paramètres du jeu | Les conclusions changent-elles avec les règles ? | Plusieurs N, puis S = {1, 2, 3} |
| Interaction humaine | Le mécanisme est-il observable en pratique ? | Quelques parties commentées, sans prétendre en tirer une conclusion statistique |

Éviter de croiser tous les paramètres dès le départ. Faire varier un facteur à la fois autour de la configuration de référence.

### Mesures à conserver

1. **Taux de victoire** contre un adversaire et dans une configuration initiale explicitement définis.
2. **Probabilité de choisir un coup optimal** dans chaque position gagnante, obtenue en additionnant les probabilités des actions vers le noyau.
3. **Évolution des scores ou probabilités** sur quelques états représentatifs.
4. **Nombre de visites par état**, pour expliquer ce que l'agent a eu l'occasion d'apprendre.

Une moyenne de la deuxième mesure sur les positions gagnantes est possible, en précisant si chaque état compte autant. Dans les positions perdantes, aucun coup ne garantit la victoire contre un adversaire parfait : ne pas y inventer un unique « bon coup ».

### Pièges d'interprétation

- Un agent optimal peut perdre systématiquement s'il commence dans une position perdante contre un adversaire optimal.
- Deux agents qui progressent ensemble peuvent conserver un taux de victoire proche de 50 % l'un contre l'autre.
- Un bon score depuis N = 8 ne prouve pas que toutes les positions sont bien apprises.
- Une table entraînée jusqu'à N = 8 n'a rien appris sur les états supérieurs à 8. Comparer plusieurs tailles implique de préciser si l'on réentraîne l'agent.

**Résultat attendu :** trois ou quatre figures lisibles, chacune accompagnée d'une question, du protocole, d'une observation et d'une interprétation prudente.

## 9. Structure du notebook à rendre

1. **Introduction** : contexte, problématique et périmètre.
2. **Règles et formalisation** : états, actions, stratégies et hypothèses.
3. **Résolution mathématique** : démonstration, graphe, noyau et référence exacte.
4. **Modèle d'apprentissage** : probabilités, mises à jour, conventions et limites.
5. **Implémentation** : organisation et vérifications importantes, avec explications avant les blocs de code.
6. **Protocole expérimental** : paramètres, répétitions et mesures.
7. **Résultats et discussion** : graphiques commentés et comparaison avec la théorie.
8. **Difficultés rencontrées** : problèmes réels, solutions et conséquences éventuelles.
9. **Conclusion** : réponse à la problématique, limites et prolongements.
10. **Sources et contributions** : références utilisées et répartition du travail.

### Vérification avant remise

- [ ] Redémarrer le noyau Jupyter et exécuter toutes les cellules dans l'ordre.
- [ ] Supprimer les chemins propres à un ordinateur et les dépendances inutiles.
- [ ] Indiquer comment lancer le projet et reproduire les expériences.
- [ ] Vérifier titres, axes, unités, légendes et taille du texte des figures.
- [ ] Vérifier que chaque conclusion s'appuie sur un résultat présenté.
- [ ] Distinguer clairement démonstration mathématique, observation expérimentale et hypothèse.
- [ ] Citer les ressources et signaler les adaptations de code éventuelles.
- [ ] Relire le notebook sans les diapositives : il doit se suffire à lui-même.

## 10. Préparer la soutenance de 15 minutes

Répartition indicative, à ajuster selon les consignes sur le temps de questions :

| Durée | Contenu |
|---|---|
| 2 min | Problématique, règles et exemple |
| 4 min | Positions gagnantes/perdantes, démonstration et noyau |
| 3 min | Apprentissage et évolution des probabilités |
| 3 min | Expériences principales et interprétation |
| 2 min | Démonstration du programme |
| 1 min | Réponse à la problématique et limites |

- [ ] Préparer une démonstration courte, avec un agent déjà entraîné.
- [ ] Prévoir des résultats enregistrés si la démonstration en direct échoue.
- [ ] Faire une répétition chronométrée.
- [ ] S'assurer que chaque membre sait expliquer la démonstration mathématique et le protocole.
- [ ] Préparer les réponses à : « Pourquoi est-ce de l'apprentissage ? », « Pourquoi peut-il encore perdre ? », « Comment mesurez-vous un bon choix ? » et « Que gagne-t-on par rapport au calcul exact ? ».

## 11. Organisation dans l'enveloppe de 20 heures

Budget indicatif pour organiser le projet, à adapter au fonctionnement du groupe et aux séances ; ce n'est pas une prescription du professeur.

| Bloc | Budget | Livrable vérifiable |
|---|---:|---|
| Lecture, périmètre et validation | 1 h | Problématique et règles fixées |
| Mathématiques et graphe | 4 h | Démonstration, graphe et référence exacte |
| Moteur de jeu et joueurs de référence | 3 h | Parties correctes et mode humain |
| Agent apprenant et vérifications | 4 h | Entraînement fonctionnel et expliqué |
| Expériences et graphiques | 4 h | Comparaisons reproductibles et commentées |
| Finalisation du notebook | 2 h | Exécution complète et relecture |
| Diapositives et répétition | 2 h | Présentation chronométrée |
| **Total** | **20 h** | |

Rédiger le notebook et noter les difficultés au fil du travail : les deux heures de finalisation ne suffiront pas pour tout écrire depuis zéro.

Pour quatre personnes, attribuer un responsable à chacun des axes mathématiques, jeu/référence, apprentissage et expériences/rédaction. Faire relire chaque partie par un autre membre et partager la compréhension du projet. Définir ensemble les interfaces entre composants avant de répartir le code.

## État du code au 26 novembre 2026

Première version opérationnelle, sans considérer le projet comme terminé :

Mise à jour : mode d'entraînement avec alternance des rôles et comparaison
multi-graines disponibles dans `experiments.py`. Résultats, paramètres et code
conservés sous `results/`, avec évaluation séparée par rôle et adversaire.
Les graphiques et leur analyse restent à réaliser.

- `games/nim.py` : moteur existant conservé.
- `agents/reinforce.py` : agent tabulaire indépendant des règles de Nim.
- `training.py` : apprentissage contre adversaire fixe aléatoire ou optimal,
  évaluation sans apprentissage et résolution exacte par récurrence.
- `main.py` : expérience avant/après paramétrable depuis le terminal.
- `tests/test_reinforce.py` : vérifications du gradient, de la reproductibilité,
  des récompenses et de l'évaluation ; essai d'exécution à 10 000 allumettes.
- `README.md` : commandes et explications de la première version.

Le mode humain est disponible dans le terminal. On peut enchaîner des parties
avec un agent préentraîné ou neuf et activer l'apprentissage après chaque partie.
Chaque lancement de `main.py` produit un journal dans `results/sessions/` avec
sa configuration et ses résultats, ainsi que les coups pour les parties humaines.
Il reste à collecter et commenter quelques parties humaines dans le rapport.

Restent à construire : graphiques et analyse des expériences multi-graines, tailles de départ variées,
rechargement de l'agent, auto-jeu, retraits paramétrables,
Chomp et morpion. Le notebook, les démonstrations et la soutenance restent à rédiger.
Un essai d'exécution à 10 000 allumettes n'est pas une validation de l'apprentissage.

## 12. Ordre des prochaines actions

- [ ] Confirmer le groupe, les échéances et le périmètre avec l'enseignant, notamment la place d'un autre jeu.
- [ ] Fixer les notations et les règles de départ.
- [ ] Résoudre à la main les positions de 0 à 8 et dessiner le graphe.
- [ ] Créer le squelette du notebook avec les sections prévues.
- [x] Programmer le moteur et la référence exacte.
- [x] Ajouter l'apprentissage et lancer une première comparaison sur plusieurs graines à 8 allumettes.
- [x] Ajouter un mode humain et les journaux de session.
- [ ] Analyser la comparaison déjà sauvegardée et tracer les premiers graphiques.
- [ ] Évaluer la politique à plusieurs étapes et collecter quelques parties humaines.
- [ ] Comparer plusieurs tailles et taux d'apprentissage, puis ajouter les retraits paramétrables.
- [ ] Préparer la démonstration et la soutenance de 15 minutes.

**Critère de réussite proposé :** pouvoir expliquer pourquoi une stratégie gagne, comment l'agent modifie ses choix et dans quelle mesure les résultats expérimentaux se rapprochent de cette stratégie.

## Sources

- Support du cours : Morgan Morancey, *Modélisations Mathématiques*, 2026, notamment diapositives 3–4, 56 et 58–60.
- Olivier Druet et Delphine Chareyron, [Intelligence artificielle et jeu de Nim (1/2) — Fonctionnement de l'apprentissage par renforcement](https://culturesciencesphysique.ens-lyon.fr/ressource/IA-Nim-1.xml), Culture Sciences Physique, 20 février 2023.
