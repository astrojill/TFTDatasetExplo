# Plan de la soutenance (10 minutes)

**Format (TP6) :** 10 minutes de présentation, puis 1 ou 2 questions techniques et métier de l'enseignant.
**Support :** le PowerPoint *TFT Placement Predictor Soutenance* (16 slides + 2 annexes). Les notes de chaque slide commencent par « Qui parle : … » avec la durée.
**Règle d'or :** les recommandations métier sont « le plus important » selon le TP6. On leur garde du temps, même si on doit couper ailleurs.

Talulah et Philippe présentent les parties données et méthode, qui ne demandent pas de connaître le jeu. Kevin et Rémi présentent les parties qui touchent au jeu et aux modèles.

| # | Slide | Qui | Durée |
|---|---|---|---|
| 1 | TFT Placement Predictor (titre, rôles) | Rémi | 0:20 |
| 2 | Teamfight Tactics en 30 secondes | Rémi | 0:30 |
| 3 | La question métier | Kevin | 0:40 |
| 4 | Les données (API Riot) | Rémi | 0:40 |
| 5 | Le nettoyage, étape par étape | Philippe | 0:50 |
| 6 | Objets et niveau vont de pair avec une bonne place | Talulah | 0:40 |
| 7 | Les unités 3 étoiles font la différence | Talulah | 0:30 |
| 8 | Méthode : séparer par partie, pas par ligne | Philippe | 0:40 |
| 9 | Gradient Boosting : environ 1 place d'erreur | Kevin | 0:50 |
| 10 | On classe les 8 prédictions de chaque partie | Kevin | 0:40 |
| 11 | Niveau, unités 3 étoiles et objets dominent | Rémi | 0:40 |
| 12 | Les 8 compositions de la méta | Talulah | 0:15 |
| 13 | Ce que les chiffres veulent dire (KPI métier) | Talulah | 0:50 |
| 14 | Ce que ça change pour les joueurs (recommandations) | Kevin | 0:40 |
| 15 | Limites et pistes | Philippe | 0:30 |
| 16 | Merci ! Des questions ? | Rémi | 0:10 |
| | **Total** | | **9:25** |
| A1 | Annexe : les variables | Kevin ou Rémi | si question |
| A2 | Annexe : contrôle de la survie | Kevin ou Rémi | si question |

Temps de parole : Kevin 2:50, Rémi 2:20, Talulah 2:15, Philippe 2:00.

## Les 4 questions du TP6, et où on y répond

| Question | Slides |
|---|---|
| 1. Le problème de départ | 3 |
| 2. Le meilleur modèle et ses performances | 9 et 10 |
| 3. Ce qu'il faut faire concrètement | 13 et 14 |
| 4. Ce que le modèle fait mal | 15 (places du milieu, plateau vu à l'élimination, un seul patch) |

---

# Questions probables de l'enseignant

**Pourquoi séparer par partie plutôt qu'au hasard ?** (slide 8)
Les 8 joueurs d'une partie se partagent les places 1 à 8. S'ils étaient répartis entre l'entraînement et le test, le modèle pourrait déduire certaines places du test à partir des autres joueurs de la même partie, et son score serait faussement bon.

**Le niveau, ce n'est pas tricher ?** (annexe A2)
En partie, car un joueur qui survit plus longtemps monte plus de niveaux. C'est pour ça qu'on a testé le modèle sans `level` ni `game_length_s` : l'erreur passe seulement de 1,01 à 1,05.

**Pourquoi la précision, le rappel et le F1 sont-ils identiques ?** (slide 10)
Dans chaque partie, il y a exactement 4 joueurs prédits top 4 et 4 joueurs réellement top 4. Chaque faux positif est donc compensé par un faux négatif.

**Pourquoi le Gradient Boosting si la régression linéaire fait presque aussi bien ?** (slide 9)
Il est le plus précis, et c'est ce qui compte pour un site qui affiche une place attendue. Pour expliquer pourquoi un plateau est bon, la régression linéaire reste un bon choix, mais ses prédictions peuvent sortir de l'intervalle 1 à 8.

**Qu'est-ce que le modèle fait mal ?** (slide 15)
Les places du milieu : il trouve la place exacte dans 33 à 37 % des cas pour les places 3 à 6, contre 62 % pour la 1re et 65 % pour la 8e. Mais il se trompe rarement de plus d'une place (71 à 78 % à une place près).

**Vos données sont-elles en open data ?**
L'API de Riot est publique et gratuite, mais il faut une clé. Nous avons collecté les données nous-mêmes, puis publié le fichier anonymisé dans ce dépôt.

**Remplacer les valeurs manquantes par la médiane, ça ne fausse pas les données ?** (slide 5)
Les trous concernent uniquement les joueurs dont le rang est inconnu. Le modèle peut les repérer grâce à la colonne `ladder_tier` encodée, qui indique quand le rang est inconnu.

**Pourquoi ne pas avoir utilisé les augments (bonus choisis pendant la partie) ?**
Ils ne sont pas dans les données renvoyées par l'API pour ce set. *À confirmer par Kevin ou Rémi avant la soutenance.*
