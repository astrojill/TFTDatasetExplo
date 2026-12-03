# TFT Placement Predictor

**Projet fil rouge Data Mining B3 (2025-2026)**
**Groupe :** Talulah Charles · Kevin Nguyen · Philippe Peng · Rémi Paillaud-Iwabuchi

**Livrables :** le notebook [`TFT_Data_Mining.ipynb`](TFT_Data_Mining.ipynb) (exécutable sur Colab) et la présentation orale.

## Répartition des rôles

| Rôle | Responsable |
|---|---|
| Collecte des données (API Riot) | Rémi |
| Exploration et nettoyage (Phase II) | Talulah, Philippe |
| Modélisation et évaluation (Phase III) | Kevin, Rémi |
| Interprétation métier et soutenance | Tout le groupe |

---

# Fiche projet (Phase I : lancement et cadrage)

---

## Nom du projet

**TFT Placement Predictor : qu'est-ce qui fait gagner une partie de Teamfight Tactics à haut niveau ?**

## Lien vers le dataset

- **Fichier :** [`Dataset/tft_dataset_clean.csv`](Dataset/tft_dataset_clean.csv), publié dans ce dépôt.
- **Source :** API publique de Riot Games (TFT-MATCH-V1 et TFT-LEAGUE-V1) : <https://developer.riotgames.com/apis>
- **Collecte :** parties classées (queue 1100) des joueurs **Grandmaster et Challenger** des serveurs **EUW et NA** et **Master** sur 24 h, ainsi que leurs adversaires.
- **Fichier de travail :** `Dataset/tft_dataset_clean.csv`, où chaque ligne correspond à un joueur dans une partie (8 lignes par partie). Il contient **4 182 parties classées, soit 33 456 lignes et 115 colonnes** (19 336 lignes EUW et 14 120 NA, parties jouées entre le 11/11/2026 à 00h34 et le 12/11/2026 à 00h34, heure de Paris). Le fichier est sous la limite de **50 000 lignes**. Si nous ajoutons des données plus tard, le script tirera au hasard jusqu'à 6 250 parties complètes, en gardant toujours les 8 joueurs d'une même partie.
- **Répartition des rangs :** 1 116 lignes Challenger, 3 324 Grandmaster, 18 543 Master et 10 473 adversaires dont le rang est inférieur à Master ou inconnu. Les données brutes complètes sont conservées à part dans `tft_dataset_participants.csv` et `data/raw/`.
- **Scripts :** `fetch_matches.py` (collecte via l'API) et `build_dataset.py` (mise à plat en tableau et nettoyage).

### Nettoyage appliqué au fichier de travail

| Étape | Raison |
|---|---|
| Identifiants joueurs (`puuid`) et parties anonymisés (`player_00001`, `game_00001`) | Protection des données personnelles. Nous gardons la possibilité de regrouper les lignes par joueur ou par partie. |
| Suppression des variables qui fuient le résultat | `last_round`, `players_eliminated`, `time_eliminated_s` et `total_damage_to_players` dépendent du moment où le joueur est éliminé, et `top4` et `win` sont calculés à partir de la cible. |
| Suppression des unités et traits rares (présents sur moins de 1 % des plateaux) | Ces colonnes sont presque toujours à 0 et ajoutent surtout du bruit. |
| Suppression des colonnes constantes (`game_version`, `set_number`…) | Elles n'apportent aucune information au modèle. |
| Valeurs manquantes conservées volontairement | `league_points` est vide pour les adversaires dont le rang n'est pas connu. Nous traiterons ces valeurs dans le notebook (imputation ou indicateur). |

## Problème métier

Teamfight Tactics est un jeu de stratégie en ligne. Chaque partie oppose 8 joueurs, qui composent une équipe d'unités, l'équipent d'objets et activent des synergies (« traits »). Finir dans le **top 4** fait gagner des points de classement, et finir dans le bottom 4 en fait perdre.

Nous cherchons à **comprendre et prédire la place finale d'un joueur (de 1 à 8)** chez les meilleurs joueurs, à partir de facteurs comme : composition finale, niveau, synergies actives, nombre d'unités 3 étoiles, objets, économie (or restant), etc.

**Pour qui ?** Les joueurs et coachs qui veulent savoir quelles compositions et décisions marchent réellement à haut niveau, ainsi que les sites de statistiques TFT qui pourraient recommander des compositions selon la place moyenne qu'elles obtiennent.

## Variable cible

**`placement`** : la place finale du joueur dans la partie, un entier de 1 (victoire) à 8. En TFT, la place moyenne (*average placement*) est l'indicateur de référence de la force d'une composition.

**Variables explicatives :** `level`, `gold_left`, `n_units`, `n_items`, `n_three_star`, `board_cost`, `n_active_traits`, une colonne par unité (`unit_<nom>` = nombre d'étoiles, 0 si l'unité est absente), une colonne par trait (`trait_<nom>` = palier actif), `ladder_tier`, `league_points`, `region` et `game_length_s`.

> ⚠️ `level` et `game_length_s` sont partiellement liés à la durée de survie du joueur : un joueur qui reste plus longtemps en jeu monte plus de niveaux. Nous mesurerons leur effet en entraînant le modèle avec et sans ces variables.

## Type de tâche

**Régression** : prédire `placement` (de 1 à 8). Modèles envisagés :

1. **Régression linéaire** (ou Ridge) comme référence interprétable,
2. **Random Forest Regressor** et **Gradient Boosting** (`HistGradientBoostingRegressor` de scikit-learn), comparés sur la **MAE**, la **RMSE** et le **R²**.

En complément, nous ferons du **clustering** (K-Means sur la présence de chaque unité) pour retrouver automatiquement les grandes compositions jouées (« méta ») et comparer leur place moyenne.

---

# Résultats (Phases II et III)

| Modèle | MAE test | R² test | Place exacte | Top 4 bien prédit |
|---|---|---|---|---|
| Référence (prédit toujours 4,5) | 2,00 | 0,00 | 12,5 % (hasard) | 50 % (hasard) |
| Régression linéaire | 1,13 | 0,62 | 40,0 % | 85,0 % |
| Random Forest | 1,09 | 0,65 | 40,5 % | 84,3 % |
| **Gradient Boosting (retenu)** | **1,01** | **0,68** | **43,5 %** | **86,5 %** |

- Séparation train 70 % / test 30 % **par partie**, pour que les 8 joueurs d'une partie restent du même côté.
- Le niveau, le nombre d'unités 3 étoiles et le nombre d'objets expliquent l'essentiel de la place.
- Clustering K-Means (K = 8) : la composition Riftbeast a la meilleure place moyenne (4,26, 54 % de top 4), Flora Fatalis / Summoner la pire (4,77, 45 %).
- Conclusion métier, KPI et limites : dernière partie du notebook.

---

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `Dataset/tft_dataset_clean.csv` | Le fichier de travail : 33 456 lignes, 115 colonnes, identifiants anonymisés. |
| `TFT_Data_Mining.ipynb` | Notebook complet : Phase II (exploration, nettoyage, séparation 70/30), Phase III (modélisation et évaluation), clustering, conclusion. |
| `datasetexplo.ipynb` | Première exploration du dataset. |
| `fetch_matches.py` | Collecte des parties via l'API Riot (clé dans un fichier `.env`, non versionné). |
| `build_dataset.py` | Transforme les parties brutes en tableau et produit le fichier nettoyé. |
| `make_notebook.py` | Régénère `TFT_Data_Mining.ipynb`. |
| `SOUTENANCE.md` | Plan de la soutenance de 10 minutes : les 16 slides du PowerPoint, qui parle, durées, questions probables. |

Les données brutes (`data/`) et les fichiers complets non anonymisés ne sont pas publiés dans le dépôt.
