# Fiche Projet 1 : Lancement & Cadrage

**Module :** Data Mining B3 (2025-2026)
**Groupe :** Talulah Charles · Kevin Nguyen · Philippe Peng · Rémi Paillaud-Iwabuchi

---

## Nom du projet

**TFT Placement Predictor : qu'est-ce qui fait gagner une partie de Teamfight Tactics à haut niveau ?**

## Lien vers le dataset

- **Source :** API publique de Riot Games (TFT-MATCH-V1 et TFT-LEAGUE-V1) : <https://developer.riotgames.com/apis>
- **Collecte :** parties classées (queue 1100) des joueurs **Grandmaster et Challenger** des serveurs **EUW et NA** sur les dernières 24 h, puis des joueurs **Master** dans un second temps.
- **Fichier de travail :** `tft_dataset_clean.csv`, où chaque ligne correspond à un joueur dans une partie (8 lignes par partie). Il contient **4 182 parties classées, soit 33 456 lignes et 115 colonnes** (19 336 lignes EUW et 14 120 NA, parties jouées entre le 11/11/2026 à 00h34 et le 12/11/2026 à 00h34, heure de Paris). Le fichier est sous la limite de **50 000 lignes**. Si nous ajoutons des données plus tard, le script tirera au hasard jusqu'à 6 250 parties complètes, en gardant toujours les 8 joueurs d'une même partie.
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
- _À compléter : lien Kaggle si le dataset y est publié._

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
2. **Random Forest Regressor** et **Gradient Boosting** (XGBoost ou LightGBM), comparés sur la **MAE**, la **RMSE** et le **R²**.

En complément, nous ferons du **clustering** (K-Means sur les colonnes unités/traits) pour retrouver automatiquement les grandes compositions jouées (« méta ») et comparer leur place moyenne.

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

Les données brutes (`data/`) et les fichiers complets non anonymisés ne sont pas publiés dans le dépôt.
