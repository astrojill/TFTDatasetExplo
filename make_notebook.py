"""Generates TFT_Data_Mining.ipynb (French, Colab-ready)."""
import sys
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# TFT Placement Predictor
### Projet Fil Rouge Data Mining B3 (2025-2026)

**Groupe :** Talulah Charles · Kevin Nguyen · Philippe Peng · Rémi Paillaud-Iwabuchi

**Question métier :** chez les meilleurs joueurs de Teamfight Tactics (Challenger, Grandmaster, Master ; serveurs EUW et NA), quels éléments du plateau final expliquent la **place finale (1 à 8)** d'un joueur ?

| Rôle | Responsable |
|---|---|
| Collecte des données (API Riot) | Rémi |
| Exploration et nettoyage (Phase II) | Talulah, Philippe |
| Modélisation et évaluation (Phase III) | Kevin, Rémi |
| Interprétation métier et soutenance | Tout le groupe |

Le notebook suit la méthode CRISP-DM : Phase I (compréhension du métier, voir la fiche projet), **Phase II (exploration et préparation des données)**, puis **Phase III (modélisation et évaluation)**.
""")

md("""
## 0. Rappel du jeu (pour les non-joueurs)

- Une partie oppose **8 joueurs**. Chacun achète des **unités** (coût de 1 à 5 pièces d'or) et les place sur un plateau, puis les plateaux s'affrontent automatiquement à chaque round. Le dernier joueur en vie gagne.
- Trois copies d'une unité donnent une version **2 étoiles**, et trois unités 2 étoiles une version **3 étoiles**.
- Chaque unité possède des **traits**. Avec assez d'unités du même trait, on active un bonus (un palier).
- Certaines unités ne sont pas des champions mais des **monstres neutres** de League of Legends (Krug, Sentinel, Brambleback, Murkwolf…). Elles appartiennent au trait **Riftbeast**.
- Le **niveau** du joueur fixe le nombre d'unités qu'il peut poser sur le plateau. On peut aussi équiper les unités d'**objets**.
- **Placement** : place finale de 1 (victoire) à 8. Finir dans le top 4 fait gagner des points de classement.
""")

md("# Phase II : Exploration et préparation des données")
md("## 1. Chargement")
code("""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

pd.set_option("display.max_columns", 40)
plt.rcParams["figure.figsize"] = (9, 4)

CSV = "tft_dataset_clean.csv"
if os.path.exists(os.path.join("Dataset", CSV)):  # structure du dépôt GitHub
    CSV = os.path.join("Dataset", CSV)
if not os.path.exists(CSV):
    # Sur Colab : choisir le fichier tft_dataset_clean.csv dans la fenêtre d'upload
    from google.colab import files
    files.upload()

# keep_default_na=False : sinon pandas lit la région "NA" (Amérique du Nord) comme une valeur manquante !
df = pd.read_csv(CSV, keep_default_na=False, na_values=[""], low_memory=False)
print(f"{df.shape[0]} lignes, {df.shape[1]} colonnes, {df['match_id'].nunique()} parties")
df.head()
""")

md("## 2. Structure et statistiques descriptives")
code("""
base_cols = [c for c in df.columns if not c.startswith(("unit_", "trait_"))]
unit_cols = [c for c in df.columns if c.startswith("unit_")]
trait_cols = [c for c in df.columns if c.startswith("trait_")]
print(f"{len(base_cols)} colonnes générales, {len(unit_cols)} colonnes unités, {len(trait_cols)} colonnes traits\\n")
df[base_cols].info()
""")
code("""
df[base_cols].describe().T.round(2)
""")
md("""
**Ce qu'on repère :**
- **Variable cible :** `placement` (entier de 1 à 8).
- **Colonnes textuelles :** `region` et `ladder_tier`. Il faudra les encoder.
- **Colonnes inutiles pour la prédiction :** `match_id`, `player_id` (identifiants anonymisés) et `game_datetime` (un horodatage).
- **Valeurs manquantes :** à vérifier ci-dessous.
""")
code("""
na = df.isna().sum()
na = na[na > 0]
print(na.to_frame("nb_manquants").assign(pct=lambda t: (100 * t.nb_manquants / len(df)).round(1)))
print()
print(df.groupby("ladder_tier", dropna=False)["league_points"].apply(lambda s: s.isna().mean()).rename("part manquante"))
""")
md("""
Seule `league_points` a des trous. Ils concernent les adversaires dont le rang n'a pas été récupéré : ils ne font pas partie du classement Master+ que nous avons téléchargé. Les trous ne sont donc pas aléatoires, car ils correspondent à des joueurs probablement moins bien classés.
""")

md("## 3. Exploration de la cible et des variables")
code("""
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
df["placement"].value_counts().sort_index().plot.bar(ax=ax[0], color="#4C72B0")
ax[0].set_title("Distribution de la cible (placement)")
ax[0].set_xlabel("placement")
df.groupby("level")["placement"].agg(["mean", "size"]).query("size > 50")["mean"].plot(marker="o", ax=ax[1])
ax[1].set_title("Place moyenne selon le niveau du joueur")
ax[1].set_ylabel("place moyenne (plus bas = mieux)")
ax[1].invert_yaxis()
plt.tight_layout(); plt.show()
""")
md("""
La cible est **parfaitement uniforme**, puisque chaque partie contient exactement une 1re, une 2e, …, et une 8e place. Un modèle qui prédirait toujours 4,5 ferait une erreur moyenne de 2 places. **C'est la référence à battre.**

Le niveau est fortement lié à la place. Attention cependant : un joueur qui survit plus longtemps a aussi plus de temps pour monter de niveau. Une partie du lien vient donc de la survie elle-même (nous testerons le modèle sans cette variable).
""")
code("""
num = ["level", "gold_left", "n_units", "n_items", "n_three_star", "board_cost", "n_active_traits",
       "league_points", "game_length_s"]
corr = df[num + ["placement"]].corr()["placement"].drop("placement").sort_values()
corr.plot.barh(color=np.where(corr < 0, "#55A868", "#C44E52"))
plt.title("Corrélation avec placement (négatif = meilleure place)")
plt.tight_layout(); plt.show()
corr.round(3)
""")
code("""
# Place moyenne quand une unité est jouée (unités présentes sur au moins 3 % des plateaux)
rows = []
for c in unit_cols:
    present = df[c] > 0
    if present.mean() >= 0.03:
        rows.append({"unite": c[5:], "presence_%": 100 * present.mean(),
                     "place_moy": df.loc[present, "placement"].mean(),
                     "nb_3etoiles": int((df[c] == 3).sum()),
                     "place_moy_3etoiles": df.loc[df[c] == 3, "placement"].mean()})
units = pd.DataFrame(rows).set_index("unite").round(2)
# moyenne 3 étoiles affichée seulement si l'échantillon est suffisant (>= 30 plateaux)
units.loc[units.nb_3etoiles < 30, "place_moy_3etoiles"] = np.nan
print("Meilleures unités (place moyenne la plus basse)")
display(units.sort_values("place_moy").head(10))
print("Unités les moins performantes")
display(units.sort_values("place_moy").tail(10))
""")
code("""
df.groupby("n_three_star")["placement"].agg(place_moyenne="mean", nb_joueurs="size").round(2)
""")

md("## 4. Nettoyage")
md("""
1. **Valeurs manquantes :** on remplace les trous de `league_points` par la **médiane** (moins sensible aux valeurs extrêmes). Ces trous ne sont pas aléatoires, mais le modèle peut quand même repérer les valeurs complétées : elles correspondent exactement à `ladder_tier = BELOW_MASTER_OR_UNKNOWN`, que l'encodage garde.
2. **Encodage :** *One-Hot Encoding* de `region` et `ladder_tier` avec `drop_first=True`. On supprime une catégorie par variable, sinon les colonnes créées s'additionnent toujours à 1 (*piège des variables indicatrices*) et les coefficients de la régression linéaire deviennent instables.
3. **Suppression :** `player_id` et `game_datetime`. On garde `match_id` à part, car il sert uniquement à séparer les parties entre l'entraînement et le test.
""")
code("""
data = df.copy()
data["league_points"] = data["league_points"].fillna(data["league_points"].median())

data = pd.get_dummies(data, columns=["region", "ladder_tier"], drop_first=True, dtype=int)
print("Colonnes créées :", [c for c in data.columns if c.startswith(("region_", "ladder_tier_"))])

groups = data.pop("match_id")
data = data.drop(columns=["player_id", "game_datetime"])

print("Valeurs manquantes restantes :", int(data.isna().sum().sum()))
print("Colonnes non numériques :", list(data.select_dtypes(exclude="number").columns))
print("Taille finale :", data.shape)
""")

md("## 5. Séparation Train (70 %) / Test (30 %)")
md("""
On sépare **par partie** et non par ligne, avec `GroupShuffleSplit`. Les 8 joueurs d'une même partie se partagent forcément les places 1 à 8 : s'ils étaient répartis entre l'entraînement et le test, le modèle pourrait en tirer des indices sur le test, et la note serait faussement bonne.
""")
code("""
from sklearn.model_selection import GroupShuffleSplit

X = data.drop(columns=["placement"])
y = data["placement"]

gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
g_test = groups.iloc[test_idx]

print(f"X_train {X_train.shape}  X_test {X_test.shape}  y_train {y_train.shape}  y_test {y_test.shape}")
print(f"Ratio test : {len(X_test) / len(X):.1%}")
print("La cible est-elle dans X ?", "placement" in X.columns)
print("Parties communes entre train et test :", len(set(groups.iloc[train_idx]) & set(g_test)))
""")

md("# Phase III : Modélisation et évaluation")
md("""
**Tâche :** régression (prédire `placement`).

**Modèles comparés :**
1. **Référence naïve** (`DummyRegressor`), qui prédit toujours la moyenne (4,5).
2. **Régression linéaire**, simple et interprétable. Les variables sont normalisées avec `StandardScaler`, ajusté sur le train uniquement.
3. **Random Forest**, un ensemble d'arbres de décision qui capte les interactions entre variables (par exemple un trait qui ne sert qu'avec certaines unités).
4. **Gradient Boosting** (`HistGradientBoostingRegressor`), qui construit des arbres successifs pour corriger les erreurs des précédents.

**Métriques :** MAE (erreur moyenne en places), RMSE et R², sur le train et sur le test pour détecter le surapprentissage.
""")
code("""
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

models = {
    "Référence (moyenne)": DummyRegressor(strategy="mean"),
    "Régression linéaire": make_pipeline(StandardScaler(), LinearRegression()),
    "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.33,
                                           n_jobs=-1, random_state=42),
    "Gradient Boosting": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=42),
}

results, preds = [], {}
for name, model in models.items():
    model.fit(X_train, y_train)
    p_train, p_test = model.predict(X_train), model.predict(X_test)
    preds[name] = p_test
    results.append({
        "Modèle": name,
        "MAE train": mean_absolute_error(y_train, p_train),
        "MAE test": mean_absolute_error(y_test, p_test),
        "RMSE test": mean_squared_error(y_test, p_test) ** 0.5,
        "R² train": r2_score(y_train, p_train),
        "R² test": r2_score(y_test, p_test),
    })
    print(f"{name:22s} prédictions entre {p_test.min():.2f} et {p_test.max():.2f}")

reg_table = pd.DataFrame(results).set_index("Modèle").round(3)
reg_table
""")

md("""
### Des prédictions aux places réelles

Le modèle prédit un nombre à virgule (par exemple 3,7). Dans une partie, les 8 places sont forcément 1, 2, …, 8. On **classe donc les 8 prédictions de chaque partie** pour obtenir une place entière, puis on en déduit une prédiction **top 4 oui/non**. Cela permet aussi de remplir le tableau de classification du cours (Accuracy, Précision, Rappel, F1).
""")
code("""
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def rank_in_match(p):
    return pd.Series(p, index=g_test.index).groupby(g_test.values).rank(method="first").astype(int).values

real_top4 = (y_test.values <= 4).astype(int)
rows = []
for name, p in preds.items():
    if name.startswith("Référence"):
        continue
    r = rank_in_match(p)
    pred_top4 = (r <= 4).astype(int)
    rows.append({
        "Modèle": name,
        "MAE place (rang)": mean_absolute_error(y_test, r),
        "Place exacte": accuracy_score(y_test, r),
        "Accuracy top4": accuracy_score(real_top4, pred_top4),
        "Précision top4": precision_score(real_top4, pred_top4),
        "Rappel top4": recall_score(real_top4, pred_top4),
        "F1 top4": f1_score(real_top4, pred_top4),
    })
clf_table = pd.DataFrame(rows).set_index("Modèle").round(3)
print("Hasard : place exacte = 0,125 ; accuracy top4 = 0,5")
clf_table
""")
code("""
best = reg_table.drop(index="Référence (moyenne)")["MAE test"].idxmin()
r = rank_in_match(preds[best])
cm = confusion_matrix(y_test, r)
fig, ax = plt.subplots(figsize=(6, 5))
ax.imshow(cm, cmap="Blues")
for i in range(8):
    for j in range(8):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks(range(8), range(1, 9)); ax.set_yticks(range(8), range(1, 9))
ax.set_xlabel("place prédite"); ax.set_ylabel("place réelle")
ax.set_title(f"Matrice de confusion des places : {best}")
plt.tight_layout(); plt.show()
""")
md("### Quelles places sont les plus difficiles à prédire ?")
code("""
par_place = pd.DataFrame({
    "place exacte trouvée": cm.diagonal() / cm.sum(axis=1),
    "à 1 place près": [cm[i, max(i - 1, 0):i + 2].sum() / cm[i].sum() for i in range(8)],
}, index=pd.Index(range(1, 9), name="place réelle")).round(3)
par_place
""")
md("""
**Les extrêmes sont faciles, le milieu est difficile.** Le modèle trouve la 1re place (62 %) et la 8e place (65 %) bien plus souvent que les places 3 à 6 (33 à 37 %). C'est logique : un plateau très fort ou très faible se reconnaît, alors que les plateaux moyens se ressemblent. Mais même au milieu, le modèle se trompe rarement de plus d'une place (71 à 78 % des cas à une place près).
""")

md("""
### Test sans les variables liées à la durée de survie

`level` et `game_length_s` dépendent en partie du temps passé en vie. On réentraîne le meilleur modèle sans ces deux variables pour mesurer la part de la performance qui en dépend.
""")
code("""
from sklearn.base import clone
drop = ["level", "game_length_s"]
m = clone(models[best]).fit(X_train.drop(columns=drop), y_train)
p = m.predict(X_test.drop(columns=drop))
print(f"{best} sans {drop}")
print(f"  MAE test : {mean_absolute_error(y_test, p):.3f}  (avec : {reg_table.loc[best, 'MAE test']:.3f})")
print(f"  R² test  : {r2_score(y_test, p):.3f}  (avec : {reg_table.loc[best, 'R² test']:.3f})")
""")

md("## 6. Interprétation : quelles variables comptent ?")
code("""
lin = models["Régression linéaire"][-1]
coefs = pd.Series(lin.coef_, index=X.columns).sort_values()
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
coefs.head(12).plot.barh(ax=ax[0], color="#55A868"); ax[0].set_title("Régression linéaire : améliorent la place")
coefs.tail(12).plot.barh(ax=ax[1], color="#C44E52"); ax[1].set_title("Régression linéaire : dégradent la place")
plt.tight_layout(); plt.show()
pd.concat([coefs.head(8), coefs.tail(8)]).round(3)
""")
md("Les coefficients sont calculés sur des variables normalisées : ils indiquent de combien de places la prédiction change quand la variable augmente d'un écart-type. **Un coefficient négatif signifie une meilleure place.**")
code("""
from sklearn.inspection import permutation_importance
sample = X_test.sample(4000, random_state=0)
imp = permutation_importance(models[best], sample, y_test.loc[sample.index], n_repeats=5,
                             random_state=0, n_jobs=-1, scoring="neg_mean_absolute_error")
imp = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False)
imp.head(15)[::-1].plot.barh(color="#4C72B0")
plt.title(f"Importance par permutation : {best}\\n(hausse de la MAE quand la variable est mélangée)")
plt.tight_layout(); plt.show()
imp.head(15).round(3)
""")

md("# Bonus : clustering des compositions (K-Means)")
md("""
On représente chaque plateau par la **présence (0/1) de chaque unité**, puis on regroupe les plateaux similaires avec K-Means pour retrouver les grandes compositions jouées (la « méta »). On choisit K avec la méthode du coude.
""")
code("""
from sklearn.cluster import KMeans
B = (df[unit_cols] > 0).astype(int)
ks = range(2, 16)
inertias = [KMeans(n_clusters=k, n_init=5, random_state=42).fit(B).inertia_ for k in ks]
plt.plot(list(ks), inertias, marker="o")
plt.xlabel("K"); plt.ylabel("inertie"); plt.title("Méthode du coude")
plt.tight_layout(); plt.show()
print({k: round(i) for k, i in zip(ks, inertias)})
""")
md("""
La courbe du coude descend régulièrement, sans cassure nette. Pour départager les valeurs de K, on calcule aussi le **score de silhouette** (de -1 à 1 : plus il est haut, mieux les groupes sont séparés), sur un échantillon de 8 000 plateaux pour limiter le temps de calcul.
""")
code("""
from sklearn.metrics import silhouette_score
Bs = B.sample(8000, random_state=0)
sil = {k: silhouette_score(Bs, KMeans(n_clusters=k, n_init=5, random_state=42).fit(B).predict(Bs))
       for k in range(4, 13)}
pd.Series(sil, name="silhouette").rename_axis("K").round(3)
""")
md("""
Le score de silhouette augmente avec K mais reste **faible (0,13 à 0,27)** : les compositions partagent beaucoup d'unités, donc les groupes se chevauchent et il n'existe pas de « bon » K naturel. Ni le coude ni la silhouette ne donnent de cassure : nous gardons **K = 8**, un compromis entre des groupes bien séparés et un nombre de compositions qu'un joueur peut lire.
""")
code("""
K = 8
km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(B)
df = df.copy()
df["cluster"] = km.labels_
profile = []
for c in range(K):
    members = df[df.cluster == c]
    top_units = B.loc[members.index].mean().sort_values(ascending=False).head(6)
    tr = (members[trait_cols] > 0).mean().sort_values(ascending=False).head(3)
    profile.append({
        "cluster": c, "nb_plateaux": len(members), "place_moy": round(members.placement.mean(), 2),
        "top4_%": round(100 * (members.placement <= 4).mean(), 1),
        "unités clés": ", ".join(u[5:] for u in top_units.index),
        "traits clés": ", ".join(t[6:] for t in tr.index),
    })
pd.DataFrame(profile).set_index("cluster").sort_values("place_moy")
""")

md("# Conclusion et recommandations")
md("""
## Synthèse : les 4 questions du TP6

1. **Le problème.** Chez les meilleurs joueurs de TFT (Master et plus, EUW et NA), quels éléments du plateau final expliquent la place finale (1 à 8) ? Le but est d'aider les joueurs, les coachs et les sites de statistiques à savoir ce qui fonctionne vraiment à haut niveau.
2. **Le modèle.** Le Gradient Boosting est retenu. Il se trompe en moyenne de 1,01 place (contre 2,00 sans modèle), avec un R² de 0,68, et il prédit correctement le top 4 dans 86,5 % des cas.
3. **La recommandation.** Pour un joueur : viser le niveau 9, chercher plusieurs unités 3 étoiles et équiper son plateau au maximum, en privilégiant la composition Riftbeast (54 % de top 4) plutôt que Flora Fatalis / Summoner (45 %). Pour un site de statistiques : afficher une place attendue pour chaque plateau et classer les compositions selon cette place.
4. **Les limites.** Le modèle reconnaît mal les places du milieu (de la 3e à la 6e, il ne trouve la place exacte qu'environ une fois sur trois). Il décrit le plateau au moment de l'élimination, ce qui avantage les joueurs qui survivent. Enfin, il ne couvre qu'une journée et un seul patch : il faut le réentraîner à chaque mise à jour du jeu.

Le détail de chaque point est donné ci-dessous.
""")
md("""
## Tableau comparatif (jeu de test : 10 040 lignes, 1 255 parties)

| Modèle | MAE | R² | R² train | Place exacte | Accuracy / F1 top 4 |
|---|---|---|---|---|---|
| Référence (prédit toujours 4,5) | 2,00 | 0,00 | 0,00 | 12,5 % (hasard) | 50 % (hasard) |
| Régression linéaire | 1,13 | 0,62 | 0,62 | 40,0 % | 85,0 % |
| Random Forest | 1,09 | 0,65 | **0,80** | 40,5 % | 84,3 % |
| **Gradient Boosting** | **1,01** | **0,68** | 0,73 | **43,5 %** | **86,5 %** |

*Dans le top 4, la précision, le rappel, l'accuracy et le F1 sont identiques par construction : chaque partie compte exactement 4 joueurs prédits top 4 et 4 joueurs réellement top 4, donc chaque faux positif est compensé par un faux négatif.*

## Choix du modèle

- **Gradient Boosting est retenu.** Il fait la plus petite erreur : il se trompe en moyenne d'environ 1 place, contre 2 places pour la référence. Une fois les prédictions classées dans chaque partie, il trouve la place exacte 43 % du temps, et le top 4 dans 86 % des cas.
- **Le Random Forest surapprend** : son R² passe de 0,80 sur le train à 0,65 sur le test. Il est plus complexe que la régression linéaire mais à peine meilleur.
- **La régression linéaire** fait presque aussi bien (MAE de 1,13) sans aucun surapprentissage, et reste la plus facile à expliquer. Ses prédictions peuvent cependant sortir de l'intervalle 1 à 8 (de -5 à 13), ce qui n'a pas de sens pour une place.
- **Le modèle le plus complexe est-il le meilleur ?** Pas de beaucoup : le Gradient Boosting ne gagne que 0,12 place de MAE sur la régression linéaire. Pour un site qui affiche une place attendue, ce gain vaut le coup. Pour un coach qui doit expliquer *pourquoi* un plateau est bon, la régression linéaire, plus lisible, reste une bonne alternative.
- **Effet de la survie :** sans `level` ni `game_length_s`, la MAE passe seulement de 1,01 à 1,05. L'essentiel de la performance vient donc bien de la **composition du plateau**, et pas seulement du temps passé en vie.
- **Places difficiles :** le modèle reconnaît bien les 1res et 8es places, moins bien les places du milieu (3 à 6), mais se trompe rarement de plus d'une place.

## KPI métier : ce que les chiffres veulent dire

| KPI technique | Traduction métier |
|---|---|
| MAE de 1,01 contre 2,00 pour la référence | Un site de statistiques peut estimer la place d'un plateau **deux fois plus précisément** qu'en supposant une place moyenne. |
| 86,5 % de top 4 bien prédits (hasard : 50 %) | Sur 100 plateaux, le modèle dit correctement si le joueur gagne ou perd des points de classement dans environ **87 cas**. |
| Riftbeast : 54,0 % de top 4 ; Flora Fatalis / Summoner : 45,4 % | Sur 100 parties, la meilleure composition donne environ **9 top 4 de plus** que la pire, donc 9 parties de plus où le joueur gagne des points. |
| Place moyenne : 4,71 sans unité 3 étoiles, 3,23 avec 6 | Les joueurs qui finissent avec 6 unités 3 étoiles terminent en moyenne **1,5 place plus haut**. |

*Ces écarts sont des associations observées, pas des effets causaux garantis : un joueur qui réussit déjà sa partie a aussi plus de chances d'obtenir des unités 3 étoiles.*

## Ce qui fait une bonne place (interprétation métier)

1. **Le niveau** est le facteur le plus important dans les deux modèles. Monter niveau 9 est fortement associé à une meilleure place.
2. **Les unités 3 étoiles** : la place moyenne passe de 4,7 sans unité 3 étoiles à 3,2 avec 6 unités 3 étoiles, et 1,2 avec 8.
3. **Les objets** : `n_items` est la variable la plus corrélée à la place (-0,49). Un plateau bien équipé finit plus haut.
4. **Les unités** : Lux, Alune, Ashe, Elder Dragon, Taric et Ivern ont les meilleures places moyennes (3,5 à 3,9). Elise, Camille et Cinderling ont les pires (4,9 à 5,3). Sentinel, Taric et Amumu sont les unités qui pèsent le plus dans le modèle.
5. **Le rang compte peu** une fois le plateau connu : la corrélation entre `league_points` et la place n'est que de -0,09. Ce qui compte, c'est le plateau joué ce jour-là.

**Compositions (clustering) :** la composition **Riftbeast** a la meilleure place moyenne (4,26, avec 54 % de top 4). Ce trait regroupe des unités inspirées des monstres neutres de League of Legends : Krug, Sentinel, Brambleback, Murkwolf, etc. Ceux construits autour de Zyra, Flora Fatalis et Summoner ont la pire (4,77, avec 45 % de top 4). La courbe du coude descend régulièrement sans cassure nette : nous avons choisi K = 8 parce que les groupes restent lisibles.

## Recommandations

- **Pour les joueurs :** chercher à monter niveau 9, jouer pour obtenir plusieurs unités 3 étoiles et équiper au maximum le plateau ; privilégier les compositions les mieux classées (Riftbeast) et éviter celles qui sous-performent.
- **Pour un site de statistiques ou un coach :** le modèle peut servir à estimer la place attendue d'un plateau et à classer les compositions par place prédite, avec une erreur d'environ 1 place.

## Limites

- Le plateau observé est celui **du moment de l'élimination** : un joueur éliminé tôt a forcément un plateau moins développé, donc une partie du lien entre plateau et place vient de la survie.
- Les données couvrent **24 heures et un seul patch**. La méta change à chaque mise à jour du jeu, donc les résultats ne sont valables que pour cette période.
- **Uniquement du haut niveau** (Master et plus, avec leurs adversaires), sur EUW et NA.
- Les coefficients de la régression linéaire sont à lire avec prudence pour les variables corrélées entre elles (`level`, `n_units`, `board_cost`). Par exemple, `board_cost` a un coefficient positif alors qu'il est lié à une meilleure place quand on le regarde seul.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"}, "colab": {"provenance": []}})
nbf.write(nb, sys.argv[1])
print("written", sys.argv[1])
