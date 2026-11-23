"""Flatten cached raw matches into tabular CSVs for the data-mining notebook.

Usage:
    python build_dataset.py                      # all tiers fetched so far
    python build_dataset.py --tiers challenger,grandmaster --out tft_gm_plus

Outputs (in the project folder):
    <out>_clean.csv          THE MODELLING FILE: <= 6250 sampled whole matches (<= 50 000 rows),
                             anonymised ids, no leakage / rare / constant columns. Target: placement.
    <out>_participants.csv   full file: one row per player per match (8 per game), nothing removed
        targets: placement (1-8, regression/ordinal), top4 (0/1, classification), win (0/1)
        features: level, gold_left, last_round, damage, board composition
                  (unit_<name> = star level, trait_<name> = active trait tier), items, ladder tier/LP
    <out>_units.csv          long format: one row per unit on a final board
Only ranked games (queue 1100) inside the fetch window are kept.
"""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RANKED_QUEUE = 1100


def short(name):
    """Normalise Set 18 ids: DA_18_Yorick / TFT18_Yorick / Amumu18 / Nidalee18_AP -> Yorick / Amumu / Nidalee_AP."""
    n = re.sub(r"^(DA_|TFT(Set)?\d*_|Set\d+_)+", "", name or "")
    n = re.sub(r"^\d+_", "", n)
    return re.sub(r"(?<=[A-Za-z])18(?=_|$)", "", n)


def load_ladder():
    # a player can sit in two snapshots (promoted/demoted between pulls): keep the highest tier
    rank = {"CHALLENGER": 3, "GRANDMASTER": 2, "MASTER": 1}
    ladder = {}
    for f in DATA.glob("players_*_*.csv"):
        with open(f, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                old = ladder.get(row["puuid"])
                if old is None or rank[row["tier"]] > rank[old["tier"]]:
                    ladder[row["puuid"]] = row
    return ladder


def load_match_ids(regions, tiers):
    """Match ids belonging to the requested regions/tiers, with each region's window."""
    keep = {}
    for f in (DATA / "ids").glob("*.json"):
        region, tier = f.stem.split("_", 1)
        if region not in regions or (tiers and tier not in tiers):
            continue
        d = json.loads(f.read_text())
        for ids in d["players"].values():
            for m in ids:
                keep[m] = (region, d["window"])
    return keep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--regions", default="euw,na")
    p.add_argument("--tiers", default="", help="comma list; empty = every tier fetched")
    p.add_argument("--out", default="tft_dataset")
    p.add_argument("--max-matches", type=int, default=6250, help="8 rows each; 6250 -> 50 000 rows")
    p.add_argument("--min-presence", type=float, default=0.01, help="drop unit/trait cols on < this share of boards")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    regions = set(a.regions.split(","))
    tiers = set(t for t in a.tiers.split(",") if t)

    ladder = load_ladder()
    wanted = load_match_ids(regions, tiers)

    rows, unit_rows = [], []
    all_units, all_traits = Counter(), Counter()
    skipped = Counter()
    for mid, (region, (start, end)) in sorted(wanted.items()):
        f = DATA / "raw" / region / f"{mid}.json"
        if not f.exists():
            skipped["not downloaded"] += 1
            continue
        info = json.loads(f.read_text())["info"]
        if info.get("queue_id") != RANKED_QUEUE:
            skipped["not ranked"] += 1
            continue
        ts = info["game_datetime"] / 1000
        if not (start <= ts <= end + 3600):
            skipped["outside window"] += 1
            continue
        for pt in info["participants"]:
            lad = ladder.get(pt["puuid"], {})
            units = pt.get("units", [])
            row = {
                "match_id": mid,
                "region": region.upper(),
                "game_datetime": int(ts),
                "game_length_s": round(info.get("game_length", 0), 1),
                "game_version": info.get("game_version"),
                "set_number": info.get("tft_set_number"),
                "puuid": pt["puuid"],
                "ladder_tier": lad.get("tier", "BELOW_MASTER_OR_UNKNOWN"),
                "league_points": lad.get("league_points", ""),
                "placement": pt["placement"],
                "top4": int(pt["placement"] <= 4),
                "win": int(pt["placement"] == 1),
                "level": pt.get("level"),
                "last_round": pt.get("last_round"),
                "gold_left": pt.get("gold_left"),
                "players_eliminated": pt.get("players_eliminated"),
                "time_eliminated_s": round(pt.get("time_eliminated", 0), 1),
                "total_damage_to_players": pt.get("total_damage_to_players"),
                "n_units": len(units),
                "n_items": sum(len(u.get("itemNames", [])) for u in units),
                "n_three_star": sum(1 for u in units if u.get("tier") == 3),
                "board_cost": sum((u.get("rarity", 0) + 1) for u in units),
                "n_active_traits": sum(1 for t in pt.get("traits", []) if t.get("tier_current", 0) > 0),
            }
            for u in units:
                name = short(u["character_id"])
                all_units[name] += 1
                row[f"unit_{name}"] = max(row.get(f"unit_{name}", 0), u.get("tier", 1))
                unit_rows.append({
                    "match_id": mid, "puuid": pt["puuid"], "placement": pt["placement"],
                    "unit": name, "star": u.get("tier"), "rarity": u.get("rarity"),
                    "items": "|".join(short(i) for i in u.get("itemNames", [])),
                })
            for t in pt.get("traits", []):
                if t.get("tier_current", 0) > 0:
                    name = short(t["name"])
                    all_traits[name] += 1
                    row[f"trait_{name}"] = t["tier_current"]
            rows.append(row)

    unit_cols = [f"unit_{u}" for u, _ in all_units.most_common()]
    trait_cols = [f"trait_{t}" for t, _ in all_traits.most_common()]
    base_cols = [c for c in rows[0] if not c.startswith(("unit_", "trait_"))] if rows else []
    cols = base_cols + unit_cols + trait_cols

    out = ROOT / f"{a.out}_participants.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval=0)
        w.writeheader()
        w.writerows(rows)
    out_units = ROOT / f"{a.out}_units.csv"
    with open(out_units, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["match_id", "puuid", "placement", "unit", "star", "rarity", "items"])
        w.writeheader()
        w.writerows(unit_rows)

    n_matches = len({r["match_id"] for r in rows})
    print(f"FULL : {n_matches} ranked matches -> {len(rows)} participant rows, {len(cols)} columns -> {out.name}")
    print(f"       {len(unit_rows)} unit rows -> {out_units.name}")
    if skipped:
        print("       skipped:", dict(skipped))

    write_clean(rows, cols, ROOT / f"{a.out}_clean.csv", a.max_matches, a.seed, a.min_presence)


# Columns that reveal the result (they depend on when the player was knocked out) or are
# derived from the target itself. Kept in the full file, removed from the modelling file.
LEAKAGE = ["last_round", "players_eliminated", "time_eliminated_s", "total_damage_to_players", "top4", "win"]


def write_clean(rows, cols, path, max_matches, seed, min_presence):
    """Modelling file: <= max_matches whole matches, anonymised, no leakage/rare/constant columns."""
    import random

    matches = sorted({r["match_id"] for r in rows})
    if len(matches) > max_matches:
        matches = set(random.Random(seed).sample(matches, max_matches))
    rows = [r for r in rows if r["match_id"] in set(matches)]

    # anonymise: puuid -> player_00001, match id -> game_00001 (order of first appearance)
    players, games = {}, {}
    clean = []
    for r in rows:
        c = {k: r.get(k, 0) for k in cols}
        c["match_id"] = games.setdefault(r["match_id"], f"game_{len(games) + 1:05d}")
        c["puuid"] = players.setdefault(r["puuid"], f"player_{len(players) + 1:05d}")
        clean.append(c)

    keep = [k for k in cols if k not in LEAKAGE]
    dropped = {"leakage": [k for k in LEAKAGE if k in cols], "rare": [], "constant": []}
    n = len(clean)
    for k in list(keep):
        values = [c[k] for c in clean]
        if k.startswith(("unit_", "trait_")) and sum(1 for v in values if v) < min_presence * n:
            keep.remove(k)
            dropped["rare"].append(k)
        elif len(set(map(str, values))) <= 1:
            keep.remove(k)
            dropped["constant"].append(k)

    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["player_id" if k == "puuid" else k for k in keep])
        for c in clean:
            w.writerow([c[k] for k in keep])

    print(f"CLEAN: {len(games)} matches -> {n} rows, {len(keep)} columns -> {path.name}")
    for why, ks in dropped.items():
        print(f"       dropped {len(ks)} {why}: {', '.join(ks[:12])}{' ...' if len(ks) > 12 else ''}")


if __name__ == "__main__":
    main()
