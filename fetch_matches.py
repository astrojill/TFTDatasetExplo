"""Fetch recent TFT ranked matches for high-elo players from the Riot API.

Usage:
    python fetch_matches.py --tiers challenger,grandmaster --regions euw,na --hours 24
    python fetch_matches.py --tiers master --regions euw,na --hours 24

Everything is cached under data/ so the script can be stopped and resumed:
    data/players_<region>_<tier>.csv       ladder snapshot (puuid, LP, wins, losses)
    data/ids/<region>_<tier>.json          puuid -> match ids in the window
    data/raw/<region>/<match_id>.json      raw match payloads

The API key is read from the RIOT_API_KEY env var or from the .env file next to this script.
"""

import argparse
import csv
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

REGIONS = {
    # name: (platform host, regional routing host)
    "euw": ("euw1", "europe"),
    "na": ("na1", "americas"),
}
LEAGUE_PATH = {
    "challenger": "/tft/league/v1/challenger?queue=RANKED_TFT",
    "grandmaster": "/tft/league/v1/grandmaster?queue=RANKED_TFT",
    "master": "/tft/league/v1/master?queue=RANKED_TFT",
}

print_lock = threading.Lock()


def log(*a):
    with print_lock:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_key():
    key = os.environ.get("RIOT_API_KEY")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("RIOT_API_KEY="):
                key = line.split("=", 1)[1].strip()
    if not key:
        sys.exit("RIOT_API_KEY not set (env var or .env file)")
    return key


class RateLimiter:
    """Sliding-window limiter for one routing host (dev key: 20/1s and 100/120s)."""

    def __init__(self, windows=((19, 1.0), (98, 120.0))):
        self.windows = windows
        self.hits = deque()
        self.lock = threading.Lock()
        self.blocked_until = 0.0

    def wait(self):
        while True:
            with self.lock:
                now = time.time()
                delay = self.blocked_until - now
                longest = max(w for _, w in self.windows)
                while self.hits and now - self.hits[0] > longest:
                    self.hits.popleft()
                for limit, window in self.windows:
                    recent = [t for t in self.hits if now - t < window]
                    if len(recent) >= limit:
                        delay = max(delay, recent[-limit] + window - now + 0.05)
                if delay <= 0:
                    self.hits.append(now)
                    return
            time.sleep(min(delay, 5))

    def block(self, seconds):
        with self.lock:
            self.blocked_until = max(self.blocked_until, time.time() + seconds)


class Riot:
    def __init__(self, key):
        self.key = key
        self.limiters = {}

    def get(self, host, path):
        lim = self.limiters.setdefault(host, RateLimiter())
        url = f"https://{host}.api.riotgames.com{path}"
        for attempt in range(8):
            lim.wait()
            # Riot's CDN rejects urllib's default User-Agent (Cloudflare error 1010)
            req = urllib.request.Request(url, headers={"X-Riot-Token": self.key,
                                                       "User-Agent": "tft-data-mining/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    wait = int(e.headers.get("Retry-After", "10"))
                    log(f"[{host}] 429, sleeping {wait}s")
                    lim.block(wait)
                    continue
                if e.code == 404:
                    return None
                if e.code in (401, 403):
                    log(f"API key rejected ({e.code}): {e.read()[:200]!r} - dev keys expire every 24h")
                    os._exit(1)  # sys.exit would only end this worker thread
                if e.code >= 500:
                    time.sleep(2 ** attempt)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                log(f"[{host}] network error {e}, retrying")
                time.sleep(2 ** attempt)
        raise RuntimeError(f"giving up on {url}")


def fetch_region(riot, region, tiers, start_time, end_time):
    platform, routing = REGIONS[region]
    raw_dir = DATA / "raw" / region
    raw_dir.mkdir(parents=True, exist_ok=True)
    (DATA / "ids").mkdir(parents=True, exist_ok=True)

    all_ids = set()
    for tier in tiers:
        # 1) ladder snapshot
        league = riot.get(platform, LEAGUE_PATH[tier])
        entries = league["entries"] if league else []
        with open(DATA / f"players_{region}_{tier}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["puuid", "tier", "league_points", "wins", "losses", "hot_streak", "veteran", "fresh_blood"])
            for e in entries:
                w.writerow([e["puuid"], tier.upper(), e["leaguePoints"], e["wins"], e["losses"],
                            e.get("hotStreak"), e.get("veteran"), e.get("freshBlood")])
        log(f"[{region}] {tier}: {len(entries)} players")

        # 2) match ids per player in the window (cached + resumable)
        ids_file = DATA / "ids" / f"{region}_{tier}.json"
        ids_map = json.loads(ids_file.read_text()) if ids_file.exists() else {"window": [start_time, end_time], "players": {}}
        if ids_map.get("window") != [start_time, end_time] and ids_map["players"]:
            # resuming an earlier run: keep its window so the dataset stays consistent
            start_time, end_time = ids_map["window"]
            log(f"[{region}] {tier}: resuming with saved window {start_time}..{end_time}")
        todo = [e["puuid"] for e in entries if e["puuid"] not in ids_map["players"]]
        for i, puuid in enumerate(todo, 1):
            ids = riot.get(routing, f"/tft/match/v1/matches/by-puuid/{puuid}/ids"
                                    f"?startTime={start_time}&endTime={end_time}&count=200") or []
            ids_map["players"][puuid] = ids
            if i % 25 == 0 or i == len(todo):
                ids_file.write_text(json.dumps(ids_map))
                log(f"[{region}] {tier}: match ids {i}/{len(todo)}")
        ids_file.write_text(json.dumps(ids_map))
        for ids in ids_map["players"].values():
            all_ids.update(ids)

    # 3) match payloads
    missing = sorted(m for m in all_ids if not (raw_dir / f"{m}.json").exists())
    log(f"[{region}] {len(all_ids)} unique matches, {len(missing)} to download")
    for i, mid in enumerate(missing, 1):
        data = riot.get(routing, f"/tft/match/v1/matches/{mid}")
        if data is not None:
            (raw_dir / f"{mid}.json").write_text(json.dumps(data))
        if i % 50 == 0 or i == len(missing):
            log(f"[{region}] matches {i}/{len(missing)}")
    log(f"[{region}] done")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tiers", default="challenger,grandmaster")
    p.add_argument("--regions", default="euw,na")
    p.add_argument("--hours", type=float, default=24)
    p.add_argument("--end", type=int, default=None, help="window end (unix seconds), default now")
    a = p.parse_args()

    end_time = a.end or int(time.time())
    start_time = end_time - int(a.hours * 3600)
    riot = Riot(load_key())
    tiers = [t.strip() for t in a.tiers.split(",")]
    def worker(region):
        try:
            fetch_region(riot, region, tiers, start_time, end_time)
        except Exception as e:
            log(f"[{region}] FAILED: {e!r}")
            os._exit(1)

    threads = [threading.Thread(target=worker, args=(r.strip(),))
               for r in a.regions.split(",")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
