"""Round-robin tournament between all agents.

Every pair of agents plays each opening twice, once from each seat, so neither
agent benefits from moving first. Writes:
  results/tournament_games.csv    one row per game
  results/tournament_summary.csv  one row per (agent, opponent) with CI and p-value

Usage:  python -m experiments.run_tournament --openings 100 --workers 2
"""
from __future__ import annotations

import argparse
import csv
import itertools
import os
import time
from multiprocessing import Pool

from experiments.common import AGENTS, make_agent, play_game, unique_openings
from experiments.stats import binomial_two_sided, wilson

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def _job(args):
    a_name, b_name, idx, opening, swap = args
    seed = 1000 * idx + (1 if swap else 0)
    a, b = make_agent(a_name, seed), make_agent(b_name, seed + 7)
    first, second = (b, a) if swap else (a, b)
    t = time.perf_counter()
    g, recs = play_game(first, second, opening)
    stores = (g.board[6], g.board[13])
    a_store, b_store = (stores[1], stores[0]) if swap else stores
    a_moves = [r for r in recs if (r["player"] == 1) == swap]
    b_moves = [r for r in recs if (r["player"] == 1) != swap]
    return {"agent": a_name, "opponent": b_name, "opening": idx,
            "agent_seat": 1 if swap else 0, "agent_store": a_store, "opponent_store": b_store,
            "result": "win" if a_store > b_store else "loss" if a_store < b_store else "draw",
            "agent_move_seconds": sum(r["seconds"] for r in a_moves) / max(1, len(a_moves)),
            "opponent_move_seconds": sum(r["seconds"] for r in b_moves) / max(1, len(b_moves)),
            "plies": len(recs), "wall_seconds": time.perf_counter() - t}


def summarise(rows):
    out = []
    pairs = {}
    for r in rows:
        for me, opp, mine, theirs, res in (
                (r["agent"], r["opponent"], r["agent_store"], r["opponent_store"], r["result"]),
                (r["opponent"], r["agent"], r["opponent_store"], r["agent_store"],
                 {"win": "loss", "loss": "win", "draw": "draw"}[r["result"]])):
            pairs.setdefault((me, opp), []).append((res, mine - theirs))
    for (me, opp), games in sorted(pairs.items()):
        w = sum(1 for g in games if g[0] == "win")
        d = sum(1 for g in games if g[0] == "draw")
        l = sum(1 for g in games if g[0] == "loss")
        n = len(games)
        score = (w + 0.5 * d) / n
        lo, hi = wilson(w + 0.5 * d, n)
        p = binomial_two_sided(w, w + l) if w + l else 1.0
        out.append({"agent": me, "opponent": opp, "games": n, "wins": w, "draws": d,
                    "losses": l, "score": round(score, 4), "ci95_low": round(lo, 4),
                    "ci95_high": round(hi, 4), "p_value": p,
                    "mean_margin": round(sum(g[1] for g in games) / n, 2)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--openings", type=int, default=100)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--agents", nargs="*", default=AGENTS)
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    openings = unique_openings(args.openings)
    jobs = [(a, b, i, op, swap)
            for a, b in itertools.combinations(args.agents, 2)
            for i, op in enumerate(openings) for swap in (False, True)]
    print(f"{len(jobs)} games, {args.workers} workers")
    t = time.time()
    rows = []
    with Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=4), 1):
            rows.append(r)
            if k % 200 == 0:
                print(f"  {k}/{len(jobs)} games ({time.time() - t:.0f}s)", flush=True)
    rows.sort(key=lambda r: (r["agent"], r["opponent"], r["opening"], r["agent_seat"]))
    with open(os.path.join(RESULTS, "tournament_games.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = summarise(rows)
    with open(os.path.join(RESULTS, "tournament_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
