"""Decision time, nodes searched and search memory for each agent on a fixed set of positions.

Writes:
  results/search_benchmark.csv  one row per (agent, position)
  results/search_summary.csv    mean / sd / median / p95 / max time, mean nodes, peak memory
  results/depth_sweep.csv       nodes and time vs depth for plain minimax and alpha-beta

Run it on an otherwise idle machine:  python -m experiments.benchmark_search
"""
from __future__ import annotations

import argparse
import csv
import os
import platform
import random
import statistics
import time
import tracemalloc

from mancala.agents import (AlphaBetaAgent, GreedyAgent, LegacyMinimaxAgent, MCTSAgent,
                            MinimaxAgent)
from mancala.engine import Mancala

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def sample_positions(count, seed=7):
    """Positions from varied games (AlphaBeta-d4 vs Greedy after 4 random plies)."""
    rng = random.Random(seed)
    pool = []
    for gi in range(400):
        g = Mancala()
        agents = (AlphaBetaAgent(4), GreedyAgent(gi))
        for _ in range(4):
            if not g.is_over():
                g.play(rng.choice(g.legal_moves()))
        while not g.is_over():
            if len(g.legal_moves()) >= 2:
                pool.append(g.copy())
            g.play(agents[g.player].choose(g))
    rng.shuffle(pool)
    return pool[:count]


def agents():
    return [
        ("Legacy-MM3", lambda: LegacyMinimaxAgent(3)),
        ("Minimax-d4", lambda: MinimaxAgent(4)),
        ("Minimax-d6", lambda: MinimaxAgent(6)),
        ("AlphaBeta-d6 (no ordering, no TT)",
         lambda: AlphaBetaAgent(6, ordering=False, use_tt=False)),
        ("AlphaBeta-d6", lambda: AlphaBetaAgent(6)),
        ("AlphaBeta-d10", lambda: AlphaBetaAgent(10)),
        ("Hard (iterative deepening, 1 s)", lambda: AlphaBetaAgent(14, time_limit=1.0)),
        ("MCTS-1000", lambda: MCTSAgent(1000, seed=1)),
    ]


def pct(vals, q):
    s = sorted(vals)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", type=int, default=300)
    ap.add_argument("--memory-positions", type=int, default=60)
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    positions = sample_positions(args.positions)
    print(f"{len(positions)} positions on {platform.processor() or platform.machine()}, "
          f"Python {platform.python_version()}")

    rows, summary = [], []
    for name, factory in agents():
        times, nodes = [], []
        for i, g in enumerate(positions):
            a = factory()
            t = time.perf_counter()
            a.choose(g)
            dt = time.perf_counter() - t
            times.append(dt)
            nodes.append(a.last_stats.get("nodes", 0))
            rows.append({"agent": name, "position": i, "seconds": dt,
                         "nodes": a.last_stats.get("nodes", 0),
                         "depth": a.last_stats.get("depth", 0)})
        # search memory: Python allocations made during one decision (tracemalloc peak)
        peaks = []
        for g in positions[:args.memory_positions]:
            a = factory()
            tracemalloc.start()
            a.choose(g)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peaks.append(peak / 1024)
        s = {"agent": name, "positions": len(times),
             "mean_ms": round(1000 * statistics.mean(times), 2),
             "sd_ms": round(1000 * statistics.stdev(times), 2),
             "median_ms": round(1000 * statistics.median(times), 2),
             "p95_ms": round(1000 * pct(times, 0.95), 2),
             "max_ms": round(1000 * max(times), 2),
             "mean_nodes": round(statistics.mean(nodes), 1),
             "mean_peak_kb": round(statistics.mean(peaks), 1),
             "max_peak_kb": round(max(peaks), 1)}
        summary.append(s)
        print(s, flush=True)

    with open(os.path.join(RESULTS, "search_benchmark.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(RESULTS, "search_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    # depth sweep: how fast does the search grow with depth?
    sweep = []
    sub = positions[:100]
    for algo, depths, make in (("Minimax", range(1, 7), lambda d: MinimaxAgent(d)),
                               ("Alpha-beta", range(1, 13), lambda d: AlphaBetaAgent(d))):
        for d in depths:
            ns, ts = [], []
            for g in sub:
                a = make(d)
                t = time.perf_counter()
                a.choose(g)
                ts.append(time.perf_counter() - t)
                ns.append(a.last_stats["nodes"])
            sweep.append({"algorithm": algo, "depth": d,
                          "mean_nodes": round(statistics.mean(ns), 1),
                          "mean_ms": round(1000 * statistics.mean(ts), 3)})
            print(sweep[-1], flush=True)
    with open(os.path.join(RESULTS, "depth_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep[0]))
        w.writeheader()
        w.writerows(sweep)

    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except Exception:
        pass
    with open(os.path.join(RESULTS, "environment.txt"), "w") as f:
        f.write(f"platform: {platform.platform()}\nprocessor: {cpu}\n"
                f"machine: {platform.machine()}\ncpus: {os.cpu_count()}\n"
                f"python: {platform.python_version()}\n")


if __name__ == "__main__":
    main()
