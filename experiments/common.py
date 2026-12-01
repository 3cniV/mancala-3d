"""Shared helpers for the experiments: agent line-up, openings, and playing one game."""
from __future__ import annotations

import random
import time

from mancala.agents import (AlphaBetaAgent, GreedyAgent, LegacyMinimaxAgent, MCTSAgent,
                            MinimaxAgent, RandomAgent)
from mancala.engine import Mancala

OPENING_PLIES = 4  # random plies before the agents take over (gives varied, fair games)


def make_agent(name: str, seed: int = 0):
    """Agents used in the paper, by short name. ``seed`` only affects random/MCTS agents."""
    table = {
        "Random": lambda: RandomAgent(seed),
        "Greedy": lambda: GreedyAgent(seed),
        "Legacy-MM3": lambda: LegacyMinimaxAgent(3),
        "Minimax-d4": lambda: MinimaxAgent(4),
        "AlphaBeta-d6": lambda: AlphaBetaAgent(6),
        "AlphaBeta-d10": lambda: AlphaBetaAgent(10),
        "MCTS-1000": lambda: MCTSAgent(1000, seed=seed),
    }
    return table[name]()


AGENTS = ["Random", "Greedy", "Legacy-MM3", "Minimax-d4", "AlphaBeta-d6", "MCTS-1000",
          "AlphaBeta-d10"]
PROPOSED = "AlphaBeta-d10"


def unique_openings(count: int, seed: int = 2026):
    """``count`` distinct random openings (move lists) that do not end the game."""
    rng = random.Random(seed)
    seen, out = set(), []
    tries = 0
    while len(out) < count and tries < 100000:
        tries += 1
        g = Mancala()
        moves = []
        for _ in range(OPENING_PLIES):
            m = rng.choice(g.legal_moves())
            g.play(m)
            moves.append(m)
            if g.is_over():
                break
        if g.is_over() or g.key() in seen:
            continue
        seen.add(g.key())
        out.append(moves)
    return out


def play_game(agent0, agent1, opening):
    """Play one game; returns (final_game, per-move records)."""
    g = Mancala()
    for m in opening:
        g.play(m)
    agents = (agent0, agent1)
    records = []
    while not g.is_over():
        a = agents[g.player]
        p = g.player
        t = time.perf_counter()
        m = a.choose(g)
        dt = time.perf_counter() - t
        g.play(m)
        records.append({"player": p, "move": m, "seconds": dt,
                        "nodes": a.last_stats.get("nodes", 0)})
    return g, records
