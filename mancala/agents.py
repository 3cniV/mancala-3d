"""Computer players.

Every agent has ``choose(game) -> pit`` and fills ``last_stats`` with what the
search did (nodes visited, depth reached, seconds spent). Agents never modify
the game they are given.

* ``RandomAgent``        – uniform random legal move (baseline).
* ``GreedyAgent``        – best immediate store gain, preferring extra turns.
* ``LegacyMinimaxAgent`` – re-implementation of the search in the original
  project (depth 3, players strictly alternate, so extra turns are ignored,
  no pruning). Kept as the "previous version" baseline.
* ``MinimaxAgent``       – correct minimax with extra-turn handling, no pruning.
* ``AlphaBetaAgent``     – the proposed agent: minimax with alpha-beta pruning,
  correct extra-turn handling, move ordering, a transposition table and
  optional iterative deepening under a time budget.
* ``MCTSAgent``          – Monte Carlo Tree Search (UCT) with random play-outs.
"""
from __future__ import annotations

import math
import random
import time
from typing import Dict, Optional, Tuple

from mancala.engine import Mancala

WIN_SCORE = 1000  # terminal positions are scored as WIN_SCORE + final margin


def evaluate(game: Mancala, player: int) -> int:
    """Heuristic value from ``player``'s point of view.

    Non-terminal: store difference (the same heuristic as the original project).
    Terminal: +/- WIN_SCORE plus the final margin, so a sure win always beats a
    big-but-unfinished lead.
    """
    d = game.score(player)
    if game.is_over():
        if d > 0:
            return WIN_SCORE + d
        if d < 0:
            return -WIN_SCORE + d
        return 0
    return d


class Agent:
    name = "agent"

    def __init__(self):
        self.last_stats: Dict[str, float] = {}

    def choose(self, game: Mancala) -> int:  # pragma: no cover - interface
        raise NotImplementedError

    def __repr__(self):
        return self.name


# ---------------------------------------------------------------------------
class RandomAgent(Agent):
    def __init__(self, seed: Optional[int] = None):
        super().__init__()
        self.rng = random.Random(seed)
        self.name = "Random"

    def choose(self, game):
        t = time.perf_counter()
        move = self.rng.choice(game.legal_moves())
        self.last_stats = {"nodes": 1, "depth": 0, "seconds": time.perf_counter() - t}
        return move


class GreedyAgent(Agent):
    """One-ply lookahead: maximise store difference; an extra turn wins ties."""

    def __init__(self, seed: Optional[int] = None):
        super().__init__()
        self.rng = random.Random(seed)
        self.name = "Greedy"

    def choose(self, game):
        t = time.perf_counter()
        me = game.player
        best, best_val = [], None
        for m in game.legal_moves():
            g = game.copy()
            r = g.play(m)
            val = (evaluate(g, me), 1 if r.extra_turn else 0)
            if best_val is None or val > best_val:
                best, best_val = [m], val
            elif val == best_val:
                best.append(m)
        move = self.rng.choice(best)
        self.last_stats = {"nodes": len(game.legal_moves()), "depth": 1,
                           "seconds": time.perf_counter() - t}
        return move


# ---------------------------------------------------------------------------
class LegacyMinimaxAgent(Agent):
    """The original project's AI, re-implemented on the new engine.

    Faithful to ``play_with_ai.py`` of the thesis version: after each simulated
    move the search hands the turn to the other side, even when the rules give
    the mover an extra turn, searches 3 plies below the root move with no
    pruning, and scores leaves by store difference. Ties go to the first pit.
    """

    def __init__(self, depth: int = 3):
        super().__init__()
        self.depth = depth
        self.name = f"Legacy-MM{depth}"
        self._nodes = 0

    def _forced_children(self, game: Mancala, side: int):
        g = game.copy()
        g.player = side  # the legacy search ignores whose turn it really is
        for m in g.legal_moves():
            c = g.copy()
            c.play(m)
            yield c

    def _minimax(self, game, depth, maximizing, me):
        self._nodes += 1
        if depth == self.depth or game.is_over():
            return game.score(me)
        side = me if maximizing else 1 - me
        vals = [self._minimax(c, depth + 1, not maximizing, me)
                for c in self._forced_children(game, side)]
        if not vals:  # forced side has no seeds: legacy code just fell through
            return game.score(me)
        return max(vals) if maximizing else min(vals)

    def choose(self, game):
        t = time.perf_counter()
        self._nodes = 0
        me = game.player
        best_move, best_score = -1, -math.inf
        for m in game.legal_moves():
            c = game.copy()
            c.play(m)
            s = self._minimax(c, 0, False, me)
            if s > best_score:
                best_score, best_move = s, m
        self.last_stats = {"nodes": self._nodes, "depth": self.depth + 1,
                           "seconds": time.perf_counter() - t}
        return best_move


# ---------------------------------------------------------------------------
class MinimaxAgent(Agent):
    """Plain depth-limited minimax that respects extra turns (no pruning)."""

    def __init__(self, depth: int = 4):
        super().__init__()
        self.depth = depth
        self.name = f"Minimax-d{depth}"
        self._nodes = 0

    def _search(self, game: Mancala, depth: int, me: int) -> int:
        self._nodes += 1
        if depth == 0 or game.is_over():
            return evaluate(game, me)
        maximizing = game.player == me
        best = -math.inf if maximizing else math.inf
        for m in game.legal_moves():
            c = game.copy()
            c.play(m)
            v = self._search(c, depth - 1, me)
            best = max(best, v) if maximizing else min(best, v)
        return best

    def root_values(self, game: Mancala) -> Dict[int, int]:
        me = game.player
        out = {}
        for m in game.legal_moves():
            c = game.copy()
            c.play(m)
            out[m] = self._search(c, self.depth - 1, me)
        return out

    def choose(self, game):
        t = time.perf_counter()
        self._nodes = 0
        vals = self.root_values(game)
        best = max(vals.values())
        move = min(m for m, v in vals.items() if v == best)
        self.last_stats = {"nodes": self._nodes, "depth": self.depth,
                           "seconds": time.perf_counter() - t}
        return move


# ---------------------------------------------------------------------------
EXACT, LOWER, UPPER = 0, 1, 2


class _Timeout(Exception):
    pass


class AlphaBetaAgent(Agent):
    """Proposed agent: alpha-beta minimax with extra-turn handling.

    depth        – fixed search depth in plies (an extra turn counts as a ply).
    time_limit   – if set, iterative deepening up to ``depth`` until the budget
                   is used; the best move of the last finished depth is played.
    ordering     – try extra-turn moves, then captures, first.
    use_tt       – transposition table keyed on (player, board).
    """

    def __init__(self, depth: int = 8, time_limit: Optional[float] = None,
                 ordering: bool = True, use_tt: bool = True, name: Optional[str] = None):
        super().__init__()
        self.depth = depth
        self.time_limit = time_limit
        self.ordering = ordering
        self.use_tt = use_tt
        self.name = name or (f"AlphaBeta-d{depth}" + (f"-{time_limit}s" if time_limit else ""))
        self._nodes = 0
        self._tt: Dict[Tuple, Tuple[int, int, int, int]] = {}
        self._deadline = math.inf

    # move ordering: extra turns first, then captures, then the rest (pit order)
    def _ordered(self, game: Mancala, tt_move: Optional[int] = None):
        moves = game.legal_moves()
        if not self.ordering:
            return moves
        b = game.board
        me = game.player
        store = game.store(me)
        cycle, where = self._cycle(game, me)
        L = len(cycle)

        def prio(m):
            if m == tt_move:
                return -1
            seeds = b[m]
            land = cycle[(where[m] + seeds) % L]
            if land == store:
                return 0
            if seeds < L and game.owner(land) == me and (b[land] == 0 or land == m) \
                    and b[game.opposite(land)] > 0:
                return 1
            return 2

        return sorted(moves, key=prio)

    _cycles: Dict[Tuple[int, int], Tuple[list, dict]] = {}

    @classmethod
    def _cycle(cls, game: Mancala, player: int):
        """Sowing order for ``player`` (every index except the opponent's store)."""
        k = (game.pits, player)
        if k not in cls._cycles:
            skip = game.store(1 - player)
            cyc = [i for i in range(2 * game.pits + 2) if i != skip]
            cls._cycles[k] = (cyc, {v: j for j, v in enumerate(cyc)})
        return cls._cycles[k]

    def _search(self, game: Mancala, depth: int, alpha: float, beta: float, me: int) -> int:
        self._nodes += 1
        if (self._nodes & 1023) == 0 and time.perf_counter() > self._deadline:
            raise _Timeout
        if depth == 0 or game.is_over():
            return evaluate(game, me)

        key = None
        tt_move = None
        if self.use_tt:
            key = game.key()
            hit = self._tt.get(key)
            if hit is not None:
                h_depth, h_val, h_flag, h_move = hit
                tt_move = h_move
                if h_depth >= depth:
                    if h_flag == EXACT:
                        return h_val
                    if h_flag == LOWER and h_val >= beta:
                        return h_val
                    if h_flag == UPPER and h_val <= alpha:
                        return h_val

        a0, b0 = alpha, beta
        maximizing = game.player == me
        best_move = None
        if maximizing:
            best = -math.inf
            for m in self._ordered(game, tt_move):
                c = game.copy()
                c.play(m)
                v = self._search(c, depth - 1, alpha, beta, me)
                if v > best:
                    best, best_move = v, m
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break
        else:
            best = math.inf
            for m in self._ordered(game, tt_move):
                c = game.copy()
                c.play(m)
                v = self._search(c, depth - 1, alpha, beta, me)
                if v < best:
                    best, best_move = v, m
                if best < beta:
                    beta = best
                if alpha >= beta:
                    break

        if self.use_tt:
            if best <= a0:
                flag = UPPER
            elif best >= b0:
                flag = LOWER
            else:
                flag = EXACT
            self._tt[key] = (depth, best, flag, best_move)
        return best

    def root_values(self, game: Mancala, depth: Optional[int] = None) -> Dict[int, int]:
        """Exact minimax value of every root move (full window, for testing)."""
        depth = depth or self.depth
        me = game.player
        self._tt = {}
        self._deadline = math.inf
        out = {}
        for m in game.legal_moves():
            c = game.copy()
            c.play(m)
            out[m] = self._search(c, depth - 1, -math.inf, math.inf, me)
        return out

    def _root(self, game: Mancala, depth: int, me: int, pv: Optional[int]) -> Tuple[int, int]:
        alpha = -math.inf
        best_move = None
        moves = self._ordered(game, pv)
        for m in moves:
            c = game.copy()
            c.play(m)
            v = self._search(c, depth - 1, alpha, math.inf, me)
            # ties keep the earlier (better-ordered) move
            if best_move is None or v > alpha:
                alpha, best_move = v, m
        return best_move, alpha

    def choose(self, game):
        t0 = time.perf_counter()
        self._nodes = 0
        self._tt = {}
        me = game.player
        moves = game.legal_moves()
        if len(moves) == 1:
            self.last_stats = {"nodes": 1, "depth": 0, "seconds": time.perf_counter() - t0}
            return moves[0]

        if self.time_limit is None:
            self._deadline = math.inf
            move, _ = self._root(game, self.depth, me, None)
            reached = self.depth
        else:
            self._deadline = t0 + self.time_limit
            move, reached = moves[0], 0
            for d in range(1, self.depth + 1):
                try:
                    m, _ = self._root(game, d, me, move)
                except _Timeout:
                    break
                move, reached = m, d
        self.last_stats = {"nodes": self._nodes, "depth": reached,
                           "seconds": time.perf_counter() - t0}
        return move


# ---------------------------------------------------------------------------
class _Node:
    __slots__ = ("move", "parent", "children", "untried", "visits", "value", "player")

    def __init__(self, game: Mancala, move=None, parent=None):
        self.move = move
        self.parent = parent
        self.children = []
        self.untried = game.legal_moves()
        self.visits = 0
        self.value = 0.0          # from the point of view of the player who moved INTO this node
        self.player = game.player  # player to move at this node


class MCTSAgent(Agent):
    """UCT Monte Carlo Tree Search with uniformly random play-outs.

    Rewards are 1 / 0.5 / 0 for win / draw / loss. Extra turns are handled
    because each node stores whose turn it is.
    """

    def __init__(self, iterations: int = 1000, c: float = 1.4, seed: Optional[int] = None):
        super().__init__()
        self.iterations = iterations
        self.c = c
        self.rng = random.Random(seed)
        self.name = f"MCTS-{iterations}"

    def _rollout(self, game: Mancala) -> Optional[int]:
        rng = self.rng
        while not game.is_over():
            game.play(rng.choice(game.legal_moves()))
        return game.winner()

    def choose(self, game):
        t = time.perf_counter()
        root = _Node(game)
        if len(root.untried) == 1:
            self.last_stats = {"nodes": 1, "depth": 0, "seconds": time.perf_counter() - t}
            return root.untried[0]
        logc = self.c
        for _ in range(self.iterations):
            node, g = root, game.copy()
            # selection
            while not node.untried and node.children:
                lnv = math.log(node.visits)
                node = max(node.children,
                           key=lambda ch: ch.value / ch.visits + logc * math.sqrt(lnv / ch.visits))
                g.play(node.move)
            # expansion
            if node.untried:
                m = node.untried.pop(self.rng.randrange(len(node.untried)))
                g.play(m)
                child = _Node(g, m, node)
                node.children.append(child)
                node = child
            # simulation
            w = self._rollout(g)
            # back-propagation: credit each node to the player who moved into it
            while node.parent is not None:
                mover = node.parent.player
                node.visits += 1
                node.value += 1.0 if w == mover else (0.5 if w is None else 0.0)
                node = node.parent
            root.visits += 1
        best = max(root.children, key=lambda ch: ch.visits)
        self.last_stats = {"nodes": self.iterations, "depth": 0,
                           "seconds": time.perf_counter() - t}
        return best.move


# ---------------------------------------------------------------------------
# Difficulty levels used by the game UI
DIFFICULTY = {
    "Easy": lambda: AlphaBetaAgent(depth=2, name="Easy"),
    "Medium": lambda: AlphaBetaAgent(depth=5, name="Medium"),
    "Hard": lambda: AlphaBetaAgent(depth=14, time_limit=1.0, name="Hard"),
}
