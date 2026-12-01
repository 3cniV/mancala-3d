"""Kalah-style Mancala rules engine (no graphics, no Pygame).

Board layout for the default 6-pit game (indices into ``board``)::

         13  12 11 10  9  8  7          <- player 1 (top row, AI in "Play with AI")
     [S1]                       [S0]
              0  1  2  3  4  5          <- player 0 (bottom row, human)

* ``0..5``   player 0 pits, ``6``  player 0 store
* ``7..12``  player 1 pits, ``13`` player 1 store

Seeds are sown counter-clockwise (increasing index), skipping the opponent's store.

Rules implemented (standard Kalah):

1. Each pit starts with ``seeds`` seeds (default 4, 48 in total).
2. A move picks one of your own non-empty pits and sows its seeds one by one.
3. If the last seed lands in your own store you move again (extra turn).
4. If the last seed lands in an empty pit on your own side and the opposite pit
   is not empty, that seed and all seeds in the opposite pit go to your store.
5. When all six pits on either side are empty the game ends; each player moves
   the seeds left on their own side into their own store.
6. The player with more seeds in their store wins; equal stores is a draw.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

PLAYER_0 = 0
PLAYER_1 = 1


@dataclass
class MoveResult:
    """What happened during one move (used by the UI to animate and by the logger)."""

    pit: int
    player: int
    path: List[int] = field(default_factory=list)  # every index that received a seed, in order
    extra_turn: bool = False
    captured: int = 0           # seeds moved to the store by a capture (including the capturing seed)
    capture_pit: Optional[int] = None
    opposite_pit: Optional[int] = None
    game_over: bool = False
    swept: tuple = (0, 0)       # seeds swept into each store when the game ended


class IllegalMoveError(ValueError):
    pass


class Mancala:
    """Game state plus rules. ``copy()`` is cheap, so search agents copy freely."""

    __slots__ = ("pits", "board", "player", "_over")

    def __init__(self, pits: int = 6, seeds: int = 4, board: Optional[List[int]] = None,
                 player: int = PLAYER_0):
        self.pits = pits
        if board is None:
            board = ([seeds] * pits + [0]) * 2
        if len(board) != 2 * pits + 2:
            raise ValueError("board must have 2*pits+2 entries")
        self.board = list(board)
        self.player = player
        self._over = self._side_empty()

    # ------------------------------------------------------------------ helpers
    def store(self, player: int) -> int:
        return self.pits if player == PLAYER_0 else 2 * self.pits + 1

    def pit_range(self, player: int) -> range:
        return range(0, self.pits) if player == PLAYER_0 else range(self.pits + 1, 2 * self.pits + 1)

    def owner(self, index: int) -> Optional[int]:
        if index < self.pits:
            return PLAYER_0
        if self.pits < index < 2 * self.pits + 1:
            return PLAYER_1
        return None  # a store

    def opposite(self, index: int) -> int:
        return 2 * self.pits - index

    def _side_empty(self) -> bool:
        b, n = self.board, self.pits
        return not any(b[0:n]) or not any(b[n + 1:2 * n + 1])

    def copy(self) -> "Mancala":
        g = Mancala.__new__(Mancala)
        g.pits = self.pits
        g.board = self.board[:]
        g.player = self.player
        g._over = self._over
        return g

    def key(self) -> tuple:
        return (self.player, *self.board)

    # ------------------------------------------------------------------ queries
    def is_over(self) -> bool:
        return self._over

    def legal_moves(self) -> List[int]:
        if self._over:
            return []
        b = self.board
        return [i for i in self.pit_range(self.player) if b[i] > 0]

    def is_legal(self, pit: int) -> bool:
        return (not self._over) and self.owner(pit) == self.player and self.board[pit] > 0

    def score(self, player: int = PLAYER_0) -> int:
        """Store difference from ``player``'s point of view."""
        b = self.board
        diff = b[self.pits] - b[2 * self.pits + 1]
        return diff if player == PLAYER_0 else -diff

    def winner(self) -> Optional[int]:
        """0 or 1 for the winner, None for a draw. Only meaningful when the game is over."""
        d = self.score(PLAYER_0)
        if d > 0:
            return PLAYER_0
        if d < 0:
            return PLAYER_1
        return None

    def total_seeds(self) -> int:
        return sum(self.board)

    # ------------------------------------------------------------------ the move
    def play(self, pit: int, record_path: bool = False) -> MoveResult:
        if not self.is_legal(pit):
            raise IllegalMoveError(f"pit {pit} is not a legal move for player {self.player}")
        n = self.pits
        b = self.board
        me = self.player
        my_store = n if me == PLAYER_0 else 2 * n + 1
        their_store = 2 * n + 1 if me == PLAYER_0 else n
        size = 2 * n + 2

        res = MoveResult(pit=pit, player=me)
        seeds = b[pit]
        b[pit] = 0
        i = pit
        path = res.path if record_path else None
        while seeds:
            i += 1
            if i == size:
                i = 0
            if i == their_store:
                continue
            b[i] += 1
            seeds -= 1
            if path is not None:
                path.append(i)

        if i == my_store:
            res.extra_turn = True
        else:
            mine = (i < n) if me == PLAYER_0 else (n < i < 2 * n + 1)
            if mine and b[i] == 1:
                opp = 2 * n - i
                if b[opp] > 0:
                    gained = b[opp] + 1
                    b[my_store] += gained
                    b[opp] = 0
                    b[i] = 0
                    res.captured = gained
                    res.capture_pit = i
                    res.opposite_pit = opp

        if self._side_empty():
            s0 = sum(b[0:n])
            s1 = sum(b[n + 1:2 * n + 1])
            for k in range(0, n):
                b[k] = 0
            for k in range(n + 1, 2 * n + 1):
                b[k] = 0
            b[n] += s0
            b[2 * n + 1] += s1
            res.swept = (s0, s1)
            res.game_over = True
            self._over = True
        elif not res.extra_turn:
            self.player = 1 - me
        return res

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        n, b = self.pits, self.board
        top = " ".join(f"{b[i]:2d}" for i in range(2 * n, n, -1))
        bot = " ".join(f"{b[i]:2d}" for i in range(0, n))
        return (f"    {top}\n{b[2 * n + 1]:2d}  {' ' * len(top)}  {b[n]:2d}\n    {bot}\n"
                f"to move: player {self.player}{' (game over)' if self._over else ''}")
