"""Rule tests: each test sets up a position where the correct outcome is known by hand."""
import random

import pytest

from mancala.engine import IllegalMoveError, Mancala, PLAYER_0, PLAYER_1


def make(board, player=PLAYER_0):
    return Mancala(board=board, player=player)


def test_initial_position():
    g = Mancala()
    assert g.board == [4] * 6 + [0] + [4] * 6 + [0]
    assert g.total_seeds() == 48
    assert g.player == PLAYER_0
    assert g.legal_moves() == [0, 1, 2, 3, 4, 5]


def test_simple_sowing_switches_turn():
    g = Mancala()
    r = g.play(0, record_path=True)
    assert r.path == [1, 2, 3, 4]
    assert g.board[:7] == [0, 5, 5, 5, 5, 4, 0]
    assert not r.extra_turn
    assert g.player == PLAYER_1


def test_extra_turn_when_last_seed_in_own_store():
    g = Mancala()
    r = g.play(2)  # 4 seeds: 3, 4, 5, store
    assert r.extra_turn
    assert g.board[6] == 1
    assert g.player == PLAYER_0


def test_extra_turn_for_player_1():
    g = Mancala(player=PLAYER_1)
    r = g.play(9)  # 4 seeds: 10, 11, 12, store 13
    assert r.extra_turn and g.board[13] == 1 and g.player == PLAYER_1


def test_capture_from_opposite_pit():
    #        13 12 11 10  9  8  7
    board = [1, 0, 0, 0, 0, 0, 0,   # pits 0..5, store 6
             0, 0, 0, 0, 7, 0, 0]   # pits 7..12, store 13
    g = make(board)
    r = g.play(0)  # one seed lands in empty pit 1; opposite of 1 is 11 (7 seeds)
    assert r.captured == 8 and r.capture_pit == 1 and r.opposite_pit == 11
    # player 0 now has no seeds on their side, so the game ends
    assert g.is_over()
    assert g.board[6] == 8 and g.board[13] == 0


def test_capture_mid_game_switches_turn():
    board = [1, 0, 3, 0, 0, 0, 0,
             2, 0, 0, 0, 7, 0, 0]
    g = make(board)
    r = g.play(0)
    assert r.captured == 8
    assert not g.is_over()
    assert g.board == [0, 0, 3, 0, 0, 0, 8, 2, 0, 0, 0, 0, 0, 0]
    assert g.player == PLAYER_1


def test_no_capture_when_opposite_pit_empty():
    board = [1, 0, 3, 0, 0, 0, 0,
             2, 0, 0, 0, 0, 0, 0]
    g = make(board)
    r = g.play(0)
    assert r.captured == 0
    assert g.board[1] == 1


def test_no_capture_on_opponent_side():
    board = [1, 0, 0, 0, 0, 2, 0,
             0, 5, 0, 0, 0, 0, 0]
    g = make(board)
    r = g.play(5)  # lands in store (6) then pit 7 (empty, opponent's side)
    assert r.captured == 0
    assert g.board[7] == 1


def test_opponent_store_is_skipped():
    board = [0, 0, 0, 0, 0, 9, 0,
             1, 1, 1, 1, 1, 1, 0]
    g = make(board)
    r = g.play(5, record_path=True)
    assert 13 not in r.path
    assert r.path == [6, 7, 8, 9, 10, 11, 12, 0, 1]
    assert g.board[13] == 0


def test_game_end_sweeps_remaining_seeds():
    board = [0, 0, 0, 0, 0, 1, 20,
             3, 2, 0, 0, 0, 1, 21]
    g = make(board)
    r = g.play(5)  # last seed in own store -> but side is now empty -> game over
    assert r.game_over
    assert r.swept == (0, 6)
    assert g.board[6] == 21 and g.board[13] == 27
    assert g.winner() == PLAYER_1


def test_illegal_moves_rejected():
    g = Mancala()
    with pytest.raises(IllegalMoveError):
        g.play(7)          # opponent's pit
    with pytest.raises(IllegalMoveError):
        g.play(6)          # a store
    g.board[0] = 0
    with pytest.raises(IllegalMoveError):
        g.play(0)          # empty pit


def test_seed_conservation_in_random_games():
    rng = random.Random(0)
    for _ in range(2000):
        g = Mancala()
        while not g.is_over():
            g.play(rng.choice(g.legal_moves()))
            assert g.total_seeds() == 48
            assert all(x >= 0 for x in g.board)
        assert sum(g.board[0:6]) == 0 and sum(g.board[7:13]) == 0
        assert g.board[6] + g.board[13] == 48


def test_copy_is_independent():
    g = Mancala()
    c = g.copy()
    c.play(0)
    assert g.board == [4] * 6 + [0] + [4] * 6 + [0]
