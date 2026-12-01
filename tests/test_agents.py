import random

from mancala.agents import (AlphaBetaAgent, GreedyAgent, LegacyMinimaxAgent, MCTSAgent,
                            MinimaxAgent, RandomAgent)
from mancala.engine import Mancala


def random_positions(count, seed=0, max_plies=40):
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        g = Mancala()
        for _ in range(rng.randrange(0, max_plies)):
            if g.is_over():
                break
            g.play(rng.choice(g.legal_moves()))
        if not g.is_over():
            out.append(g)
    return out


def test_alpha_beta_matches_plain_minimax():
    """Pruning must never change the minimax value of any root move."""
    for g in random_positions(150, seed=1):
        for depth in (1, 3, 5):
            mm = MinimaxAgent(depth).root_values(g)
            ab_vals = AlphaBetaAgent(depth, use_tt=False).root_values(g)
            best = max(mm.values())
            # alpha-beta with a full window gives exact values for every root move
            assert ab_vals == mm, (g, depth)
            assert max(ab_vals.values()) == best


def test_alpha_beta_choice_has_minimax_value():
    for g in random_positions(100, seed=2):
        mm = MinimaxAgent(5).root_values(g)
        for agent in (AlphaBetaAgent(5, use_tt=False), AlphaBetaAgent(5)):
            m = agent.choose(g)
            assert mm[m] == max(mm.values())


def test_alpha_beta_visits_fewer_nodes():
    g = Mancala()
    mm, ab = MinimaxAgent(6), AlphaBetaAgent(6)
    mm.choose(g)
    ab.choose(g)
    assert ab.last_stats["nodes"] < mm.last_stats["nodes"] / 5


def test_all_agents_return_legal_moves_and_do_not_mutate():
    agents = [RandomAgent(0), GreedyAgent(0), LegacyMinimaxAgent(), MinimaxAgent(3),
              AlphaBetaAgent(6), AlphaBetaAgent(10, time_limit=0.05), MCTSAgent(200, seed=0)]
    for g in random_positions(40, seed=3):
        before = (g.player, g.board[:])
        for a in agents:
            m = a.choose(g)
            assert m in g.legal_moves()
            assert (g.player, g.board) == before


def test_greedy_takes_extra_turn_in_opening():
    assert GreedyAgent(0).choose(Mancala()) == 2


def test_alpha_beta_chains_extra_turn_into_capture():
    # Pit 5 (1 seed) earns an extra turn and empties pit 5; pit 4 (1 seed) then
    # lands in the now-empty pit 5 and captures the 9 seeds opposite (pit 7).
    # Playing pit 4 first captures nothing.
    board = [0, 0, 0, 0, 1, 1, 0,
             9, 0, 0, 0, 0, 1, 0]
    g = Mancala(board=board)
    vals = MinimaxAgent(4).root_values(g)
    assert vals[5] > vals[4]
    assert AlphaBetaAgent(4).choose(g) == 5
