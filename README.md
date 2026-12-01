# Mancala 3D

A digital version of the traditional Mancala board game (Kalah rules) with Blender-rendered
board art, two play modes (two players on one screen, or one player against the computer)
and a computer opponent based on minimax search with alpha-beta pruning.

This repository holds the game, the experiments and the raw results behind the paper
*"A Culturally Styled 3D Digital Mancala Game with a Benchmarked Alpha-Beta AI Opponent"*
(O. V. Falade, Federal University of Abeokuta).

**Play in the browser:** https://3cniV.github.io/mancala-3d/ (built automatically from this repository)

## Run it on your computer

Requires Python 3.9 or newer.

```bash
git clone https://github.com/3cniV/mancala-3d.git
cd mancala-3d
pip install -r requirements.txt
python main.py
```

In **Settings** you can change the board, the seed colour and the AI difficulty:

| Level | Search |
| --- | --- |
| Easy | alpha-beta, 2 plies |
| Medium | alpha-beta, 5 plies |
| Hard | alpha-beta with iterative deepening, up to 14 plies or 1 second per move |

Every game you play writes a log file to `logs/` (moves, AI search time, frame rate and
memory). Run with `--no-log` to switch this off.

## Rules (Kalah)

1. Each player has six pits and a store. Every pit starts with 4 seeds (48 in total).
2. On your turn, pick one of your non-empty pits. Its seeds are sown one per pit,
   counter-clockwise, skipping your opponent's store.
3. If your last seed lands in your own store, you play again.
4. If your last seed lands in an empty pit on your side and the opposite pit has seeds,
   that seed and the opposite seeds go to your store.
5. When all six pits on one side are empty the game ends; the seeds left on the other
   side go to that side's store.
6. The player with the most seeds in their store wins.

## Project layout

```
main.py                     entry point (desktop and browser)
mancala/
  engine.py                 rules engine (no graphics) - board, moves, captures, game end
  agents.py                 computer players: random, greedy, legacy minimax, minimax,
                            alpha-beta (proposed), Monte Carlo Tree Search
  app.py                    Pygame interface: menus, settings, rules, game screen
  assets.py                 image loading (with drawn fall-backs)
  game_logger.py            per-game logs: moves, timings, frame rate, memory
images/                     board, seed and background images
tests/                      rule and agent tests (pytest)
experiments/                scripts that produce every result in the paper
results/                    CSV results and figures used in the paper
```

## Reproduce the paper's results

```bash
pip install -r requirements-dev.txt
python -m pytest -q                                   # rule and agent tests
python -m experiments.run_tournament --openings 100   # round-robin tournament (~15-30 min)
python -m experiments.benchmark_search                # decision time, nodes, memory
python -m experiments.make_figures                    # figures in results/figures/
```

or simply `bash experiments/run_all.sh`.

To measure frame rate and memory of the full game on your own machine, play a few games
(or run `python main.py --benchmark 10`, which plays AI-vs-AI games in the real
interface) and then run `python -m experiments.summarise_logs`.

The numbers in `results/` were produced on the machine described in
`results/environment.txt`. Times will differ on other machines; win rates will not
(the search agents are deterministic and the random agents are seeded).

## Build the browser version yourself

```bash
pip install pygbag
mkdir webapp && cp -r main.py mancala images webapp/
python -m pygbag webapp        # then open http://localhost:8000
```

The GitHub Actions workflow in `.github/workflows/pages.yml` does the same and publishes
the result on GitHub Pages.

## Cite

See `CITATION.cff`. An archived copy of each release has a DOI on Zenodo.

## Licence

MIT - see `LICENSE`.
