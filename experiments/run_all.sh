#!/usr/bin/env bash
# Reproduce every number and figure in the paper. Takes about 20-40 minutes.
set -e
cd "$(dirname "$0")/.."
python -m pytest -q
python -m experiments.run_tournament --openings 100
python -m experiments.benchmark_search
python -m experiments.summarise_logs || true
python -m experiments.make_figures
echo "Results are in results/ and results/figures/"
