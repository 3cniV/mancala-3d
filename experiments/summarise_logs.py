"""Summarise the game logs written by the UI (logs/*.jsonl): frame rate, memory, move times.

Play some games (or run `python main.py --benchmark 10`) on the machine you report
in the paper, then run:  python -m experiments.summarise_logs
"""
import glob
import json
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    files = sorted(glob.glob(os.path.join(ROOT, "logs", "*.jsonl")))
    if not files:
        print("no logs found in logs/ - play some games first")
        return
    fps, low, worst, mem, peak, ai, human = [], [], [], [], [], [], []
    for path in files:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r["event"] == "move":
                    if r["actor"] == "ai" and "search_seconds" in r:
                        ai.append(r["search_seconds"])
                    elif r["actor"] == "human":
                        human.append(r["think_seconds"])
                elif r["event"] == "end":
                    if r.get("fps"):
                        fps.append(r["fps"]["mean"])
                        low.append(r["fps"]["p1_low"])
                        worst.append(r["fps"]["max_frame_ms"])
                    if r.get("rss"):
                        mem.append(r["rss"]["mean_mb"])
                        peak.append(r["rss"]["peak_mb"])

    def show(label, xs, unit, scale=1.0):
        if xs:
            xs = [x * scale for x in xs]
            sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
            print(f"{label:32s} n={len(xs):5d}  mean={statistics.mean(xs):9.2f} {unit}  "
                  f"sd={sd:8.2f}  max={max(xs):9.2f}")

    print(f"{len(files)} game logs")
    show("frame rate per game", fps, "fps")
    show("1% low frame rate per game", low, "fps")
    show("worst frame per game", worst, "ms")
    show("memory (RSS) per game", mem, "MB")
    show("peak memory (RSS) per game", peak, "MB")
    show("AI search time per move", ai, "ms", 1000)
    show("human think time per move", human, "s")


if __name__ == "__main__":
    main()
