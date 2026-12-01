"""Writes one JSON-lines file per game: every move, its timing, and frame-rate/memory stats.

Uses no ``statistics`` module on purpose: the browser build (pygbag) does not ship it
and would try to download an incompatible old package from PyPI instead.

These logs are the raw data for the paper's latency, FPS and memory figures on a
real machine. Logging is switched off automatically in the browser build.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime

WEB = sys.platform == "emscripten"


def _mean(xs):
    return sum(xs) / len(xs)


def _median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def rss_mb():
    """Resident memory of this process in MB, or None if it cannot be read."""
    try:
        import importlib  # psutil is optional; imported this way so the browser
        psutil = importlib.import_module("psutil")  # build does not try to fetch it
        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        pass
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1e3
    except Exception:
        pass
    return None


class GameLogger:
    def __init__(self, mode: str, difficulty: str, log_dir: str = "logs", enabled: bool = True):
        self.enabled = enabled and not WEB
        self.mode = mode
        self.difficulty = difficulty
        self.frame_times = []
        self.memory = []
        self._last_mem = 0.0
        self.path = None
        if self.enabled:
            os.makedirs(log_dir, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self.path = os.path.join(log_dir, f"game_{stamp}.jsonl")
            self._write({"event": "start", "mode": mode, "difficulty": difficulty,
                         "time": datetime.now().isoformat(), "python": sys.version.split()[0]})

    def _write(self, record):
        if self.enabled:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

    def frame(self, dt_seconds: float):
        if not self.enabled:
            return
        self.frame_times.append(dt_seconds)
        now = time.perf_counter()
        if now - self._last_mem > 1.0:
            m = rss_mb()
            if m is not None:
                self.memory.append(m)
            self._last_mem = now

    def move(self, ply, player, actor, pit, think_seconds, board_after, stats=None):
        rec = {"event": "move", "ply": ply, "player": player, "actor": actor, "pit": pit,
               "think_seconds": round(think_seconds, 6), "board": board_after}
        if stats:
            rec.update({"search_seconds": round(stats.get("seconds", 0.0), 6),
                        "nodes": int(stats.get("nodes", 0)), "depth": int(stats.get("depth", 0))})
        self._write(rec)

    def finish(self, winner, stores):
        if not self.enabled:
            return
        fts = [t for t in self.frame_times if t > 0]
        fps = None
        if fts:
            fps_vals = sorted(1.0 / t for t in fts)
            fps = {"mean": round(len(fts) / sum(fts), 2),
                   "median": round(_median(fps_vals), 2),
                   "p1_low": round(fps_vals[max(0, len(fps_vals) // 100 - 1)], 2),
                   "frames": len(fts),
                   "max_frame_ms": round(1000 * max(fts), 2)}
        mem = None
        if self.memory:
            mem = {"mean_mb": round(_mean(self.memory), 1),
                   "peak_mb": round(max(self.memory), 1), "samples": len(self.memory)}
        self._write({"event": "end", "winner": winner, "stores": stores, "fps": fps, "rss": mem})
