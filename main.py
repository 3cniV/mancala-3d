"""Mancala — entry point.

Desktop:   python main.py
Options:   python main.py --no-log          (don't write logs/ files)
           python main.py --benchmark 5     (AI-vs-AI games in the real UI, for FPS/memory logs)
Browser:   pygbag .  (see README)
"""
import asyncio
import sys

# The browser build (pygbag) only loads pygame if main.py itself imports it.
import pygame  # noqa: F401


async def main():
    # Imported here, not at the top, so the browser build loads pygame fully first.
    # One module at a time, so a browser import problem names the exact module.
    import mancala.engine  # noqa: F401
    import mancala.agents  # noqa: F401
    import mancala.assets  # noqa: F401
    import mancala.game_logger  # noqa: F401
    from mancala.app import App

    args = sys.argv[1:] if sys.platform != "emscripten" else []
    benchmark = 0
    if "--benchmark" in args:
        i = args.index("--benchmark")
        benchmark = int(args[i + 1]) if i + 1 < len(args) else 3
    app = App(logging="--no-log" not in args, benchmark_games=benchmark)
    await app.run()


asyncio.run(main())
