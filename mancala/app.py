"""Pygame front end: menus, settings, rules and the game screen.

One non-blocking main loop drives everything (no nested loops), so the same code
runs on the desktop and in the browser (pygbag/WebAssembly). The AI searches on
a background thread on the desktop; in the browser, where threads are not
available, it searches inline (a search takes well under a second).
"""
from __future__ import annotations

import asyncio
import sys

# The browser build (pygbag) only loads pygame if main.py itself imports it.
import pygame  # noqa: F401

from mancala.app import App

from .agents import DIFFICULTY, AlphaBetaAgent
from .assets import BIN_POSITIONS, SCREEN_SIZE, Assets
from .engine import Mancala, PLAYER_0, PLAYER_1
from .game_logger import GameLogger

WEB = sys.platform == "emscripten"
if not WEB:
    from concurrent.futures import ThreadPoolExecutor

SCREEN_WIDTH, SCREEN_HEIGHT = SCREEN_SIZE
FPS_CAP = 60
BUTTON_COLOR = (100, 100, 200)
BUTTON_HOVER_COLOR = (150, 150, 250)
BUTTON_TEXT_COLOR = (255, 255, 255)
TEXT_COLOR = (30, 0, 30)
RULE_BOX = (150, 150, 250)
MESSAGE_MS = 2000
SOW_STEP_MS = 140          # time for one seed to hop to the next pit
AI_MIN_SHOW_MS = 400       # "AI is thinking..." stays visible at least this long (UX only;
                           # search time is measured and logged separately)

RULES = [
    "Mancala (Kalah) rules:",
    "1. Each player has six pits and a store. Every pit starts with 4 seeds (48 in total).",
    "2. On your turn pick one of your non-empty pits; its seeds are sown one per pit, counter-clockwise, skipping your opponent's store.",
    "3. If your last seed lands in your own store, you play again.",
    "4. If your last seed lands in an empty pit on your side and the opposite pit has seeds, that seed and the opposite seeds go to your store.",
    "5. When all six pits on one side are empty the game ends; seeds left on the other side go to that side's store.",
    "6. The player with the most seeds in their store wins.",
]


def wrap(text, font, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        test = (cur + " " + w).strip()
        if font.size(test)[0] <= width:
            cur = test
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


class Button:
    def __init__(self, text, rect):
        self.text = text
        self.rect = pygame.Rect(rect)

    def draw(self, surf, font):
        hover = self.rect.collidepoint(pygame.mouse.get_pos())
        pygame.draw.rect(surf, BUTTON_HOVER_COLOR if hover else BUTTON_COLOR, self.rect)
        label = font.render(self.text, True, BUTTON_TEXT_COLOR)
        surf.blit(label, label.get_rect(center=self.rect.center))

    def hit(self, event):
        return (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                and self.rect.collidepoint(event.pos))


def centered(y, w=200, h=50):
    return (SCREEN_WIDTH // 2 - w // 2, int(y) - h // 2, w, h)


# ---------------------------------------------------------------------------
class Scene:
    def __init__(self, app):
        self.app = app

    def handle(self, event):
        pass

    def update(self, dt):
        pass

    def draw(self, surf):
        pass


class MenuScene(Scene):
    """A background plus a column of buttons; ``actions`` maps label -> callable."""

    def __init__(self, app, items, title=None):
        super().__init__(app)
        self.title = title
        self.buttons = [(Button(label, rect), action) for label, rect, action in items]

    def handle(self, event):
        for b, action in self.buttons:
            if b.hit(event):
                action()
                return

    def draw(self, surf):
        surf.blit(self.app.assets.background, (0, 0))
        if self.title:
            t = self.app.title_font.render(self.title, True, BUTTON_TEXT_COLOR)
            surf.blit(t, t.get_rect(center=(SCREEN_WIDTH // 2, 40)))
        for b, _ in self.buttons:
            b.draw(surf, self.app.font)
        self.app.draw_message(surf)


class RulesScene(Scene):
    def __init__(self, app):
        super().__init__(app)
        self.back = Button("Back", (10, 10, 200, 50))

    def handle(self, event):
        if self.back.hit(event):
            self.app.go("main")

    def draw(self, surf):
        surf.blit(self.app.assets.rules_bg, (0, 0))
        self.back.draw(surf, self.app.font)
        y = 75
        for line in RULES:
            lines = wrap(line, self.app.small_font, SCREEN_WIDTH - 130)
            h = 12 + 18 * len(lines)
            box = pygame.Rect(50, y, SCREEN_WIDTH - 100, h)
            pygame.draw.rect(surf, RULE_BOX, box)
            pygame.draw.rect(surf, (0, 0, 0), box, 2)
            for k, ln in enumerate(lines):
                surf.blit(self.app.small_font.render(ln, True, (0, 0, 0)), (60, y + 7 + 18 * k))
            y += h + 8


class GameScene(Scene):
    """Human vs human (same screen) or human vs AI."""

    def __init__(self, app, vs_ai: bool, ai_agent=None, human_first=True, autoplay_agents=None):
        super().__init__(app)
        self.vs_ai = vs_ai
        self.autoplay = autoplay_agents  # (agent0, agent1) for --benchmark runs
        self.ai_agent = ai_agent
        self.human_first = human_first
        self.restart_btn = Button("Restart", (SCREEN_WIDTH - 120, 10, 100, 40))
        self.back_btn = Button("Back", (0, 10, 100, 40))
        self.executor = None if WEB else ThreadPoolExecutor(max_workers=1)
        self.new_game()

    # -------------------------------------------------------------- game flow
    def new_game(self):
        self.game = Mancala()
        if self.vs_ai and not self.human_first:
            self.game.player = PLAYER_1
        self.shown = self.game.board[:]       # what is drawn (lags behind during animation)
        self.anim = None                      # dict(path, k, t, result, final)
        self.pending = None                   # AI future (desktop) or ready move (web)
        self.ai_started = 0.0
        self.turn_started = time.perf_counter()
        self.ply = 0
        self.status = ""
        mode = "autoplay" if self.autoplay else ("human_vs_ai" if self.vs_ai else "human_vs_human")
        self.logger = GameLogger(mode, self.app.difficulty if self.vs_ai else "-",
                                 enabled=self.app.logging)
        self.finished = False

    def is_ai_turn(self):
        if self.autoplay:
            return not self.game.is_over()
        return self.vs_ai and self.game.player == PLAYER_1 and not self.game.is_over()

    def current_agent(self):
        if self.autoplay:
            return self.autoplay[self.game.player]
        return self.ai_agent

    def apply_move(self, pit, actor, stats=None):
        before = self.game.board[:]
        player = self.game.player
        think = time.perf_counter() - self.turn_started
        result = self.game.play(pit, record_path=True)
        self.ply += 1
        self.logger.move(self.ply, player, actor, pit, think, self.game.board[:], stats)
        shown = before[:]
        shown[pit] = 0
        self.shown = shown
        self.anim = {"path": result.path, "k": 0, "t": 0.0, "from": pit,
                     "result": result, "final": self.game.board[:]}

    def finish_animation(self):
        r = self.anim["result"]
        self.shown = self.anim["final"]
        self.anim = None
        self.turn_started = time.perf_counter()
        if r.captured:
            self.app.message(f"Capture! {r.captured} seeds to the store")
        elif r.extra_turn and not r.game_over:
            self.app.message("Last seed in the store: play again")
        if self.game.is_over() and not self.finished:
            self.finished = True
            self.logger.finish(self.game.winner(), [self.game.board[6], self.game.board[13]])
            self.app.on_game_over(self)

    # -------------------------------------------------------------- input
    def pit_at(self, pos):
        img = self.app.seed_img
        for idx, (x, y) in enumerate(BIN_POSITIONS):
            if idx in (6, 13):
                continue
            r = pygame.Rect(x - 50, y - 50, img.get_width() + 95, img.get_height() + 80)
            if r.collidepoint(pos):
                return idx
        return None

    def handle(self, event):
        if self.back_btn.hit(event):
            self.app.go("main")
            return
        if self.restart_btn.hit(event):
            if self.vs_ai:
                self.human_first = not self.human_first   # alternate who starts
            self.new_game()
            return
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.anim or self.is_ai_turn() or self.game.is_over():
                return
            pit = self.pit_at(event.pos)
            if pit is not None and self.game.is_legal(pit):
                self.apply_move(pit, "human")

    # -------------------------------------------------------------- update
    def update(self, dt):
        if self.anim:
            self.anim["t"] += dt * 1000
            while self.anim and self.anim["t"] >= SOW_STEP_MS:
                self.anim["t"] -= SOW_STEP_MS
                idx = self.anim["path"][self.anim["k"]]
                self.shown[idx] += 1
                self.anim["k"] += 1
                if self.anim["k"] >= len(self.anim["path"]):
                    self.finish_animation()
            return

        if self.is_ai_turn():
            agent = self.current_agent()
            if self.pending is None:
                self.ai_started = time.perf_counter()
                snapshot = self.game.copy()
                if self.executor:
                    self.pending = self.executor.submit(lambda: (agent.choose(snapshot),
                                                                 dict(agent.last_stats)))
                else:
                    self.pending = ("ready", (agent.choose(snapshot), dict(agent.last_stats)))
            done = (self.pending[0] == "ready") if isinstance(self.pending, tuple) \
                else self.pending.done()
            min_show = 0 if self.autoplay else AI_MIN_SHOW_MS / 1000
            if done and time.perf_counter() - self.ai_started >= min_show:
                move, stats = (self.pending[1] if isinstance(self.pending, tuple)
                               else self.pending.result())
                self.pending = None
                self.apply_move(move, "ai", stats)

    # -------------------------------------------------------------- draw
    def place_seeds(self, surf, pos, count, store=False):
        img = self.app.seed_img
        w, h = img.get_width(), img.get_height()
        max_rows, max_cols = (16, 3) if store else (3, 6)
        cols = max(1, min((count + max_rows - 1) // max_rows, max_cols))
        for i in range(count):
            row, col = divmod(i, cols)
            surf.blit(img, (pos[0] + col * w, pos[1] + row * h))

    def draw(self, surf):
        surf.fill((255, 255, 255))
        surf.blit(self.app.board_img, (0, 0))
        hover = None
        if not (self.anim or self.is_ai_turn() or self.game.is_over()):
            hover = self.pit_at(pygame.mouse.get_pos())
            if hover is not None and not self.game.is_legal(hover):
                hover = None
        for idx, pos in enumerate(BIN_POSITIONS):
            store = idx in (6, 13)
            if idx == hover:
                pygame.draw.ellipse(surf, (255, 230, 120), (pos[0] - 38, pos[1] - 32, 120, 90), 3)
            self.place_seeds(surf, pos, self.shown[idx], store)
            # seed count label
            lab = self.app.small_font.render(str(self.shown[idx]), True, (255, 255, 255))
            if store:
                lx, ly = pos[0] + 12, (pos[1] - 25 if idx == 13 else pos[1] - 25)
            else:
                lx, ly = pos[0] + 20, (pos[1] + 62 if idx < 6 else pos[1] - 48)
            pygame.draw.rect(surf, (0, 0, 0), (lx - 4, ly - 2, lab.get_width() + 8, 18),
                             border_radius=4)
            surf.blit(lab, (lx, ly))

        if self.anim and self.anim["k"] < len(self.anim["path"]):
            path, k = self.anim["path"], self.anim["k"]
            a = BIN_POSITIONS[self.anim["from"] if k == 0 else path[k - 1]]
            b = BIN_POSITIONS[path[k]]
            t = min(1.0, self.anim["t"] / SOW_STEP_MS)
            x = a[0] + (b[0] - a[0]) * t
            y = a[1] + (b[1] - a[1]) * t - 30 * (4 * t * (1 - t))   # small arc
            surf.blit(self.app.seed_img, (x, y))

        self.draw_status(surf)
        self.restart_btn.draw(surf, self.app.font)
        self.back_btn.draw(surf, self.app.font)
        self.app.draw_message(surf, y=SCREEN_HEIGHT - 30)

    def draw_status(self, surf):
        g = self.game
        if g.is_over():
            w = g.winner()
            if self.vs_ai:
                text = "Player wins!" if w == PLAYER_0 else "AI wins!" if w == PLAYER_1 else "It's a tie!"
            else:
                text = ("Player One wins!" if w == PLAYER_0 else
                        "Player Two wins!" if w == PLAYER_1 else "It's a tie!")
            text += f"  ({g.board[6]} - {g.board[13]})"
        elif self.anim:
            text = "Sowing..."
        elif self.is_ai_turn():
            text = "AI is thinking..." if not self.autoplay else f"{self.current_agent()} to move"
        elif self.vs_ai:
            text = "Player's turn"
        else:
            text = f"Player {'One' if g.player == PLAYER_0 else 'Two'}'s turn"
        label = self.app.font.render(text, True, (0, 0, 0))
        r = label.get_rect(center=(SCREEN_WIDTH // 2, 30))
        pygame.draw.rect(surf, (255, 255, 255), r.inflate(16, 8), border_radius=6)
        surf.blit(label, r)


# ---------------------------------------------------------------------------
class App:
    def __init__(self, logging=True, benchmark_games=0):
        pygame.init()
        self.screen = pygame.display.set_mode(SCREEN_SIZE)
        pygame.display.set_caption("Mancala Game")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 36)
        self.title_font = pygame.font.Font(None, 40)
        self.small_font = pygame.font.Font(None, 20)
        self.assets = Assets()
        self.board_index = 0
        self.seed_index = 0
        self.difficulty = "Medium"
        self.logging = logging
        self._msg, self._msg_time = "", 0
        self.running = True
        self.benchmark_left = benchmark_games
        self.go("main")
        if benchmark_games:
            self._start_benchmark_game()

    # ---- shared helpers
    @property
    def board_img(self):
        return self.assets.boards[self.board_index]

    @property
    def seed_img(self):
        return self.assets.seeds[self.seed_index]

    def message(self, text):
        self._msg, self._msg_time = text, pygame.time.get_ticks()

    def draw_message(self, surf, y=SCREEN_HEIGHT // 8):
        if self._msg and pygame.time.get_ticks() - self._msg_time < MESSAGE_MS:
            label = self.font.render(self._msg, True, TEXT_COLOR)
            r = label.get_rect(center=(SCREEN_WIDTH // 2, y))
            pygame.draw.rect(surf, (255, 255, 255), r.inflate(16, 8), border_radius=6)
            surf.blit(label, r)

    # ---- navigation
    def go(self, name):
        W, H = SCREEN_WIDTH, SCREEN_HEIGHT
        if name == "main":
            self.scene = MenuScene(self, [
                ("Play Game", centered(H // 4), lambda: self.go("play")),
                ("Game rules", centered(H - 320 + 25), lambda: self.go("rules")),
                ("Settings", centered(H - 220 + 25), lambda: self.go("settings")),
                ("Exit", centered(H - 150 + 25), self.quit),
            ])
        elif name == "play":
            self.scene = MenuScene(self, [
                ("Play with Human", centered(H // 3), lambda: self.start(False)),
                ("Play with AI", centered(H // 2), lambda: self.start(True)),
                ("Back", centered(H // 3 + 150), lambda: self.go("main")),
            ])
        elif name == "settings":
            self.scene = MenuScene(self, [
                ("Select Board", centered(H * 0.22), lambda: self.go("boards")),
                ("Select Seeds", centered(H * 0.40), lambda: self.go("seeds")),
                (f"AI: {self.difficulty}", centered(H * 0.58), self.cycle_difficulty),
                ("Home", centered(H * 0.76), lambda: self.go("main")),
            ], title="Settings")
        elif name == "boards":
            n = len(self.assets.boards)
            items = [(f"Board {i + 1}", centered(H // (n + 1) * (i + 1)),
                      (lambda i=i: self.pick_board(i))) for i in range(n)]
            items.append(("Back", (W // 2 - 100, H - 75, 200, 50), lambda: self.go("settings")))
            self.scene = MenuScene(self, items)
        elif name == "seeds":
            n = len(self.assets.seeds)
            items = [(f"Seed {i + 1}", centered(H // (n + 1) * (i + 1)),
                      (lambda i=i: self.pick_seed(i))) for i in range(n)]
            items.append(("Back", (W // 2 - 100, H - 75, 200, 50), lambda: self.go("settings")))
            self.scene = MenuScene(self, items)
        elif name == "rules":
            self.scene = RulesScene(self)

    def cycle_difficulty(self):
        order = list(DIFFICULTY)
        self.difficulty = order[(order.index(self.difficulty) + 1) % len(order)]
        self.message(f"AI difficulty: {self.difficulty}")
        self.go("settings")

    def pick_board(self, i):
        self.board_index = i
        self.message("Board selected successfully")

    def pick_seed(self, i):
        self.seed_index = i
        self.message("Seeds selected successfully")

    def start(self, vs_ai):
        agent = DIFFICULTY[self.difficulty]() if vs_ai else None
        self.scene = GameScene(self, vs_ai, agent)

    def _start_benchmark_game(self):
        a = (AlphaBetaAgent(depth=5), AlphaBetaAgent(depth=12, time_limit=1.0))
        if self.benchmark_left % 2 == 0:      # alternate seats between games
            a = a[::-1]
        self.scene = GameScene(self, True, autoplay_agents=a)

    def on_game_over(self, scene):
        if self.benchmark_left:
            self.benchmark_left -= 1
            if self.benchmark_left:
                self._start_benchmark_game()
            else:
                self.quit()

    def quit(self):
        self.running = False

    # ---- main loop (async so the same code runs under pygbag in a browser)
    async def run(self):
        while self.running:
            dt = self.clock.tick(FPS_CAP) / 1000.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                else:
                    self.scene.handle(event)
            self.scene.update(dt)
            self.scene.draw(self.screen)
            pygame.display.flip()
            if isinstance(self.scene, GameScene):
                self.scene.logger.frame(dt)
            await asyncio.sleep(0)
        pygame.quit()
