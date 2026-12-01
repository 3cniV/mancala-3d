"""Image loading with drawn fall-backs, so the game still runs if an image is missing."""
from __future__ import annotations

import os

import pygame

SCREEN_SIZE = (1037, 521)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE_DIR = os.path.join(ROOT, "images")

BOARD_FILES = ["board.png", "board2.png"]
SEED_FILES = ["blue.png", "red.png"]
SEED_COLOURS = [(40, 90, 200), (190, 40, 40)]
BOARD_COLOURS = [(110, 62, 30), (70, 45, 28)]

# Top-left anchor of each pit/store on the 1037x521 board images (index = engine index)
BIN_POSITIONS = [
    (160, 315), (290, 315), (420, 315), (550, 315), (680, 315), (810, 315),   # player 0 pits
    (970, 130),                                                                 # player 0 store
    (810, 165), (680, 165), (550, 165), (420, 165), (290, 165), (160, 165),   # player 1 pits
    (40, 130),                                                                  # player 1 store
]


def _path(name: str) -> str:
    return os.path.join(IMAGE_DIR, name)


def _load(name: str, alpha: bool):
    p = _path(name)
    if not os.path.exists(p):
        return None
    try:
        img = pygame.image.load(p)
        return img.convert_alpha() if alpha else img.convert()
    except pygame.error:
        return None


def _fallback_board(colour) -> pygame.Surface:
    s = pygame.Surface(SCREEN_SIZE)
    s.fill((215, 210, 200))
    pygame.draw.rect(s, colour, (15, 70, 1007, 400), border_radius=60)
    dark = tuple(max(0, c - 35) for c in colour)
    for i, (x, y) in enumerate(BIN_POSITIONS):
        if i in (6, 13):
            pygame.draw.rect(s, dark, (x - 20, y - 30, 75, 300), border_radius=35)
        else:
            pygame.draw.ellipse(s, dark, (x - 35, y - 30, 115, 85))
    return s


def _fallback_seed(colour) -> pygame.Surface:
    s = pygame.Surface((14, 14), pygame.SRCALPHA)
    pygame.draw.circle(s, colour, (7, 7), 7)
    pygame.draw.circle(s, (255, 255, 255), (5, 5), 2)
    return s


def _fallback_background() -> pygame.Surface:
    s = pygame.Surface(SCREEN_SIZE)
    for y in range(SCREEN_SIZE[1]):
        t = y / SCREEN_SIZE[1]
        s.fill((int(120 - 60 * t), int(70 - 35 * t), int(35 - 15 * t)), (0, y, SCREEN_SIZE[0], 1))
    return s


class Assets:
    def __init__(self):
        self.background = _load("main_bg.jpg", False) or _fallback_background()
        self.rules_bg = _load("rules.jpg", False) or self.background
        self.boards = [(_load(f, False) or _fallback_board(BOARD_COLOURS[i]))
                       for i, f in enumerate(BOARD_FILES)]
        self.seeds = [(_load(f, True) or _fallback_seed(SEED_COLOURS[i]))
                      for i, f in enumerate(SEED_FILES)]
        self.missing = [f for f in ["main_bg.jpg", "rules.jpg", *BOARD_FILES, *SEED_FILES]
                        if not os.path.exists(_path(f))]
