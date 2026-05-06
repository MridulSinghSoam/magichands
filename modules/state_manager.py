"""
modules/state_manager.py
─────────────────────────
Central mutable state shared across subsystems.
"""

import time
import numpy as np


# ── Color themes (BGR) ──────────────────────────────────────────────────────
THEMES = [
    # name,         primary-BGR,          accent-BGR,           glow-BGR
    ("Arcane Blue",  (255, 180,  60),     (255, 255, 120),      (255, 100,  20)),
    ("Violet Dream", (220,  80, 160),     (255, 150, 220),      (200,  40, 120)),
    ("Neon Green",   ( 50, 255, 100),     (150, 255, 200),      ( 20, 200,  60)),
    ("Solar Flare",  (  0, 120, 255),     ( 40, 200, 255),      (  0,  60, 200)),
    ("Rose Gold",    (100, 160, 255),     (180, 200, 255),      ( 60, 100, 220)),
]


class StateManager:
    def __init__(self):
        self.gestures_enabled: bool = True

        # Theme
        self.theme_idx: int   = 0
        self._refresh_theme()

        # Music
        self.music_playing: bool  = False
        self.track_index: int     = 0

        # Volume (0–100)
        self.volume: float        = 50.0

        # Active effects
        self.magic_circle_active: bool  = False
        self.energy_ball_active:  bool  = False
        self.ok_menu_active:      bool  = False

        self.effects_active: set  = set()   # generic tag set

        # Last pinch position (for ripple origin)
        self.last_pinch_pos: tuple | None = None

        # Last gesture timestamps
        self.last_gesture_time: dict = {}

        # Energy ball state
        self.energy_ball_radius: float  = 0
        self.energy_ball_center: tuple  = (0, 0)

        # Laser beam state
        self.laser_active:  bool  = False
        self.laser_start:   tuple = (0, 0)
        self.laser_end:     tuple = (0, 0)
        self.laser_until:   float = 0

        # OK menu state
        self.ok_menu_pos:   tuple = (0, 0)
        self.ok_menu_until: float = 0

        # Magic circle
        self.magic_circle_angle: float = 0

    # ─────────────────────────────────────────────────────────
    def _refresh_theme(self):
        name, primary, accent, glow = THEMES[self.theme_idx]
        self.theme_name: str    = name
        self.theme_primary      = primary
        self.theme_accent       = accent
        self.theme_glow         = glow

    def next_theme(self):
        self.theme_idx = (self.theme_idx + 1) % len(THEMES)
        self._refresh_theme()
        return self.theme_name

    @property
    def primary(self):  return self.theme_primary
    @property
    def accent(self):   return self.theme_accent
    @property
    def glow(self):     return self.theme_glow

    # ─────────────────────────────────────────────────────────
    def reset_effects(self):
        """Fist gesture / manual reset."""
        self.magic_circle_active = False
        self.energy_ball_active  = False
        self.ok_menu_active      = False
        self.laser_active        = False
        self.effects_active.clear()

    def mark_gesture(self, name: str):
        self.last_gesture_time[name] = time.time()

    def seconds_since(self, name: str) -> float:
        t = self.last_gesture_time.get(name, 0)
        return time.time() - t
