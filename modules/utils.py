"""
modules/utils.py
─────────────────
Utility helpers: FPS counter, help overlay drawing.
"""

import cv2
import numpy as np
import time
from collections import deque


class FPSCounter:
    """Rolling-average FPS counter."""

    def __init__(self, window: int = 30):
        self._times: deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        self._times.append(time.time())
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / max(elapsed, 1e-6)


# ── Help overlay ──────────────────────────────────────────────────────────────

_HELP_LINES = [
    ("ARCANE HANDS — Gesture Reference", None),
    ("", None),
    ("✋  Open Palm",   "Glowing heart shower + Magic Circle"),
    ("🤏  Pinch",       "Play / Pause music  +  Ripple effect"),
    ("🔍  Zoom",        "System volume  ↑↓  +  Circular UI"),
    ("✨  Magic Circle","Auto when palm is open + steady"),
    ("👉  Swipe L/R",   "Prev / Next track  +  Motion trail"),
    ("✊  Fist",        "Reset all effects  +  Burst animation"),
    ("🤲  Two Hands",   "Glowing energy ball between palms"),
    ("☝️   Finger Gun",  "Laser beam shoot effect"),
    ("✌️   Peace Sign",  "Cycle visual theme  (9 colors)"),
    ("👌  OK",          "Floating radial menu"),
    ("", None),
    ("Keyboard Controls:", None),
    ("  Q / ESC",   "Quit"),
    ("  T",         "Toggle gestures ON/OFF"),
    ("  R",         "Reset all effects"),
    ("  H",         "Hide this help panel"),
]


def draw_help_overlay(frame, W: int, H: int):
    """Draw a semi-transparent help panel."""
    panel_w = 560
    panel_h = len(_HELP_LINES) * 26 + 40
    px      = (W - panel_w) // 2
    py      = (H - panel_h) // 2

    # Background
    panel = frame[py:py + panel_h, px:px + panel_w].copy()
    dark  = np.full_like(panel, (15, 15, 30))
    cv2.addWeighted(panel, 0.15, dark, 0.85, 0, panel)
    frame[py:py + panel_h, px:px + panel_w] = panel

    # Border
    cv2.rectangle(frame, (px, py), (px + panel_w, py + panel_h),
                  (100, 100, 200), 1, cv2.LINE_AA)

    y = py + 28
    for gesture, desc in _HELP_LINES:
        if gesture == "":
            y += 10
            continue
        if desc is None:
            # Section header
            cv2.putText(frame, gesture, (px + 16, y),
                        cv2.FONT_HERSHEY_DUPLEX, 0.65,
                        (200, 180, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(frame, gesture, (px + 16, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                        (120, 200, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, desc, (px + 200, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                        (200, 200, 200), 1, cv2.LINE_AA)
        y += 26
