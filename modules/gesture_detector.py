"""
modules/gesture_detector.py
────────────────────────────
Classifies hand poses into named gestures.
Uses smoothed landmark positions from the tracker.

Gesture labels
--------------
OPEN_PALM   PINCH   ZOOM   MAGIC_CIRCLE
SWIPE_LEFT  SWIPE_RIGHT
FIST        FINGER_GUN  PEACE  OK  TWO_HANDS
UNKNOWN
"""

import numpy as np
import time
from collections import deque


def _dist(a, b) -> float:
    return float(np.linalg.norm(np.array(a) - np.array(b)))


def _finger_extended(lm, tip_idx: int, pip_idx: int, mcp_idx: int) -> bool:
    """True if finger tip is further from wrist than its PIP joint."""
    wrist = lm[0, :2]
    tip   = lm[tip_idx, :2]
    pip   = lm[pip_idx, :2]
    return _dist(tip, wrist) > _dist(pip, wrist)


def _thumb_extended(lm, handedness: str) -> bool:
    """Thumb check using x-axis separation (mirrored for left hand)."""
    tip = lm[4, :2]
    ip  = lm[3, :2]
    mcp = lm[2, :2]
    return _dist(tip, mcp) > _dist(ip, mcp) * 1.1


class GestureDetector:
    """
    Stateless classifier + swipe state machine.

    detect(hands_data, W, H) → dict  {hand_idx: gesture_str}
    """

    def __init__(self):
        # Swipe detection state
        self._wrist_history: dict[int, deque] = {}
        self._swipe_cooldown: dict[int, float] = {}
        self._swipe_window   = 0.5   # seconds
        self._swipe_px       = 120   # pixels threshold
        self._swipe_cd       = 1.0   # cooldown seconds

    # ─────────────────────────────────────────────────────────
    def detect(self, hands_data: dict, W: int, H: int) -> dict[int, str]:
        now     = time.time()
        result  = {}

        hand_ids = list(hands_data.keys())

        # TWO_HANDS check (requires exactly 2 hands)
        if len(hand_ids) == 2:
            for hid in hand_ids:
                result[hid] = "TWO_HANDS"
            return result

        for hid, info in hands_data.items():
            lm         = info["lm"]        # (21,3) pixel + z
            handedness = info["handedness"]
            gesture    = self._classify(lm, handedness, hid, now)
            result[hid] = gesture

        return result

    # ─────────────────────────────────────────────────────────
    def _classify(self, lm, handedness: str, hid: int, now: float) -> str:
        lm2 = lm[:, :2]   # just x,y pixels

        # ── Finger extension states ─────────────────────────
        index_ext  = _finger_extended(lm, 8,  6,  5)
        middle_ext = _finger_extended(lm, 12, 10, 9)
        ring_ext   = _finger_extended(lm, 16, 14, 13)
        pinky_ext  = _finger_extended(lm, 20, 18, 17)
        thumb_ext  = _thumb_extended(lm, handedness)

        ext_count  = sum([thumb_ext, index_ext, middle_ext, ring_ext, pinky_ext])

        # ── Pinch distance ──────────────────────────────────
        pinch_d    = _dist(lm2[4], lm2[8])   # thumb tip ↔ index tip

        # ── FIST ────────────────────────────────────────────
        if ext_count == 0:
            self._update_wrist_history(hid, lm2[0], now)
            return "FIST"

        # ── OPEN PALM ───────────────────────────────────────
        if ext_count == 5:
            # Check swipe before returning OPEN_PALM
            swipe = self._check_swipe(hid, lm2[0], now)
            self._update_wrist_history(hid, lm2[0], now)
            if swipe:
                return swipe
            return "OPEN_PALM"

        # ── PINCH ───────────────────────────────────────────
        hand_scale = _dist(lm2[0], lm2[9])   # wrist→middle MCP as ref
        if pinch_d < hand_scale * 0.28 and not middle_ext:
            self._update_wrist_history(hid, lm2[0], now)
            return "PINCH"

        # ── ZOOM (thumb + index spread, others folded) ──────
        if thumb_ext and index_ext and not middle_ext and not ring_ext and not pinky_ext:
            zoom_d = _dist(lm2[4], lm2[8])
            if zoom_d > hand_scale * 0.35:
                self._update_wrist_history(hid, lm2[0], now)
                return "ZOOM"

        # ── FINGER GUN (index + thumb, others tucked) ───────
        if index_ext and thumb_ext and not middle_ext and not ring_ext and not pinky_ext:
            self._update_wrist_history(hid, lm2[0], now)
            return "FINGER_GUN"

        # ── PEACE / V-sign ──────────────────────────────────
        if index_ext and middle_ext and not ring_ext and not pinky_ext:
            self._update_wrist_history(hid, lm2[0], now)
            return "PEACE"

        # ── OK sign ─────────────────────────────────────────
        # Thumb + index form ring; middle/ring/pinky extended
        if pinch_d < hand_scale * 0.32 and middle_ext and ring_ext and pinky_ext:
            self._update_wrist_history(hid, lm2[0], now)
            return "OK"

        self._update_wrist_history(hid, lm2[0], now)
        return "UNKNOWN"

    # ─────────────────────────────────────────────────────────
    def _update_wrist_history(self, hid: int, wrist_pos, now: float):
        if hid not in self._wrist_history:
            self._wrist_history[hid] = deque()
        self._wrist_history[hid].append((now, wrist_pos.copy()))
        # Keep only recent entries
        while (self._wrist_history[hid] and
               now - self._wrist_history[hid][0][0] > self._swipe_window):
            self._wrist_history[hid].popleft()

    def _check_swipe(self, hid: int, wrist_pos, now: float) -> str | None:
        """Return SWIPE_LEFT / SWIPE_RIGHT if motion qualifies, else None."""
        cooldown_until = self._swipe_cooldown.get(hid, 0)
        if now < cooldown_until:
            return None

        history = self._wrist_history.get(hid)
        if not history or len(history) < 4:
            return None

        oldest_t, oldest_pos = history[0]
        if now - oldest_t < 0.15:
            return None

        dx = float(wrist_pos[0]) - float(oldest_pos[0])
        dy = float(wrist_pos[1]) - float(oldest_pos[1])

        if abs(dx) > self._swipe_px and abs(dx) > abs(dy) * 1.5:
            self._swipe_cooldown[hid] = now + self._swipe_cd
            return "SWIPE_RIGHT" if dx > 0 else "SWIPE_LEFT"

        return None
