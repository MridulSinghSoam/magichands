"""
modules/renderer.py
────────────────────
Draws all visual effects onto the camera frame.

Pipeline per frame:
  1. Draw skeleton / landmarks on base frame
  2. Create BGRA overlay for alpha-composited effects
  3. Render per-gesture effects
  4. Update + draw particles
  5. Composite overlay → frame
  6. Draw HUD (gesture label, FPS, status bar)
"""

import cv2
import numpy as np
import math
import time


def _lerp(a, b, t):
    return a + (b - a) * t


def _ease_out(t):
    return 1 - (1 - t) ** 2


def _alpha_composite(base_bgr, overlay_bgra):
    """Fast in-place alpha composite of BGRA overlay onto BGR base."""
    a     = overlay_bgra[:, :, 3:4].astype(np.float32) / 255.0
    bg    = base_bgr.astype(np.float32)
    fg    = overlay_bgra[:, :, :3].astype(np.float32)
    result = fg * a + bg * (1 - a)
    np.clip(result, 0, 255, out=result)
    base_bgr[:] = result.astype(np.uint8)


def _glow_circle(overlay, cx, cy, r, color_bgr, alpha,
                 glow_layers=4, glow_spread=12):
    """Draw a glowing filled / hollow circle."""
    for i in range(glow_layers, 0, -1):
        gr   = r + i * glow_spread
        ga   = alpha * (0.12 * (glow_layers - i + 1) / glow_layers)
        cv2.circle(overlay, (cx, cy), gr,
                   (*color_bgr, int(ga * 255)), -1, cv2.LINE_AA)
    cv2.circle(overlay, (cx, cy), r,
               (*color_bgr, int(alpha * 230)), -1, cv2.LINE_AA)


def _glow_line(overlay, pt1, pt2, color_bgr, alpha, width=3):
    for w, a in [(width + 8, 0.15), (width + 4, 0.30), (width, 1.0)]:
        cv2.line(overlay, pt1, pt2,
                 (*color_bgr, int(alpha * a * 255)), w, cv2.LINE_AA)


class Renderer:
    def __init__(self, W: int, H: int):
        self.W  = W
        self.H  = H
        self._prev_t = time.time()
        self._trail_pts: dict[int, list] = {}   # hand_id → recent palm positions

        # Static heart glyph cache
        self._frame_count = 0

    # ─── Main entry ──────────────────────────────────────────
    def draw(self, frame, hands_data: dict, gestures: dict,
             particles, state, fps: float):

        now = time.time()
        dt  = now - self._prev_t
        self._prev_t = now
        self._frame_count += 1

        # ── 1. Overlay canvas (BGRA) ─────────────────────────
        overlay = np.zeros((self.H, self.W, 4), dtype=np.uint8)

        # ── 2. Draw skeleton ─────────────────────────────────
        if hands_data:
            self._draw_skeleton(frame, hands_data)

        # ── 3. Per-gesture effects ───────────────────────────
        for hid, gesture in gestures.items():
            info = hands_data.get(hid)
            if info is None:
                continue
            lm   = info["lm"]
            palm = (int(lm[9, 0]), int(lm[9, 1]))

            if gesture == "OPEN_PALM":
                self._fx_magic_circle(overlay, lm, state, now)
                # Continuously spawn hearts
                if self._frame_count % 8 == 0:
                    particles.spawn_hearts(
                        palm[0], palm[1] - 50, count=2,
                        color=state.primary)

            elif gesture == "PINCH":
                t4 = (int(lm[4, 0]), int(lm[4, 1]))
                t8 = (int(lm[8, 0]), int(lm[8, 1]))
                mx = (t4[0] + t8[0]) // 2
                my = (t4[1] + t8[1]) // 2
                self._fx_pinch_icon(overlay, mx, my, state)

            elif gesture == "ZOOM":
                self._fx_zoom_ui(overlay, lm, state)

            elif gesture in ("SWIPE_LEFT", "SWIPE_RIGHT"):
                self._fx_trail(overlay, hid, palm, state, gesture)

            elif gesture == "FIST":
                pass  # burst spawned on transition in action_handler

            elif gesture == "TWO_HANDS":
                self._fx_energy_ball(overlay, hands_data, state, now, particles)

            elif gesture == "FINGER_GUN":
                self._fx_laser(overlay, state, now)

            elif gesture == "PEACE":
                self._fx_peace_aura(overlay, lm, state, now)

            elif gesture == "OK":
                self._fx_ok_menu(overlay, state, now)

        # ── Trail update ─────────────────────────────────────
        for hid, info in hands_data.items():
            palm = (int(info["lm"][9, 0]), int(info["lm"][9, 1]))
            if gestures.get(hid) in ("SWIPE_LEFT", "SWIPE_RIGHT"):
                particles.spawn_trail(palm[0], palm[1], color=state.accent)

        # ── 4. Particles ─────────────────────────────────────
        particles.update(dt)
        particles.draw(frame, overlay)

        # ── 5. Composite ─────────────────────────────────────
        _alpha_composite(frame, overlay)

        # ── 6. HUD ───────────────────────────────────────────
        self._draw_hud(frame, gestures, state, fps, particles.count())

        return frame

    # ─── Skeleton ────────────────────────────────────────────
    def _draw_skeleton(self, frame, hands_data: dict):
        CONNECTIONS = [
            (0,1),(1,2),(2,3),(3,4),
            (0,5),(5,6),(6,7),(7,8),
            (0,9),(9,10),(10,11),(11,12),
            (0,13),(13,14),(14,15),(15,16),
            (0,17),(17,18),(18,19),(19,20),
            (5,9),(9,13),(13,17),
        ]
        for info in hands_data.values():
            lm = info["lm"]
            for a, b in CONNECTIONS:
                pt1 = (int(lm[a, 0]), int(lm[a, 1]))
                pt2 = (int(lm[b, 0]), int(lm[b, 1]))
                cv2.line(frame, pt1, pt2, (180, 200, 255), 1, cv2.LINE_AA)
            for i in range(21):
                pt = (int(lm[i, 0]), int(lm[i, 1]))
                cv2.circle(frame, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, pt, 4, (80, 120, 255), 1, cv2.LINE_AA)

    # ─── FX: Open Palm + Magic Circle ────────────────────────
    def _fx_magic_circle(self, overlay, lm, state, now: float):
        palm   = np.array([lm[9, :2]], dtype=np.float32)
        cx, cy = int(lm[9, 0]), int(lm[9, 1])

        # Rotate angle
        wrist  = lm[0, :2]
        mid_mc = lm[9, :2]
        angle  = math.atan2(mid_mc[1] - wrist[1], mid_mc[0] - wrist[0])
        state.magic_circle_angle += 0.04

        outer_r = 90
        mid_r   = 60
        inner_r = 35
        col     = state.primary
        acc     = state.accent
        glow    = state.glow

        # Outer glow ring
        for i in range(6, 0, -1):
            r  = outer_r + i * 6
            ga = 0.06 * (7 - i) / 6
            cv2.circle(overlay, (cx, cy), r, (*glow, int(ga * 255)), 2, cv2.LINE_AA)

        # Rotating segmented ring
        segs = 12
        for i in range(segs):
            a1 = state.magic_circle_angle + (math.pi * 2 / segs) * i
            a2 = a1 + math.pi * 2 / segs * 0.7
            pts_list = []
            for t_steps in range(20):
                t = t_steps / 19
                a = _lerp(a1, a2, t)
                pts_list.append((
                    int(cx + math.cos(a) * outer_r),
                    int(cy + math.sin(a) * outer_r)
                ))
            pts_arr = np.array(pts_list, dtype=np.int32)
            cv2.polylines(overlay, [pts_arr], False, (*col, 220), 2, cv2.LINE_AA)

        # Inner rotating ring (opposite direction)
        for i in range(8):
            a1 = -state.magic_circle_angle * 1.5 + (math.pi * 2 / 8) * i
            a2 = a1 + math.pi * 2 / 8 * 0.6
            pts_list = []
            for t_steps in range(12):
                t = t_steps / 11
                a = _lerp(a1, a2, t)
                pts_list.append((
                    int(cx + math.cos(a) * mid_r),
                    int(cy + math.sin(a) * mid_r)
                ))
            pts_arr = np.array(pts_list, dtype=np.int32)
            cv2.polylines(overlay, [pts_arr], False, (*acc, 200), 2, cv2.LINE_AA)

        # Central glow dot
        _glow_circle(overlay, cx, cy, inner_r, col, 0.6,
                     glow_layers=3, glow_spread=8)

        # Rune-like marks at cardinal points
        for i in range(4):
            a = state.magic_circle_angle * 0.5 + math.pi * i / 2
            rx = int(cx + math.cos(a) * outer_r)
            ry = int(cy + math.sin(a) * outer_r)
            cv2.circle(overlay, (rx, ry), 5, (*acc, 220), -1, cv2.LINE_AA)
            cv2.circle(overlay, (rx, ry), 8, (*col, 100), 1, cv2.LINE_AA)

    # ─── FX: Pinch icon ──────────────────────────────────────
    def _fx_pinch_icon(self, overlay, mx: int, my: int, state):
        icon = "▶" if not state.music_playing else "⏸"
        col  = state.accent
        _glow_circle(overlay, mx, my, 28, col, 0.7, glow_layers=3, glow_spread=8)
        # Draw simple ▶ / ⏸ via rectangles
        if state.music_playing:
            # Two bars
            cv2.rectangle(overlay, (mx - 10, my - 14), (mx - 3, my + 14),
                          (*col, 220), -1)
            cv2.rectangle(overlay, (mx + 3,  my - 14), (mx + 10, my + 14),
                          (*col, 220), -1)
        else:
            # Triangle
            pts = np.array([[mx - 10, my - 14],
                            [mx - 10, my + 14],
                            [mx + 12, my]], np.int32)
            cv2.fillPoly(overlay, [pts], (*col, 230))

    # ─── FX: Zoom circular UI ────────────────────────────────
    def _fx_zoom_ui(self, overlay, lm, state):
        cx, cy = int(lm[9, 0]), int(lm[9, 1])
        spread = float(np.linalg.norm(lm[4, :2] - lm[8, :2]))
        r      = int(np.clip(spread * 0.8, 30, 160))
        col    = state.primary
        acc    = state.accent

        # Arc representing volume
        vol_frac = state.volume / 100.0
        cv2.circle(overlay, (cx, cy), r, (*col, 60), 2, cv2.LINE_AA)

        # Filled arc for current volume
        start_a = -90
        end_a   = start_a + int(360 * vol_frac)
        cv2.ellipse(overlay, (cx, cy), (r, r), 0,
                    start_a, end_a, (*acc, 200), 4, cv2.LINE_AA)

        # Glow at thumb/index tips
        t4 = (int(lm[4, 0]), int(lm[4, 1]))
        t8 = (int(lm[8, 0]), int(lm[8, 1]))
        for tp in (t4, t8):
            _glow_circle(overlay, tp[0], tp[1], 10, acc, 0.8,
                         glow_layers=2, glow_spread=6)

        # Volume % text
        vol_txt = f"{int(state.volume)}%"
        tw, th  = 10 * len(vol_txt), 14
        cv2.putText(overlay, vol_txt,
                    (cx - tw // 2, cy + 6),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (*acc, 230), 1, cv2.LINE_AA)

    # ─── FX: Swipe trail ─────────────────────────────────────
    def _fx_trail(self, overlay, hid: int, palm: tuple, state, gesture: str):
        # Directional arrow glow
        col = state.primary
        arrow_len = 80
        if gesture == "SWIPE_RIGHT":
            pts = [(palm[0] - arrow_len, palm[1]),
                   (palm[0], palm[1]),
                   (palm[0] + arrow_len, palm[1])]
        else:
            pts = [(palm[0] + arrow_len, palm[1]),
                   (palm[0], palm[1]),
                   (palm[0] - arrow_len, palm[1])]

        for i in range(len(pts) - 1):
            _glow_line(overlay, pts[i], pts[i+1], col, 0.8, width=3)

    # ─── FX: Energy ball (two hands) ─────────────────────────
    def _fx_energy_ball(self, overlay, hands_data: dict, state, now: float, particles):
        ids   = list(hands_data.keys())
        if len(ids) < 2:
            return
        lm0   = hands_data[ids[0]]["lm"]
        lm1   = hands_data[ids[1]]["lm"]
        p0    = lm0[9, :2]
        p1    = lm1[9, :2]
        mid   = ((p0 + p1) / 2).astype(int)
        dist  = float(np.linalg.norm(p0 - p1))
        r     = int(np.clip(dist * 0.18, 20, 180))

        col   = state.primary
        acc   = state.accent

        # Pulsing glow layers
        pulse = 0.5 + 0.5 * math.sin(now * 5)
        _glow_circle(overlay, mid[0], mid[1],
                     r + int(pulse * 15), col, 0.55,
                     glow_layers=5, glow_spread=10)

        # Inner bright core
        _glow_circle(overlay, mid[0], mid[1], int(r * 0.4), acc, 0.85,
                     glow_layers=2, glow_spread=6)

        # Lines from each palm to ball
        for p in (p0, p1):
            _glow_line(overlay, tuple(p.astype(int)), tuple(mid),
                       col, 0.5, width=2)

        # Spawn energy particles
        if int(now * 30) % 2 == 0:
            particles.spawn_energy_dot(mid[0], mid[1], color=acc)

        state.energy_ball_center = tuple(mid)
        state.energy_ball_radius  = r

    # ─── FX: Laser beam ──────────────────────────────────────
    def _fx_laser(self, overlay, state, now: float):
        if not state.laser_active:
            return
        if now > state.laser_until:
            state.laser_active = False
            return
        alpha = max(0.0, (state.laser_until - now) / 0.5)
        col   = state.primary
        _glow_line(overlay, state.laser_start, state.laser_end, col,
                   alpha, width=2)
        # Muzzle flash
        _glow_circle(overlay, state.laser_start[0], state.laser_start[1],
                     14, state.accent, alpha, glow_layers=2, glow_spread=6)

    # ─── FX: Peace aura ──────────────────────────────────────
    def _fx_peace_aura(self, overlay, lm, state, now: float):
        cx, cy = int(lm[9, 0]), int(lm[9, 1])
        col    = state.primary
        pulse  = 0.5 + 0.5 * math.sin(now * 4)
        for layer in range(3):
            r  = 60 + layer * 20 + int(pulse * 8)
            ga = 0.25 - layer * 0.06
            cv2.circle(overlay, (cx, cy), r, (*col, int(ga * 255)), 2, cv2.LINE_AA)

        # Theme name badge
        txt  = state.theme_name
        tw   = 10 * len(txt)
        cv2.putText(overlay, txt,
                    (cx - tw // 2, cy - 80),
                    cv2.FONT_HERSHEY_DUPLEX, 0.65,
                    (*state.accent, 220), 1, cv2.LINE_AA)

    # ─── FX: OK radial menu ──────────────────────────────────
    def _fx_ok_menu(self, overlay, state, now: float):
        if not state.ok_menu_active:
            return
        if now > state.ok_menu_until:
            state.ok_menu_active = False
            return

        cx, cy  = state.ok_menu_pos
        alpha   = min(1.0, (state.ok_menu_until - now) / 0.5)
        col     = state.primary
        acc     = state.accent
        items   = ["🎵 Music", "🔊 Volume", "🎨 Theme", "✨ FX", "❌ Close"]
        n       = len(items)
        r       = 90

        for i, label in enumerate(items):
            a    = -math.pi / 2 + math.pi * 2 * i / n
            ix   = int(cx + math.cos(a) * r)
            iy   = int(cy + math.sin(a) * r)
            _glow_circle(overlay, ix, iy, 28, col, alpha * 0.8,
                         glow_layers=2, glow_spread=6)
            # Item label (without emoji for cv2)
            txt  = label.split()[-1]   # last word
            tw   = 7 * len(txt)
            cv2.putText(overlay, txt, (ix - tw // 2, iy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (*acc, int(alpha * 220)), 1, cv2.LINE_AA)

        # Centre glow
        _glow_circle(overlay, cx, cy, 18, acc, alpha, glow_layers=2, glow_spread=5)

    # ─── HUD ─────────────────────────────────────────────────
    def _draw_hud(self, frame, gestures: dict, state, fps: float, particle_count: int):
        H, W = frame.shape[:2]

        # ── Dark top bar ─────────────────────────────────────
        bar = np.zeros((44, W, 3), dtype=np.uint8)
        bar[:] = (18, 18, 28)
        cv2.addWeighted(frame[:44], 0.3, bar, 0.7, 0, frame[:44])

        # FPS
        cv2.putText(frame, f"FPS {fps:.0f}",
                    (12, 28), cv2.FONT_HERSHEY_DUPLEX, 0.7,
                    (80, 220, 120), 1, cv2.LINE_AA)

        # Gesture labels
        gesture_vals = list(gestures.values())
        if gesture_vals:
            label = " | ".join(set(gesture_vals))
            cv2.putText(frame, label,
                        (140, 28), cv2.FONT_HERSHEY_DUPLEX, 0.7,
                        state.accent, 1, cv2.LINE_AA)

        # Theme dot
        cv2.circle(frame, (W - 60, 22), 8, state.primary, -1, cv2.LINE_AA)
        cv2.putText(frame, state.theme_name,
                    (W - 50 - len(state.theme_name) * 9 - 5, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, state.accent, 1)

        # Particle count (bottom right corner)
        cv2.putText(frame, f"✦ {particle_count}",
                    (W - 80, H - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 180), 1)

        # Music status (bottom left)
        if state.music_playing:
            status = f"♪ Track {state.track_index + 1}"
        else:
            status = "⏸ Paused"
        cv2.putText(frame, status,
                    (12, H - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, state.accent, 1)

        # Gesture OFF warning
        if not state.gestures_enabled:
            cv2.putText(frame, "GESTURES OFF [T to enable]",
                        (W // 2 - 180, H // 2),
                        cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 80, 255), 2)
