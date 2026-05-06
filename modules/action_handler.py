"""
modules/action_handler.py
──────────────────────────
Maps recognized gestures to system actions + spawns initial particles.
All heavy visual rendering lives in renderer.py.
"""

import time
import math
import subprocess
import platform


def _try_volume_change(delta: int):
    """Best-effort system volume via platform-native commands."""
    sys = platform.system()
    try:
        if sys == "Linux":
            # amixer (ALSA)
            direction = "+" if delta > 0 else "-"
            amt = abs(delta)
            subprocess.run(
                ["amixer", "-D", "pulse", "sset", "Master", f"{amt}%{direction}"],
                capture_output=True, timeout=1
            )
        elif sys == "Darwin":
            # macOS: osascript
            cmd = f"set volume output volume (output volume of (get volume settings) + {delta})"
            subprocess.run(["osascript", "-e", cmd], capture_output=True, timeout=1)
        elif sys == "Windows":
            from ctypes import cast, POINTER
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            volume = cast(interface, POINTER(IAudioEndpointVolume))
            current = volume.GetMasterVolumeLevelScalar()
            new_vol = max(0.0, min(1.0, current + delta / 100.0))
            volume.SetMasterVolumeLevelScalar(new_vol, None)
    except Exception:
        pass   # Silently ignore; purely optional


def _try_media_control(action: str):
    """Send media key via pyautogui (best-effort)."""
    try:
        import pyautogui
        pyautogui.press(action)   # 'playpause', 'nexttrack', 'prevtrack'
    except Exception:
        pass


class ActionHandler:
    """
    handle(gesture, hand_info, particles, state, W, H)
    Called once per gesture transition (not every frame).
    """

    def handle(self, gesture: str, hand_info: dict | None,
               particles, state, W: int, H: int):

        now = time.time()

        # ── Pull out useful positions ─────────────────────────
        if hand_info is not None:
            lm    = hand_info["lm"]
            wrist = hand_info["wrist"]
            palm  = (int(lm[9, 0]), int(lm[9, 1]))   # middle MCP
            thumb = (int(lm[4, 0]), int(lm[4, 1]))
            index = (int(lm[8, 0]), int(lm[8, 1]))
            mid_x = (thumb[0] + index[0]) // 2
            mid_y = (thumb[1] + index[1]) // 2
        else:
            palm  = (W // 2, H // 2)
            wrist = palm
            mid_x, mid_y = palm

        c = state.primary   # current theme colour

        # ════════════════════════════════════════════════════
        if gesture == "OPEN_PALM":
            # Glowing hearts above palm + activate magic circle
            particles.spawn_hearts(palm[0], palm[1] - 60,
                                   count=12, color=c)
            state.magic_circle_active = True
            state.mark_gesture("OPEN_PALM")

        elif gesture == "PINCH":
            # Toggle music play/pause + ripple
            state.music_playing = not state.music_playing
            _try_media_control("playpause")
            particles.spawn_ripple(mid_x, mid_y, color=state.accent)
            state.last_pinch_pos = (mid_x, mid_y)
            state.mark_gesture("PINCH")

        elif gesture == "ZOOM":
            # Volume control based on spread distance
            if hand_info is not None:
                import numpy as np
                spread = float(np.linalg.norm(lm[4, :2] - lm[8, :2]))
                hand_scale = float(np.linalg.norm(lm[0, :2] - lm[9, :2]))
                ratio = spread / max(hand_scale, 1)
                # Map ratio to delta: 0.3–1.5 → -5..+5
                delta = int((ratio - 0.75) * 15)
                delta = max(-10, min(10, delta))
                state.volume = max(0, min(100, state.volume + delta))
                _try_volume_change(delta)
            state.mark_gesture("ZOOM")

        elif gesture == "SWIPE_LEFT":
            state.track_index = max(0, state.track_index - 1)
            _try_media_control("prevtrack")
            # Trail spawned live in renderer
            state.mark_gesture("SWIPE_LEFT")

        elif gesture == "SWIPE_RIGHT":
            state.track_index += 1
            _try_media_control("nexttrack")
            state.mark_gesture("SWIPE_RIGHT")

        elif gesture == "FIST":
            # Reset + burst
            state.reset_effects()
            particles.spawn_burst(palm[0], palm[1],
                                  color=state.primary)
            state.mark_gesture("FIST")

        elif gesture == "TWO_HANDS":
            state.energy_ball_active = True
            state.mark_gesture("TWO_HANDS")

        elif gesture == "FINGER_GUN":
            # Laser beam from index tip in pointing direction
            if hand_info is not None:
                tip   = (int(lm[8, 0]),  int(lm[8, 1]))
                base  = (int(lm[5, 0]),  int(lm[5, 1]))
                dx    = tip[0] - base[0]
                dy    = tip[1] - base[1]
                dist  = math.hypot(dx, dy) or 1
                # Extend beam 800px
                ex    = int(tip[0] + dx / dist * 800)
                ey    = int(tip[1] + dy / dist * 800)
                state.laser_active = True
                state.laser_start  = tip
                state.laser_end    = (ex, ey)
                state.laser_until  = time.time() + 0.5
            state.mark_gesture("FINGER_GUN")

        elif gesture == "PEACE":
            new_theme = state.next_theme()
            # Spawn burst with new colour to celebrate
            particles.spawn_burst(palm[0], palm[1],
                                  color=state.primary)
            state.mark_gesture("PEACE")

        elif gesture == "OK":
            state.ok_menu_active = True
            state.ok_menu_pos    = palm
            state.ok_menu_until  = time.time() + 4.0
            state.mark_gesture("OK")

        elif gesture == "UNKNOWN":
            state.magic_circle_active = False
