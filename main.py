"""
╔══════════════════════════════════════════════════════════╗
║     ARCANE HANDS — Real-Time Hand Gesture System         ║
║     Built with OpenCV + MediaPipe                        ║
╚══════════════════════════════════════════════════════════╝

Controls:
  Q / ESC  — Quit
  T        — Toggle gesture enable/disable
  H        — Show/hide help overlay
  1-9      — Toggle individual gestures on/off

Gestures:
  ✋ Open Palm     → Animated glowing heart + particles
  🤏 Pinch        → Toggle music play/pause + ripple
  🔍 Zoom         → System volume ↑↓ + circular UI
  ✨ Magic Circle → Doctor Strange ring effect
  👉 Swipe L/R    → Change music track + motion trail
  ✊ Fist         → Reset all effects + burst animation
  🤲 Two Hands    → Glowing energy ball between palms
  👆 Finger Gun   → Laser beam shoot animation
  ✌️  Peace Sign   → Cycle visual theme colors
  👌 OK Sign      → Floating radial menu
"""

import cv2
import sys
import time

from modules.tracker import HandTracker
from modules.gesture_detector import GestureDetector
from modules.renderer import Renderer
from modules.action_handler import ActionHandler
from modules.particle_engine import ParticleEngine
from modules.state_manager import StateManager
from modules.utils import FPSCounter, draw_help_overlay


def main():
    # ── Init webcam ──────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Check that a camera is connected.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Camera: {W}×{H}")

    # ── Init subsystems ──────────────────────────────────────
    tracker      = HandTracker(max_hands=2, detection_conf=0.7, tracking_conf=0.6)
    detector     = GestureDetector()
    renderer     = Renderer(W, H)
    actions      = ActionHandler()
    particles    = ParticleEngine()
    state        = StateManager()
    fps_counter  = FPSCounter()

    show_help    = False
    prev_gestures = {}

    print("[INFO] Arcane Hands ready. Press H for help, Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame grab failed – retrying…")
            time.sleep(0.01)
            continue

        # Mirror for natural interaction
        frame = cv2.flip(frame, 1)
        fps   = fps_counter.tick()

        # ── Track hands ─────────────────────────────────────
        hands_data = tracker.process(frame)

        # ── Detect gestures ──────────────────────────────────
        gestures = {}
        if state.gestures_enabled and hands_data:
            gestures = detector.detect(hands_data, W, H)

        # ── Fire actions on NEW gestures ─────────────────────
        for hand_id, gesture in gestures.items():
            prev = prev_gestures.get(hand_id)
            if gesture != prev:
                actions.handle(gesture, hands_data.get(hand_id), particles, state, W, H)
        prev_gestures = dict(gestures)

        # ── Render frame ─────────────────────────────────────
        canvas = renderer.draw(frame, hands_data, gestures, particles, state, fps)

        # ── Help overlay ─────────────────────────────────────
        if show_help:
            draw_help_overlay(canvas, W, H)

        cv2.imshow("✨ Arcane Hands", canvas)

        # ── Key handling ─────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):           # Q / ESC → quit
            break
        elif key == ord('t'):               # T → toggle gestures
            state.gestures_enabled = not state.gestures_enabled
            status = "ON" if state.gestures_enabled else "OFF"
            print(f"[INFO] Gestures {status}")
        elif key == ord('h'):               # H → help
            show_help = not show_help
        elif key == ord('r'):               # R → reset effects
            particles.clear()
            state.reset_effects()

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Arcane Hands closed.")


if __name__ == "__main__":
    main()
