# ✨ Arcane Hands
### Real-Time Hand Gesture Interactive System

Built with **OpenCV** + **MediaPipe** | Python 3.10+

---

## Installation

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

---

## Gesture Reference

| Gesture | Action | Visual Effect |
|---|---|---|
| ✋ Open Palm | Activates magic circle | Heart shower + Doctor Strange ring |
| 🤏 Pinch | Toggle music play/pause | Ripple animation at pinch point |
| 🔍 Zoom | System volume ↑↓ | Expanding/contracting circular UI |
| 👉 Swipe L/R | Prev/Next track | Motion trail + arrow |
| ✊ Fist | Reset all effects | Burst explosion animation |
| 🤲 Two Hands | Energy ball | Glowing orb between palms |
| ☝️ Finger Gun | Laser shoot | Beam of light from index finger |
| ✌️ Peace Sign | Cycle theme colors | Aura + theme label flash |
| 👌 OK Sign | Open radial menu | Floating UI around hand |

---

## Keyboard Controls

| Key | Action |
|---|---|
| `Q` / `ESC` | Quit |
| `T` | Toggle gestures ON/OFF |
| `R` | Reset all effects |
| `H` | Show/hide help overlay |

---

## Architecture

```
gesture_system/
├── main.py                   # Entry point, main loop
└── modules/
    ├── tracker.py            # MediaPipe hand tracking + EMA smoothing
    ├── gesture_detector.py   # Pose → gesture classification
    ├── renderer.py           # All OpenCV visual effects
    ├── particle_engine.py    # BGRA particle system
    ├── action_handler.py     # Gesture → system action mapping
    ├── state_manager.py      # Shared mutable state
    └── utils.py              # FPS counter, help overlay
```

---

## Features
- **EMA landmark smoothing** — eliminates jitter without lag
- **Per-frame BGRA overlay** — all effects alpha-composited
- **Particle system** — hearts, ripples, bursts, sparks, energy dots, trails
- **Doctor Strange Magic Circle** — rotating multi-ring glyph with rune marks
- **9 color themes** — cycle with Peace gesture
- **System volume + media keys** — cross-platform (Linux ALSA/PulseAudio, macOS, Windows pycaw)
- **FPS counter** — live HUD
- **Modular** — easy to add new gestures by extending `gesture_detector.py` + `renderer.py`

---

## Extending

### Add a new gesture
1. Add detection logic in `modules/gesture_detector.py → _classify()`
2. Add visual effect in `modules/renderer.py → draw()`
3. Add action in `modules/action_handler.py → handle()`

That's it — the pipeline handles everything else.
