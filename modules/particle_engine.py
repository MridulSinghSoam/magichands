"""
modules/particle_engine.py
───────────────────────────
Manages all animated particles / ephemeral effects.

Particle types:
  HEART      – floating, fading ♥
  RIPPLE     – expanding circle ring
  TRAIL      – motion trail dot
  BURST      – exploding radial lines (fist)
  SPARK      – magic-circle orbiting spark
  LASER      – single-frame light beam
  RING       – expanding magic ring
  ENERGY     – pulsing energy ball glow dot
"""

import cv2
import numpy as np
import time
import random
import math


class Particle:
    __slots__ = (
        "kind", "x", "y", "vx", "vy",
        "life", "max_life", "size", "color",
        "angle", "spin", "data"
    )

    def __init__(self, kind, x, y, **kw):
        self.kind     = kind
        self.x        = float(x)
        self.y        = float(y)
        self.vx       = float(kw.get("vx",   0))
        self.vy       = float(kw.get("vy",  -1))
        self.life     = float(kw.get("life", 1.0))
        self.max_life = self.life
        self.size     = float(kw.get("size", 10))
        self.color    = kw.get("color", (200, 80, 200))
        self.angle    = float(kw.get("angle", 0))
        self.spin     = float(kw.get("spin",  0))
        self.data     = kw.get("data",  {})   # kind-specific extras


class ParticleEngine:
    def __init__(self):
        self._particles: list[Particle] = []

    # ─── Public spawn helpers ────────────────────────────────

    def spawn_hearts(self, cx: int, cy: int, count: int = 8,
                     color=(100, 80, 255)):
        """Floating hearts above a palm."""
        for _ in range(count):
            angle = random.uniform(-0.6, 0.6)
            speed = random.uniform(1.5, 3.5)
            self._particles.append(Particle(
                "HEART", cx + random.randint(-60, 60), cy,
                vx=math.sin(angle) * speed,
                vy=-speed,
                life=random.uniform(1.2, 2.4),
                size=random.uniform(14, 28),
                color=color,
            ))

    def spawn_ripple(self, cx: int, cy: int, color=(80, 200, 255)):
        """Expanding ripple at pinch point."""
        for i in range(3):
            self._particles.append(Particle(
                "RIPPLE", cx, cy,
                life=0.7 + i * 0.15,
                size=0,
                color=color,
                data={"max_r": 80 + i * 30},
            ))

    def spawn_trail(self, cx: int, cy: int, color=(80, 120, 255)):
        self._particles.append(Particle(
            "TRAIL", cx, cy,
            life=0.45,
            size=random.uniform(5, 12),
            color=color,
        ))

    def spawn_burst(self, cx: int, cy: int, color=(80, 80, 255)):
        """Fist burst – radial lines."""
        for i in range(18):
            ang = math.pi * 2 * i / 18 + random.uniform(-0.1, 0.1)
            spd = random.uniform(4, 10)
            self._particles.append(Particle(
                "BURST", cx, cy,
                vx=math.cos(ang) * spd,
                vy=math.sin(ang) * spd,
                life=0.55,
                size=random.uniform(3, 7),
                color=color,
            ))

    def spawn_sparks(self, cx: int, cy: int, radius: int,
                     count: int = 3, color=(180, 255, 255)):
        """Orbiting sparks for magic circle."""
        for i in range(count):
            ang = random.uniform(0, math.pi * 2)
            r   = radius + random.randint(-15, 15)
            px  = cx + math.cos(ang) * r
            py  = cy + math.sin(ang) * r
            self._particles.append(Particle(
                "SPARK", px, py,
                vx=random.uniform(-1, 1),
                vy=random.uniform(-2, 0),
                life=random.uniform(0.3, 0.8),
                size=random.uniform(2, 5),
                color=color,
            ))

    def spawn_ring(self, cx: int, cy: int, color=(120, 200, 255)):
        self._particles.append(Particle(
            "RING", cx, cy,
            life=0.9,
            size=0,
            color=color,
            data={"max_r": 130},
        ))

    def spawn_energy_dot(self, cx: int, cy: int, color=(80, 255, 180)):
        ang = random.uniform(0, math.pi * 2)
        spd = random.uniform(1, 3)
        self._particles.append(Particle(
            "ENERGY", cx, cy,
            vx=math.cos(ang) * spd,
            vy=math.sin(ang) * spd,
            life=random.uniform(0.4, 0.9),
            size=random.uniform(3, 8),
            color=color,
        ))

    # ─── Update ──────────────────────────────────────────────

    def update(self, dt: float):
        alive = []
        for p in self._particles:
            p.life -= dt
            if p.life <= 0:
                continue
            p.x += p.vx
            p.y += p.vy
            p.angle += p.spin
            # Gravity for hearts
            if p.kind == "HEART":
                p.vx *= 0.97
                p.vy *= 0.97
            alive.append(p)
        self._particles = alive

    # ─── Draw ────────────────────────────────────────────────

    def draw(self, canvas, overlay):
        """Draw all particles onto overlay (BGRA)."""
        for p in self._particles:
            alpha = max(0.0, p.life / p.max_life)
            self._draw_particle(overlay, p, alpha)

    def _draw_particle(self, overlay, p: Particle, alpha: float):
        h, w = overlay.shape[:2]
        x, y = int(p.x), int(p.y)
        kind  = p.kind
        col   = p.color          # BGR tuple

        def bgra(b, g, r, a):
            return (int(b), int(g), int(r), int(a * 255))

        if kind == "HEART":
            self._draw_heart(overlay, x, y, int(p.size), col, alpha)

        elif kind in ("RIPPLE", "RING"):
            max_r = p.data.get("max_r", 80)
            t     = 1 - (p.life / p.max_life)
            r     = int(max_r * t)
            thick = max(1, int(3 * alpha))
            color = (*col, int(alpha * 200))
            if 0 < r < max(h, w):
                cv2.circle(overlay, (x, y), r, color, thick, cv2.LINE_AA)

        elif kind == "TRAIL":
            r = max(2, int(p.size * alpha))
            color = (*col, int(alpha * 180))
            cv2.circle(overlay, (x, y), r, color, -1, cv2.LINE_AA)

        elif kind in ("BURST", "SPARK", "ENERGY"):
            r = max(1, int(p.size))
            color = (*col, int(alpha * 220))
            cv2.circle(overlay, (x, y), r, color, -1, cv2.LINE_AA)

    # ── Heart drawing ────────────────────────────────────────
    @staticmethod
    def _draw_heart(overlay, cx, cy, size, color, alpha):
        """Draw a simple filled heart using bezier approx."""
        s    = max(4, size)
        pts  = []
        steps = 40
        for i in range(steps + 1):
            t = math.pi * 2 * i / steps
            x = 16 * math.sin(t) ** 3
            y = -(13 * math.cos(t) - 5 * math.cos(2*t) - 2 * math.cos(3*t) - math.cos(4*t))
            pts.append((int(cx + x * s / 18), int(cy + y * s / 18)))
        pts_arr = np.array(pts, dtype=np.int32)
        cv2.fillPoly(overlay,
                     [pts_arr],
                     (*color, int(alpha * 240)),
                     cv2.LINE_AA)
        cv2.polylines(overlay,
                      [pts_arr],
                      True,
                      (255, 255, 255, int(alpha * 160)),
                      1, cv2.LINE_AA)

    # ─────────────────────────────────────────────────────────
    def clear(self):
        self._particles.clear()

    def count(self) -> int:
        return len(self._particles)
