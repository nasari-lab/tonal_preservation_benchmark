"""
Nasari Research — hero image generator.

Visual concept: "Voice Field"

  Abstract concentric wave fronts emanating from multiple source points
  across the canvas. Reads metaphorically as sound, voice, or signal
  propagating through space. Layered overlap creates organic interference.

  The visual language is intentionally distinct from existing AI-lab
  iconography (Anthropic's wireframe spheres, Thinking Machines' grid
  networks, OpenAI's gradient photography). It is generative and seedable,
  so every paper or post receives a unique-but-related variant.

  Palette: cream ground, warm gold and earth-toned strokes, soft black for
  contrast. Matches the nasari.co aesthetic without literal brand watermark.

Usage:
  python scripts/generate_hero.py --seed 1 --out hero.png
  python scripts/generate_hero.py --seed 42 --out hero_synthdata.png

  Same script, different seed produces a distinct but visually-related image.
"""

import argparse
import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# ── Palette ──────────────────────────────────────────────────────────

PALETTE = {
    "bg":       "#F4EFE8",   # warm cream, slightly deeper than site bg for visual weight
    "gold":     "#B8860B",   # Nasari accent
    "gold_dk":  "#7E5A06",   # deeper gold for contrast
    "earth":    "#9A7B47",   # warm earth
    "graphite": "#36322E",   # near-black for emphasis arcs
    "rose":     "#B07254",   # muted warm rose for tonal variation
}

STROKE_COLORS = [
    PALETTE["gold"],
    PALETTE["gold_dk"],
    PALETTE["earth"],
    PALETTE["graphite"],
    PALETTE["rose"],
]


def golden_ratio_positions(count, width, height, seed=0):
    """
    Place `count` source points using a golden-angle spiral, scaled into
    the canvas. Produces visually pleasing non-grid distributions.
    """
    rng = random.Random(seed)
    golden_angle = math.pi * (3 - math.sqrt(5))
    pts = []
    for i in range(count):
        theta = i * golden_angle
        # Spiral radius, scaled to fit canvas
        r = 0.42 * math.sqrt(i / max(count - 1, 1))
        # Rotate the whole spiral by seeded amount for variation
        phi = rng.uniform(0, 2 * math.pi)
        x = 0.5 + r * math.cos(theta + phi)
        y = 0.5 + r * math.sin(theta + phi)
        # Convert normalised to canvas coords
        pts.append((x * width, y * height))
    return pts


def render(seed=1, out_path="hero.png",
           width_in=16, height_in=9, dpi=180):
    """Render a Voice Field hero image."""
    rng = random.Random(seed)
    np.random.seed(seed)

    # ── Figure setup ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(width_in, height_in),
                           facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])
    ax.set_aspect("equal")

    # Internal coordinate system: width=160, height=90 (10x figure inches)
    W, H = 160, 90
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # ── Choose source points ────────────────────────────────────────
    # 3-5 source points placed via golden-angle spiral, jittered.
    n_sources = rng.randint(3, 5)
    sources = golden_ratio_positions(n_sources, W, H, seed=seed)

    # ── For each source, emit a family of concentric wave arcs ───────
    for src_idx, (cx, cy) in enumerate(sources):
        # Number of arcs per source — vary by source for visual rhythm
        n_arcs = rng.randint(10, 18)

        # Source has a "personality" — base color and stroke weight tendency
        base_color = STROKE_COLORS[src_idx % len(STROKE_COLORS)]

        # Initial radius and growth factor
        r0 = rng.uniform(3, 6)
        growth = rng.uniform(1.18, 1.32)

        # Arcs fade with distance from source — far ones more transparent
        for k in range(n_arcs):
            radius = r0 * (growth ** k)
            if radius > 1.5 * max(W, H):
                break

            # Each arc is partial — like a wave segment, not a full circle.
            # Choose a random angular extent for organic feel.
            arc_extent = rng.uniform(180, 320)  # degrees
            arc_start = rng.uniform(0, 360)

            # Color: mostly base, occasional contrast
            if rng.random() < 0.15:
                color = PALETTE["graphite"]
            elif rng.random() < 0.3:
                color = rng.choice(STROKE_COLORS)
            else:
                color = base_color

            # Stroke weight: thinner at far distances
            distance_factor = max(0.25, 1 - (k / n_arcs))
            lw = rng.uniform(0.4, 1.2) * (0.6 + 0.6 * distance_factor)

            # Opacity: also falls off with distance
            alpha = rng.uniform(0.35, 0.75) * (0.4 + 0.6 * distance_factor)

            arc = patches.Arc(
                (cx, cy),
                width=radius * 2,
                height=radius * 2,
                angle=0,
                theta1=arc_start,
                theta2=arc_start + arc_extent,
                color=color,
                linewidth=lw,
                alpha=alpha,
                capstyle="round",
                zorder=2,
            )
            ax.add_patch(arc)

        # Source point itself: small soft dot (subtle, not always visible)
        if rng.random() < 0.6:
            dot = patches.Circle((cx, cy), radius=0.6,
                                 facecolor=base_color, alpha=0.55,
                                 edgecolor="none", zorder=5)
            ax.add_patch(dot)

    # ── Subtle texture: very faint scattered dots for grain feel ────
    n_grain = 80
    for _ in range(n_grain):
        gx = rng.uniform(0, W)
        gy = rng.uniform(0, H)
        gsize = rng.uniform(0.05, 0.25)
        ax.add_patch(patches.Circle(
            (gx, gy), radius=gsize,
            facecolor=PALETTE["graphite"], alpha=rng.uniform(0.04, 0.10),
            edgecolor="none", zorder=1,
        ))

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(out_path, dpi=dpi, facecolor=PALETTE["bg"],
                bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(f"✓ {out_path}  (seed={seed}, {n_sources} sources)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=str, default="hero.png")
    args = p.parse_args()
    render(seed=args.seed, out_path=args.out)
