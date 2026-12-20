"""Visual theme, material-aware color mapping, and semantic palette for hlrir.viz."""

from __future__ import annotations

import numpy as np
import matplotlib.colors as mcolors

# Core architectural light studio palette (clean, publication-grade)
THEME = {
    "fig_bg": "#F8FAFC",
    "panel_bg": "#FFFFFF",
    "panel_border": "#CBD5E1",
    "grid": "#E2E8F0",
    "ink": "#0F172A",
    "ink_muted": "#475569",
    "ink_subtle": "#64748B",
    "accent": "#0D9488",
    "accent_dark": "#0F766E",
    "badge_bg": "#F1F5F9",
    "badge_border": "#CBD5E1",
    "room_edge": "#1E293B",
    "floor_fill": "#F1F5F9",
}

# Semantic acoustic actor colors (colorblind-aware, crisp contrast on light bg)
ROLE_COLORS = {
    "event": "#DC2626",       # Vivid crimson
    "noise": "#2563EB",       # Royal cobalt
    "ego": "#16A34A",         # Emerald green
    "source": "#DC2626",      # Default single source
    "extra_0": "#7C3AED",     # Violet
    "extra_1": "#D97706",     # Amber
    "extra_2": "#DB2777",     # Magenta
    "mic": "#0D9488",         # Deep teal
    "mic_edge": "#FFFFFF",
    "robot_chassis": "#475569",
    "robot_chassis_edge": "#0F172A",
    "robot_turret": "#1E293B",
}

# Obstacle / architectural element semantic fills
OBSTACLE_COLORS = {
    "robot_chassis": ("#475569", "#0F172A"),
    "robot_turret": ("#1E293B", "#020617"),
    "rack": ("#D97706", "#78350F"),
    "shelf": ("#D97706", "#78350F"),
    "furniture": ("#B45309", "#78350F"),
    "table": ("#B45309", "#78350F"),
    "counter": ("#C2410C", "#7C2D12"),
    "kiosk": ("#0891B2", "#164E63"),
    "pillar": ("#64748B", "#1E293B"),
    "column": ("#64748B", "#1E293B"),
    "partition": ("#6366F1", "#312E81"),
    "cubicle": ("#818CF8", "#3730A3"),
    "baffle": ("#0284C7", "#0C4A6E"),
    "canopy": ("#0369A1", "#0C4A6E"),
    "vehicle": ("#4F46E5", "#1E1B4B"),
    "truck": ("#4F46E5", "#1E1B4B"),
    "obstacle": ("#D97706", "#78350F"),
}

# Specular reflection order colors
ORDER_COLORS = {
    0: "#DC2626",   # Direct path (crimson)
    1: "#EA580C",   # 1st-order specular (orange)
    2: "#0284C7",   # 2nd-order specular (sky blue)
    3: "#7C3AED",   # 3rd-order (violet)
}

# Continuous architectural absorption colormap:
#   0.0 (reflective concrete/glass/tile) -> cool architectural slate-steel
#   0.35 (medium plaster/wood/brick)     -> warm architectural limestone/sand
#   0.70 (absorptive tile/carpet)        -> muted acoustic sage/teal
#   1.0 (anechoic/open)                  -> pale sky mist
_ABSORPTION_STOPS = [
    (0.00, "#7C93B0"),  # Hard reflective concrete / stone / glass
    (0.15, "#A5B8CE"),  # Light reflective tile / metal
    (0.35, "#E2D5BE"),  # Medium wood / plasterboard / brick
    (0.60, "#8CC5B0"),  # Acoustic tile / carpet / curtain
    (0.85, "#4E9A84"),  # Heavy absorber / mineral wool
    (1.00, "#BAE6FD"),  # Open boundary / anechoic sky
]

ABSORPTION_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "hlrir_absorption", _ABSORPTION_STOPS, N=256
)


def absorption_to_rgba(
    mean_alpha: float,
    role: str = "room_wall",
    material_tag: str = "",
    alpha: float = 0.72,
) -> tuple[float, float, float, float]:
    """Map surface absorption & role to a harmonious RGBA color."""
    a = float(np.clip(mean_alpha, 0.0, 1.0))
    tag_l = (material_tag or "").lower()
    role_l = (role or "room_wall").lower()

    if role_l == "open_boundary" or a >= 0.96:
        return (0.73, 0.90, 0.99, min(alpha, 0.12))

    if role_l in ("robot_chassis", "robot_turret"):
        fc, _ = OBSTACLE_COLORS[role_l]
        r, g, b = mcolors.to_rgb(fc)
        return (r, g, b, alpha)

    if role_l in (
        "obstacle",
        "partition",
        "cubicle",
        "furniture",
        "counter",
        "kiosk",
        "rack",
        "shelf",
        "pillar",
        "baffle",
        "canopy",
        "vehicle",
    ):
        # Look for semantic hint in material_tag or role
        for key, (fc, _) in OBSTACLE_COLORS.items():
            if key in role_l or key in tag_l:
                r, g, b = mcolors.to_rgb(fc)
                # Slightly modulate brightness by absorption so softer obstacles look warmer/lighter
                mix = 0.25 * a
                return (
                    r * (1.0 - mix) + 0.92 * mix,
                    g * (1.0 - mix) + 0.90 * mix,
                    b * (1.0 - mix) + 0.85 * mix,
                    alpha,
                )
        r, g, b = mcolors.to_rgb("#D97706")
        return (r, g, b, alpha)

    # Subtle glass tint for reflective glass walls
    if "glass" in tag_l or "window" in tag_l:
        return (0.68, 0.86, 0.95, min(alpha, 0.45))

    if role_l == "floor":
        # Grounded floor tint modulated by absorption
        r, g, b, _ = ABSORPTION_CMAP(min(a, 0.92))
        # Slightly lighten so sources/obstacles pop against floor
        return (0.35 + 0.65 * r, 0.35 + 0.65 * g, 0.35 + 0.65 * b, alpha)

    r, g, b, _ = ABSORPTION_CMAP(min(a, 0.92))
    return (float(r), float(g), float(b), float(alpha))


def absorption_to_hex(mean_alpha: float, role: str = "room_wall", material_tag: str = "") -> str:
    """Return #RRGGBB hex string for a wall/obstacle surface."""
    rgba = absorption_to_rgba(mean_alpha, role=role, material_tag=material_tag, alpha=1.0)
    return mcolors.to_hex(rgba[:3])


def obstacle_colors(kind: str, material_tag: str = "") -> tuple[str, str]:
    """Return (facecolor_hex, edgecolor_hex) for an obstacle kind."""
    kl = (kind or "obstacle").lower()
    tl = (material_tag or "").lower()
    for key, pair in OBSTACLE_COLORS.items():
        if key in kl or key in tl:
            return pair
    return OBSTACLE_COLORS["obstacle"]


def source_color(role: str, index: int = 0) -> str:
    """Semantic hex color for a sound source role."""
    rl = (role or "source").lower()
    if rl in ROLE_COLORS:
        return ROLE_COLORS[rl]
    extras = [ROLE_COLORS["extra_0"], ROLE_COLORS["extra_1"], ROLE_COLORS["extra_2"]]
    return extras[index % len(extras)]


def source_marker(role: str) -> str:
    """Matplotlib marker style for a sound source role."""
    rl = (role or "source").lower()
    if rl == "event":
        return "*"
    if rl == "noise":
        return "^"
    if rl == "ego":
        return "s"
    return "D"


def shade_rgb(
    rgba: tuple[float, float, float, float],
    normal: np.ndarray,
    light_dir: np.ndarray | None = None,
    ambient: float = 0.62,
) -> tuple[float, float, float, float]:
    """Apply subtle architectural Lambertian shading to an RGBA color."""
    if light_dir is None:
        light_dir = np.array([0.45, -0.55, 0.70], dtype=float)
    n = np.asarray(normal, dtype=float)
    n_norm = float(np.linalg.norm(n))
    if n_norm < 1e-12:
        return rgba
    n = n / n_norm
    ld = light_dir / max(float(np.linalg.norm(light_dir)), 1e-12)
    # Two-sided gentle shading so interior/exterior normals both read cleanly
    ndotl = abs(float(np.dot(n, ld)))
    factor = ambient + (1.0 - ambient) * (0.35 + 0.65 * ndotl)
    return (
        float(np.clip(rgba[0] * factor, 0.0, 1.0)),
        float(np.clip(rgba[1] * factor, 0.0, 1.0)),
        float(np.clip(rgba[2] * factor, 0.0, 1.0)),
        float(rgba[3]),
    )
