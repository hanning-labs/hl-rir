"""Visual theme, material-aware color mapping, and semantic palette for hlrir.viz."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import numpy as np
import matplotlib.colors as mcolors

# Core architectural light studio palette (clean, publication-grade)
_LIGHT_THEME = {
    "fig_bg": "#F8FAFC",
    "panel_bg": "#FFFFFF",
    "panel_border": "#CBD5E1",
    "grid": "#E2E8F0",
    "ink": "#0F172A",
    "ink_muted": "#475569",
    "ink_subtle": "#64748B",
    "accent": "#0D9488",
    "accent_dark": "#0F766E",
    "badge_bg": "#FFFFFF",
    "badge_border": "#CBD5E1",
    "room_edge": "#1E293B",
    "floor_fill": "#F1F5F9",
    "label_bg": "#FFFFFF",
    "marker_edge": "#FFFFFF",
    "wave_bg": "#CBD5E1",
    "fit_line": "#94A3B8",
    "hit_ring": "#F59E0B",
    "wall_outline_3d": "#334155",
    "front_outline_3d": "#64748B",
    "open_sky": "#0284C7",
    "glass_edge": "#38BDF8",
    "pane_edge": None,
}

# Hanning Labs website dark palette (exact OKLCH -> sRGB tokens from website/src/styles.css)
HANNING_DARK_THEME = {
    "fig_bg": "#0C1316",          # ink
    "panel_bg": "#1D282E",        # ink_elevated
    "panel_border": "#2A363D",    # subtle border/grid
    "grid": "#2A363D",            # subtle border/grid
    "ink": "#F0EBE0",             # parchment
    "ink_muted": "#B4BFC5",       # crisp secondary text on dark slate
    "ink_subtle": "#7C888F",      # muted_fg
    "accent": "#B5D3C4",          # mint
    "accent_dark": "#B5D3C4",     # mint (high contrast on #0C1316 / #1D282E)
    "badge_bg": "#1D282E",        # ink_elevated
    "badge_border": "#2A363D",    # subtle border
    "room_edge": "#F0EBE0",       # parchment
    "floor_fill": "#1A2327",      # muted
    "label_bg": "#1D282E",        # ink_elevated
    "marker_edge": "#0C1316",     # ink halo
    "wave_bg": "#3A4952",         # muted inactive RIR waveform
    "fit_line": "#7C888F",        # muted_fg dashed EDC fit
    "hit_ring": "#D8C0A1",        # sand wall-impact flash
    "wall_outline_3d": "#F0EBE0", # parchment crisp back-wall edges
    "front_outline_3d": "#7C888F",# muted_fg cutaway wireframe
    "open_sky": "#B5D3C4",        # mint dashed open portal
    "glass_edge": "#B5D3C4",      # mint glazing highlight
    "pane_edge": "#2A363D",       # subtle 3D pane edge/grid
}

THEME = dict(_LIGHT_THEME)

# Semantic acoustic actor colors (colorblind-aware, crisp contrast on light bg)
_LIGHT_ROLE_COLORS = {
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

HANNING_DARK_ROLE_COLORS = {
    "event": "#D77E49",       # Copper (primary accent)
    "noise": "#7C9EB2",       # Muted steel-blue
    "ego": "#B5D3C4",         # Mint (secondary accent)
    "source": "#D77E49",      # Copper
    "extra_0": "#A994C9",     # Muted violet
    "extra_1": "#D8C0A1",     # Sand (tertiary accent)
    "extra_2": "#D74745",     # Destructive crimson
    "mic": "#B5D3C4",         # Mint
    "mic_edge": "#0C1316",    # Ink
    "robot_chassis": "#33434C",
    "robot_chassis_edge": "#F0EBE0",
    "robot_turret": "#0C1316",
}

ROLE_COLORS = dict(_LIGHT_ROLE_COLORS)

# Obstacle / architectural element semantic fills
_LIGHT_OBSTACLE_COLORS = {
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
    "occupant": ("#7C3AED", "#4C1D95"),
    "plant": ("#15803D", "#14532D"),
    "appliance": ("#64748B", "#334155"),
    "equipment": ("#475569", "#1E293B"),
    "obstacle": ("#D97706", "#78350F"),
}

HANNING_DARK_OBSTACLE_COLORS = {
    "robot_chassis": ("#33434C", "#F0EBE0"),
    "robot_turret": ("#1D282E", "#F0EBE0"),
    "rack": ("#5E4E3D", "#D8C0A1"),
    "shelf": ("#5E4E3D", "#D8C0A1"),
    "furniture": ("#55483B", "#D8C0A1"),
    "table": ("#55483B", "#D8C0A1"),
    "counter": ("#6B4A38", "#D77E49"),
    "kiosk": ("#2D484B", "#B5D3C4"),
    "pillar": ("#323F47", "#7C888F"),
    "column": ("#323F47", "#7C888F"),
    "partition": ("#34444C", "#7C888F"),
    "cubicle": ("#384A52", "#B5D3C4"),
    "baffle": ("#2E474C", "#B5D3C4"),
    "canopy": ("#293D42", "#B5D3C4"),
    "vehicle": ("#3A4852", "#D8C0A1"),
    "truck": ("#3A4852", "#D8C0A1"),
    "occupant": ("#4A3F5C", "#A994C9"),
    "plant": ("#2B473D", "#8EB8A4"),
    "appliance": ("#36454E", "#B4BFC5"),
    "equipment": ("#33414A", "#B5D3C4"),
    "obstacle": ("#5E4E3D", "#D8C0A1"),
}

OBSTACLE_COLORS = dict(_LIGHT_OBSTACLE_COLORS)

# Specular reflection order colors
_LIGHT_ORDER_COLORS = {
    0: "#DC2626",   # Direct path (crimson)
    1: "#EA580C",   # 1st-order specular (orange)
    2: "#0284C7",   # 2nd-order specular (sky blue)
    3: "#7C3AED",   # 3rd-order (violet)
}

HANNING_DARK_ORDER_COLORS = {
    0: "#D77E49",   # Direct path (copper)
    1: "#D8C0A1",   # 1st-order specular (sand)
    2: "#B5D3C4",   # 2nd-order specular (mint)
    3: "#7C888F",   # 3rd-order (muted slate)
}

ORDER_COLORS = dict(_LIGHT_ORDER_COLORS)

# Continuous architectural absorption colormap:
#   0.0 (reflective concrete/glass/tile) -> cool architectural slate-steel
#   0.35 (medium plaster/wood/brick)     -> warm architectural limestone/sand
#   0.70 (absorptive tile/carpet)        -> muted acoustic sage/teal
#   1.0 (anechoic/open)                  -> pale sky mist
_LIGHT_ABSORPTION_STOPS = [
    (0.00, "#7C93B0"),  # Hard reflective concrete / stone / glass
    (0.15, "#A5B8CE"),  # Light reflective tile / metal
    (0.35, "#E2D5BE"),  # Medium wood / plasterboard / brick
    (0.60, "#8CC5B0"),  # Acoustic tile / carpet / curtain
    (0.85, "#4E9A84"),  # Heavy absorber / mineral wool
    (1.00, "#BAE6FD"),  # Open boundary / anechoic sky
]

_HANNING_DARK_ABSORPTION_STOPS = [
    (0.00, "#243239"),  # Hard reflective concrete / stone / glass
    (0.25, "#31424A"),  # Light reflective tile / metal
    (0.50, "#4A483E"),  # Medium wood / plasterboard / warm stone
    (0.75, "#3F5E56"),  # Acoustic tile / carpet / curtain
    (1.00, "#7CA697"),  # Heavy absorber / open boundary (soft mint)
]

_ABSORPTION_STOPS = list(_LIGHT_ABSORPTION_STOPS)

ABSORPTION_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "hlrir_absorption", _ABSORPTION_STOPS, N=256
)

_ACTIVE_THEME = "light"

_THEME_REGISTRY = {
    "light": (_LIGHT_THEME, _LIGHT_ROLE_COLORS, _LIGHT_OBSTACLE_COLORS, _LIGHT_ORDER_COLORS, _LIGHT_ABSORPTION_STOPS),
    "hanning_dark": (
        HANNING_DARK_THEME,
        HANNING_DARK_ROLE_COLORS,
        HANNING_DARK_OBSTACLE_COLORS,
        HANNING_DARK_ORDER_COLORS,
        _HANNING_DARK_ABSORPTION_STOPS,
    ),
}


def get_theme() -> str:
    """Return the currently active visualization theme name."""
    return _ACTIVE_THEME


def set_theme(name: str = "light") -> None:
    """Swap palette dicts and absorption colormap in-place."""
    global _ACTIVE_THEME
    key = (name or "light").lower()
    if key not in _THEME_REGISTRY:
        valid = ", ".join(sorted(_THEME_REGISTRY))
        raise ValueError(f"Unknown theme {name!r}; expected one of: {valid}")
    t_map, r_map, o_map, ord_map, stops = _THEME_REGISTRY[key]
    THEME.clear()
    THEME.update(t_map)
    ROLE_COLORS.clear()
    ROLE_COLORS.update(r_map)
    OBSTACLE_COLORS.clear()
    OBSTACLE_COLORS.update(o_map)
    ORDER_COLORS.clear()
    ORDER_COLORS.update(ord_map)
    _ABSORPTION_STOPS[:] = list(stops)
    tmp_cmap = mcolors.LinearSegmentedColormap.from_list("hlrir_absorption", stops, N=256)
    ABSORPTION_CMAP._segmentdata = tmp_cmap._segmentdata
    ABSORPTION_CMAP._isinit = False
    _ACTIVE_THEME = key


@contextmanager
def use_theme(name: str = "light") -> Iterator[None]:
    """Context manager to temporarily activate a visualization theme."""
    prev = get_theme()
    set_theme(name)
    try:
        yield
    finally:
        set_theme(prev)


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
    is_dark = _ACTIVE_THEME == "hanning_dark"

    if role_l == "open_boundary" or a >= 0.96:
        if is_dark:
            r, g, b = mcolors.to_rgb(THEME["open_sky"])
            return (r, g, b, min(alpha, 0.14))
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
        "occupant",
        "plant",
        "appliance",
        "equipment",
    ):
        # Look for semantic hint in material_tag or role
        for key, (fc, _) in OBSTACLE_COLORS.items():
            if key in role_l or key in tag_l:
                r, g, b = mcolors.to_rgb(fc)
                # Slightly modulate brightness by absorption so softer obstacles look warmer/lighter
                if is_dark:
                    mix = 0.22 * a
                    return (
                        r * (1.0 - mix) + 0.85 * mix,
                        g * (1.0 - mix) + 0.75 * mix,
                        b * (1.0 - mix) + 0.63 * mix,
                        alpha,
                    )
                mix = 0.25 * a
                return (
                    r * (1.0 - mix) + 0.92 * mix,
                    g * (1.0 - mix) + 0.90 * mix,
                    b * (1.0 - mix) + 0.85 * mix,
                    alpha,
                )
        r, g, b = mcolors.to_rgb(OBSTACLE_COLORS["obstacle"][0])
        return (r, g, b, alpha)

    # Subtle glass tint for reflective glass walls
    if "glass" in tag_l or "window" in tag_l:
        if is_dark:
            r, g, b = mcolors.to_rgb(THEME["glass_edge"])
            return (r, g, b, min(alpha, 0.28))
        return (0.68, 0.86, 0.95, min(alpha, 0.45))

    if role_l == "floor":
        # Grounded floor tint modulated by absorption
        r, g, b, _ = ABSORPTION_CMAP(min(a, 0.92))
        if is_dark:
            fr, fg, fb = mcolors.to_rgb(THEME["floor_fill"])
            return (0.55 * fr + 0.45 * r, 0.55 * fg + 0.45 * g, 0.55 * fb + 0.45 * b, alpha)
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
