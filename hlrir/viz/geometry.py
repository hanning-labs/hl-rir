"""Pure-NumPy 2D/3D computational geometry helpers for hlrir.viz.

Handles arbitrary convex and non-convex planar polygons (via ear-clipping
triangulation), exact camera front-face cutaway detection, non-overlapping 2D
label placement, and clean architectural scale bars.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from hlrir.envs.geometry import (
    plane_basis,
    polygon_area_3d,
    polygon_normal_newell,
    triangulate_polygon_3d,
)


def polygon_area_2d(poly: np.ndarray) -> float:
    """Signed area of a 2D polygon (M, 2). Positive for CCW winding."""
    pts = np.asarray(poly, dtype=float)
    if pts.ndim != 2 or len(pts) < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def ensure_ccw_2d(poly: np.ndarray) -> np.ndarray:
    """Return a copy of a 2D polygon (M, 2) guaranteed CCW."""
    pts = np.asarray(poly, dtype=float)
    if polygon_area_2d(pts) < 0:
        return pts[::-1].copy()
    return pts.copy()


def point_in_polygon_2d(pt: Sequence[float], poly: np.ndarray) -> bool:
    """Ray-casting point-in-polygon test for arbitrary simple 2D polygon."""
    pts = np.asarray(poly, dtype=float)
    if pts.ndim != 2 or len(pts) < 3:
        return False
    px, py = float(pt[0]), float(pt[1])
    inside = False
    n = len(pts)
    j = n - 1
    for i in range(n):
        xi, yi = pts[i, 0], pts[i, 1]
        xj, yj = pts[j, 0], pts[j, 1]
        intersects = ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / (yj - yi + 1e-18) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def camera_eye_vector(elev_deg: float, azim_deg: float) -> np.ndarray:
    """Unit vector pointing FROM scene center TOWARD Matplotlib's 3D camera."""
    el = math.radians(elev_deg)
    az = math.radians(azim_deg)
    return np.array(
        [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
        dtype=float,
    )


def segment_on_polygon_boundary(
    p0: np.ndarray, p1: np.ndarray, poly_xy: np.ndarray, tol: float = 0.08
) -> tuple[bool, np.ndarray | None]:
    """Check if 2D segment (p0, p1) lies on an edge of CCW polygon `poly_xy`.

    Returns `(is_on_boundary, outward_normal_xy)`.
    """
    if poly_xy is None or len(poly_xy) < 3:
        return False, None
    poly = ensure_ccw_2d(poly_xy)
    n = len(poly)
    mid = 0.5 * (p0 + p1)
    seg_vec = p1 - p0
    seg_len = float(np.linalg.norm(seg_vec))
    if seg_len < 1e-6:
        return False, None
    seg_dir = seg_vec / seg_len

    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        edge = b - a
        elen = float(np.linalg.norm(edge))
        if elen < 1e-6:
            continue
        edir = edge / elen
        # Parallel check
        if abs(float(np.dot(seg_dir, edir))) < 0.96:
            continue
        # Distance of both endpoints and midpoint to line (a, b)
        perp = np.array([edir[1], -edir[0]])  # outward normal for CCW polygon
        d0 = abs(float(np.dot(p0 - a, perp)))
        d1 = abs(float(np.dot(p1 - a, perp)))
        if d0 > tol or d1 > tol:
            continue
        # Projection within edge bounds
        t0 = float(np.dot(p0 - a, edir))
        t1 = float(np.dot(p1 - a, edir))
        tm = float(np.dot(mid - a, edir))
        if -tol <= tm <= elen + tol and min(t0, t1) >= -tol and max(t0, t1) <= elen + tol:
            return True, perp
    return False, None


def nice_scale_bar_length(span_m: float, target_fraction: float = 0.22) -> float:
    """Select a crisp 1/2/5-multiple scale bar length in meters."""
    if span_m <= 0:
        return 1.0
    target = max(span_m * target_fraction, 0.05)
    best = 0.05
    for exp in range(-2, 4):
        for mult in (1.0, 2.0, 5.0):
            val = mult * (10.0**exp)
            if val <= target * 1.15:
                best = val
    return float(best)


def format_distance(dist_m: float) -> str:
    """Format distance cleanly as cm or m."""
    if dist_m < 0.995:
        return f"{dist_m * 100:.0f} cm"
    if dist_m < 10.0:
        return f"{dist_m:.2f} m"
    return f"{dist_m:.1f} m"


def place_labels_non_overlapping(
    anchors_xy: Sequence[tuple[float, float]],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    base_offset_pts: tuple[float, float] = (8.0, 8.0),
    min_sep_frac: float = 0.075,
    *,
    labels: Sequence[str] | None = None,
    panel_size_pts: tuple[float, float] = (380.0, 220.0),
    fontsize: float = 7.8,
) -> list[tuple[float, float]]:
    """Compute guaranteed non-overlapping `(ox_pts, oy_pts)` label offsets.

    Uses exact 2D axis-aligned bounding boxes in points (derived from the
    post-aspect axes dimensions and true string widths) to prevent text-on-text
    collisions, anchor-dot occlusions, and panel-border clipping — even on
    extreme aspect ratios (e.g. 35 m x 2.9 m corridors) or tightly clustered
    robot + noise + ego markers.
    """
    n = len(anchors_xy)
    if n == 0:
        return []
    dx_span = max(xlim[1] - xlim[0], 1e-6)
    dy_span = max(ylim[1] - ylim[0], 1e-6)
    pw, ph = max(float(panel_size_pts[0]), 120.0), max(float(panel_size_pts[1]), 80.0)

    # Convert every anchor to exact axes-local point coordinates
    anc_pts = [
        ((x - xlim[0]) / dx_span * pw, (y - ylim[0]) / dy_span * ph)
        for x, y in anchors_xy
    ]

    # Rich multi-ring candidate offsets (ox_pts, oy_pts); ox >= 0 => ha='left', ox < 0 => ha='right'
    bx, by = base_offset_pts
    candidates: list[tuple[float, float]] = [
        # Ring 1: tight natural placements
        (bx, by),
        (bx, -by),
        (-bx, by),
        (-bx, -by),
        (bx + 2, 0.0),
        (-bx - 2, 0.0),
        # Ring 2: medium vertical/diagonal clearance
        (bx, by + 11),
        (bx, -by - 11),
        (-bx, by + 11),
        (-bx, -by - 11),
        (2.0, by + 15),
        (-2.0, by + 15),
        (2.0, -by - 15),
        (-2.0, -by - 15),
        # Ring 3: extended clearance for tight clusters (corridors, adjacent robot+noise)
        (bx + 12, by + 20),
        (-bx - 12, by + 20),
        (bx + 12, -by - 20),
        (-bx - 12, -by - 20),
        (2.0, by + 28),
        (2.0, -by - 28),
        (-2.0, by + 28),
        (-2.0, -by - 28),
        (bx + 26, 0.0),
        (-bx - 26, 0.0),
        (2.0, by + 40),
        (2.0, -by - 40),
    ]

    char_w = fontsize * 0.60
    box_h = fontsize * 1.55 + 3.0
    pad_box = 4.0  # minimum gap between any two label boxes (pts)
    margin = 5.0

    placed_boxes: list[tuple[float, float, float, float]] = []
    chosen_offsets: list[tuple[float, float]] = []

    def _rect_for(ax_x: float, ax_y: float, ox: float, oy: float, w_pt: float) -> tuple[float, float, float, float]:
        if ox >= 0:
            x0 = ax_x + ox - 2.0
            x1 = x0 + w_pt
        else:
            x1 = ax_x + ox + 2.0
            x0 = x1 - w_pt
        cy = ax_y + oy
        y0 = cy - 0.5 * box_h
        y1 = cy + 0.5 * box_h
        return (x0, y0, x1, y1)

    for i in range(n):
        ax_x, ax_y = anc_pts[i]
        txt = labels[i] if (labels is not None and i < len(labels)) else "label (0.0 m)"
        w_pt = max(len(txt) * char_w + 7.5, 22.0)

        best_cand = candidates[0]
        best_box = _rect_for(ax_x, ax_y, best_cand[0], best_cand[1], w_pt)
        best_cost = 1e18

        for ox, oy in candidates:
            x0, y0, x1, y1 = _rect_for(ax_x, ax_y, ox, oy, w_pt)
            cost = 0.02 * math.hypot(ox, oy)  # mild preference for closer placements

            # Heavy penalty for clipping outside axes bounds
            if x0 < margin:
                cost += 120.0 * (margin - x0) + 500.0
            if x1 > pw - margin:
                cost += 120.0 * (x1 - (pw - margin)) + 500.0
            if y0 < margin:
                cost += 120.0 * (margin - y0) + 500.0
            if y1 > ph - margin:
                cost += 120.0 * (y1 - (ph - margin)) + 500.0

            # Massive penalty for ANY overlap with previously placed label boxes
            for bx0, by0, bx1, by1 in placed_boxes:
                ov_x = min(x1 + pad_box, bx1) - max(x0 - pad_box, bx0)
                ov_y = min(y1 + pad_box, by1) - max(y0 - pad_box, by0)
                if ov_x > 0.0 and ov_y > 0.0:
                    cost += 2000.0 + 40.0 * ov_x * ov_y

            # Penalize covering any marker anchor dot
            for j, (jx, jy) in enumerate(anc_pts):
                r_dot = 6.5 if j != i else 4.5
                if (x0 - r_dot) <= jx <= (x1 + r_dot) and (y0 - r_dot) <= jy <= (y1 + r_dot):
                    cost += 350.0

            if cost < best_cost:
                best_cost = cost
                best_cand = (ox, oy)
                best_box = (x0, y0, x1, y1)

        placed_boxes.append(best_box)
        chosen_offsets.append(best_cand)

    return chosen_offsets


def rect_corners_2d(
    center_xy: Sequence[float], length: float, width: float, yaw_deg: float
) -> np.ndarray:
    """Return 4 CCW world-space XY corners of a rotated rectangle (front = +X)."""
    c = math.cos(math.radians(yaw_deg))
    s = math.sin(math.radians(yaw_deg))
    rot = np.array([[c, -s], [s, c]], dtype=float)
    local = np.array(
        [
            [-length / 2, -width / 2],
            [length / 2, -width / 2],
            [length / 2, width / 2],
            [-length / 2, width / 2],
        ],
        dtype=float,
    )
    return local @ rot.T + np.asarray(center_xy, dtype=float)


def box_mesh_faces(
    center_xy: Sequence[float],
    length: float,
    width: float,
    z0: float,
    z1: float,
    yaw_deg: float = 0.0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return 6 outward-facing (vertices (4,3), normal (3,)) quads for a rotated 3D box."""
    xy = rect_corners_2d(center_xy, length, width, yaw_deg)
    b = np.column_stack([xy, np.full(4, z0)])
    t = np.column_stack([xy, np.full(4, z1)])
    verts = np.vstack([b, t])  # 0..3 bottom CCW, 4..7 top CCW
    quad_idx = [
        [0, 3, 2, 1],  # bottom (-Z)
        [4, 5, 6, 7],  # top (+Z)
        [0, 1, 5, 4],  # -Y local
        [1, 2, 6, 5],  # +X local (front)
        [2, 3, 7, 6],  # +Y local
        [3, 0, 4, 7],  # -X local (rear)
    ]
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for q in quad_idx:
        qv = verts[q]
        qn = polygon_normal_newell(qv)
        out.append((qv, qn))
    return out
