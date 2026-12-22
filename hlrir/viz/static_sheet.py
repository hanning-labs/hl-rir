"""Publication-grade static diagnostic sheets & shared 2D/3D renderers.

Public entry point: `visualize_env(env, out=None, ...)`
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from .acoustics import (
    AcousticMetrics,
    SpecularPath,
    compute_acoustic_metrics,
    sabine_rt60_estimate,
    trace_specular_paths,
)
from .geometry import (
    camera_eye_vector,
    format_distance,
    nice_scale_bar_length,
    place_labels_non_overlapping,
    rect_corners_2d,
)
from .palette import (
    ABSORPTION_CMAP,
    ORDER_COLORS,
    ROLE_COLORS,
    THEME,
    absorption_to_rgba,
    obstacle_colors,
    shade_rgb,
    source_marker,
)
from .scene import VizScene, normalize_scene


# ---------------------------------------------------------------------------
# Shared 3D Cutaway Room Renderer
# ---------------------------------------------------------------------------

def draw_3d_room(
    ax: Any,
    scene: VizScene,
    *,
    elev: float = 26.0,
    azim: float = -54.0,
    paths: Sequence[SpecularPath] | None = None,
    max_paths_drawn: int = 10,
    cutaway: bool = True,
    show_stems: bool = True,
    show_title: bool = True,
    zoom: float | None = None,
) -> None:
    """Render an unobstructed 3D cutaway architectural view of `scene`."""
    ax.set_facecolor(THEME["panel_bg"])
    ax.computed_zorder = False
    eye = camera_eye_vector(elev, azim)

    floor_polys, floor_fc, floor_ec, floor_lw = [], [], [], []
    back_polys, back_fc, back_ec, back_lw = [], [], [], []
    obs_polys, obs_fc, obs_ec, obs_lw = [], [], [], []
    front_outlines: list[np.ndarray] = []
    open_outlines: list[np.ndarray] = []

    for w in scene.walls:
        if len(w.triangles) == 0:
            continue
        mean_a = w.mean_absorption
        tris_3d = [w.vertices[t] for t in w.triangles]

        if w.role == "open_boundary":
            open_outlines.append(w.vertices)
            continue

        if w.is_obstacle:
            base = absorption_to_rgba(mean_a, role=w.role, material_tag=w.material_tag, alpha=0.90)
            shaded = shade_rgb(base, w.normal, ambient=0.58)
            _, edge_hex = obstacle_colors(w.role, w.material_tag)
            for tri in tris_3d:
                obs_polys.append(tri)
                obs_fc.append(shaded)
                obs_ec.append(edge_hex)
                obs_lw.append(0.35)
            continue

        # Room shell wall (floor, ceiling, outer walls)
        is_front = cutaway and (float(np.dot(w.normal, eye)) > 0.10)
        if is_front:
            front_outlines.append(w.vertices)
        elif w.role == "floor":
            base = absorption_to_rgba(mean_a, role="floor", material_tag=w.material_tag, alpha=0.82)
            shaded = shade_rgb(base, w.normal, ambient=0.72)
            for tri in tris_3d:
                floor_polys.append(tri)
                floor_fc.append(shaded)
                floor_ec.append((0.20, 0.25, 0.33, 0.06))
                floor_lw.append(0.2)
        else:
            base = absorption_to_rgba(mean_a, role=w.role, material_tag=w.material_tag, alpha=0.58)
            shaded = shade_rgb(base, w.normal, ambient=0.64)
            for tri in tris_3d:
                back_polys.append(tri)
                back_fc.append(shaded)
                back_ec.append((0.20, 0.25, 0.33, 0.08))
                back_lw.append(0.25)

    # Layer 1 (zorder=1): Floor strictly underneath everything
    if floor_polys:
        c_floor = Poly3DCollection(floor_polys, facecolors=floor_fc, edgecolors=floor_ec, linewidths=floor_lw, zsort="average")
        c_floor.set_zorder(1)
        ax.add_collection3d(c_floor)

    # Layer 2 (zorder=2): Back shell walls strictly behind interior obstacles
    if back_polys:
        c_back = Poly3DCollection(back_polys, facecolors=back_fc, edgecolors=back_ec, linewidths=back_lw, zsort="average")
        c_back.set_zorder(2)
        ax.add_collection3d(c_back)

    # Crisp architectural outline edges of visible back shell walls
    for w in scene.walls:
        if not w.is_shell or w.role == "open_boundary":
            continue
        is_front = cutaway and (float(np.dot(w.normal, eye)) > 0.10)
        if not is_front and len(w.vertices) >= 3:
            pts = np.vstack([w.vertices, w.vertices[0]])
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=THEME.get("wall_outline_3d", "#334155"), lw=0.9, alpha=0.58, zorder=3)

    # Layer 3 (zorder=5): Internal obstacles / partitions / robot chassis (crisp & unveiled!)
    if obs_polys:
        c_obs = Poly3DCollection(obs_polys, facecolors=obs_fc, edgecolors=obs_ec, linewidths=obs_lw, zsort="average")
        c_obs.set_zorder(5)
        ax.add_collection3d(c_obs)

    # Layer 4 (zorder=7): Open sky / outdoor portals (dashed sky outline)
    for poly in open_outlines:
        if len(poly) >= 3:
            pts = np.vstack([poly, poly[0]])
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=THEME.get("open_sky", "#0284C7"), lw=1.05, ls="--", alpha=0.55, zorder=7)

    # Layer 5 (zorder=8): Ghosted front cutaway wireframe edges only (zero interior veiling!)
    for poly in front_outlines:
        if len(poly) >= 3:
            pts = np.vstack([poly, poly[0]])
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=THEME.get("front_outline_3d", "#64748B"), lw=0.72, ls="-", alpha=0.28, zorder=8)

    # Specular reflection paths (primary mic only to stay crisp)
    if paths:
        # Prefer paths for mic 0 (or first mic with paths)
        p_direct = [p for p in paths if p.order == 0]
        p_refl = [p for p in paths if p.order > 0]
        # Draw direct paths for up to 3 mics (or mic 0)
        for p in p_direct[:3]:
            pts = p.points
            ls = "--" if p.occluded else "-"
            ax.plot(
                pts[:, 0], pts[:, 1], pts[:, 2],
                color=ORDER_COLORS[0], lw=1.7 if p.mic_idx == 0 else 0.9,
                ls=ls, alpha=0.85 if p.mic_idx == 0 else 0.35, zorder=15,
            )
        # Draw strongest early reflections (mic 0)
        m0_refls = [p for p in p_refl if p.mic_idx == 0][:max_paths_drawn]
        for p in m0_refls:
            pts = p.points
            col = ORDER_COLORS.get(p.order, ORDER_COLORS[2])
            lw = 1.15 if p.order == 1 else 0.75
            al = 0.62 if p.order == 1 else 0.32
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=col, lw=lw, alpha=al, zorder=14)
            # Mark bounce points on walls
            if len(pts) > 2:
                bp = pts[1:-1]
                ax.scatter(bp[:, 0], bp[:, 1], bp[:, 2], s=14, color=col, alpha=0.80, marker="D", depthshade=False)

    z0 = float(scene.bbox[0, 2])
    # Draw sources with elevation stems
    for s in scene.sources:
        p = s.position
        if show_stems and p[2] > z0 + 0.05:
            ax.plot([p[0], p[0]], [p[1], p[1]], [z0, p[2]], color=s.color, lw=0.85, ls=":", alpha=0.55)
            ax.scatter([p[0]], [p[1]], [z0], s=14, color=s.color, alpha=0.35, depthshade=False)
        ms = 120 if s.role == "event" else (55 if s.role == "noise" else 40)
        ax.scatter(
            [p[0]], [p[1]], [p[2]],
            s=ms, c=[s.color], marker=source_marker(s.role),
            edgecolors=THEME.get("marker_edge", "white"), linewidths=0.7, depthshade=False, zorder=25,
        )

    # Draw microphones
    if scene.mics.count > 0:
        mp = scene.mics.positions
        if show_stems:
            mc = scene.mics.centroid
            if mc[2] > z0 + 0.05:
                ax.plot([mc[0], mc[0]], [mc[1], mc[1]], [z0, mc[2]], color=ROLE_COLORS["mic"], lw=0.8, ls=":", alpha=0.45)
        ax.scatter(
            mp[:, 0], mp[:, 1], mp[:, 2],
            s=36, c=ROLE_COLORS["mic"], marker="o",
            edgecolors=THEME.get("marker_edge", "white"), linewidths=0.7, depthshade=False, zorder=26,
        )

    # Set clean limits & readable aspect ratio
    lo, hi = scene.bbox[0], scene.bbox[1]
    dims = np.maximum(hi - lo, 0.5)
    pad = 0.04 * dims
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax.set_zlim(lo[2], hi[2] + max(pad[2], 0.05 * dims[2]))

    # True scale unless aspect is > 6:1 (e.g. 45m x 2m corridor) where clamping floor to 0.18 prevents razor sliver
    max_d = float(np.max(dims))
    box_asp = np.maximum(dims / max_d, 0.18)
    z_tall = dims[2] / max(dims[0], dims[1], 1e-6)
    if zoom is None:
        zoom = 0.88 if z_tall > 1.15 else 0.96
    try:
        ax.set_box_aspect(box_asp, zoom=zoom)
    except TypeError:
        ax.set_box_aspect(box_asp)
    ax.view_init(elev=elev, azim=azim)

    # Clean architectural axes styling
    pane_edge = THEME.get("pane_edge")
    if pane_edge is not None:
        pe_rgb = matplotlib.colors.to_rgb(pane_edge)
        pane_rgba = (*pe_rgb, 0.72)
        grid_rgba = (*pe_rgb, 0.85)
    else:
        pane_rgba = (0.82, 0.86, 0.90, 0.45)
        grid_rgba = (0.85, 0.89, 0.93, 0.55)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor(pane_rgba)
        axis._axinfo["grid"]["color"] = grid_rgba
        axis._axinfo["grid"]["linewidth"] = 0.5
        axis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
    ax.tick_params(labelsize=7.5, colors=THEME["ink_subtle"], pad=1)
    ax.set_xlabel("X (m)", fontsize=8, color=THEME["ink_muted"], labelpad=3)
    ax.set_ylabel("Y (m)", fontsize=8, color=THEME["ink_muted"], labelpad=3)
    ax.set_zlabel("Z (m)", fontsize=8, color=THEME["ink_muted"], labelpad=1)

    if show_title:
        mode_note = "3D Architectural Cutaway"
        if np.any(dims / max_d < 0.16):
            mode_note += " (narrow axis boosted)"
        ax.set_title(mode_note, fontsize=10, fontweight="bold", color=THEME["ink"], pad=4, loc="left")


# ---------------------------------------------------------------------------
# Shared 2D Top-Down Floor Plan Renderer
# ---------------------------------------------------------------------------

def draw_floor_plan(
    ax: Any,
    scene: VizScene,
    *,
    paths: Sequence[SpecularPath] | None = None,
    show_paths: bool = True,
    show_labels: bool = True,
    show_title: bool = True,
) -> None:
    """Render true-scale top-down architectural floor plan (XY)."""
    ax.set_facecolor(THEME["panel_bg"])

    # Floor fill & outer boundary
    if scene.floor_polygon_xy is not None and len(scene.floor_polygon_xy) >= 3:
        fp = scene.floor_polygon_xy
        ax.add_patch(
            Polygon(
                fp,
                closed=True,
                facecolor=THEME["floor_fill"],
                edgecolor=THEME["room_edge"],
                linewidth=2.0,
                zorder=1,
            )
        )

    # Highlight vertical open boundary edges (dashed sky blue) & glass walls (cyan)
    for w in scene.walls:
        if not w.is_shell or w.role in ("floor", "ceiling") or abs(w.normal[2]) > 0.7:
            continue
        xy = w.vertices[:, :2]
        if len(xy) < 2:
            continue
        dmat = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
        i, j = np.unravel_index(int(np.argmax(dmat)), dmat.shape)
        p0, p1 = xy[i], xy[j]
        if w.role == "open_boundary":
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=THEME.get("open_sky", "#0284C7"), lw=2.4, ls="--", zorder=3)
        elif "glass" in (w.material_tag or "").lower():
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=THEME.get("glass_edge", "#38BDF8"), lw=2.8, zorder=3)

    # Internal obstacles / partitions / racks / pillars / composite multi-part objects
    # Sort bottom-to-top by z_max so composite object tiers (legs -> table/bed -> pillows/monitors/heads)
    # layer with crisp CAD architectural depth in top-down plan view!
    z_floor = float(scene.bbox[0, 2])
    plan_obs = [o for o in scene.obstacles if o.kind not in ("robot_chassis", "robot_turret")]
    plan_obs.sort(
        key=lambda o: (
            1 if ((o.bbox[0, 2] - z_floor) > 1.8 or o.kind in ("canopy",)) else 0,
            float(o.bbox[1, 2]),
            float(o.bbox[0, 2]),
        )
    )
    for obs in plan_obs:
        fc, ec = obstacle_colors(obs.kind, obs.material_tag)
        # Overhead elements (canopies, tree crowns, high baffles above 1.8 m) use CAD dashed translucent style
        is_overhead = (obs.bbox[0, 2] - z_floor) > 1.8 or obs.kind in ("canopy",)
        is_subpart = obs.object_id is not None
        if len(obs.footprint_xy) >= 3:
            ax.add_patch(
                Polygon(
                    obs.footprint_xy,
                    closed=True,
                    facecolor=fc,
                    edgecolor=ec,
                    linewidth=1.15 if is_overhead else (0.85 if is_subpart else 1.05),
                    linestyle="--" if is_overhead else "-",
                    alpha=0.24 if is_overhead else (0.76 if is_subpart else 0.68),
                    zorder=3 if is_overhead else 4,
                )
            )
        elif len(obs.footprint_xy) == 2:
            ax.plot(
                obs.footprint_xy[:, 0], obs.footprint_xy[:, 1],
                color=ec, lw=2.6, solid_capstyle="butt", zorder=4,
            )

    # Robot chassis + heading arrow + turret
    if scene.robot is not None:
        rob = scene.robot
        L_c, W_c, _ = rob.chassis_lwh
        rc = rob.center_xy
        corners = rect_corners_2d(rc, L_c, W_c, rob.yaw_deg)
        ax.add_patch(
            Polygon(
                corners,
                closed=True,
                facecolor=ROLE_COLORS["robot_chassis"],
                edgecolor=ROLE_COLORS["robot_chassis_edge"],
                linewidth=1.1,
                alpha=0.90,
                zorder=6,
            )
        )
        # Heading arrow
        yaw_rad = math.radians(rob.yaw_deg)
        arrow_len = max(L_c * 0.85, 0.04 * float(np.max(scene.dims[:2])))
        tip = rc + np.array([math.cos(yaw_rad), math.sin(yaw_rad)]) * arrow_len
        ax.add_patch(
            FancyArrowPatch(
                (rc[0], rc[1]),
                (tip[0], tip[1]),
                arrowstyle="-|>",
                mutation_scale=9,
                linewidth=1.2,
                color=ROLE_COLORS["robot_chassis_edge"],
                zorder=7,
            )
        )
        if rob.turret_w > 0:
            tc = rect_corners_2d(rc, rob.turret_w, rob.turret_w, rob.yaw_deg)
            ax.add_patch(
                Polygon(
                    tc,
                    closed=True,
                    facecolor=ROLE_COLORS["robot_turret"],
                    edgecolor=THEME.get("marker_edge", "white"),
                    linewidth=0.5,
                    zorder=8,
                )
            )
    else:
        # Draw any robot_chassis obstacles if RobotSpec wasn't explicitly set
        for obs in scene.obstacles:
            if obs.kind in ("robot_chassis", "robot_turret") and len(obs.footprint_xy) >= 3:
                fc, ec = obstacle_colors(obs.kind)
                ax.add_patch(
                    Polygon(obs.footprint_xy, closed=True, facecolor=fc, edgecolor=ec, lw=1.0, alpha=0.88, zorder=6)
                )

    # Specular paths (direct + top 1st-order reflections for mic 0)
    if show_paths and paths:
        for p in paths:
            if p.mic_idx != 0:
                continue
            pts = p.points
            if p.order == 0:
                ls = "--" if p.occluded else "-"
                ax.plot(
                    pts[:, 0], pts[:, 1],
                    color=ORDER_COLORS[0], lw=1.6, ls=ls, alpha=0.82, zorder=5,
                )
            elif p.order == 1:
                ax.plot(
                    pts[:, 0], pts[:, 1],
                    color=ORDER_COLORS[1], lw=0.9, alpha=0.42, zorder=4,
                )
                ax.scatter([pts[1, 0]], [pts[1, 1]], s=14, color=ORDER_COLORS[1], marker="D", alpha=0.65, zorder=5)

    # Compute limits before label layout (reserve clean bottom margin for scale bar)
    lo, hi = scene.bbox[0], scene.bbox[1]
    dx = max(hi[0] - lo[0], 0.5)
    dy = max(hi[1] - lo[1], 0.5)
    pad_x = max(0.08 * dx, 0.25)
    pad_y_top = max(0.14 * dy, 0.28)
    pad_y_bot = max(0.22 * dy, 0.42)
    # Extra breathing room in Y for extreme corridor aspect ratios (> 4.5:1)
    if dx / dy > 4.5:
        pad_y_top = max(pad_y_top, 0.055 * dx)
        pad_y_bot = max(pad_y_bot, 0.075 * dx)
    elif dy / dx > 4.5:
        pad_x = max(pad_x, 0.06 * dy)
    xlim = (float(lo[0] - pad_x), float(hi[0] + pad_x))
    ylim = (float(lo[1] - pad_y_bot), float(hi[1] + pad_y_top))

    # Draw sources
    anchor_pts: list[tuple[float, float]] = []
    anchor_meta: list[tuple[str, str]] = []
    mic_ref = scene.mics.centroid if scene.mics.count > 0 else scene.center

    for s in scene.sources:
        ms = 11.5 if s.role == "event" else (7.5 if s.role == "noise" else 5.5)
        ax.plot(
            [s.position[0]], [s.position[1]],
            marker=source_marker(s.role), ms=ms, color=s.color,
            mec=THEME.get("marker_edge", "white"), mew=0.6, zorder=10,
        )
        if show_labels:
            d_m = float(np.linalg.norm(s.position - mic_ref))
            if s.role == "ego":
                lbl = "ego"
            elif s.role in ("event", "noise"):
                lbl = f"{s.role} ({format_distance(d_m)})"
            else:
                lbl = f"{s.name} ({format_distance(d_m)})"
            anchor_pts.append((float(s.position[0]), float(s.position[1])))
            anchor_meta.append((lbl, s.color))

    # Draw microphones
    if scene.mics.count > 0:
        mp = scene.mics.positions
        ax.scatter(
            mp[:, 0], mp[:, 1],
            s=30, c=ROLE_COLORS["mic"], edgecolors=THEME.get("marker_edge", "white"), linewidths=0.65, zorder=11,
        )
        if show_labels:
            if scene.mics.count <= 4 and scene.robot is None and scene.mics.aperture_m > 0.18 * max(dx, dy):
                for i, p in enumerate(mp):
                    anchor_pts.append((float(p[0]), float(p[1])))
                    anchor_meta.append((scene.mics.labels[i], ROLE_COLORS["mic"]))
            else:
                anchor_pts.append((float(mic_ref[0]), float(mic_ref[1])))
                m_lbl = f"array ({scene.mics.count} ch)" if scene.mics.count > 1 else "mic"
                anchor_meta.append((m_lbl, ROLE_COLORS["mic"]))

    # Finalize equal-aspect data limits FIRST so label placement sees the exact rendered frame
    ax.set_aspect("equal", adjustable="datalim")
    ax.update_datalim([[xlim[0], ylim[0]], [xlim[1], ylim[1]]])
    ax.autoscale_view(tight=True)
    ax.apply_aspect()
    final_xlim = ax.get_xlim()
    final_ylim = ax.get_ylim()
    fig_w, fig_h = ax.figure.get_size_inches()
    ax_pos = ax.get_position()
    panel_pts = (ax_pos.width * fig_w * 72.0, ax_pos.height * fig_h * 72.0)

    if show_labels and anchor_pts:
        offsets = place_labels_non_overlapping(
            anchor_pts,
            final_xlim,
            final_ylim,
            labels=[lbl for lbl, _ in anchor_meta],
            panel_size_pts=panel_pts,
            fontsize=7.6,
        )
        for (px, py), (lbl, col), (ox, oy) in zip(anchor_pts, anchor_meta, offsets):
            ha = "left" if ox >= 0 else "right"
            use_leader = math.hypot(ox, oy) > 15.0
            ax.annotate(
                lbl,
                (px, py),
                xytext=(ox, oy),
                textcoords="offset points",
                fontsize=7.6,
                fontweight="bold",
                color=col,
                ha=ha,
                va="center",
                bbox=dict(boxstyle="round,pad=0.18", fc=THEME.get("label_bg", "white"), ec=col if use_leader else "none", lw=0.45, alpha=0.90),
                arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.60, shrinkA=1, shrinkB=3) if use_leader else None,
                zorder=15,
            )

    ax.grid(True, color=THEME["grid"], lw=0.55, ls="-", zorder=0)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.tick_params(labelsize=7.5, colors=THEME["ink_subtle"])
    ax.set_xlabel("X (m)", fontsize=8, color=THEME["ink_muted"])
    ax.set_ylabel("Y (m)", fontsize=8, color=THEME["ink_muted"])
    for sp in ax.spines.values():
        sp.set_edgecolor(THEME["panel_border"])
        sp.set_linewidth(0.8)

    # Crisp architectural scale bar cleanly tucked in the reserved bottom margin below floor
    sb = nice_scale_bar_length(max(dx, dy))
    sx0 = float(lo[0])
    sy0 = float(lo[1] - 0.62 * pad_y_bot)
    ax.plot([sx0, sx0 + sb], [sy0, sy0], color=THEME["ink"], lw=2.6, solid_capstyle="butt", zorder=20)
    ax.annotate(
        format_distance(sb),
        (sx0 + 0.5 * sb, sy0),
        xytext=(0, 4.5),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=7.5,
        fontweight="bold",
        color=THEME["ink"],
        bbox=dict(boxstyle="round,pad=0.12", fc=THEME.get("label_bg", "white"), ec="none", alpha=0.85),
        zorder=20,
    )

    if show_title:
        ax.set_title("Top-Down Floor Plan (XY)", fontsize=10, fontweight="bold", color=THEME["ink"], pad=5, loc="left")


# ---------------------------------------------------------------------------
# Side Elevation (XZ or YZ)
# ---------------------------------------------------------------------------

def draw_elevation(
    ax: Any,
    scene: VizScene,
    *,
    paths: Sequence[SpecularPath] | None = None,
    axis_idx: int | None = None,
    show_labels: bool = False,
    show_title: bool = True,
    equal_aspect: bool = False,
) -> None:
    """Render side elevation along a horizontal axis (X or Y) vs Z."""
    ax.set_facecolor(THEME["panel_bg"])
    dims = scene.dims
    if axis_idx is None:
        use_x = dims[0] >= dims[1]
        h_idx = 0 if use_x else 1
    else:
        h_idx = int(axis_idx)
        use_x = h_idx == 0
    h_label = "X (m)" if use_x else "Y (m)"
    lo, hi = scene.bbox[0], scene.bbox[1]
    h_lo, h_hi = float(lo[h_idx]), float(hi[h_idx])
    z_lo, z_hi = float(lo[2]), float(hi[2])

    # Room shell envelope
    has_open_sky = any(w.role == "open_boundary" and w.normal[2] > 0.7 for w in scene.walls)
    ax.add_patch(
        Rectangle(
            (h_lo, z_lo), h_hi - h_lo, z_hi - z_lo,
            facecolor=THEME["floor_fill"], edgecolor="none", zorder=1,
        )
    )
    # Floor & side walls
    ax.plot([h_lo, h_hi], [z_lo, z_lo], color=THEME["room_edge"], lw=2.0, zorder=3)
    ax.plot([h_lo, h_lo], [z_lo, z_hi], color=THEME["room_edge"], lw=1.6, zorder=3)
    ax.plot([h_hi, h_hi], [z_lo, z_hi], color=THEME["room_edge"], lw=1.6, zorder=3)
    # Ceiling (dashed sky-blue if semi-outdoor open sky)
    ax.plot(
        [h_lo, h_hi], [z_hi, z_hi],
        color=THEME.get("open_sky", "#0284C7") if has_open_sky else THEME["room_edge"],
        lw=1.6, ls="--" if has_open_sky else "-", zorder=3,
    )

    # Obstacles projected into (H, Z)
    for obs in sorted(scene.obstacles, key=lambda o: (float(o.bbox[0, 2]), float(o.bbox[1, 2]))):
        fc, ec = obstacle_colors(obs.kind, obs.material_tag)
        oh0, oh1 = float(obs.bbox[0, h_idx]), float(obs.bbox[1, h_idx])
        oz0, oz1 = float(obs.bbox[0, 2]), float(obs.bbox[1, 2])
        is_subpart = obs.object_id is not None
        ax.add_patch(
            Rectangle(
                (oh0, oz0), max(oh1 - oh0, 0.03), max(oz1 - oz0, 0.03),
                facecolor=fc, edgecolor=ec, lw=0.72 if is_subpart else 0.85,
                alpha=0.74 if is_subpart else 0.68, zorder=4,
            )
        )

    # Direct path in elevation
    if paths:
        for p in paths:
            if p.order == 0 and p.mic_idx == 0:
                pts = p.points
                ax.plot(
                    pts[:, h_idx], pts[:, 2],
                    color=ORDER_COLORS[0], lw=1.4, ls="--" if p.occluded else "-", alpha=0.80, zorder=5,
                )

    # Sources & Mics
    anchor_pts: list[tuple[float, float]] = []
    anchor_meta: list[tuple[str, str]] = []
    mic_ref = scene.mics.centroid if scene.mics.count > 0 else scene.center

    for s in scene.sources:
        ms = 11.0 if s.role == "event" else 7.0
        ax.plot(
            [s.position[h_idx]], [s.position[2]],
            marker=source_marker(s.role), ms=ms, color=s.color, mec=THEME.get("marker_edge", "white"), mew=0.6, zorder=10,
        )
        if show_labels:
            d_m = float(np.linalg.norm(s.position - mic_ref))
            lbl = "ego" if s.role == "ego" else (f"{s.role} ({format_distance(d_m)})" if s.role in ("event", "noise") else f"{s.name} ({format_distance(d_m)})")
            anchor_pts.append((float(s.position[h_idx]), float(s.position[2])))
            anchor_meta.append((lbl, s.color))
    if scene.mics.count > 0:
        mp = scene.mics.positions
        ax.scatter(
            mp[:, h_idx], mp[:, 2],
            s=30, c=ROLE_COLORS["mic"], edgecolors=THEME.get("marker_edge", "white"), linewidths=0.65, zorder=11,
        )
        if show_labels:
            anchor_pts.append((float(mic_ref[h_idx]), float(mic_ref[2])))
            m_lbl = f"array ({scene.mics.count} ch)" if scene.mics.count > 1 else "mic"
            anchor_meta.append((m_lbl, ROLE_COLORS["mic"]))

    h_span = max(h_hi - h_lo, 0.5)
    z_span = max(z_hi - z_lo, 0.5)
    pad_h = max(0.08 * h_span, 0.35)
    pad_z_bot = max(0.10 * z_span, 0.5)
    pad_z_top = max(0.10 * z_span, 0.5)
    xlim = (h_lo - pad_h, h_hi + pad_h)
    ylim = (z_lo - pad_z_bot, z_hi + pad_z_top)

    if equal_aspect:
        ax.set_aspect("equal", adjustable="datalim")
        ax.update_datalim([[xlim[0], ylim[0]], [xlim[1], ylim[1]]])
        ax.autoscale_view(tight=True)
        ax.apply_aspect()
        final_xl, final_yl = ax.get_xlim(), ax.get_ylim()
    else:
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        final_xl, final_yl = xlim, ylim

    if show_labels and anchor_pts:
        fig_w, fig_h = ax.figure.get_size_inches()
        ax_pos = ax.get_position()
        panel_pts = (ax_pos.width * fig_w * 72.0, ax_pos.height * fig_h * 72.0)
        offsets = place_labels_non_overlapping(
            anchor_pts,
            final_xl,
            final_yl,
            labels=[lbl for lbl, _ in anchor_meta],
            panel_size_pts=panel_pts,
            fontsize=7.6,
        )
        for (px, py), (lbl, col), (ox, oy) in zip(anchor_pts, anchor_meta, offsets):
            ha = "left" if ox >= 0 else "right"
            use_leader = math.hypot(ox, oy) > 15.0
            ax.annotate(
                lbl,
                (px, py),
                xytext=(ox, oy),
                textcoords="offset points",
                fontsize=7.6,
                fontweight="bold",
                color=col,
                ha=ha,
                va="center",
                bbox=dict(boxstyle="round,pad=0.18", fc=THEME.get("label_bg", "white"), ec=col if use_leader else "none", lw=0.45, alpha=0.90),
                arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.60, shrinkA=1, shrinkB=3) if use_leader else None,
                zorder=15,
            )

    if equal_aspect:
        sb = nice_scale_bar_length(max(h_span, z_span))
        sx0 = h_lo
        sy0 = z_lo - 0.55 * pad_z_bot
        ax.plot([sx0, sx0 + sb], [sy0, sy0], color=THEME["ink"], lw=2.6, solid_capstyle="butt", zorder=20)
        ax.annotate(
            format_distance(sb),
            (sx0 + 0.5 * sb, sy0),
            xytext=(0, 4.5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=THEME["ink"],
            bbox=dict(boxstyle="round,pad=0.12", fc=THEME.get("label_bg", "white"), ec="none", alpha=0.85),
            zorder=20,
        )

    ax.grid(True, color=THEME["grid"], lw=0.5)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.tick_params(labelsize=7.5, colors=THEME["ink_subtle"])
    ax.set_xlabel(h_label, fontsize=8, color=THEME["ink_muted"])
    ax.set_ylabel("Z (m)", fontsize=8, color=THEME["ink_muted"])
    for sp in ax.spines.values():
        sp.set_edgecolor(THEME["panel_border"])
        sp.set_linewidth(0.8)
    if show_title:
        title_str = f"Side Elevation ({'XZ' if use_x else 'YZ'})" + (" · open sky" if has_open_sky else "")
        ax.set_title(title_str, fontsize=9.5, fontweight="bold", color=THEME["ink"], pad=4, loc="left")


# ---------------------------------------------------------------------------
# Robot / Mic Array Detail Zoom
# ---------------------------------------------------------------------------

def draw_mic_zoom(ax: Any, scene: VizScene) -> None:
    """Render a crisp true-scale close-up of the robot chassis & mic array."""
    ax.set_facecolor(THEME["panel_bg"])
    if scene.mics.count == 0 and scene.robot is None:
        ax.text(0.5, 0.5, "No microphones placed", ha="center", va="center", fontsize=9, color=THEME["ink_subtle"], transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("Microphone Array Detail", fontsize=9.5, fontweight="bold", color=THEME["ink"], pad=4, loc="left")
        return

    if scene.robot is not None:
        center = scene.robot.center_xy
        L_c, W_c, H_c = scene.robot.chassis_lwh
        radius = max(0.88 * max(L_c, W_c), 0.72 * scene.mics.aperture_m, 0.45)
    else:
        center = scene.mics.centroid[:2]
        radius = max(0.85 * scene.mics.aperture_m, 0.45)

    # Background floor polygon
    if scene.floor_polygon_xy is not None and len(scene.floor_polygon_xy) >= 3:
        ax.add_patch(
            Polygon(scene.floor_polygon_xy, closed=True, facecolor=THEME["floor_fill"], edgecolor=THEME["room_edge"], lw=1.6, zorder=1)
        )

    # Nearby non-robot obstacles (overhead elements translucent CAD style)
    z_floor = float(scene.bbox[0, 2])
    for obs in scene.obstacles:
        if obs.kind in ("robot_chassis", "robot_turret") or len(obs.footprint_xy) < 2:
            continue
        is_overhead = (obs.bbox[0, 2] - z_floor) > 1.8 or obs.kind in ("canopy",)
        fc, ec = obstacle_colors(obs.kind, obs.material_tag)
        if len(obs.footprint_xy) >= 3:
            ax.add_patch(
                Polygon(
                    obs.footprint_xy, closed=True, facecolor=fc, edgecolor=ec,
                    lw=0.9, ls="--" if is_overhead else "-", alpha=0.18 if is_overhead else 0.55, zorder=2,
                )
            )

    # Robot chassis, yaw arrow, ring guide, turret
    if scene.robot is not None:
        rob = scene.robot
        L_c, W_c, H_c = rob.chassis_lwh
        corners = rect_corners_2d(center, L_c, W_c, rob.yaw_deg)
        ax.add_patch(
            Polygon(
                corners, closed=True,
                facecolor=ROLE_COLORS["robot_chassis"],
                edgecolor=ROLE_COLORS["robot_chassis_edge"],
                lw=1.4, alpha=0.88, zorder=4,
            )
        )
        # Front face accent bar (+X local)
        front_edge = corners[1:3]
        ax.plot(front_edge[:, 0], front_edge[:, 1], color="#38BDF8", lw=2.6, zorder=5)
        yaw_rad = math.radians(rob.yaw_deg)
        tip = center + np.array([math.cos(yaw_rad), math.sin(yaw_rad)]) * (L_c * 0.72)
        ax.add_patch(
            FancyArrowPatch(
                (center[0], center[1]), (tip[0], tip[1]),
                arrowstyle="-|>", mutation_scale=11, lw=1.5, color="#F8FAFC", zorder=6,
            )
        )
        if rob.ring_radius > 0:
            ax.add_patch(
                Circle(
                    (center[0], center[1]), rob.ring_radius,
                    fill=False, edgecolor=ROLE_COLORS["mic"], ls=":", lw=1.0, alpha=0.75, zorder=5,
                )
            )
        if rob.turret_w > 0:
            tc = rect_corners_2d(center, rob.turret_w, rob.turret_w, rob.yaw_deg)
            ax.add_patch(
                Polygon(tc, closed=True, facecolor=ROLE_COLORS["robot_turret"], edgecolor=THEME.get("marker_edge", "white"), lw=0.8, zorder=7)
            )

    # Ego source if inside window (keep label compact & clear of mic badges)
    for s in scene.sources:
        if np.linalg.norm(s.position[:2] - center) <= radius * 1.15:
            ax.plot(
                [s.position[0]], [s.position[1]],
                marker=source_marker(s.role), ms=7.2 if s.role != "event" else 11,
                color=s.color, mec=THEME.get("marker_edge", "white"), mew=0.6, zorder=9,
            )
            short_lbl = "ego" if s.role == "ego" else s.name
            ax.annotate(
                short_lbl, (s.position[0], s.position[1]),
                xytext=(-14, -12) if s.role == "ego" else (6, -10),
                textcoords="offset points",
                fontsize=7.0, fontweight="bold", color=s.color,
                bbox=dict(boxstyle="round,pad=0.14", fc=THEME.get("label_bg", "white"), ec="none", alpha=0.90),
                zorder=12,
            )

    # Numbered microphones (stagger badges if closely packed like front_linear_bar)
    xlim = (float(center[0] - radius), float(center[0] + radius))
    ylim = (float(center[1] - radius), float(center[1] + radius))
    if scene.mics.count > 0:
        mp = scene.mics.positions
        ax.scatter(
            mp[:, 0], mp[:, 1],
            s=48, c=ROLE_COLORS["mic"], edgecolors=THEME.get("marker_edge", "white"), linewidths=0.9, zorder=10,
        )
        min_pair = 999.0
        if scene.mics.count >= 2:
            dm = np.linalg.norm(mp[:, None, :2] - mp[None, :, :2], axis=-1)
            np.fill_diagonal(dm, 999.0)
            min_pair = float(np.min(dm))
        tight_pack = min_pair < 0.14 * radius * 2.0
        for i, p in enumerate(mp):
            v = p[:2] - center
            vn = float(np.linalg.norm(v))
            if vn > 1e-4:
                u = v / vn
                dist_pts = (11.0 if (i % 2 == 0) else 20.5) if tight_pack else 12.0
                ox, oy = u[0] * dist_pts, u[1] * dist_pts
            else:
                ox, oy = 9.0, 9.0
            ax.annotate(
                str(i + 1), (p[0], p[1]),
                xytext=(ox, oy), textcoords="offset points",
                ha="center", va="center", fontsize=7.2 if tight_pack else 7.5, fontweight="bold",
                color=ROLE_COLORS["mic"],
                bbox=dict(boxstyle="circle,pad=0.12", fc=THEME.get("label_bg", "white"), ec=ROLE_COLORS["mic"], lw=0.5, alpha=0.92),
                zorder=13,
            )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color=THEME["grid"], lw=0.5)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.tick_params(labelsize=7, colors=THEME["ink_subtle"])
    for sp in ax.spines.values():
        sp.set_edgecolor(THEME["panel_border"])
        sp.set_linewidth(0.8)

    # Centimeter scale bar
    sb = nice_scale_bar_length(2.0 * radius, target_fraction=0.28)
    sx0 = xlim[0] + 0.06 * (xlim[1] - xlim[0])
    sy0 = ylim[0] + 0.07 * (ylim[1] - ylim[0])
    ax.plot([sx0, sx0 + sb], [sy0, sy0], color=THEME["ink"], lw=2.4, solid_capstyle="butt", zorder=20)
    ax.annotate(
        format_distance(sb), (sx0 + 0.5 * sb, sy0),
        xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
        fontsize=7.2, fontweight="bold", color=THEME["ink"],
        bbox=dict(boxstyle="round,pad=0.1", fc=THEME.get("label_bg", "white"), ec="none", alpha=0.85),
        zorder=20,
    )

    if scene.robot is not None:
        lay = scene.robot.layout.replace("_", " ") if scene.robot.layout else "robot array"
        t_str = f"Robot Zoom · {lay} (yaw {scene.robot.yaw_deg:.0f}°)"
    else:
        ap_str = f" · Ø {format_distance(scene.mics.aperture_m)}" if scene.mics.count > 1 else ""
        t_str = f"Mic Array Detail ({scene.mics.count} ch{ap_str})"
    ax.set_title(t_str, fontsize=9.2, fontweight="bold", color=THEME["ink"], pad=4, loc="left")


# ---------------------------------------------------------------------------
# Acoustic Signal Panels (Waveform, Schroeder EDC, ITD/ILD + Octave Profile)
# ---------------------------------------------------------------------------

def draw_rir_waveform(ax: Any, rir: np.ndarray, fs: int, metrics: AcousticMetrics, title: str = "RIR Waveform") -> None:
    ax.set_facecolor(THEME["panel_bg"])
    h = np.asarray(rir, dtype=np.float64)
    if h.ndim == 1:
        h = h[None, :]
    n_m, n_s = h.shape
    pk = float(np.max(np.abs(h))) or 1.0
    h_norm = h / pk

    # Show active window (up to ~1.15 * RT60, min 80 ms, max full duration)
    if metrics.rt60_s is not None:
        t_show = min(metrics.duration_s, max(0.10, metrics.onset_times_s.min() + 1.15 * metrics.rt60_s))
    else:
        t_show = min(metrics.duration_s, 0.50)
    n_show = max(min(int(round(t_show * fs)), n_s), 16)
    step = max(1, n_show // 2400)
    t_ms = np.arange(0, n_show, step) / float(fs) * 1000.0

    # Background channels
    for m in range(1, n_m):
        ax.plot(t_ms, h_norm[m, :n_show:step], color="#94A3B8", lw=0.55, alpha=0.35, zorder=2)
    # Highlight mic 0
    ax.plot(t_ms, h_norm[0, :n_show:step], color=ROLE_COLORS["mic"], lw=0.85, alpha=0.92, label="M1", zorder=4)
    if n_m >= 2:
        # Highlight max-ITD channel
        far_m = int(np.argmax(np.abs(metrics.itd_us)))
        if far_m != 0:
            ax.plot(
                t_ms, h_norm[far_m, :n_show:step],
                color="#E11D48", lw=0.65, alpha=0.55, label=f"M{far_m + 1}", zorder=3,
            )

    on_ms = float(metrics.onset_times_s.min()) * 1000.0
    ax.axvline(on_ms, color=ORDER_COLORS[0], lw=0.9, ls="--", alpha=0.75, zorder=5)
    ax.axhline(0.0, color=THEME["grid"], lw=0.7, zorder=1)
    ax.set_xlim(0.0, max(float(t_ms[-1]), 1.0))
    ax.set_ylim(-1.12, 1.18)
    ax.grid(True, color=THEME["grid"], lw=0.5)
    ax.tick_params(labelsize=7.5, colors=THEME["ink_subtle"])
    ax.set_xlabel("Time (ms)", fontsize=8, color=THEME["ink_muted"])
    ax.set_ylabel("Norm. amp", fontsize=8, color=THEME["ink_muted"])
    for sp in ax.spines.values():
        sp.set_edgecolor(THEME["panel_border"])
        sp.set_linewidth(0.8)
    ax.set_title(title, fontsize=9.5, fontweight="bold", color=THEME["ink"], pad=4, loc="left")

    # Early onset zoom inset (first 12 ms after direct arrival)
    i0 = max(0, int(metrics.onset_samples.min()) - int(0.001 * fs))
    i1 = min(n_s, int(metrics.onset_samples.min()) + int(0.012 * fs))
    if i1 - i0 >= 12:
        ins = ax.inset_axes([0.52, 0.56, 0.45, 0.39])
        ins.set_facecolor(THEME["fig_bg"])
        tz = np.arange(i0, i1) / float(fs) * 1000.0
        cmap_m = plt.cm.viridis(np.linspace(0.15, 0.85, max(n_m, 2)))
        for m in range(min(n_m, 8)):
            c = ROLE_COLORS["mic"] if m == 0 else cmap_m[m]
            ins.plot(tz, h_norm[m, i0:i1], color=c, lw=0.85 if m == 0 else 0.65, alpha=0.9 if m == 0 else 0.65)
        ins.axhline(0.0, color=THEME["grid"], lw=0.5)
        ins.set_xlim(float(tz[0]), float(tz[-1]))
        ins.set_ylim(-1.05, 1.05)
        ins.tick_params(labelsize=6.2, colors=THEME["ink_subtle"], length=2)
        ins.set_yticks([])
        ins.set_title("Direct onset (+12 ms)", fontsize=6.8, color=THEME["ink_muted"], pad=1.5)
        for sp in ins.spines.values():
            sp.set_edgecolor("#94A3B8")
            sp.set_linewidth(0.7)


def draw_schroeder_edc(
    ax: Any,
    metrics: AcousticMetrics,
    *,
    extra_edcs: dict[str, tuple[np.ndarray, np.ndarray, str]] | None = None,
) -> None:
    ax.set_facecolor(THEME["panel_bg"])
    t_ms = metrics.edc_time_s * 1000.0

    # Extra source curves (e.g. noise, ego) subtly in background
    if extra_edcs:
        for lbl, (et, edb, col) in extra_edcs.items():
            ax.plot(et * 1000.0, edb, color=col, lw=0.9, ls=":", alpha=0.65, label=lbl, zorder=2)

    # All mic EDCs
    for m in range(1, metrics.n_mics):
        ax.plot(t_ms, metrics.edc_db[m], color="#94A3B8", lw=0.7, alpha=0.35, zorder=3)
    ax.plot(t_ms, metrics.edc_db[0], color=ROLE_COLORS["mic"], lw=1.7, label="Event EDC", zorder=5)

    # RT60 linear fit line
    if metrics.rt60_fit_line is not None and metrics.rt60_s is not None:
        tl, yl = metrics.rt60_fit_line
        ax.plot(
            tl * 1000.0, yl,
            color=ORDER_COLORS[0], lw=1.5, ls="--",
            label=f"{metrics.rt60_method}: {metrics.rt60_s:.2f} s", zorder=6,
        )

    # Reference dB levels
    for lvl in (-5, -25, -35, -60):
        ax.axhline(lvl, color=THEME["grid"], lw=0.6, ls=":" if lvl != -60 else "--", zorder=1)

    t_max_ms = float(t_ms[-1]) if len(t_ms) else 100.0
    if metrics.rt60_s is not None:
        t_max_ms = min(t_max_ms, max(120.0, (metrics.onset_times_s.min() + 1.25 * metrics.rt60_s) * 1000.0))
    ax.set_xlim(0.0, max(t_max_ms, 20.0))
    ax.set_ylim(-64.0, 4.0)
    ax.grid(True, axis="x", color=THEME["grid"], lw=0.5)
    ax.tick_params(labelsize=7.5, colors=THEME["ink_subtle"])
    ax.set_xlabel("Time (ms)", fontsize=8, color=THEME["ink_muted"])
    ax.set_ylabel("Energy Decay (dB)", fontsize=8, color=THEME["ink_muted"])
    for sp in ax.spines.values():
        sp.set_edgecolor(THEME["panel_border"])
        sp.set_linewidth(0.8)

    # Compact acoustic summary callout
    lines = []
    if metrics.rt60_s is not None:
        lines.append(f"RT60 ({metrics.rt60_method}): {metrics.rt60_s:.2f} s")
    if metrics.edt_s is not None:
        lines.append(f"EDT: {metrics.edt_s:.2f} s")
    if metrics.drr_db is not None:
        lines.append(f"DRR: {metrics.drr_db:+.1f} dB")
    if metrics.c50_db is not None:
        lines.append(f"C50: {metrics.c50_db:+.1f} dB")
    if lines:
        ax.text(
            0.97, 0.95, "\n".join(lines),
            transform=ax.transAxes, ha="right", va="top",
            fontsize=7.3, family="monospace", color=THEME["ink"],
            bbox=dict(boxstyle="round,pad=0.35", fc=THEME["badge_bg"], ec=THEME["panel_border"], lw=0.7, alpha=0.94),
            zorder=10,
        )
    ax.legend(
        loc="lower left", fontsize=7.0, frameon=True,
        facecolor=THEME["badge_bg"], edgecolor=THEME["panel_border"], labelcolor=THEME["ink"],
    )
    ax.set_title("Schroeder Energy Decay Curve", fontsize=9.5, fontweight="bold", color=THEME["ink"], pad=4, loc="left")


def draw_spatial_or_spectral(ax: Any, scene: VizScene, metrics: AcousticMetrics | None) -> None:
    """Render per-mic ITD/ILD (for multi-mic RIRs) or octave-band acoustics & absorption."""
    ax.set_facecolor(THEME["panel_bg"])

    if metrics is not None and metrics.n_mics >= 2:
        # Clean dual-axis bar/lollipop showing ITD (µs) & direct-window ILD (dB) across mics
        ch = np.arange(metrics.n_mics)
        labels = [f"M{i + 1}" for i in range(metrics.n_mics)]
        w = 0.36
        b1 = ax.bar(ch - w / 2, metrics.itd_us, width=w, color=ROLE_COLORS["mic"], alpha=0.85, label="ITD vs M1 (µs)", zorder=4)
        ax.axhline(0.0, color=THEME["panel_border"], lw=0.8, zorder=2)
        itd_lo = float(np.min(metrics.itd_us))
        itd_hi = float(np.max(metrics.itd_us))
        itd_span_y = max(itd_hi - itd_lo, 50.0)
        ax.set_ylim(
            min(0.0, itd_lo - 0.12 * itd_span_y),
            max(itd_hi + 0.30 * itd_span_y, 50.0),
        )
        ax.set_xticks(ch)
        ax.set_xticklabels(labels, fontsize=7.5, color=THEME["ink"])
        ax.set_ylabel("ITD (µs)", fontsize=8, color=ROLE_COLORS["mic"])
        ax.tick_params(axis="y", labelsize=7.5, colors=ROLE_COLORS["mic"])
        ax.grid(True, axis="y", color=THEME["grid"], lw=0.5)
        ax.set_axisbelow(True)

        ax2 = ax.twinx()
        ax2.plot(ch + w / 2, metrics.ild_db, color="#EA580C", marker="o", ms=5, lw=1.5, label="Direct ILD (dB)", zorder=6)
        ax2.set_ylabel("Direct ILD (dB)", fontsize=8, color="#EA580C")
        ax2.tick_params(axis="y", labelsize=7.5, colors="#EA580C")
        max_ild = max(float(np.max(np.abs(metrics.ild_db))), 2.5)
        ax2.set_ylim(-max_ild * 1.35, max_ild * 1.55)

        for sp in ax.spines.values():
            sp.set_edgecolor(THEME["panel_border"])
            sp.set_linewidth(0.8)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_edgecolor("#EA580C")
        ax2.spines["right"].set_alpha(0.5)

        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(
            h1 + h2, l1 + l2, loc="upper right", ncol=2, fontsize=6.6, frameon=True,
            facecolor=THEME["badge_bg"], edgecolor=THEME["panel_border"], framealpha=0.94, labelcolor=THEME["ink"],
        )
        itd_span = float(np.ptp(metrics.itd_us))
        ild_span = float(np.ptp(metrics.ild_db))
        ax.set_title(
            f"Multi-Channel Cues (ΔITD {itd_span:.0f} µs · ΔILD {ild_span:.1f} dB)",
            fontsize=9.0, fontweight="bold", color=THEME["ink"], pad=4, loc="left",
        )
        return

    # Single-mic or geometry-only: Octave-band wall absorption & (if available) band RT60
    freqs = scene.octave_freqs
    x = np.arange(len(freqs))
    f_labels = [f"{int(f)}" if f < 1000 else f"{f / 1000:g}k" for f in freqs]

    def _mean_band_alpha(role_filter: set[str]) -> np.ndarray | None:
        ws = [w for w in scene.walls if w.role in role_filter and len(w.absorption) > 0]
        if not ws:
            return None
        acc = np.zeros(len(freqs), dtype=float)
        w_sum = 0.0
        for w in ws:
            arr = w.absorption
            if len(arr) != len(freqs):
                arr = np.interp(np.linspace(0, 1, len(freqs)), np.linspace(0, 1, len(arr)), arr)
            wt = max(w.area, 0.1)
            acc += arr * wt
            w_sum += wt
        return acc / max(w_sum, 1e-6)

    for label, roles, col in (
        ("Walls", {"room_wall"}, "#334155"),
        ("Floor", {"floor"}, "#0D9488"),
        ("Ceiling", {"ceiling"}, "#6366F1"),
        ("Obstacles", {"obstacle", "rack", "partition", "furniture", "pillar", "robot_chassis"}, "#D97706"),
    ):
        curve = _mean_band_alpha(roles)
        if curve is not None:
            ax.plot(x, curve, marker="o", ms=4, lw=1.6, color=col, label=f"α {label}")

    ax.set_xticks(x)
    ax.set_xticklabels(f_labels, fontsize=7.5, color=THEME["ink"])
    ax.set_xlabel("Octave Band (Hz)", fontsize=8, color=THEME["ink_muted"])
    ax.set_ylabel("Mean Absorption α", fontsize=8, color=THEME["ink_muted"])
    ax.set_ylim(-0.04, 1.06)
    ax.grid(True, color=THEME["grid"], lw=0.5)

    if metrics is not None and np.any(np.isfinite(metrics.octave_rt60_s)):
        ax2 = ax.twinx()
        # Align metric freqs to x
        valid = np.isfinite(metrics.octave_rt60_s)
        fx = [int(np.argmin(np.abs(freqs - f))) for f in metrics.octave_freqs[valid]]
        ax2.bar(fx, metrics.octave_rt60_s[valid], width=0.45, color="#F59E0B", alpha=0.28, label="Band RT60 (s)")
        ax2.set_ylabel("Band RT60 (s)", fontsize=8, color="#B45309")
        ax2.tick_params(axis="y", labelsize=7.5, colors="#B45309")
        ax2.spines["top"].set_visible(False)

    ax.tick_params(labelsize=7.5, colors=THEME["ink_subtle"])
    for sp in ax.spines.values():
        sp.set_edgecolor(THEME["panel_border"])
        sp.set_linewidth(0.8)
    ax.legend(
        loc="upper right", fontsize=6.8, ncol=2, frameon=True,
        facecolor=THEME["badge_bg"], edgecolor=THEME["panel_border"], labelcolor=THEME["ink"],
    )
    ax.set_title("Surface Absorption & Band Profile", fontsize=9.3, fontweight="bold", color=THEME["ink"], pad=4, loc="left")


def draw_geometry_echogram(ax: Any, scene: VizScene, paths: Sequence[SpecularPath]) -> None:
    """Geometric arrival-time stem plot when RIRs have not been computed yet."""
    ax.set_facecolor(THEME["panel_bg"])
    m0_paths = [p for p in paths if p.mic_idx == 0]
    if not m0_paths:
        ax.text(0.5, 0.5, "Place source + mic to inspect ray arrivals", ha="center", va="center", fontsize=8.5, color=THEME["ink_subtle"], transform=ax.transAxes)
    else:
        max_amp = max((p.amplitude for p in m0_paths), default=1.0) or 1.0
        for p in m0_paths:
            t_ms = p.arrival_time_s * 1000.0
            a_norm = p.amplitude / max_amp
            col = ORDER_COLORS.get(p.order, ORDER_COLORS[2])
            ax.vlines(t_ms, 0.0, a_norm, color=col, lw=2.0 if p.order == 0 else 1.3, ls="--" if p.occluded else "-")
            ax.plot([t_ms], [a_norm], marker="o", ms=4.5, color=col)
        ax.set_ylim(0.0, 1.15)
        ax.set_xlabel("Arrival Time (ms)", fontsize=8, color=THEME["ink_muted"])
        ax.set_ylabel("Rel. Amp", fontsize=8, color=THEME["ink_muted"])
        sab = sabine_rt60_estimate(scene)
        if sab is not None:
            ax.text(
                0.97, 0.92, f"Eyring RT60 ≈ {sab:.2f} s\n(RIR not yet computed)",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.3, color=THEME["ink"],
                bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec=THEME["panel_border"], lw=0.7),
            )
    ax.grid(True, color=THEME["grid"], lw=0.5)
    ax.tick_params(labelsize=7.5, colors=THEME["ink_subtle"])
    for sp in ax.spines.values():
        sp.set_edgecolor(THEME["panel_border"])
        sp.set_linewidth(0.8)
    ax.set_title("Geometric Early Reflection Arrivals (M1)", fontsize=9.3, fontweight="bold", color=THEME["ink"], pad=4, loc="left")


# ---------------------------------------------------------------------------
# Public API: visualize_env
# ---------------------------------------------------------------------------

def visualize_env(
    env: Any,
    out: str | Path | None = None,
    *,
    source_idx: int = 0,
    elev: float = 26.0,
    azim: float = -54.0,
    show_paths: bool = True,
    max_order: int = 2,
    dpi: int = 160,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    npz_path: str | Path | None = None,
    close: bool | None = None,
) -> plt.Figure:
    """Render a publication-grade architectural & acoustic diagnostic sheet.

    Works on ANY `pyroomacoustics.Room`, `EnvironmentScene`, manifest row dict,
    or `.npz` file — with or without computed RIRs.
    """
    scene = normalize_scene(env, npz_path=npz_path, title=title, subtitle=subtitle)
    paths = trace_specular_paths(scene, source_idx=source_idx, max_order=max_order) if show_paths else []

    rir = scene.rir_for_source(source_idx)
    has_rir = rir is not None and rir.size > 0 and scene.rirs is not None
    metrics = (
        compute_acoustic_metrics(
            rir,
            scene.rirs.fs,
            mic_positions=scene.mics.positions if scene.mics.count == rir.shape[0] else None,
            sound_speed=scene.sound_speed,
        )
        if has_rir
        else None
    )

    if figsize is None:
        figsize = (16.2, 10.6) if has_rir else (15.6, 9.2)

    fig = plt.figure(figsize=figsize, facecolor=THEME["fig_bg"])

    # --- Header Banner ---
    fig.text(
        0.022, 0.972, scene.title,
        fontsize=15.5, fontweight="bold", color=THEME["ink"], va="top", ha="left",
    )
    fig.text(
        0.022, 0.942, scene.subtitle,
        fontsize=9.2, color=THEME["ink_muted"], va="top", ha="left",
    )

    # Compact HUD stat pills along top-right
    dims = scene.dims
    pills: list[str] = [f"Dim {dims[0]:.1f}×{dims[1]:.1f}×{dims[2]:.1f} m", f"Vol {scene.volume_m3:.0f} m³"]
    non_robot_obs = [o for o in scene.obstacles if o.kind not in ("robot_chassis", "robot_turret")]
    if non_robot_obs:
        obj_ids = {o.object_id for o in non_robot_obs if o.object_id}
        standalone_obs = [o for o in non_robot_obs if not o.object_id]
        if obj_ids:
            n_items = len(obj_ids) + len(standalone_obs)
            pills.append(f"{len(obj_ids)} object{'s' if len(obj_ids) != 1 else ''}" + (f" · {len(standalone_obs)} struct" if standalone_obs else ""))
        else:
            n_ob = len(non_robot_obs)
            pills.append(f"{n_ob} obstacle{'s' if n_ob != 1 else ''}")
    if metrics is not None and metrics.rt60_s is not None:
        pills.append(f"RT60 {metrics.rt60_s:.2f} s")
    elif scene.rirs is not None and scene.rirs.rt60_reported is not None:
        pills.append(f"RT60 {scene.rirs.rt60_reported:.2f} s")
    else:
        sab = sabine_rt60_estimate(scene)
        if sab is not None:
            pills.append(f"RT60~{sab:.2f} s (Eyring)")
    if metrics is not None and metrics.drr_db is not None:
        pills.append(f"DRR {metrics.drr_db:+.1f} dB")

    fig.text(
        0.978, 0.964, "   ·   ".join(pills),
        fontsize=8.6, fontweight="bold", color=THEME["accent_dark"], va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.38", fc=THEME["badge_bg"], ec=THEME["badge_border"], lw=0.8),
    )

    # Legend strip just below header
    mec_col = THEME.get("marker_edge", "white")
    legend_handles = [
        Line2D([0], [0], marker="*", color="none", mfc=ROLE_COLORS["event"], mec=mec_col, ms=10, label="Event src"),
        Line2D([0], [0], marker="o", color="none", mfc=ROLE_COLORS["mic"], mec=mec_col, ms=7, label="Mics"),
    ]
    if any(s.role == "noise" for s in scene.sources):
        legend_handles.append(Line2D([0], [0], marker="^", color="none", mfc=ROLE_COLORS["noise"], mec=mec_col, ms=7.5, label="Noise src"))
    if any(s.role == "ego" for s in scene.sources):
        legend_handles.append(Line2D([0], [0], marker="s", color="none", mfc=ROLE_COLORS["ego"], mec=mec_col, ms=6.5, label="Ego src"))
    if non_robot_obs:
        ofc, oec = obstacle_colors("furniture")
        legend_handles.append(Line2D([0], [0], marker="s", color="none", mfc=ofc, mec=oec, ms=7, label="Objects / obstacles"))
    if scene.robot is not None:
        legend_handles.append(Line2D([0], [0], marker="s", color="none", mfc=ROLE_COLORS["robot_chassis"], mec=ROLE_COLORS["robot_chassis_edge"], ms=7, label="Robot chassis"))
    if show_paths and paths:
        legend_handles.append(Line2D([0], [0], color=ORDER_COLORS[0], lw=1.8, label="Direct (dashed=occluded)"))
        legend_handles.append(Line2D([0], [0], color=ORDER_COLORS[1], lw=1.3, label="1st-order specular"))

    fig.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.978, 0.928),
        ncol=len(legend_handles),
        fontsize=7.6,
        frameon=False,
        handletextpad=0.4,
        columnspacing=1.1,
        labelcolor=THEME["ink_muted"],
    )

    if has_rir:
        # Explicit left 3D cutaway box with clean 5.5% gutter before right architectural stack
        ax_3d = fig.add_axes([0.015, 0.352, 0.445, 0.528], projection="3d")
        gs_right = GridSpec(
            2, 2, figure=fig,
            left=0.525, right=0.975, top=0.878, bottom=0.355,
            hspace=0.35, wspace=0.28,
            height_ratios=[1.15, 0.92],
        )
        gs_bot = GridSpec(
            1, 3, figure=fig,
            left=0.052, right=0.955, top=0.275, bottom=0.055,
            wspace=0.28,
        )
        ax_xy = fig.add_subplot(gs_right[0, :])
        ax_el = fig.add_subplot(gs_right[1, 0])
        ax_zm = fig.add_subplot(gs_right[1, 1])
        ax_wv = fig.add_subplot(gs_bot[0, 0])
        ax_ed = fig.add_subplot(gs_bot[0, 1])
        ax_sp = fig.add_subplot(gs_bot[0, 2])

        draw_3d_room(ax_3d, scene, elev=elev, azim=azim, paths=paths)
        draw_floor_plan(ax_xy, scene, paths=paths, show_paths=show_paths)
        draw_elevation(ax_el, scene, paths=paths)
        draw_mic_zoom(ax_zm, scene)

        # Absorption colorbar tucked cleanly at bottom-left clear of tall 3D shafts
        cax = fig.add_axes([0.032, 0.340, 0.135, 0.011])
        sm = plt.cm.ScalarMappable(cmap=ABSORPTION_CMAP, norm=plt.Normalize(0.0, 1.0))
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_ticks([0.0, 0.5, 1.0])
        cb.set_ticklabels(["0.0 hard", "0.5 med", "1.0 open"], fontsize=6.8, color=THEME["ink_muted"])
        cb.ax.set_title("Wall absorption α", fontsize=7.0, color=THEME["ink_muted"], pad=2)
        cb.outline.set_edgecolor(THEME["panel_border"])

        src_lbl = scene.primary_source(source_idx).name if scene.primary_source(source_idx) else "primary"
        draw_rir_waveform(ax_wv, rir, scene.rirs.fs, metrics, title=f"RIR Waveform ({src_lbl}, {scene.rirs.fs // 1000} kHz)")

        # Extra EDCs for noise/ego sources if available
        extra_edcs = {}
        for k, arr in scene.rirs.rirs.items():
            if k == scene.rirs.primary_key or arr.size == 0:
                continue
            em = compute_acoustic_metrics(arr[:1], scene.rirs.fs)
            col = ROLE_COLORS.get(k, "#64748B")
            extra_edcs[f"{k} EDC"] = (em.edc_time_s, em.edc_db[0], col)
        draw_schroeder_edc(ax_ed, metrics, extra_edcs=extra_edcs)
        draw_spatial_or_spectral(ax_sp, scene, metrics)
    else:
        # 2-row geometry + material + ray-arrival diagnostic sheet
        ax_3d = fig.add_axes([0.015, 0.435, 0.485, 0.435], projection="3d")
        gs_xy = GridSpec(
            1, 1, figure=fig,
            left=0.560, right=0.972, top=0.870, bottom=0.435,
        )
        gs_bot = GridSpec(
            1, 3, figure=fig,
            left=0.052, right=0.968, top=0.355, bottom=0.068,
            wspace=0.28,
        )
        ax_xy = fig.add_subplot(gs_xy[0, 0])
        ax_el = fig.add_subplot(gs_bot[0, 0])
        ax_zm = fig.add_subplot(gs_bot[0, 1])
        ax_ec = fig.add_subplot(gs_bot[0, 2])

        draw_3d_room(ax_3d, scene, elev=elev, azim=azim, paths=paths)
        draw_floor_plan(ax_xy, scene, paths=paths, show_paths=show_paths)
        draw_elevation(ax_el, scene, paths=paths)
        draw_mic_zoom(ax_zm, scene)
        if paths:
            draw_geometry_echogram(ax_ec, scene, paths)
        else:
            draw_spatial_or_spectral(ax_ec, scene, None)

        cax = fig.add_axes([0.052, 0.440, 0.16, 0.013])
        sm = plt.cm.ScalarMappable(cmap=ABSORPTION_CMAP, norm=plt.Normalize(0.0, 1.0))
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_ticks([0.0, 0.5, 1.0])
        cb.set_ticklabels(["0.0 hard", "0.5 med", "1.0 open"], fontsize=6.8, color=THEME["ink_muted"])
        cb.ax.set_title("Wall absorption α", fontsize=7.0, color=THEME["ink_muted"], pad=2)
        cb.outline.set_edgecolor(THEME["panel_border"])

    if out is not None:
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, facecolor=fig.get_facecolor())
        if close is None:
            close = True

    if close:
        plt.close(fig)
    return fig
