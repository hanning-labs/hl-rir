"""Vectorized 2D FDTD continuous acoustic pressure-wave solver for `hlrir.viz`.

Solves the 2D scalar acoustic wave equation on a room horizontal (XY) or
vertical elevation (XZ/YZ) slice with:
  - Exact acoustic Neumann (zero normal velocity) boundaries via graph Laplacian
    (positive compression crests reflect in-phase off rigid surfaces),
  - Material-calibrated boundary impedance damping from each wall & furniture
    surface's `mean_absorption`,
  - Quadratic absorbing sponge (PML) layers on `open_boundary` / outdoor edges
    so waves radiate cleanly out into open air without spurious reflections,
  - Zero-phase Ricker acoustic pulse tuned well below grid dispersion limits
    (`lambda_0 ~= 8.5 * dx`) for smooth Huygens diffraction around doorways,
    tables, chairs, sofas, pillars, and vehicles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .acoustics import _select_obstacle_rich_slice_z
from .scene import VizScene


@dataclass
class WavefieldSimulation:
    """Precomputed continuous acoustic pressure frames on a 2D slice."""

    frames: np.ndarray        # (n_frames, ny, nx) float32 pressure field
    air_mask: np.ndarray      # (ny, nx) bool: True inside room interior (excluding sponge)
    solid_obs_mask: np.ndarray  # (ny, nx) bool: True inside sliced internal obstacles
    x0: float                 # world coord of left grid edge (ax0)
    x1: float                 # world coord of right grid edge (ax0)
    y0: float                 # world coord of bottom grid edge (ax1)
    y1: float                 # world coord of top grid edge (ax1)
    dx: float                 # grid cell spacing in meters
    slice_z: float            # world Z height of horizontal slice (or slice coord)
    p_ref: float              # characteristic peak pressure for perceptual scaling
    times_s: np.ndarray       # (n_frames,) physical time per frame


def _points_in_polygon_2d(
    xx: np.ndarray, yy: np.ndarray, poly: np.ndarray
) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon test for 2D grids `(ny, nx)`."""
    pts = np.asarray(poly, dtype=np.float64)
    k = len(pts)
    inside = np.zeros(xx.shape, dtype=bool)
    if k < 3:
        return inside
    j = k - 1
    for i in range(k):
        xi, yi = pts[i, 0], pts[i, 1]
        xj, yj = pts[j, 0], pts[j, 1]
        cond = (yi > yy) != (yj > yy)
        denom = (yj - yi) if abs(yj - yi) > 1e-12 else 1e-12
        x_int = (xj - xi) * (yy - yi) / denom + xi
        inside ^= cond & (xx < x_int)
        j = i
    return inside


def _dist_to_segment_grid(
    xx: np.ndarray, yy: np.ndarray, p0: np.ndarray, p1: np.ndarray
) -> np.ndarray:
    """Vectorized Euclidean distance from every `(xx, yy)` cell to 2D segment `(p0, p1)`."""
    vx = float(p1[0] - p0[0])
    vy = float(p1[1] - p0[1])
    l2 = vx * vx + vy * vy
    if l2 <= 1e-12:
        return np.hypot(xx - float(p0[0]), yy - float(p0[1]))
    t = np.clip(((xx - float(p0[0])) * vx + (yy - float(p0[1])) * vy) / l2, 0.0, 1.0)
    qx = float(p0[0]) + t * vx
    qy = float(p0[1]) + t * vy
    return np.hypot(xx - qx, yy - qy)


def _polygon_dilated_mask(
    xx: np.ndarray, yy: np.ndarray, poly: np.ndarray, pad_m: float
) -> np.ndarray:
    """True inside `poly` OR within `pad_m` of any edge (prevents leaky thin walls)."""
    pts = np.asarray(poly, dtype=np.float64)
    if len(pts) < 2:
        return np.zeros(xx.shape, dtype=bool)
    # Fast AABB pre-filter
    xmin, ymin = float(pts[:, 0].min()) - pad_m, float(pts[:, 1].min()) - pad_m
    xmax, ymax = float(pts[:, 0].max()) + pad_m, float(pts[:, 1].max()) + pad_m
    ys = np.where((yy[:, 0] >= ymin) & (yy[:, 0] <= ymax))[0]
    xs = np.where((xx[0, :] >= xmin) & (xx[0, :] <= xmax))[0]
    mask = np.zeros(xx.shape, dtype=bool)
    if ys.size == 0 or xs.size == 0:
        return mask

    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    sub_x = xx[y0:y1, x0:x1]
    sub_y = yy[y0:y1, x0:x1]

    sub_m = _points_in_polygon_2d(sub_x, sub_y, pts) if len(pts) >= 3 else np.zeros(sub_x.shape, dtype=bool)
    if pad_m > 1e-6:
        n_edges = len(pts) if len(pts) >= 3 else 1
        for i in range(n_edges):
            p0 = pts[i]
            p1 = pts[(i + 1) % len(pts)]
            sub_m |= _dist_to_segment_grid(sub_x, sub_y, p0, p1) <= pad_m
    mask[y0:y1, x0:x1] = sub_m
    return mask


def simulate_wavefield_2d(
    scene: VizScene,
    *,
    source_idx: int = 0,
    times_s: np.ndarray,
    plane: str = "xy",
    slice_z: float | None = None,
    grid_res: int = 220,
    courant: float = 0.64,
    wavelength_cells: float = 8.5,
) -> WavefieldSimulation:
    """Run a fast vectorized 2D FDTD acoustic wave simulation on a scene slice.

    Returns a `WavefieldSimulation` containing continuous pressure snapshots
    aligned to `times_s` with real Neumann reflections, material absorption,
    open-boundary PML sponges, and Huygens diffraction around all sliced
    furniture/obstacles.
    """
    src = scene.primary_source(source_idx)
    if src is None:
        raise ValueError("simulate_wavefield_2d requires at least one sound source.")

    plane_l = (plane or "xy").lower()
    if plane_l == "xy":
        ax0, ax1, ax_orth = 0, 1, 2
    elif plane_l == "xz":
        ax0, ax1, ax_orth = 0, 2, 1
    else:
        ax0, ax1, ax_orth = 1, 2, 0

    c = float(scene.sound_speed)
    lo = scene.bbox[0]
    hi = scene.bbox[1]
    span0 = max(float(hi[ax0] - lo[ax0]), 0.5)
    span1 = max(float(hi[ax1] - lo[ax1]), 0.5)

    # Pick slice coordinate along orthogonal axis
    s_pos = src.position.copy()
    if plane_l == "xy":
        z_lo = float(lo[2]) + 0.12
        z_hi = float(hi[2]) - 0.12
        if slice_z is not None:
            z_s = float(np.clip(float(slice_z), z_lo, z_hi))
        else:
            mic_z = float(scene.mics.centroid[2]) if scene.mics.count > 0 else float(s_pos[2])
            default_z = float(np.clip(0.25 * s_pos[2] + 0.75 * mic_z, z_lo, z_hi))
            z_s = _select_obstacle_rich_slice_z(scene, s_pos, default_z)
    else:
        z_s = float(s_pos[ax_orth])

    # Choose dx so total cell count stays crisp & fast (<= ~55k cells)
    max_span = max(span0, span1)
    dx = max_span / float(max(grid_res, 64))
    pad_cells = 14
    nx_room = max(int(math.ceil(span0 / dx)), 24)
    ny_room = max(int(math.ceil(span1 / dx)), 24)
    if (nx_room + 2 * pad_cells) * (ny_room + 2 * pad_cells) > 58_000:
        scale = math.sqrt(((nx_room + 2 * pad_cells) * (ny_room + 2 * pad_cells)) / 56_000.0)
        dx *= scale
        nx_room = max(int(math.ceil(span0 / dx)), 24)
        ny_room = max(int(math.ceil(span1 / dx)), 24)

    nx = nx_room + 2 * pad_cells
    ny = ny_room + 2 * pad_cells
    x0 = float(lo[ax0]) - pad_cells * dx
    y0 = float(lo[ax1]) - pad_cells * dx
    x1 = x0 + nx * dx
    y1 = y0 + ny * dx

    xs = x0 + (np.arange(nx, dtype=np.float64) + 0.5) * dx
    ys = y0 + (np.arange(ny, dtype=np.float64) + 0.5) * dx
    xx, yy = np.meshgrid(xs, ys)

    # 1. Room interior air mask
    if plane_l == "xy" and scene.floor_polygon_xy is not None and len(scene.floor_polygon_xy) >= 3:
        room_air = _points_in_polygon_2d(xx, yy, scene.floor_polygon_xy)
    else:
        room_air = (
            (xx >= float(lo[ax0])) & (xx <= float(hi[ax0]))
            & (yy >= float(lo[ax1])) & (yy <= float(hi[ax1]))
        )

    sim_air = room_air.copy()
    sigma = np.zeros((ny, nx), dtype=np.float32)  # absorbing sponge + wall impedance loss
    wall_alpha = np.full((ny, nx), 0.12, dtype=np.float32)

    # 2. Outer shell absorption & open-boundary PML sponges
    sponge_w = max((pad_cells - 1) * dx, dx)
    for w in scene.walls:
        if not w.is_shell:
            continue
        if plane_l == "xy":
            if w.role in ("floor", "ceiling") or abs(float(w.normal[2])) > 0.7:
                continue
        else:
            if abs(float(w.normal[ax_orth])) > 0.7:
                continue
        pts2 = w.vertices[:, [ax0, ax1]]
        if len(pts2) < 2:
            continue
        dmat = np.linalg.norm(pts2[:, None, :] - pts2[None, :, :], axis=-1)
        i_a, i_b = np.unravel_index(int(np.argmax(dmat)), dmat.shape)
        p0, p1 = pts2[i_a], pts2[i_b]
        seg_len = float(np.linalg.norm(p1 - p0))
        if seg_len < 1e-4:
            continue

        if w.role == "open_boundary" or w.mean_absorption >= 0.95:
            # Extrude an absorbing PML sponge outward from this open edge
            n_out = np.array([float(w.normal[ax0]), float(w.normal[ax1])], dtype=np.float64)
            n_norm = float(np.linalg.norm(n_out))
            if n_norm < 1e-4:
                continue
            n_out /= n_norm
            # Orient outward from room interior
            mid = 0.5 * (p0 + p1)
            test_pt = mid + 0.5 * dx * n_out
            if plane_l == "xy" and scene.floor_polygon_xy is not None:
                if _points_in_polygon_2d(np.array([[test_pt[0]]]), np.array([[test_pt[1]]]), scene.floor_polygon_xy)[0, 0]:
                    n_out = -n_out
            else:
                if (lo[ax0] <= test_pt[0] <= hi[ax0]) and (lo[ax1] <= test_pt[1] <= hi[ax1]):
                    n_out = -n_out
            t_vec = (p1 - p0) / seg_len
            rel_x = xx - p0[0]
            rel_y = yy - p0[1]
            along = rel_x * t_vec[0] + rel_y * t_vec[1]
            out_d = rel_x * n_out[0] + rel_y * n_out[1]
            in_sponge = (along >= -dx) & (along <= seg_len + dx) & (out_d >= -0.5 * dx) & (out_d <= sponge_w)
            sim_air |= in_sponge
            frac = np.clip(out_d / sponge_w, 0.0, 1.0)
            sponge_sig = (0.34 * (frac ** 2)).astype(np.float32)
            sigma = np.where(in_sponge, np.maximum(sigma, sponge_sig), sigma)
        else:
            near_w = _dist_to_segment_grid(xx, yy, p0, p1) <= 1.35 * dx
            wall_alpha = np.where(near_w, np.float32(w.mean_absorption), wall_alpha)

    # Enforce outer border ring always solid so stencil stays strictly in-bounds
    sim_air[0, :] = False
    sim_air[-1, :] = False
    sim_air[:, 0] = False
    sim_air[:, -1] = False

    # 3. Rasterize internal obstacles / multi-part furniture sliced at `z_s`
    solid_obs = np.zeros((ny, nx), dtype=bool)
    thin_pad = 0.42 * dx
    for obs in scene.obstacles:
        if obs.kind in ("robot_chassis", "robot_turret"):
            continue
        if plane_l == "xy":
            if not (float(obs.bbox[0, 2]) <= z_s <= float(obs.bbox[1, 2])):
                continue
            if len(obs.footprint_xy) < 2:
                continue
            om = _polygon_dilated_mask(xx, yy, obs.footprint_xy, pad_m=thin_pad)
        else:
            if not (float(obs.bbox[0, ax_orth]) <= z_s <= float(obs.bbox[1, ax_orth])):
                continue
            rect = np.array(
                [
                    [obs.bbox[0, ax0], obs.bbox[0, ax1]],
                    [obs.bbox[1, ax0], obs.bbox[0, ax1]],
                    [obs.bbox[1, ax0], obs.bbox[1, ax1]],
                    [obs.bbox[0, ax0], obs.bbox[1, ax1]],
                ],
                dtype=np.float64,
            )
            om = _polygon_dilated_mask(xx, yy, rect, pad_m=thin_pad)

        if np.any(om):
            solid_obs |= om
            wall_alpha = np.where(om, np.float32(obs.mean_absorption), wall_alpha)

    # Ensure source cell & immediate 3x3 neighborhood stay strictly in air
    sx = int(np.clip(round((float(s_pos[ax0]) - x0) / dx - 0.5), 2, nx - 3))
    sy = int(np.clip(round((float(s_pos[ax1]) - y0) / dx - 0.5), 2, ny - 3))
    solid_obs[sy - 1 : sy + 2, sx - 1 : sx + 2] = False
    sim_air &= ~solid_obs
    sim_air[sy - 1 : sy + 2, sx - 1 : sx + 2] = True
    room_air_out = room_air & (~solid_obs)

    # 4. Precompute exact Neumann graph-Laplacian neighbor masks & wall impedance damping
    air_f = sim_air.astype(np.float32)
    m_up = air_f[:-2, 1:-1]
    m_dn = air_f[2:, 1:-1]
    m_lt = air_f[1:-1, :-2]
    m_rt = air_f[1:-1, 2:]
    n_open = m_up + m_dn + m_lt + m_rt
    is_boundary_air = sim_air[1:-1, 1:-1] & (n_open < 3.5)

    # Transfer adjacent solid wall absorption onto boundary air cells
    adj_alpha = np.maximum.reduce(
        [
            np.where(m_up < 0.5, wall_alpha[:-2, 1:-1], 0.0),
            np.where(m_dn < 0.5, wall_alpha[2:, 1:-1], 0.0),
            np.where(m_lt < 0.5, wall_alpha[1:-1, :-2], 0.0),
            np.where(m_rt < 0.5, wall_alpha[1:-1, 2:], 0.0),
        ]
    )
    sigma_in = sigma[1:-1, 1:-1].copy()
    # Gentle air/floor-ceiling bulk attenuation + surface-calibrated boundary impedance loss
    sigma_in += np.float32(0.0012)
    sigma_in = np.where(is_boundary_air, np.maximum(sigma_in, np.float32(0.28) * adj_alpha), sigma_in)

    dt = float(courant) * dx / c
    s2 = np.float32(courant * courant)
    inv_d = np.float32(1.0) / (np.float32(1.0) + sigma_in)
    c_cur = np.float32(2.0) * inv_d
    c_prev = (np.float32(1.0) - sigma_in) * inv_d
    c_lap = s2 * inv_d

    # 5. Smooth Ricker (Mexican-hat) source wavelet tuned to `wavelength_cells * dx`
    f0 = c / (float(wavelength_cells) * dx)
    t_delay = 1.15 / f0
    t_arr = np.asarray(times_s, dtype=np.float64)
    n_frames = len(t_arr)
    t_end = float(t_arr[-1]) if n_frames > 0 else 0.05
    # Offset physical simulation clock by t_delay so wave crest leaves source right near t = 0
    step_targets = np.round((t_arr + t_delay) / dt).astype(np.int64)
    n_steps = int(max(int(step_targets[-1]) if n_frames > 0 else 0, 1)) + 1

    # Precompute Ricker injection waveform
    n_src_steps = min(n_steps, int(math.ceil((2.6 / f0) / dt)) + 2)
    ts_src = np.arange(n_src_steps, dtype=np.float64) * dt - t_delay
    pf = (math.pi * f0 * ts_src) ** 2
    src_pulse = ((1.0 - 2.0 * pf) * np.exp(-pf)).astype(np.float32)

    # Compact 3x3 isotropic spatial source kernel eliminates grid-axis anisotropy
    src_kernel = np.array(
        [[0.075, 0.125, 0.075], [0.125, 0.200, 0.125], [0.075, 0.125, 0.075]],
        dtype=np.float32,
    )

    p_prev = np.zeros((ny, nx), dtype=np.float32)
    p_cur = np.zeros((ny, nx), dtype=np.float32)
    p_next = np.zeros((ny, nx), dtype=np.float32)
    frames = np.zeros((n_frames, ny, nx), dtype=np.float32)

    # Map simulation steps -> frame indices to capture
    capture_map: dict[int, list[int]] = {}
    for fi, st in enumerate(step_targets):
        st_i = int(np.clip(st, 0, n_steps - 1))
        capture_map.setdefault(st_i, []).append(fi)

    air_in = air_f[1:-1, 1:-1]
    peak_mid = 0.0
    for step in range(n_steps):
        if step in capture_map:
            snap = p_cur * room_air_out
            for fi in capture_map[step]:
                frames[fi] = snap
                if fi == max(1, n_frames // 5):
                    peak_mid = max(peak_mid, float(np.max(np.abs(snap))))

        lap = (
            m_up * p_cur[:-2, 1:-1]
            + m_dn * p_cur[2:, 1:-1]
            + m_lt * p_cur[1:-1, :-2]
            + m_rt * p_cur[1:-1, 2:]
            - n_open * p_cur[1:-1, 1:-1]
        )
        p_next[1:-1, 1:-1] = (
            c_cur * p_cur[1:-1, 1:-1]
            - c_prev * p_prev[1:-1, 1:-1]
            + c_lap * lap
        ) * air_in

        if step < n_src_steps:
            p_next[sy - 1 : sy + 2, sx - 1 : sx + 2] += src_pulse[step] * src_kernel * air_f[sy - 1 : sy + 2, sx - 1 : sx + 2]

        p_prev, p_cur, p_next = p_cur, p_next, p_prev

    # Reference pressure at ~20% propagation so early pulse & late reflections both scale cleanly
    if peak_mid <= 1e-8:
        peak_mid = max(float(np.max(np.abs(frames))), 1e-6)

    # Crop out the exterior sponge margin when returning frames so extent matches room bbox cleanly!
    # Keep a tiny 1-cell margin for smooth anti-aliased wall edges.
    r_y0 = max(0, pad_cells - 1)
    r_y1 = min(ny, ny - pad_cells + 1)
    r_x0 = max(0, pad_cells - 1)
    r_x1 = min(nx, nx - pad_cells + 1)
    return WavefieldSimulation(
        frames=frames[:, r_y0:r_y1, r_x0:r_x1].copy(),
        air_mask=room_air_out[r_y0:r_y1, r_x0:r_x1].copy(),
        solid_obs_mask=solid_obs[r_y0:r_y1, r_x0:r_x1].copy(),
        x0=x0 + r_x0 * dx,
        x1=x0 + r_x1 * dx,
        y0=y0 + r_y0 * dx,
        y1=y0 + r_y1 * dx,
        dx=dx,
        slice_z=z_s,
        p_ref=float(peak_mid),
        times_s=t_arr,
    )


def pressure_to_rgba_lut(theme_name: str = "light", n_lut: int = 512) -> np.ndarray:
    """Build a `(n_lut, 4)` uint8 RGBA LUT for signed pressure `v in [-1, 1]`.

    - `v = 0` is fully transparent (`alpha = 0`) so architectural floors & grids stay crisp.
    - `+v` (compression crest) glows warm copper (`#D77E49` -> `#F6D2B2` on dark; crimson-copper on light).
    - `-v` (rarefaction trough) glows cool mint (`#B5D3C4` -> `#E1F4EC` on dark; cobalt-teal on light).
    """
    vs = np.linspace(-1.0, 1.0, n_lut, dtype=np.float64)
    lut = np.zeros((n_lut, 4), dtype=np.float64)
    is_dark = (theme_name or "light").lower() == "hanning_dark"

    if is_dark:
        pos_lo = np.array([0.855, 0.505, 0.290])  # #D77E49 copper
        pos_hi = np.array([0.990, 0.890, 0.770])  # luminous warm parchment-copper
        neg_lo = np.array([0.520, 0.760, 0.680])  # vivid teal-mint
        neg_hi = np.array([0.860, 0.960, 0.915])  # bright luminous mint #B5D3C4+
    else:
        pos_lo = np.array([0.918, 0.345, 0.047])  # #EA580C
        pos_hi = np.array([0.863, 0.149, 0.149])  # #DC2626
        neg_lo = np.array([0.051, 0.580, 0.533])  # #0D9488
        neg_hi = np.array([0.008, 0.518, 0.780])  # #0284C7

    for i, v in enumerate(vs):
        a = abs(v)
        if a < 0.015:
            lut[i] = (0.0, 0.0, 0.0, 0.0)
            continue
        t = min(max((a - 0.015) / 0.985, 0.0), 1.0)
        alpha = (t ** 0.65) * (0.94 if is_dark else 0.84)
        if v >= 0.0:
            rgb = pos_lo * (1.0 - t * 0.72) + pos_hi * (t * 0.72)
        else:
            rgb = neg_lo * (1.0 - t * 0.65) + neg_hi * (t * 0.65)
        lut[i, :3] = np.clip(rgb, 0.0, 1.0)
        lut[i, 3] = np.clip(alpha, 0.0, 1.0)

    return np.round(lut * 255.0).astype(np.uint8)


def field_to_rgba(
    p: np.ndarray,
    lut: np.ndarray,
    *,
    scale: float,
    air_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Convert a 2D signed pressure field `(ny, nx)` into `(ny, nx, 4)` uint8 RGBA."""
    # Smooth symmetric arcsinh perceptual gain (preserves bright wavefront crest & rich reflections)
    norm = np.arcsinh(np.float32(scale) * p) / np.float32(math.asinh(max(scale, 1.0)))
    norm = np.clip(norm, -1.0, 1.0)
    if air_mask is not None:
        norm = np.where(air_mask, norm, np.float32(0.0))
    n_lut = lut.shape[0]
    idx = np.clip(np.round((norm * 0.5 + 0.5) * (n_lut - 1)).astype(np.int32), 0, n_lut - 1)
    return lut[idx]
