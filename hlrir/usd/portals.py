"""Interior door articulation & semi-open window/door portal splitting for USD scenes.

Supports:
  - Door policies: `keep_as_modeled`, `open_interior_doors`, `randomize_open_angle`
    using USD/sidecar hinge pivots when available or automatic jamb-edge pivoting.
  - Window / exterior portal policies: closed transmissive glazing (`FLAG_TRANSMISSIVE_PORTAL`)
    and semi-open portals split cleanly into closed transmissive + outward-facing
    anechoic open aperture (`FLAG_ANECHOIC_PORTAL`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DoorConfig:
    """Policy controlling interior door articulation during USD compilation."""

    policy: str = "open_interior_doors"  # keep_as_modeled | open_interior_doors | randomize_open_angle
    open_angle_deg: float = 85.0
    angle_range_deg: tuple[float, float] = (40.0, 100.0)
    seed: int = 42


@dataclass(frozen=True)
class PortalConfig:
    """Policy controlling closed transmissive vs. semi-open anechoic windows/exterior doors."""

    semi_open_prob: float = 0.35
    open_aperture_frac: float = 0.45  # fraction of portal span converted to open aperture
    force_all_closed: bool = False
    seed: int = 42


def articulate_door_vertices(
    vertices: np.ndarray,
    *,
    angle_deg: float,
    hinge_anchor: tuple[float, float, float] | None = None,
    hinge_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
    hinge_sign: float = 1.0,
) -> np.ndarray:
    """Rotate door leaf vertices around a hinge axis (Z-vertical by default) by `angle_deg`."""
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    if v.shape[0] == 0 or abs(angle_deg) < 1e-4:
        return v.astype(np.float32, copy=True)

    axis = np.asarray(hinge_axis, dtype=np.float64)
    axis /= max(float(np.linalg.norm(axis)), 1e-12)

    if hinge_anchor is not None:
        anchor = np.asarray(hinge_anchor, dtype=np.float64).reshape(3)
    else:
        # Infer vertical jamb edge along the door leaf's major horizontal span axis
        xy = v[:, :2]
        ctr_xy = np.mean(xy, axis=0)
        rel_xy = xy - ctr_xy[None, :]
        _, _, vh = np.linalg.svd(rel_xy, full_matrices=False)
        u_xy = vh[0]
        proj = rel_xy @ u_xy
        i_min = int(np.argmin(proj))
        anchor = np.array([xy[i_min, 0], xy[i_min, 1], float(np.min(v[:, 2]))], dtype=np.float64)

    theta = math.radians(float(angle_deg) * float(hinge_sign))
    c, s = math.cos(theta), math.sin(theta)
    kx, ky, kz = float(axis[0]), float(axis[1]), float(axis[2])
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    R = np.eye(3) + s * K + (1.0 - c) * (K @ K)

    rot = (v - anchor[None, :]) @ R.T + anchor[None, :]
    return np.ascontiguousarray(rot, dtype=np.float32)


def _clip_tri_by_plane(
    tri: np.ndarray, axis: np.ndarray, offset: float, keep_le: bool
) -> list[np.ndarray]:
    """Exact Sutherland-Hodgman clip of one 3D triangle against `dot(p, axis) <= offset` (or >=)."""
    d = tri @ axis - offset
    inside = (d <= 1e-7) if keep_le else (d >= -1e-7)
    n_in = int(np.count_nonzero(inside))
    if n_in == 0:
        return []
    if n_in == 3:
        return [tri]

    poly: list[np.ndarray] = []
    for i in range(3):
        j = (i + 1) % 3
        pi, pj = tri[i], tri[j]
        di, dj = float(d[i]), float(d[j])
        in_i, in_j = bool(inside[i]), bool(inside[j])
        if in_i:
            poly.append(pi)
        if in_i != in_j:
            t = di / (di - dj) if abs(di - dj) > 1e-12 else 0.5
            poly.append(pi + np.clip(t, 0.0, 1.0) * (pj - pi))

    if len(poly) < 3:
        return []
    out = [np.stack([poly[0], poly[k], poly[k + 1]], axis=0) for k in range(1, len(poly) - 1)]
    return out


def split_semi_open_portal(
    vertices: np.ndarray,
    indices: np.ndarray,
    *,
    open_frac: float,
    interior_centroid: np.ndarray,
    split_axis: str = "horizontal",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split a portal mesh into `(closed_v, closed_f, open_v, open_f)`.

    - `split_axis="horizontal"` (windows/sliders): splits along major XY span (`<=` closed, `>=` open).
    - `split_axis="vertical"` (roll-up dock shutters): splits along Z (`<=` bottom open bay, `>=` top shutter).

    Open-aperture triangles are wound so their geometric normal points OUTWARD away from
    `interior_centroid` (required by one-way `FLAG_ANECHOIC_PORTAL` escape/entry physics).
    """
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(indices, dtype=np.int32).reshape(-1, 3)
    frac = float(np.clip(open_frac, 0.0, 1.0))
    if f.shape[0] == 0:
        z_v = np.zeros((0, 3), dtype=np.float32)
        z_f = np.zeros((0, 3), dtype=np.int32)
        return z_v, z_f, z_v, z_f

    if split_axis == "vertical":
        u_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        proj = v @ u_axis
        u_min, u_max = float(np.min(proj)), float(np.max(proj))
        u_split = u_min + frac * (u_max - u_min)
        closed_keep_le = False  # top half (>= u_split) stays closed shutter
        open_keep_le = True     # bottom half (<= u_split) is open dock aperture
    else:
        xy = v[:, :2]
        rel_xy = xy - np.mean(xy, axis=0, keepdims=True)
        _, _, vh = np.linalg.svd(rel_xy, full_matrices=False)
        u_axis = np.array([vh[0, 0], vh[0, 1], 0.0], dtype=np.float64)
        u_axis /= max(float(np.linalg.norm(u_axis)), 1e-12)
        proj = v @ u_axis
        u_min, u_max = float(np.min(proj)), float(np.max(proj))
        u_split = u_min + (1.0 - frac) * (u_max - u_min)
        closed_keep_le = True
        open_keep_le = False

    closed_tris: list[np.ndarray] = []
    open_tris: list[np.ndarray] = []
    ctr = np.asarray(interior_centroid, dtype=np.float64).reshape(3)

    for tri_idx in f:
        tri = v[tri_idx]
        if frac < 1.0:
            closed_tris.extend(_clip_tri_by_plane(tri, u_axis, u_split, keep_le=closed_keep_le))
        if frac > 0.0:
            for ot in _clip_tri_by_plane(tri, u_axis, u_split, keep_le=open_keep_le):
                # Enforce outward normal away from room interior for one-way escape
                n = np.cross(ot[1] - ot[0], ot[2] - ot[0])
                out_dir = np.mean(ot, axis=0) - ctr
                if float(np.dot(n, out_dir)) < 0.0:
                    ot = ot[[0, 2, 1]]
                open_tris.append(ot)

    def _pack(tlist: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        if not tlist:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
        arr = np.asarray(tlist, dtype=np.float32)  # (T, 3, 3)
        nv = arr.shape[0] * 3
        return np.ascontiguousarray(arr.reshape(nv, 3)), np.arange(nv, dtype=np.int32).reshape(-1, 3)

    return (*_pack(closed_tris), *_pack(open_tris))
