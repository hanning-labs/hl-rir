"""2D/3D architectural geometry, collision checks, and libroom wall helpers.

Key pyroomacoustics 0.11.0 physics invariant enforced here:
- Outer room shell walls have normals pointing OUTWARD from the air volume
  (the convention used by `pra.ShoeBox` and `pra.Room.from_corners().extrude()`).
- Internal solid 3D obstacles (partitions, racks, pillars, furniture, vehicles,
  robot chassis/turret) are built as closed 6-face oriented boxes whose normals
  point INTO the solid (= OUTWARD from the air volume). This guarantees:
    1. `room.get_volume()` equals exact free air volume (outer minus solids),
    2. `room.is_inside(pt)` returns True in air and False inside obstacles,
    3. `libroom` ISM visibility occlusion and ray-tracing reflections/scattering
       behave with physically accurate shadowing and ILDs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyroomacoustics as pra
import pyroomacoustics.libroom as libroom
from pyroomacoustics.room import find_non_convex_walls

from hlrir.envs.materials import (
    make_octave_bands,
    material_mean_absorption,
    material_mean_scattering,
    safe_resample_material,
)
from hlrir.envs.schema import ObstacleSpec, WallTag


# ---------------------------------------------------------------------------
# 2D polygon primitives
# ---------------------------------------------------------------------------

def ensure_ccw(poly_xy: np.ndarray) -> np.ndarray:
    """Return `(K, 2)` float64 polygon guaranteed counter-clockwise."""
    pts = np.asarray(poly_xy, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
        raise ValueError(f"Expected (K, 2) polygon with K >= 3, got {pts.shape}")
    area2 = float(
        np.sum(
            pts[:, 0] * np.roll(pts[:, 1], -1)
            - np.roll(pts[:, 0], -1) * pts[:, 1]
        )
    )
    if area2 < 0:
        pts = pts[::-1].copy()
    return pts


def polygon_area(poly_xy: np.ndarray) -> float:
    """Unsigned area of a simple 2D polygon `(K, 2)`."""
    pts = np.asarray(poly_xy, dtype=float)
    area2 = float(
        np.sum(
            pts[:, 0] * np.roll(pts[:, 1], -1)
            - np.roll(pts[:, 0], -1) * pts[:, 1]
        )
    )
    return 0.5 * abs(area2)


def polygon_is_convex(poly_xy: np.ndarray, tol: float = 1e-9) -> bool:
    """Return True iff simple CCW polygon `(K, 2)` is convex."""
    pts = ensure_ccw(poly_xy)
    k = len(pts)
    for i in range(k):
        a = pts[i]
        b = pts[(i + 1) % k]
        c = pts[(i + 2) % k]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if cross < -tol:
            return False
    return True


def point_in_polygon_2d(xy: tuple[float, float] | np.ndarray, poly_xy: np.ndarray) -> bool:
    """Strict ray-casting test: True if `(x, y)` lies inside simple polygon `poly_xy`."""
    px, py = float(xy[0]), float(xy[1])
    pts = np.asarray(poly_xy, dtype=float)
    k = len(pts)
    inside = False
    j = k - 1
    for i in range(k):
        xi, yi = pts[i, 0], pts[i, 1]
        xj, yj = pts[j, 0], pts[j, 1]
        if (yi > py) != (yj > py):
            x_int = (xj - xi) * (py - yi) / (yj - yi) + xi
            if px < x_int:
                inside = not inside
        j = i
    return inside


def _point_to_segment_dist(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-18:
        return float(np.hypot(px - ax, py - ay))
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return float(np.hypot(px - proj_x, py - proj_y))


def signed_distance_to_polygon_2d(
    xy: tuple[float, float] | np.ndarray, poly_xy: np.ndarray
) -> float:
    """Signed Euclidean distance from `xy` to polygon boundary (+inside, -outside)."""
    px, py = float(xy[0]), float(xy[1])
    pts = np.asarray(poly_xy, dtype=float)
    k = len(pts)
    min_d = float("inf")
    for i in range(k):
        a = pts[i]
        b = pts[(i + 1) % k]
        d = _point_to_segment_dist(px, py, a[0], a[1], b[0], b[1])
        if d < min_d:
            min_d = d
    return min_d if point_in_polygon_2d((px, py), pts) else -min_d


def _segments_intersect(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, eps: float = 1e-9
) -> bool:
    """True if closed 2D segments AB and CD intersect (including touching)."""
    def orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    def on_seg(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
        return (
            min(p[0], r[0]) - eps <= q[0] <= max(p[0], r[0]) + eps
            and min(p[1], r[1]) - eps <= q[1] <= max(p[1], r[1]) + eps
        )

    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)

    if (o1 > eps and o2 < -eps or o1 < -eps and o2 > eps) and (
        o3 > eps and o4 < -eps or o3 < -eps and o4 > eps
    ):
        return True
    if abs(o1) <= eps and on_seg(a, c, b):
        return True
    if abs(o2) <= eps and on_seg(a, d, b):
        return True
    if abs(o3) <= eps and on_seg(c, a, d):
        return True
    if abs(o4) <= eps and on_seg(c, b, d):
        return True
    return False


def rect_inside_polygon_2d(
    rect_corners_xy: np.ndarray,
    poly_xy: np.ndarray,
    margin: float = 0.0,
) -> bool:
    """Exact check: convex 4-corner rectangle lies inside `poly_xy` by at least `margin`."""
    rc = np.asarray(rect_corners_xy, dtype=float)
    poly = ensure_ccw(poly_xy)
    k = len(poly)

    mids = 0.5 * (rc + np.roll(rc, -1, axis=0))
    center = np.mean(rc, axis=0, keepdims=True)
    test_pts = np.vstack([rc, mids, center])
    for pt in test_pts:
        if signed_distance_to_polygon_2d(pt, poly) < margin - 1e-9:
            return False

    for i in range(4):
        ra = rc[i]
        rb = rc[(i + 1) % 4]
        for j in range(k):
            pa = poly[j]
            pb = poly[(j + 1) % k]
            if _segments_intersect(ra, rb, pa, pb):
                return False

    for j in range(k):
        pv = poly[j]
        if point_in_polygon_2d(pv, rc):
            return False
        if margin > 0.0:
            d_min = min(
                _point_to_segment_dist(
                    pv[0], pv[1], rc[i, 0], rc[i, 1], rc[(i + 1) % 4, 0], rc[(i + 1) % 4, 1]
                )
                for i in range(4)
            )
            if d_min < margin - 1e-9:
                return False

    return True


def rot2d(yaw_rad: float) -> np.ndarray:
    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    return np.array([[c, -s], [s, c]], dtype=float)


# ---------------------------------------------------------------------------
# 3D planar polygon triangulation (shared by backends & hlrir.viz)
# ---------------------------------------------------------------------------

def polygon_normal_newell(vertices: np.ndarray) -> np.ndarray:
    """Robust unit normal of a 3D planar polygon `(M, 3)` via Newell's method."""
    v = np.asarray(vertices, dtype=float)
    if len(v) < 3:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    v_next = np.roll(v, -1, axis=0)
    n = np.array(
        [
            np.sum((v[:, 1] - v_next[:, 1]) * (v[:, 2] + v_next[:, 2])),
            np.sum((v[:, 2] - v_next[:, 2]) * (v[:, 0] + v_next[:, 0])),
            np.sum((v[:, 0] - v_next[:, 0]) * (v[:, 1] + v_next[:, 1])),
        ],
        dtype=float,
    )
    norm = float(np.linalg.norm(n))
    if norm < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    return n / norm


def plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct right-handed orthonormal basis `(u, v, n)` for a plane normal."""
    n = np.asarray(normal, dtype=float)
    n_len = float(np.linalg.norm(n))
    if n_len < 1e-12:
        n = np.array([0.0, 0.0, 1.0], dtype=float)
    else:
        n = n / n_len
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u /= max(float(np.linalg.norm(u)), 1e-12)
    v = np.cross(n, u)
    v /= max(float(np.linalg.norm(v)), 1e-12)
    return u, v, n


def _point_in_triangle_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    """Check if 2D point `p` lies inside or on boundary of CCW triangle `(a, b, c)`."""
    c1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    c2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0])
    c3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0])
    eps = -1e-10
    return (c1 >= eps) and (c2 >= eps) and (c3 >= eps)


def triangulate_polygon_3d(
    vertices: np.ndarray, normal: np.ndarray | None = None
) -> np.ndarray:
    """Triangulate any simple 3D planar polygon (convex or concave) via ear clipping.

    Returns integer index array of shape `(T, 3)` indexing into `vertices`.
    """
    v = np.asarray(vertices, dtype=float)
    m = len(v)
    if m < 3:
        return np.zeros((0, 3), dtype=np.int32)
    if m == 3:
        return np.array([[0, 1, 2]], dtype=np.int32)

    n = polygon_normal_newell(v) if normal is None else np.asarray(normal, dtype=float)
    if float(np.linalg.norm(n)) < 1e-12:
        n = polygon_normal_newell(v)
    u, w, _ = plane_basis(n)
    origin = v[0]
    rel = v - origin
    pts2d = np.column_stack([rel @ u, rel @ w])

    # Remove consecutive near-duplicate vertices while keeping original indices
    keep = [0]
    for i in range(1, m):
        if np.linalg.norm(pts2d[i] - pts2d[keep[-1]]) > 1e-9:
            keep.append(i)
    if len(keep) > 1 and np.linalg.norm(pts2d[keep[-1]] - pts2d[keep[0]]) < 1e-9:
        keep.pop()
    if len(keep) < 3:
        return np.zeros((0, 3), dtype=np.int32)
    if len(keep) == 3:
        return np.array([[keep[0], keep[1], keep[2]]], dtype=np.int32)

    # Signed area in 2D local frame; ensure CCW order for ear clipping
    px = pts2d[keep, 0]
    py = pts2d[keep, 1]
    area = 0.5 * float(np.sum(px * np.roll(py, -1) - np.roll(px, -1) * py))
    reversed_winding = False
    if area < 0.0:
        keep = keep[::-1]
        reversed_winding = True

    idx = list(keep)
    tris: list[tuple[int, int, int]] = []
    guard = 0
    max_iters = len(idx) * len(idx) + 16

    while len(idx) > 3 and guard < max_iters:
        guard += 1
        ear_found = False
        k_len = len(idx)
        for i in range(k_len):
            i_prev = idx[(i - 1) % k_len]
            i_curr = idx[i]
            i_next = idx[(i + 1) % k_len]
            a, b, c = pts2d[i_prev], pts2d[i_curr], pts2d[i_next]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-11:
                continue  # reflex or collinear vertex
            has_inside = False
            for j in idx:
                if j in (i_prev, i_curr, i_next):
                    continue
                if _point_in_triangle_2d(pts2d[j], a, b, c):
                    has_inside = True
                    break
            if not has_inside:
                tris.append((i_prev, i_curr, i_next))
                idx.pop(i)
                ear_found = True
                break
        if not ear_found:
            tris.append((idx[0], idx[1], idx[2]))
            idx.pop(1)

    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))

    tri_arr = np.array(tris, dtype=np.int32)
    if reversed_winding and len(tri_arr) > 0:
        tri_arr = tri_arr[:, [0, 2, 1]]
    return tri_arr


def polygon_area_3d(vertices: np.ndarray, triangles: np.ndarray | None = None) -> float:
    """Compute exact surface area of a 3D planar polygon."""
    v = np.asarray(vertices, dtype=float)
    if len(v) < 3:
        return 0.0
    tris = triangulate_polygon_3d(v) if triangles is None else triangles
    if len(tris) == 0:
        return 0.0
    a = v[tris[:, 0]]
    b = v[tris[:, 1]]
    c = v[tris[:, 2]]
    return float(0.5 * np.sum(np.linalg.norm(np.cross(b - a, c - a), axis=1)))


# ---------------------------------------------------------------------------
# Oriented 3D box obstacle
# ---------------------------------------------------------------------------

@dataclass
class OrientedBox:
    """Axis-vertical 3D box rotated around Z by `yaw_rad`."""

    name: str
    kind: str
    center: tuple[float, float, float]  # (cx, cy, cz)
    size: tuple[float, float, float]  # (L, W, H)
    yaw_rad: float = 0.0
    material_name: str = ""

    @property
    def z_min(self) -> float:
        return self.center[2] - 0.5 * self.size[2]

    @property
    def z_max(self) -> float:
        return self.center[2] + 0.5 * self.size[2]

    @property
    def z_range(self) -> tuple[float, float]:
        return (self.z_min, self.z_max)

    @property
    def footprint_xy(self) -> np.ndarray:
        """(4, 2) CCW world XY corners of the rotated box."""
        hx, hy = 0.5 * self.size[0], 0.5 * self.size[1]
        local = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]], dtype=float)
        R = rot2d(self.yaw_rad)
        return local @ R.T + np.array(self.center[:2], dtype=float)

    @property
    def vertices_3d(self) -> np.ndarray:
        """(8, 3) world vertices: 0..3 bottom ring CCW, 4..7 top ring CCW."""
        fp = self.footprint_xy
        z0, z1 = self.z_min, self.z_max
        bot = np.column_stack([fp, np.full(4, z0)])
        top = np.column_stack([fp, np.full(4, z1)])
        return np.vstack([bot, top])

    def world_to_local(self, pt_3d: tuple[float, float, float] | np.ndarray) -> np.ndarray:
        p = np.asarray(pt_3d, dtype=float) - np.asarray(self.center, dtype=float)
        R_inv = rot2d(-self.yaw_rad)
        xy_loc = R_inv @ p[:2]
        return np.array([xy_loc[0], xy_loc[1], p[2]], dtype=float)

    def contains_point(
        self, pt_3d: tuple[float, float, float] | np.ndarray, pad: float = 0.0
    ) -> bool:
        loc = self.world_to_local(pt_3d)
        hx = 0.5 * self.size[0] + pad
        hy = 0.5 * self.size[1] + pad
        hz = 0.5 * self.size[2] + pad
        return abs(loc[0]) <= hx and abs(loc[1]) <= hy and abs(loc[2]) <= hz

    def distance_to_point_3d(
        self, pt_3d: tuple[float, float, float] | np.ndarray
    ) -> float:
        """Exact Euclidean distance from `pt_3d` to box surface (0.0 if inside)."""
        loc = np.abs(self.world_to_local(pt_3d))
        half = 0.5 * np.asarray(self.size, dtype=float)
        d = np.maximum(loc - half, 0.0)
        return float(np.linalg.norm(d))

    def overlaps_2d(self, other: OrientedBox, pad: float = 0.0) -> bool:
        """Exact 2D Separating Axis Theorem (SAT) overlap test with clearance `pad`."""
        c1 = self.footprint_xy
        c2 = other.footprint_xy
        axes = []
        for yaw in (self.yaw_rad, other.yaw_rad):
            c, s = float(np.cos(yaw)), float(np.sin(yaw))
            axes.append(np.array([c, s]))
            axes.append(np.array([-s, c]))
        for ax in axes:
            p1 = c1 @ ax
            p2 = c2 @ ax
            if p1.max() + pad < p2.min() or p2.max() + pad < p1.min():
                return False
        return True

    def overlaps_3d(
        self, other: OrientedBox, pad_xy: float = 0.0, pad_z: float = 0.0
    ) -> bool:
        if self.z_max + pad_z <= other.z_min or other.z_max + pad_z <= self.z_min:
            return False
        return self.overlaps_2d(other, pad=pad_xy)

    def build_walls(
        self,
        material: pra.Material,
        inward: bool = True,
        skip_bottom: bool = False,
        name_prefix: str | None = None,
    ) -> list[pra.Wall]:
        """Build 6 quad `pra.Wall` faces (already resampled material expected).

        When `inward=True` (default, required by libroom), face normals point INTO
        the box (away from the room air volume).
        """
        verts = self.vertices_3d
        faces = [
            [0, 3, 2, 1],  # bottom (-Z)
            [4, 5, 6, 7],  # top (+Z)
            [0, 1, 5, 4],  # -Y side
            [2, 3, 7, 6],  # +Y side
            [3, 0, 4, 7],  # -X side
            [1, 2, 6, 5],  # +X side
        ]
        face_names = ["bottom", "top", "side_ny", "side_py", "side_nx", "side_px"]
        if inward:
            faces = [list(reversed(f)) for f in faces]

        prefix = name_prefix or self.name
        start = 1 if skip_bottom else 0
        walls: list[pra.Wall] = []
        for idx in range(start, 6):
            f = faces[idx]
            walls.append(
                pra.wall_factory(
                    verts[f].T,
                    material.absorption_coeffs,
                    material.scattering_coeffs,
                    name=f"{prefix}_{face_names[idx]}",
                )
            )
        return walls

    def to_spec(
        self,
        material: pra.Material,
        wall_indices: list[int],
        material_name: str | None = None,
    ) -> ObstacleSpec:
        return ObstacleSpec(
            name=self.name,
            kind=self.kind,
            center=self.center,
            size=self.size,
            yaw_rad=self.yaw_rad,
            material_name=material_name or self.material_name,
            mean_absorption=material_mean_absorption(material),
            mean_scattering=material_mean_scattering(material),
            wall_indices=list(wall_indices),
            footprint_xy=self.footprint_xy.copy(),
            z_range=self.z_range,
        )


def make_oriented_box_walls(
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    yaw_rad: float,
    material: pra.Material,
    *,
    name: str = "box",
    inward: bool = True,
    skip_bottom: bool = False,
) -> list[pra.Wall]:
    """Convenience functional wrapper around `OrientedBox.build_walls`."""
    box = OrientedBox(name=name, kind="obstacle", center=center, size=size, yaw_rad=yaw_rad)
    return box.build_walls(material, inward=inward, skip_bottom=skip_bottom, name_prefix=name)


# ---------------------------------------------------------------------------
# Room construction, dynamic ray-tracing config & engine rebuild
# ---------------------------------------------------------------------------

def configure_room_ray_tracing(
    room: pra.Room,
    *,
    is_semi_outdoor: bool = False,
    is_robot: bool = False,
    min_room_span: float | None = None,
    min_chassis_dim: float | None = None,
    min_mic_ego_dist: float | None = None,
    has_directional_mics: bool = False,
    hist_bin_size_override: float | None = None,
    n_rays_override: int | None = None,
    receiver_radius_override: float | None = None,
    energy_thres: float = 1e-6,
    time_thres_override: float | None = None,
) -> None:
    """Configure physically sound, dynamic ray-tracing parameters (H1, H2, L1 fixes).

    - Caps `max_order <= 2` when `len(room.walls) > 10` to avoid O(N^3) polygonal ISM blowup.
    - Sets dynamic `time_thres` off the slowest octave band (when available) indoors so
      low-frequency tails never cliff-truncate, and `2.5 s` semi-outdoors.
    - Caps `receiver_radius <= 0.20 m` AND `<= 0.70 * min_mic_ego_dist` (floor `0.045 m`)
      for robot arrays to prevent both sphere-through-chassis leakage and near-field
      source-swallowing spikes.
    - Scales `hist_bin_size` (`8 ms` for `V > 1,200 m³` or semi-outdoor) and `n_rays`
      (up to `25k–30k` for large/semi-outdoor robot rooms) to prevent tail starvation.
    """
    if len(room.walls) > 10 and room.max_order > 2:
        room.max_order = 2

    try:
        vol = max(10.0, float(room.get_volume()))
    except Exception:
        vol = 200.0

    rt60_est = 1.0
    if not is_semi_outdoor:
        for formula in ("eyring", "sabine"):
            try:
                v = room.rt60_theory(formula=formula)
                if np.ndim(v) > 0:
                    arr = np.asarray(v, dtype=float)
                    finite = arr[np.isfinite(arr) & (arr > 0.0)]
                    v_scalar = float(np.max(finite)) if finite.size > 0 else np.nan
                else:
                    v_scalar = float(v)
                if np.isfinite(v_scalar) and v_scalar > 0.0:
                    rt60_est = v_scalar
                    break
            except Exception:
                continue

    if time_thres_override is not None:
        time_thres = float(time_thres_override)
    elif is_semi_outdoor:
        time_thres = 2.5
    else:
        # Dynamic time_thres prevents cliff truncation on long-RT halls while keeping short rooms fast
        time_thres = float(np.clip(1.6 * rt60_est, 3.0, 16.0))

    if receiver_radius_override is not None:
        r_recv = float(receiver_radius_override)
    elif is_robot:
        # H2 + near-field guard: cap <= 0.20 m, <= 0.25*min_span, <= 0.42*min_chassis, <= 0.70*d_ego
        r_cap = 0.20
        if min_room_span is not None:
            r_cap = min(r_cap, 0.25 * float(min_room_span))
        if min_chassis_dim is not None:
            r_cap = min(r_cap, max(0.05, 0.42 * float(min_chassis_dim)))
        if min_mic_ego_dist is not None and np.isfinite(min_mic_ego_dist) and min_mic_ego_dist > 0.0:
            r_cap = min(r_cap, 0.70 * float(min_mic_ego_dist))
        r_recv = float(np.clip(r_cap, 0.045, 0.20))
    else:
        r_cap = 0.45 if vol > 1500.0 else (0.35 if vol > 250.0 else 0.25)
        if min_room_span is not None:
            r_cap = min(r_cap, 0.25 * float(min_room_span))
        r_recv = float(np.clip(r_cap, 0.15, 0.45))

    if hist_bin_size_override is not None:
        hist_bin_size = float(hist_bin_size_override)
    elif vol > 1200.0 or is_semi_outdoor:
        hist_bin_size = 0.008
    else:
        hist_bin_size = 0.004

    if n_rays_override is not None:
        n_rays = int(n_rays_override)
    else:
        # Volume-aware Vorlaender sizing using actual hist_bin_size
        k_hits = 4.0 if is_robot else 3.5
        raw_rays = k_hits * vol / (np.pi * (r_recv ** 2) * float(room.c) * hist_bin_size)
        lo_rays = 4000 if is_robot else 3000
        if is_semi_outdoor:
            hi_rays = 30000 if is_robot else 20000
        elif vol > 1500.0:
            hi_rays = 25000 if is_robot else 15000
        else:
            hi_rays = 10000 if is_robot else 8500
        n_rays = int(np.clip(round(raw_rays), lo_rays, hi_rays))

    rt_kwargs: dict = {
        "n_rays": n_rays,
        "receiver_radius": r_recv,
        "energy_thres": float(energy_thres),
        "time_thres": time_thres,
        "hist_bin_size": hist_bin_size,
    }
    if has_directional_mics:
        rt_kwargs["receiver_n_directions"] = 64
    room.set_ray_tracing(**rt_kwargs)


def rebuild_room_engine(room: pra.Room) -> None:
    """Rebuild `room.room_engine` from `room.walls` with non-convex wall detection.

    Preserves any already-attached `room.mic_array` microphones and resets
    simulation-done flags so `room.compute_rir()` cleanly re-runs after wall
    or object edits.
    """
    obstructing = find_non_convex_walls(room.walls)
    room.room_engine = libroom.Room(
        room.walls,
        obstructing,
        [],
        room.c,
        room.max_order,
        room.rt_args["energy_thres"],
        room.rt_args["time_thres"],
        room.rt_args["receiver_radius"],
        room.rt_args["hist_bin_size"],
        room.simulator_state["ism_needed"] and room.simulator_state["rt_needed"],
    )
    room._wall_mapping()
    if getattr(room, "mic_array", None) is not None:
        for m in range(len(room.mic_array)):
            room.room_engine.add_mic(room.mic_array.R[:, None, m])
    room.simulator_state["ism_done"] = False
    room.simulator_state["rt_done"] = False
    room.simulator_state["rir_done"] = False


def build_extruded_room(
    footprint_xy: np.ndarray,
    height: float,
    wall_materials: list[tuple[str, str, pra.Material]],  # [(role, mat_name, mat), ...] len K
    floor_spec: tuple[str, pra.Material],                 # (mat_name, mat)
    ceiling_spec: tuple[str, pra.Material],               # (mat_name, mat)
    *,
    fs: int = 32000,
    max_order: int = 2,
    ray_tracing: bool = True,
    rt_params: dict | None = None,
    is_semi_outdoor: bool = False,
    air_absorption: bool = True,
    wall_names: list[str] | None = None,
) -> tuple[pra.Room, list[WallTag]]:
    """Build a 3D polygonal room via `Room.from_corners` + `extrude` + WallTags.

    Applies H3 safe post-resample clipping [0.01, 0.98] on all non-open walls
    and avoids pyroomacoustics' >100k automatic ray warning (L1).
    """
    poly = ensure_ccw(footprint_xy)
    k = len(poly)
    if len(wall_materials) != k:
        raise ValueError(f"Expected {k} wall materials for polygon, got {len(wall_materials)}")

    octave_bands = make_octave_bands(fs)

    # Pre-resample & post-clip every surface cleanly (H3 fix)
    prepared_walls: list[tuple[str, str, pra.Material, bool]] = []
    for role, mat_name, mat in wall_materials:
        is_open = mat_name == "anechoic_sky_open"
        safe_resample_material(mat, octave_bands, is_open=is_open)
        prepared_walls.append((role, mat_name, mat, is_open))

    floor_name, floor_mat = floor_spec
    floor_open = floor_name == "anechoic_sky_open"
    safe_resample_material(floor_mat, octave_bands, is_open=floor_open)

    ceil_name, ceil_mat = ceiling_spec
    ceil_open = ceil_name == "anechoic_sky_open"
    safe_resample_material(ceil_mat, octave_bands, is_open=ceil_open)

    r2d = pra.Room.from_corners(
        poly.T,
        fs=fs,
        materials=[m for _, _, m, _ in prepared_walls],
        max_order=max_order,
        ray_tracing=False,
        air_absorption=air_absorption,
    )
    r2d.extrude(
        float(height),
        materials={"floor": floor_mat, "ceiling": ceil_mat},
    )

    if wall_names is not None and len(wall_names) == k:
        for i, wn in enumerate(wall_names):
            r2d.walls[i].name = wn
        r2d._wall_mapping()

    if ray_tracing:
        if rt_params:
            r2d.set_ray_tracing(**dict(rt_params))
        else:
            spans = poly.max(axis=0) - poly.min(axis=0)
            configure_room_ray_tracing(
                r2d,
                is_semi_outdoor=is_semi_outdoor,
                is_robot=False,
                min_room_span=float(min(spans[0], spans[1], height)),
            )

    wall_tags: list[WallTag] = []
    for i, (role, mat_name, mat, is_open) in enumerate(prepared_walls):
        mean_abs = material_mean_absorption(mat)
        mean_scat = material_mean_scattering(mat)
        wall_tags.append(
            WallTag(
                wall_index=i,
                wall_name=str(r2d.walls[i].name),
                role=role,
                material_name=str(mat_name),
                mean_absorption=mean_abs,
                mean_scattering=mean_scat,
                obstacle_name=None,
                is_open=is_open or role in ("open_sky", "open_portal") or mean_abs >= 0.99,
            )
        )

    for offset, role_name, m_name, mat, is_open in (
        (k, "floor", floor_name, floor_mat, floor_open),
        (k + 1, "ceiling", ceil_name, ceil_mat, ceil_open),
    ):
        mean_abs = material_mean_absorption(mat)
        mean_scat = material_mean_scattering(mat)
        open_flag = is_open or mean_abs >= 0.99
        wall_tags.append(
            WallTag(
                wall_index=offset,
                wall_name=str(r2d.walls[offset].name),
                role="open_sky" if (role_name == "ceiling" and open_flag) else role_name,
                material_name=str(m_name),
                mean_absorption=mean_abs,
                mean_scattering=mean_scat,
                obstacle_name=None,
                is_open=open_flag,
            )
        )

    return r2d, wall_tags


def append_obstacle_to_room(
    room: pra.Room,
    box: OrientedBox,
    material: pra.Material,
    wall_tags: list[WallTag],
    obstacles: list[ObstacleSpec],
    *,
    role: str = "obstacle",
    material_name: str | None = None,
    inward: bool = True,
    skip_bottom: bool = False,
    object_id: str | None = None,
) -> ObstacleSpec:
    """Safely resample material, append `box` walls to `room.walls`, and record metadata."""
    if room.is_multi_band:
        safe_resample_material(material, room.octave_bands, is_open=False)

    start_idx = len(room.walls)
    new_walls = box.build_walls(
        material,
        inward=inward,
        skip_bottom=skip_bottom,
        name_prefix=box.name,
    )
    room.walls.extend(new_walls)
    wall_indices = list(range(start_idx, len(room.walls)))

    m_name = str(material_name or box.material_name or "unknown")
    mean_abs = material_mean_absorption(material)
    mean_scat = material_mean_scattering(material)
    for wi in wall_indices:
        wall_tags.append(
            WallTag(
                wall_index=wi,
                wall_name=str(room.walls[wi].name),
                role=role,
                material_name=m_name,
                mean_absorption=mean_abs,
                mean_scattering=mean_scat,
                obstacle_name=box.name,
                is_open=False,
            )
        )

    spec = box.to_spec(material, wall_indices, material_name=m_name)
    spec.object_id = object_id
    obstacles.append(spec)
    return spec


@dataclass
class OrientedPrism:
    """Regular n-sided vertical prism for cylindrical robots, columns, and tree trunks.

    Follows the same `libroom` inward-normal (= air-outward) convention as `OrientedBox`.
    """

    name: str
    kind: str
    center: tuple[float, float, float]
    radius: float
    height: float
    n_sides: int = 8
    yaw_rad: float = 0.0
    material_name: str = ""

    @property
    def z_min(self) -> float:
        return float(self.center[2] - 0.5 * self.height)

    @property
    def z_max(self) -> float:
        return float(self.center[2] + 0.5 * self.height)

    @property
    def footprint_xy(self) -> np.ndarray:
        """`(n_sides, 2)` CCW world XY polygon vertices."""
        angles = np.linspace(0.0, 2.0 * np.pi, self.n_sides, endpoint=False) + self.yaw_rad
        cx, cy = float(self.center[0]), float(self.center[1])
        return np.column_stack([cx + self.radius * np.cos(angles), cy + self.radius * np.sin(angles)])

    @property
    def bounding_box(self) -> OrientedBox:
        """Axis-aligned circumscribing `OrientedBox` for fast collision/occupancy checks."""
        d = 2.0 * float(self.radius)
        return OrientedBox(
            name=self.name,
            kind=self.kind,
            center=self.center,
            size=(d, d, float(self.height)),
            yaw_rad=self.yaw_rad,
            material_name=self.material_name,
        )

    def build_walls(
        self,
        material: pra.Material,
        inward: bool = True,
        skip_bottom: bool = False,
        name_prefix: str | None = None,
    ) -> list[pra.Wall]:
        """Build `n_sides + 2` closed quad/n-gon `pra.Wall` faces."""
        prefix = name_prefix or self.name
        fp = self.footprint_xy
        z0, z1 = self.z_min, self.z_max
        bot = np.column_stack([fp, np.full(self.n_sides, z0)])
        top = np.column_stack([fp, np.full(self.n_sides, z1)])

        walls: list[pra.Wall] = []
        abs_c = material.energy_absorption["coeffs"]
        scat_c = material.scattering["coeffs"]

        def _add_face(pts: np.ndarray, tag: str) -> None:
            w = pra.wall_factory(pts.T, abs_c, scat_c, name=f"{prefix}_{tag}")
            walls.append(w)

        # Bottom face: CCW from above has +Z normal (inward into prism)
        if not skip_bottom:
            _add_face(bot if inward else bot[::-1], "bottom")
        # Top face: CW from above has -Z normal (inward into prism)
        _add_face(top[::-1] if inward else top, "top")
        # Side faces
        for i in range(self.n_sides):
            j = (i + 1) % self.n_sides
            quad = np.array([bot[i], bot[j], top[j], top[i]], dtype=float)
            # For CCW footprint, [bot[i], bot[j], top[j], top[i]] points outward; reverse for inward
            _add_face(quad[::-1] if inward else quad, f"side_{i}")
        return walls

    def to_spec(
        self,
        material: pra.Material,
        wall_indices: list[int],
        material_name: str | None = None,
    ) -> ObstacleSpec:
        d = 2.0 * float(self.radius)
        # Store 4-corner bounding box footprint in ObstacleSpec.footprint_xy for compatibility
        # with SAT/AABB callers while the exact n-gon walls live in `room.walls[wall_indices]`.
        return ObstacleSpec(
            name=self.name,
            kind=self.kind,
            center=(float(self.center[0]), float(self.center[1]), float(self.center[2])),
            size=(d, d, float(self.height)),
            yaw_rad=float(self.yaw_rad),
            material_name=str(material_name or self.material_name),
            mean_absorption=material_mean_absorption(material),
            mean_scattering=material_mean_scattering(material),
            wall_indices=list(wall_indices),
            footprint_xy=self.bounding_box.footprint_xy,
            z_range=(self.z_min, self.z_max),
        )


def append_prism_to_room(
    room: pra.Room,
    prism: OrientedPrism,
    material: pra.Material,
    wall_tags: list[WallTag],
    obstacles: list[ObstacleSpec],
    *,
    role: str = "obstacle",
    material_name: str | None = None,
    inward: bool = True,
    skip_bottom: bool = False,
    object_id: str | None = None,
) -> ObstacleSpec:
    """Safely resample material, append `prism` walls to `room.walls`, and record metadata."""
    if room.is_multi_band:
        safe_resample_material(material, room.octave_bands, is_open=False)

    start_idx = len(room.walls)
    new_walls = prism.build_walls(
        material,
        inward=inward,
        skip_bottom=skip_bottom,
        name_prefix=prism.name,
    )
    room.walls.extend(new_walls)
    wall_indices = list(range(start_idx, len(room.walls)))

    m_name = str(material_name or prism.material_name or "unknown")
    mean_abs = material_mean_absorption(material)
    mean_scat = material_mean_scattering(material)
    for wi in wall_indices:
        wall_tags.append(
            WallTag(
                wall_index=wi,
                wall_name=str(room.walls[wi].name),
                role=role,
                material_name=m_name,
                mean_absorption=mean_abs,
                mean_scattering=mean_scat,
                obstacle_name=prism.name,
                is_open=False,
            )
        )

    spec = prism.to_spec(material, wall_indices, material_name=m_name)
    spec.object_id = object_id
    obstacles.append(spec)
    return spec


def append_mesh_to_room(
    room: pra.Room,
    name: str,
    triangles: np.ndarray,
    material: pra.Material,
    wall_tags: list[WallTag],
    obstacles: list[ObstacleSpec],
    *,
    kind: str = "robot_chassis",
    role: str = "robot_chassis",
    material_name: str = "robot_chassis_metal",
    yaw_rad: float = 0.0,
    center_override: tuple[float, float, float] | None = None,
    size_override: tuple[float, float, float] | None = None,
    object_id: str | None = None,
) -> ObstacleSpec:
    """Append a closed inward-normal `(T, 3, 3)` triangle mesh directly to `room.walls`.

    Resamples `material` safely, tags every triangle wall with `obstacle_name=name`,
    and records an `ObstacleSpec` with the yaw-aligned bounding box and exact enclosed
    volume (`volume_m3`).
    """
    tris = np.asarray(triangles, dtype=np.float64)
    if tris.ndim != 3 or tris.shape[1:] != (3, 3) or len(tris) == 0:
        raise ValueError(f"Expected non-empty (T, 3, 3) triangles for {name!r}, got {tris.shape}")

    if room.is_multi_band:
        safe_resample_material(material, room.octave_bands, is_open=False)

    abs_c = material.energy_absorption["coeffs"]
    scat_c = material.scattering["coeffs"]
    start_idx = len(room.walls)
    for t_i, tri in enumerate(tris):
        room.walls.append(
            pra.wall_factory(tri.T, abs_c, scat_c, name=f"{name}_tri_{t_i}")
        )
    wall_indices = list(range(start_idx, len(room.walls)))

    mean_abs = material_mean_absorption(material)
    mean_scat = material_mean_scattering(material)
    for wi in wall_indices:
        wall_tags.append(
            WallTag(
                wall_index=wi,
                wall_name=str(room.walls[wi].name),
                role=role,
                material_name=str(material_name),
                mean_absorption=mean_abs,
                mean_scattering=mean_scat,
                obstacle_name=name,
                is_open=False,
            )
        )

    verts = tris.reshape(-1, 3)
    if center_override is not None and size_override is not None:
        ctr = tuple(float(v) for v in center_override)
        sz = tuple(float(v) for v in size_override)
    else:
        # Compute tight yaw-aligned OBB in the obstacle's yaw frame
        R_inv = rot2d(-yaw_rad)
        xy_rot = verts[:, :2] @ R_inv.T
        lo_xy, hi_xy = np.min(xy_rot, axis=0), np.max(xy_rot, axis=0)
        z_lo, z_hi = float(np.min(verts[:, 2])), float(np.max(verts[:, 2]))
        ctr_xy_rot = 0.5 * (lo_xy + hi_xy)
        ctr_xy_w = ctr_xy_rot @ rot2d(yaw_rad).T
        ctr = (float(ctr_xy_w[0]), float(ctr_xy_w[1]), 0.5 * (z_lo + z_hi))
        sz = (
            max(1e-4, float(hi_xy[0] - lo_xy[0])),
            max(1e-4, float(hi_xy[1] - lo_xy[1])),
            max(1e-4, float(z_hi - z_lo)),
        )

    obb = OrientedBox(
        name=name,
        kind=kind,
        center=ctr,
        size=sz,
        yaw_rad=float(yaw_rad),
        material_name=str(material_name),
    )
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    vol_m3 = abs(float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))))) / 6.0

    spec = ObstacleSpec(
        name=name,
        kind=kind,
        center=ctr,
        size=sz,
        yaw_rad=float(yaw_rad),
        material_name=str(material_name),
        mean_absorption=mean_abs,
        mean_scattering=mean_scat,
        wall_indices=wall_indices,
        footprint_xy=obb.footprint_xy.copy(),
        z_range=(float(np.min(verts[:, 2])), float(np.max(verts[:, 2]))),
        object_id=object_id,
        volume_m3=vol_m3,
    )
    obstacles.append(spec)
    return spec


# ---------------------------------------------------------------------------
# Obstacle- & polygon-aware free-space placement
# ---------------------------------------------------------------------------

def _spec_to_box(obs: ObstacleSpec | OrientedBox) -> OrientedBox:
    if isinstance(obs, OrientedBox):
        return obs
    return OrientedBox(
        name=obs.name,
        kind=obs.kind,
        center=obs.center,
        size=obs.size,
        yaw_rad=obs.yaw_rad,
        material_name=obs.material_name,
    )


def is_point_free(
    pt_3d: tuple[float, float, float] | np.ndarray,
    footprint_xy: np.ndarray,
    height: float,
    obstacles: list[ObstacleSpec | OrientedBox],
    *,
    wall_margin: float = 0.25,
    obstacle_margin: float = 0.12,
    z_margin: float = 0.05,
) -> bool:
    """True if `pt_3d` is strictly inside the room polygon and outside all obstacles."""
    x, y, z = float(pt_3d[0]), float(pt_3d[1]), float(pt_3d[2])
    if z < z_margin or z > height - z_margin:
        return False
    if signed_distance_to_polygon_2d((x, y), footprint_xy) < wall_margin:
        return False
    for obs in obstacles:
        box = _spec_to_box(obs)
        if box.distance_to_point_3d((x, y, z)) < obstacle_margin:
            return False
    return True


def sample_free_point(
    rng: np.random.Generator,
    footprint_xy: np.ndarray,
    height: float,
    z_range: tuple[float, float],
    obstacles: list[ObstacleSpec | OrientedBox],
    *,
    wall_margin: float = 0.4,
    obstacle_margin: float = 0.15,
    min_dist_to: list[tuple[float, float, float] | np.ndarray] | None = None,
    min_dist: float = 0.0,
    max_tries: int = 400,
) -> list[float]:
    """Sample a guaranteed collision-free 3D point inside `footprint_xy`."""
    poly = ensure_ccw(footprint_xy)
    xmin, ymin = poly.min(axis=0)
    xmax, ymax = poly.max(axis=0)
    zlo = max(0.05, min(float(z_range[0]), height - 0.1))
    zhi = max(zlo + 1e-3, min(float(z_range[1]), height - 0.05))
    boxes = [_spec_to_box(o) for o in obstacles]
    ref_pts = [np.asarray(p, dtype=float) for p in (min_dist_to or [])]

    def _valid(pt: list[float], wm: float, om: float, md: float) -> bool:
        if signed_distance_to_polygon_2d((pt[0], pt[1]), poly) < wm:
            return False
        for b in boxes:
            if b.distance_to_point_3d(pt) < om:
                return False
        if md > 0.0 and ref_pts:
            p_arr = np.asarray(pt, dtype=float)
            for rp in ref_pts:
                if float(np.linalg.norm(p_arr - rp)) < md:
                    return False
        return True

    for _ in range(max_tries):
        pt = [
            float(rng.uniform(xmin + min(wall_margin, 0.25 * (xmax - xmin)), xmax - min(wall_margin, 0.25 * (xmax - xmin)))),
            float(rng.uniform(ymin + min(wall_margin, 0.25 * (ymax - ymin)), ymax - min(wall_margin, 0.25 * (ymax - ymin)))),
            float(rng.uniform(zlo, zhi)),
        ]
        if _valid(pt, wall_margin, obstacle_margin, min_dist):
            return pt

    for scale in (0.6, 0.35):
        wm = max(0.08, wall_margin * scale)
        om = max(0.05, obstacle_margin * scale)
        md = max(0.35, min_dist * scale) if min_dist > 0.0 else 0.0
        for _ in range(max_tries // 2):
            pt = [
                float(rng.uniform(xmin + wm, xmax - wm)),
                float(rng.uniform(ymin + wm, ymax - wm)),
                float(rng.uniform(zlo, zhi)),
            ]
            if _valid(pt, wm, om, md):
                return pt

    xs = np.linspace(xmin + 0.1, xmax - 0.1, 25)
    ys = np.linspace(ymin + 0.1, ymax - 0.1, 25)
    zs = np.linspace(zlo, zhi, 5)
    best_pt: list[float] | None = None
    best_score = -1.0
    for x in xs:
        for y in ys:
            sd = signed_distance_to_polygon_2d((x, y), poly)
            if sd < 0.06:
                continue
            for z in zs:
                pt = [float(x), float(y), float(z)]
                d_obs = min((b.distance_to_point_3d(pt) for b in boxes), default=10.0)
                if d_obs < 0.04:
                    continue
                d_ref = (
                    min(float(np.linalg.norm(np.asarray(pt) - rp)) for rp in ref_pts)
                    if ref_pts
                    else 10.0
                )
                score = min(sd, d_obs, d_ref)
                if score > best_score:
                    best_score = score
                    best_pt = pt
    if best_pt is not None:
        return best_pt
    raise RuntimeError("Could not find any collision-free point inside room geometry.")


def sample_free_box_pose(
    rng: np.random.Generator,
    footprint_xy: np.ndarray,
    height: float,
    box_lwh: tuple[float, float, float],
    z_bottom: float,
    obstacles: list[ObstacleSpec | OrientedBox],
    *,
    wall_margin: float = 0.20,
    obstacle_margin: float = 0.18,
    yaw_rad: float | None = None,
    max_tries: int = 400,
) -> tuple[tuple[float, float], float]:
    """Sample a guaranteed collision-free `((cx, cy), yaw_rad)` for a rotated 3D box."""
    poly = ensure_ccw(footprint_xy)
    xmin, ymin = poly.min(axis=0)
    xmax, ymax = poly.max(axis=0)
    L, W, H = box_lwh
    cz = z_bottom + 0.5 * H
    boxes = [_spec_to_box(o) for o in obstacles]

    def _fits(cx: float, cy: float, yaw: float, wm: float, om: float) -> bool:
        cand = OrientedBox(
            name="_cand", kind="cand", center=(cx, cy, cz), size=box_lwh, yaw_rad=yaw
        )
        if not rect_inside_polygon_2d(cand.footprint_xy, poly, margin=wm):
            return False
        for b in boxes:
            if cand.overlaps_3d(b, pad_xy=om, pad_z=0.02):
                return False
        return True

    for scale in (1.0, 0.55, 0.25):
        wm = max(0.06, wall_margin * scale)
        om = max(0.05, obstacle_margin * scale)
        pad_x = min(wm + 0.5 * min(L, W), 0.45 * (xmax - xmin))
        pad_y = min(wm + 0.5 * min(L, W), 0.45 * (ymax - ymin))
        for _ in range(max_tries):
            cx = float(rng.uniform(xmin + pad_x, xmax - pad_x))
            cy = float(rng.uniform(ymin + pad_y, ymax - pad_y))
            y_ang = float(yaw_rad) if yaw_rad is not None else float(rng.uniform(0.0, 2.0 * np.pi))
            if _fits(cx, cy, y_ang, wm, om):
                return (cx, cy), y_ang

    xs = np.linspace(xmin + 0.2, xmax - 0.2, 25)
    ys = np.linspace(ymin + 0.2, ymax - 0.2, 25)
    yaws = [float(yaw_rad)] if yaw_rad is not None else [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    for x in xs:
        for y in ys:
            for y_ang in yaws:
                if _fits(float(x), float(y), y_ang, 0.05, 0.05):
                    return (float(x), float(y)), y_ang

    raise RuntimeError(
        f"Could not place box {box_lwh} collision-free inside room polygon."
    )
