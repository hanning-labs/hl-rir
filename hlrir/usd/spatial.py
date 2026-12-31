"""Warp BVH walkable-floor extractor (single-level first, multi-floor ready) & Acoustic QA gate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from pyroomacoustics.room import fibonacci_spherical_sampling
from scipy.ndimage import distance_transform_edt, label as cc_label

from hlrir.sim.geometry import (
    FLAG_ANECHOIC_PORTAL,
    FLAG_OBSTACLE,
    FLAG_OPEN_SKY,
    MaterialTable,
    RoomMeshPacket,
)
from hlrir.sim.tracer import _ensure_warp_init
from hlrir.usd.schema import AcousticQAReport, CompiledObject, FloorLevel
from hlrir.viz.geometry import point_in_polygon_2d


@dataclass(frozen=True)
class WalkableConfig:
    """Parameters for 2.5D walkable floor & robot headroom extraction."""

    cell_size_m: float = 0.05
    robot_radius_m: float = 0.36
    robot_height_m: float = 1.40
    floor_probe_offset_m: float = 0.12
    floor_probe_depth_m: float = 0.28
    max_ceiling_height_m: float = 20.0
    require_ceiling_overhead: bool = True


_SPATIAL_KERNELS_BUILT: bool = False
_WALKABLE_KERNEL: Any = None
_QA_PROBE_KERNEL: Any = None


def _get_spatial_kernels():
    global _SPATIAL_KERNELS_BUILT, _WALKABLE_KERNEL, _QA_PROBE_KERNEL
    if _SPATIAL_KERNELS_BUILT:
        return _WALKABLE_KERNEL, _QA_PROBE_KERNEL

    wp = _ensure_warp_init()

    @wp.kernel
    def probe_walkable_grid_kernel(
        mesh_id: wp.uint64,
        tri_flags: wp.array(dtype=wp.uint32),
        origin_x: float,
        origin_y: float,
        cell_size: float,
        n_cols: int,
        n_rows: int,
        floor_z: float,
        probe_up_z: float,
        down_dist: float,
        robot_height: float,
        max_ceil_h: float,
        out_free: wp.array(dtype=wp.int32),
        out_ceil_h: wp.array(dtype=wp.float32),
    ):
        tid = wp.tid()
        if tid >= n_rows * n_cols:
            return
        row = tid // n_cols
        col = tid - row * n_cols
        x = origin_x + (float(col) + 0.5) * cell_size
        y = origin_y + (float(row) + 0.5) * cell_size

        # 1. Downward probe verifies structural floor support (not inside an obstacle box)
        q_dn = wp.mesh_query_ray(
            mesh_id, wp.vec3(x, y, floor_z + probe_up_z), wp.vec3(0.0, 0.0, -1.0), down_dist
        )
        if not q_dn.result or (tri_flags[q_dn.face] & wp.uint32(FLAG_OBSTACLE)) != wp.uint32(0):
            out_free[tid] = 0
            out_ceil_h[tid] = 0.0
            return

        hit_floor_z = (floor_z + probe_up_z) - q_dn.t
        # 2. Upward probe verifies full robot vertical headroom + ceiling enclosure (not hollow fridge/cabinet)
        q_up = wp.mesh_query_ray(
            mesh_id, wp.vec3(x, y, hit_floor_z + 0.06), wp.vec3(0.0, 0.0, 1.0), max_ceil_h
        )
        if not q_up.result:
            out_free[tid] = -1  # floor present, but open sky / exterior
            out_ceil_h[tid] = 0.0
            return

        ceil_h = 0.06 + q_up.t
        out_ceil_h[tid] = ceil_h
        up_is_obs = (tri_flags[q_up.face] & wp.uint32(FLAG_OBSTACLE)) != wp.uint32(0)
        if up_is_obs and ceil_h < 2.25:
            out_free[tid] = 0
            return
        out_free[tid] = 1 if ceil_h >= robot_height else 0

    @wp.kernel
    def qa_escape_probe_kernel(
        mesh_id: wp.uint64,
        tri_mat_ids: wp.array(dtype=wp.int32),
        mat_flags: wp.array(dtype=wp.uint32),
        origins: wp.array(dtype=wp.vec3),
        dirs: wp.array(dtype=wp.vec3),
        n_dirs: int,
        n_total: int,
        out_status: wp.array(dtype=wp.int32),  # 0=enclosed hit, 1=intentional open portal, 2=unintended miss
    ):
        tid = wp.tid()
        if tid >= n_total:
            return
        p_idx = tid // n_dirs
        d_idx = tid - p_idx * n_dirs
        q = wp.mesh_query_ray(mesh_id, origins[p_idx], dirs[d_idx], 100.0)
        if not q.result:
            out_status[tid] = 2
            return
        mf = mat_flags[tri_mat_ids[q.face]]
        if (mf & wp.uint32(FLAG_OPEN_SKY | FLAG_ANECHOIC_PORTAL)) != wp.uint32(0):
            out_status[tid] = 1
        else:
            out_status[tid] = 0

    _WALKABLE_KERNEL = probe_walkable_grid_kernel
    _QA_PROBE_KERNEL = qa_escape_probe_kernel
    _SPATIAL_KERNELS_BUILT = True
    return _WALKABLE_KERNEL, _QA_PROBE_KERNEL


def _estimate_primary_floor_z(
    room_mesh: RoomMeshPacket, objects: Sequence[CompiledObject]
) -> float:
    """Estimate primary building floor elevation `floor_z` from floor-labeled or low horizontal slabs."""
    v = room_mesh.vertices.astype(np.float64)
    f = room_mesh.indices
    if len(f) == 0:
        return 0.0
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    nz = np.abs(cross[:, 2]) / np.maximum(2.0 * areas, 1e-12)
    z_mid = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0

    floor_obj_ids = {o.obj_id for o in objects if o.label == "floor"}
    mask = (areas > 1e-4) & (nz > 0.85)
    if floor_obj_ids and room_mesh.tri_obj_ids is not None:
        is_flr = np.isin(room_mesh.tri_obj_ids, list(floor_obj_ids)) & mask
        if np.any(is_flr):
            mask = is_flr
    else:
        z_lo, z_hi = float(np.min(v[:, 2])), float(np.max(v[:, 2]))
        low_mask = mask & (z_mid <= z_lo + 0.25 * max(z_hi - z_lo, 1.0))
        if np.any(low_mask):
            mask = low_mask

    if not np.any(mask):
        return float(np.min(v[:, 2]))

    # Area-weighted elevation histogram peak (5 cm bins) robustly ignores baseboards/steps
    zs = z_mid[mask]
    ws = areas[mask]
    z_min, z_max = float(np.min(zs)), float(np.max(zs))
    if z_max - z_min < 0.05:
        return float(np.sum(zs * ws) / max(float(np.sum(ws)), 1e-12))
    n_bins = max(2, int(np.ceil((z_max - z_min) / 0.05)) + 1)
    hist, edges = np.histogram(zs, bins=n_bins, range=(z_min - 0.01, z_max + 0.01), weights=ws)
    best_b = int(np.argmax(hist))
    in_bin = (zs >= edges[best_b]) & (zs <= edges[best_b + 1])
    return float(np.sum(zs[in_bin] * ws[in_bin]) / max(float(np.sum(ws[in_bin])), 1e-12))


def _assign_room_ids(
    walkable_mask: np.ndarray,
    origin_xy: tuple[float, float],
    cell_size: float,
    objects: Sequence[CompiledObject],
    sidecar_rooms: list[dict[str, Any]] | None,
) -> tuple[np.ndarray, list[str]]:
    """Assign room IDs to walkable cells using sidecar polygons, USD room scopes, or CC labels."""
    h, w = walkable_mask.shape
    room_ids = np.full((h, w), -1, dtype=np.int16)
    rows, cols = np.where(walkable_mask)
    if rows.size == 0:
        return room_ids, []

    xs = origin_xy[0] + (cols + 0.5) * cell_size
    ys = origin_xy[1] + (rows + 0.5) * cell_size

    # Priority 1: explicit rooms.json 2D floorplan polygons (e.g., InteriorAgent)
    if sidecar_rooms:
        names: list[str] = []
        for idx, rm in enumerate(sidecar_rooms):
            poly = np.asarray(rm.get("polygon", []), dtype=float)
            if poly.ndim != 2 or len(poly) < 3:
                continue
            rname = str(rm.get("room_type", f"room_{idx}")).strip().lower().replace(" ", "_")
            names.append(rname)
            rid = len(names) - 1
            px_min, py_min = float(poly[:, 0].min()), float(poly[:, 1].min())
            px_max, py_max = float(poly[:, 0].max()), float(poly[:, 1].max())
            cand = np.where(
                (xs >= px_min) & (xs <= px_max) & (ys >= py_min) & (ys <= py_max)
            )[0]
            for k in cand:
                if room_ids[rows[k], cols[k]] < 0 and point_in_polygon_2d(
                    np.array([xs[k], ys[k]]), poly
                ):
                    room_ids[rows[k], cols[k]] = rid
        if names:
            if np.any(room_ids[walkable_mask] < 0):
                names.append("unknown")
                room_ids[walkable_mask & (room_ids < 0)] = len(names) - 1
            return room_ids, names

    # Priority 2: named USD room scopes from objects
    named_rooms: dict[str, list[CompiledObject]] = {}
    for o in objects:
        if o.room and o.room != "unknown":
            named_rooms.setdefault(o.room, []).append(o)
    if named_rooms:
        names = sorted(named_rooms.keys())
        for rid, rname in enumerate(names):
            objs = named_rooms[rname]
            bmin = np.min([o.bbox_min[:2] for o in objs], axis=0)
            bmax = np.max([o.bbox_max[:2] for o in objs], axis=0)
            hit = (xs >= bmin[0]) & (xs <= bmax[0]) & (ys >= bmin[1]) & (ys <= bmax[1])
            room_ids[rows[hit], cols[hit]] = rid
        if np.any(room_ids[walkable_mask] < 0):
            names.append("unknown")
            room_ids[walkable_mask & (room_ids < 0)] = len(names) - 1
        return room_ids, names

    # Priority 3: connected components of walkable space
    labeled, n_cc = cc_label(walkable_mask)
    names = [f"zone_{i}" for i in range(n_cc)]
    room_ids[walkable_mask] = (labeled[walkable_mask] - 1).astype(np.int16)
    return room_ids, names


def extract_walkable_levels_and_qa(
    *,
    room_mesh: RoomMeshPacket,
    materials: MaterialTable,
    objects: Sequence[CompiledObject],
    n_major_planes: int,
    walkable_config: WalkableConfig | None = None,
    sidecar_rooms: list[dict[str, Any]] | None = None,
    device: str = "cpu",
) -> tuple[list[FloorLevel], AcousticQAReport]:
    """Extract primary `FloorLevel` (`level_id=0`, multi-floor ready) and run Warp Acoustic QA."""
    cfg = walkable_config or WalkableConfig()
    v = room_mesh.vertices
    if v.shape[0] == 0 or room_mesh.n_triangles == 0:
        qa = AcousticQAReport(passed=False, errors=["Empty room mesh (0 triangles)"])
        return [], qa

    bmin = tuple(float(x) for x in np.min(v, axis=0))
    bmax = tuple(float(x) for x in np.max(v, axis=0))
    floor_z = _estimate_primary_floor_z(room_mesh, objects)

    # Build temporary Warp BVH on CPU/GPU for exact vertical + isotropic QA probes
    wp = _ensure_warp_init()
    walk_kernel, qa_kernel = _get_spatial_kernels()
    pts_wp = wp.array(room_mesh.vertices, dtype=wp.vec3, device=device)
    idx_wp = wp.array(room_mesh.indices.reshape(-1), dtype=wp.int32, device=device)
    mesh_wp = wp.Mesh(points=pts_wp, indices=idx_wp)

    cs = float(cfg.cell_size_m)
    x0, y0 = bmin[0] - cs, bmin[1] - cs
    x1, y1 = bmax[0] + cs, bmax[1] + cs
    n_cols = max(1, min(1024, int(np.ceil((x1 - x0) / cs))))
    n_rows = max(1, min(1024, int(np.ceil((y1 - y0) / cs))))
    # Adjust cell size cleanly if apartment is huge (> 50 m)
    if (x1 - x0) / n_cols > cs or (y1 - y0) / n_rows > cs:
        cs = max((x1 - x0) / n_cols, (y1 - y0) / n_rows)

    out_free_wp = wp.zeros(n_rows * n_cols, dtype=wp.int32, device=device)
    out_ceil_wp = wp.zeros(n_rows * n_cols, dtype=wp.float32, device=device)
    tri_flags_wp = wp.array(room_mesh.tri_flags, dtype=wp.uint32, device=device)
    wp.launch(
        walk_kernel,
        dim=n_rows * n_cols,
        inputs=[
            mesh_wp.id,
            tri_flags_wp,
            float(x0),
            float(y0),
            float(cs),
            int(n_cols),
            int(n_rows),
            float(floor_z),
            float(cfg.floor_probe_offset_m),
            float(cfg.floor_probe_depth_m),
            float(cfg.robot_height_m),
            float(cfg.max_ceiling_height_m),
            out_free_wp,
            out_ceil_wp,
        ],
        device=device,
    )
    free_raw = out_free_wp.numpy().reshape(n_rows, n_cols)
    ceil_h = out_ceil_wp.numpy().reshape(n_rows, n_cols)

    interior_free = (free_raw == 1) if cfg.require_ceiling_overhead else (free_raw != 0)
    clearance_m = (distance_transform_edt(interior_free) * cs).astype(np.float32)
    walkable_mask = clearance_m >= float(cfg.robot_radius_m)

    room_id_grid, room_names = _assign_room_ids(
        walkable_mask, (x0, y0), cs, objects, sidecar_rooms
    )
    level0 = FloorLevel(
        level_id=0,
        floor_z=float(floor_z),
        grid_origin_xy=(float(x0), float(y0)),
        cell_size_m=float(cs),
        walkable_mask=walkable_mask,
        clearance_m=clearance_m,
        room_id_grid=room_id_grid,
        room_names=room_names,
    )

    # Exact enclosed volume from interior floor cells * measured local ceiling height
    ceil_cells = free_raw == 1
    if np.any(ceil_cells):
        mean_ceil = float(np.mean(ceil_h[ceil_cells]))
        enclosed_vol = float(np.sum(ceil_h[ceil_cells]) * (cs * cs))
    else:
        mean_ceil = max(2.4, bmax[2] - floor_z)
        enclosed_vol = max(10.0, (bmax[0] - bmin[0]) * (bmax[1] - bmin[1]) * mean_ceil)

    # Acoustic QA isotropic ray-escape probe from interior walkable samples
    w_rows, w_cols = np.where(walkable_mask)
    if w_rows.size == 0:
        w_rows, w_cols = np.where(interior_free)

    ray_escape_frac = 0.0
    unintended_escape_frac = 0.0
    if w_rows.size > 0:
        n_pts = min(32, int(w_rows.size))
        pick_idx = np.linspace(0, w_rows.size - 1, n_pts, dtype=int)
        probe_z = floor_z + min(1.0, 0.5 * mean_ceil)
        probe_pts = np.column_stack(
            [
                x0 + (w_cols[pick_idx] + 0.5) * cs,
                y0 + (w_rows[pick_idx] + 0.5) * cs,
                np.full(n_pts, probe_z),
            ]
        ).astype(np.float32)
        n_dirs = 64
        dirs_np = np.ascontiguousarray(fibonacci_spherical_sampling(n_dirs).T, dtype=np.float32)
        n_tot = n_pts * n_dirs
        out_st_wp = wp.zeros(n_tot, dtype=wp.int32, device=device)
        wp.launch(
            qa_kernel,
            dim=n_tot,
            inputs=[
                mesh_wp.id,
                wp.array(room_mesh.tri_mat_ids, dtype=wp.int32, device=device),
                wp.array(materials.flags, dtype=wp.uint32, device=device),
                wp.array(probe_pts, dtype=wp.vec3, device=device),
                wp.array(dirs_np, dtype=wp.vec3, device=device),
                n_dirs,
                n_tot,
                out_st_wp,
            ],
            device=device,
        )
        st = out_st_wp.numpy()
        intentional_esc = float(np.mean(st == 1))
        unintended_escape_frac = float(np.mean(st == 2))
        ray_escape_frac = intentional_esc + unintended_escape_frac

    errors: list[str] = []
    warnings: list[str] = []
    walk_area = level0.walkable_area_m2
    if walk_area < 0.5:
        errors.append(f"Insufficient walkable robot area ({walk_area:.2f} m^2 < 0.5 m^2)")
    if unintended_escape_frac > 0.15:
        errors.append(
            f"High unintended ray escape ({unintended_escape_frac:.1%} > 15%): missing ceiling or broken shell"
        )
    elif unintended_escape_frac > 0.03:
        warnings.append(f"Minor mesh leakage ({unintended_escape_frac:.1%} unintended ray escape)")
    if n_major_planes == 0:
        errors.append("No major ISM reflector planes extracted")
    if enclosed_vol < 8.0:
        warnings.append(f"Very small enclosed volume ({enclosed_vol:.1f} m^3)")

    qa = AcousticQAReport(
        passed=len(errors) == 0,
        warnings=warnings,
        errors=errors,
        enclosed_volume_m3=enclosed_vol,
        mean_ceiling_height_m=mean_ceil,
        ray_escape_frac=ray_escape_frac,
        unintended_escape_frac=unintended_escape_frac,
        walkable_area_m2=walk_area,
        n_major_planes=int(n_major_planes),
        n_objects=len(objects),
        n_doors=sum(1 for o in objects if o.role == "portal_door"),
        n_windows=sum(1 for o in objects if o.role == "portal_window"),
        bounds_min=bmin,
        bounds_max=bmax,
    )
    return [level0], qa
