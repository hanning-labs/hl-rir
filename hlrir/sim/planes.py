"""Coplanar major-plane extraction for exact analytical Hybrid ISM on arbitrary triangle meshes.

Extracts bounded, material-consistent planar architectural reflectors (`WallPlaneTable`)
and per-triangle patch IDs (`tri_plane_ids`) from arbitrary triangle soups (including
unshared-vertex USD/Blender exports, double-sided partitions, and doorway cutouts).
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from hlrir.sim.geometry import (
    FLAG_ANECHOIC_PORTAL,
    FLAG_DOUBLE_SIDED,
    FLAG_NO_ISM,
    FLAG_OPEN_SKY,
    MaterialTable,
    WallPlaneTable,
)

_EXCLUDED_ISM_MASK: int = FLAG_OPEN_SKY | FLAG_ANECHOIC_PORTAL | FLAG_NO_ISM


@dataclass(frozen=True)
class PlaneExtractionConfig:
    """Accuracy-first thresholds for merging coplanar triangles into ISM mirror planes."""

    angle_tol_deg: float = 1.5
    dist_tol_m: float = 0.015
    min_area_m2: float = 0.25
    min_span_m: float = 0.25
    vertex_weld_tol_m: float = 5.0e-4
    max_planes: int | None = 256
    emit_double_sided_pairs: bool = True


@dataclass(frozen=True)
class PlaneExtractionStats:
    """Diagnostic summary of major-plane extraction."""

    n_total_triangles: int
    n_candidate_triangles: int
    n_extracted_patches: int
    n_directed_planes: int
    n_assigned_triangles: int
    n_rejected_small: int
    area_coverage_frac: float


@dataclass
class PlaneExtractionResult:
    """Extracted `WallPlaneTable`, per-triangle patch IDs (`-1` if excluded), and stats."""

    wall_planes: WallPlaneTable
    tri_plane_ids: np.ndarray  # (T,) int32
    stats: PlaneExtractionStats


def _empty_result(n_tris: int, n_bands: int) -> PlaneExtractionResult:
    return PlaneExtractionResult(
        wall_planes=WallPlaneTable(
            wall_ids=np.zeros((0,), dtype=np.int32),
            origins=np.zeros((0, 3), dtype=np.float64),
            normals=np.zeros((0, 3), dtype=np.float64),
            aabb_min=np.zeros((0, 3), dtype=np.float64),
            aabb_max=np.zeros((0, 3), dtype=np.float64),
            damping_amp=np.zeros((0, n_bands), dtype=np.float64),
            is_open_sky=np.zeros((0,), dtype=bool),
        ),
        tri_plane_ids=np.full((n_tris,), -1, dtype=np.int32),
        stats=PlaneExtractionStats(n_tris, 0, 0, 0, 0, 0, 0.0),
    )


def _fit_patch_plane(
    verts: np.ndarray,
    tri_indices: np.ndarray,
    tri_areas: np.ndarray,
    tri_normals: np.ndarray,
    tri_centroids: np.ndarray,
    is_double_sided: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Fit exact float64 `(origin, normal, aabb_min, aabb_max, area, min_span)` to a patch."""
    total_area = float(np.sum(tri_areas))
    origin = np.sum(tri_centroids * tri_areas[:, None], axis=0) / max(total_area, 1e-12)

    # Seed orientation from area-weighted normal (flip opposing normals if double-sided)
    n0 = tri_normals[0]
    if is_double_sided:
        signs = np.where(tri_normals @ n0 >= 0.0, 1.0, -1.0)
        n_avg = np.sum((tri_normals * signs[:, None]) * tri_areas[:, None], axis=0)
    else:
        n_avg = np.sum(tri_normals * tri_areas[:, None], axis=0)
    n_avg_len = float(np.linalg.norm(n_avg))
    n_ref = n_avg / n_avg_len if n_avg_len > 1e-12 else n0.copy()

    pts = verts[np.unique(tri_indices.reshape(-1))]
    rel = pts - origin[None, :]
    if pts.shape[0] >= 3:
        _, _, vh = np.linalg.svd(rel, full_matrices=False)
        n_fit = vh[-1]
        if float(np.dot(n_fit, n_ref)) < 0.0:
            n_fit = -n_fit
        # Guard against near-collinear vertex sets where SVD plane normal drifts
        if float(np.dot(n_fit, n_ref)) < 0.98:
            n_fit = n_ref
    else:
        n_fit = n_ref
    n_fit = n_fit / max(float(np.linalg.norm(n_fit)), 1e-12)

    # 2D in-plane PCA minor extent (rejects thin baseboards / trim slivers)
    ref_ax = np.array([1.0, 0.0, 0.0]) if abs(n_fit[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u_ax = np.cross(n_fit, ref_ax)
    u_ax /= max(float(np.linalg.norm(u_ax)), 1e-12)
    v_ax = np.cross(n_fit, u_ax)
    pts2 = np.column_stack((rel @ u_ax, rel @ v_ax))
    if pts2.shape[0] >= 2:
        _, _, vh2 = np.linalg.svd(pts2 - np.mean(pts2, axis=0), full_matrices=False)
        proj = pts2 @ vh2.T
        spans = np.ptp(proj, axis=0)
        min_span = float(np.min(spans))
    else:
        min_span = 0.0

    return origin, n_fit, np.min(pts, axis=0), np.max(pts, axis=0), total_area, min_span


def extract_major_planes(
    vertices: np.ndarray,
    indices: np.ndarray,
    tri_mat_ids: np.ndarray,
    materials: MaterialTable,
    *,
    tri_flags: np.ndarray | None = None,
    config: PlaneExtractionConfig | None = None,
) -> PlaneExtractionResult:
    """Extract coplanar material-consistent major reflectors for exact order 0..2 ISM."""
    cfg = config or PlaneExtractionConfig()
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    idx = np.asarray(indices, dtype=np.int32).reshape(-1, 3)
    n_tris = int(idx.shape[0])
    n_bands = max(1, materials.n_bands)
    if n_tris == 0:
        return _empty_result(0, n_bands)

    mat_ids = np.asarray(tri_mat_ids, dtype=np.int32).reshape(n_tris)
    flags = (
        np.asarray(tri_flags, dtype=np.uint32).reshape(n_tris)
        if tri_flags is not None
        else materials.flags[mat_ids].astype(np.uint32)
    )

    # Per-material specular amplitude damping sqrt(max(0, (1 - alpha - T) * (1 - s)))
    abs_m = materials.absorption.astype(np.float64)
    scat_m = materials.scattering.astype(np.float64)
    trans_m = materials.effective_transmission().astype(np.float64)
    refl_m = np.maximum(0.0, 1.0 - abs_m - trans_m)
    damp_m = np.sqrt(np.maximum(0.0, refl_m * (1.0 - scat_m)))
    mat_reflective = np.max(damp_m, axis=1) > 1e-6

    # Triangle geometry in float64
    v0, v1, v2 = verts[idx[:, 0]], verts[idx[:, 1]], verts[idx[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    cross_len = np.linalg.norm(cross, axis=1)
    areas = 0.5 * cross_len
    normals = np.divide(
        cross, np.maximum(cross_len[:, None], 1e-12), out=np.zeros_like(cross)
    )
    centroids = (v0 + v1 + v2) / 3.0

    cand_mask = (
        (areas > 1e-8)
        & ((flags & np.uint32(_EXCLUDED_ISM_MASK)) == 0)
        & mat_reflective[mat_ids]
    )
    cand_tris = np.where(cand_mask)[0]
    n_cands = int(cand_tris.size)
    if n_cands == 0:
        return _empty_result(n_tris, n_bands)

    # Quantized vertex welding for edge adjacency across unshared-vertex USD/STL meshes
    weld = max(float(cfg.vertex_weld_tol_m), 1e-6)
    q_coords = np.round(verts / weld).astype(np.int64)
    _, q_vid = np.unique(q_coords, axis=0, return_inverse=True)

    edge_to_tris: dict[tuple[int, int], list[int]] = defaultdict(list)
    q_tris = q_vid[idx[cand_tris]]
    for loc_i in range(n_cands):
        t = int(cand_tris[loc_i])
        a, b, c_v = int(q_tris[loc_i, 0]), int(q_tris[loc_i, 1]), int(q_tris[loc_i, 2])
        for u, w in ((a, b), (b, c_v), (c_v, a)):
            if u != w:
                edge_to_tris[(u, w) if u < w else (w, u)].append(t)

    neighbors: dict[int, set[int]] = defaultdict(set)
    for t_list in edge_to_tris.values():
        if len(t_list) > 1:
            for t in t_list:
                neighbors[t].update(t_list)

    # Largest-triangle-first coplanar BFS region growing
    cos_tol = math.cos(math.radians(float(cfg.angle_tol_deg)))
    dist_tol = float(cfg.dist_tol_m)
    order = cand_tris[np.argsort(-areas[cand_tris], kind="stable")]
    visited = np.zeros(n_tris, dtype=bool)
    raw_patches: list[tuple[list[int], int, bool]] = []

    for seed_t_np in order:
        seed_t = int(seed_t_np)
        if visited[seed_t]:
            continue
        visited[seed_t] = True
        s_mat = int(mat_ids[seed_t])
        s_dbl = bool(int(flags[seed_t]) & FLAG_DOUBLE_SIDED)
        s_n = normals[seed_t]
        s_d = float(np.dot(centroids[seed_t], s_n))

        patch = [seed_t]
        queue: deque[int] = deque([seed_t])
        while queue:
            cur = queue.popleft()
            for nb in neighbors.get(cur, ()):
                if visited[nb] or int(mat_ids[nb]) != s_mat:
                    continue
                if bool(int(flags[nb]) & FLAG_DOUBLE_SIDED) != s_dbl:
                    continue
                dot_n = float(np.dot(normals[nb], s_n))
                if (abs(dot_n) if s_dbl else dot_n) < cos_tol:
                    continue
                nb_pts = verts[idx[nb]]
                if float(np.max(np.abs(nb_pts @ s_n - s_d))) > dist_tol:
                    continue
                visited[nb] = True
                patch.append(nb)
                queue.append(nb)
        raw_patches.append((patch, s_mat, s_dbl))

    # Merge touching coplanar patches separated only by mesh T-junctions
    fitted: list[dict[str, object]] = []
    for patch, p_mat, p_dbl in raw_patches:
        t_arr = np.asarray(patch, dtype=np.int32)
        orig, n_fit, bmin, bmax, area, min_span = _fit_patch_plane(
            verts, idx[t_arr], areas[t_arr], normals[t_arr], centroids[t_arr], p_dbl
        )
        fitted.append(
            {
                "tris": patch,
                "mat": p_mat,
                "dbl": p_dbl,
                "orig": orig,
                "norm": n_fit,
                "bmin": bmin,
                "bmax": bmax,
                "area": area,
                "min_span": min_span,
            }
        )

    # Second pass: coalesce adjacent T-junction coplanar patches with overlapping expanded AABBs
    merged: list[dict[str, object]] = []
    used = [False] * len(fitted)
    aabb_pad = max(2.0 * dist_tol, 0.02)
    for i, pi in enumerate(fitted):
        if used[i]:
            continue
        used[i] = True
        group_tris = list(pi["tris"])  # type: ignore[arg-type]
        p_mat = int(pi["mat"])  # type: ignore[arg-type]
        p_dbl = bool(pi["dbl"])
        n_i = pi["norm"]  # type: ignore[assignment]
        o_i = pi["orig"]  # type: ignore[assignment]
        d_i = float(np.dot(o_i, n_i))
        bmin_g = pi["bmin"].copy()  # type: ignore[union-attr]
        bmax_g = pi["bmax"].copy()  # type: ignore[union-attr]

        changed = True
        while changed:
            changed = False
            for j in range(i + 1, len(fitted)):
                if used[j]:
                    continue
                pj = fitted[j]
                if int(pj["mat"]) != p_mat or bool(pj["dbl"]) != p_dbl:  # type: ignore[arg-type]
                    continue
                if np.any(pj["bmin"] > bmax_g + aabb_pad) or np.any(pj["bmax"] < bmin_g - aabb_pad):  # type: ignore[operator]
                    continue
                dot_ij = float(np.dot(pj["norm"], n_i))  # type: ignore[arg-type]
                if (abs(dot_ij) if p_dbl else dot_ij) < cos_tol:
                    continue
                if abs(float(np.dot(pj["orig"], n_i)) - d_i) > dist_tol:  # type: ignore[arg-type]
                    continue
                used[j] = True
                group_tris.extend(pj["tris"])  # type: ignore[arg-type]
                bmin_g = np.minimum(bmin_g, pj["bmin"])  # type: ignore[arg-type]
                bmax_g = np.maximum(bmax_g, pj["bmax"])  # type: ignore[arg-type]
                changed = True

        t_arr = np.asarray(group_tris, dtype=np.int32)
        orig, n_fit, bmin, bmax, area, min_span = _fit_patch_plane(
            verts, idx[t_arr], areas[t_arr], normals[t_arr], centroids[t_arr], p_dbl
        )
        merged.append(
            {
                "tris": t_arr,
                "mat": p_mat,
                "dbl": p_dbl,
                "orig": orig,
                "norm": n_fit,
                "bmin": bmin,
                "bmax": bmax,
                "area": area,
                "min_span": min_span,
            }
        )

    # Filter by Fresnel area + minor span, sort by descending area
    kept = []
    n_rejected = 0
    for p in merged:
        if float(p["area"]) >= cfg.min_area_m2 and float(p["min_span"]) >= cfg.min_span_m:  # type: ignore[arg-type]
            kept.append(p)
        else:
            n_rejected += 1

    kept.sort(key=lambda p: (-float(p["area"]), tuple(np.round(p["orig"], 4).tolist())))  # type: ignore[arg-type]
    if cfg.max_planes is not None and len(kept) > int(cfg.max_planes):
        n_rejected += len(kept) - int(cfg.max_planes)
        kept = kept[: int(cfg.max_planes)]

    tri_plane_ids = np.full((n_tris,), -1, dtype=np.int32)
    if not kept:
        return PlaneExtractionResult(
            wall_planes=_empty_result(n_tris, n_bands).wall_planes,
            tri_plane_ids=tri_plane_ids,
            stats=PlaneExtractionStats(n_tris, n_cands, 0, 0, 0, n_rejected, 0.0),
        )

    wp_ids: list[int] = []
    wp_origs: list[np.ndarray] = []
    wp_norms: list[np.ndarray] = []
    wp_bmins: list[np.ndarray] = []
    wp_bmaxs: list[np.ndarray] = []
    wp_damps: list[np.ndarray] = []
    assigned_area = 0.0
    n_assigned_tris = 0

    for pid, p in enumerate(kept):
        t_arr = p["tris"]  # type: ignore[assignment]
        tri_plane_ids[t_arr] = pid
        assigned_area += float(p["area"])  # type: ignore[arg-type]
        n_assigned_tris += int(t_arr.size)
        d_row = damp_m[int(p["mat"])]  # type: ignore[arg-type]
        n_vec = p["norm"]  # type: ignore[assignment]
        dirs = (n_vec, -n_vec) if (bool(p["dbl"]) and cfg.emit_double_sided_pairs) else (n_vec,)
        for nv in dirs:
            wp_ids.append(pid)
            wp_origs.append(p["orig"])  # type: ignore[arg-type]
            wp_norms.append(nv)
            wp_bmins.append(p["bmin"])  # type: ignore[arg-type]
            wp_bmaxs.append(p["bmax"])  # type: ignore[arg-type]
            wp_damps.append(d_row)

    total_cand_area = float(np.sum(areas[cand_tris]))
    wall_planes = WallPlaneTable(
        wall_ids=np.asarray(wp_ids, dtype=np.int32),
        origins=np.ascontiguousarray(np.vstack(wp_origs), dtype=np.float64),
        normals=np.ascontiguousarray(np.vstack(wp_norms), dtype=np.float64),
        aabb_min=np.ascontiguousarray(np.vstack(wp_bmins), dtype=np.float64),
        aabb_max=np.ascontiguousarray(np.vstack(wp_bmaxs), dtype=np.float64),
        damping_amp=np.ascontiguousarray(np.vstack(wp_damps), dtype=np.float64),
        is_open_sky=np.zeros((len(wp_ids),), dtype=bool),
    )
    stats = PlaneExtractionStats(
        n_total_triangles=n_tris,
        n_candidate_triangles=n_cands,
        n_extracted_patches=len(kept),
        n_directed_planes=len(wp_ids),
        n_assigned_triangles=n_assigned_tris,
        n_rejected_small=n_rejected,
        area_coverage_frac=assigned_area / max(total_cand_area, 1e-12),
    )
    return PlaneExtractionResult(
        wall_planes=wall_planes, tri_plane_ids=tri_plane_ids, stats=stats
    )
