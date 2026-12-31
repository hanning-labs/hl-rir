"""Standalone exact analytical Image Source Method (orders 0..2) on NVIDIA Warp BVH.

Enumerates exact `float64` direct (order 0) and planar mirror reflections
(orders 1 and 2) off architectural room walls and obstacles, pairs them with
Warp BVH shadow/reflection validation against the full 393,270-triangle CAD STL
robot mesh + room walls, and synthesizes exact sub-sample fractional-delay
multi-band ISM impulse responses using analytical Hann-windowed sinc kernels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from pyroomacoustics.directivities import CardioidFamily

from hlrir.sim.geometry import WallPlaneTable


@dataclass
class ISMCandidateBatch:
    """Flat batch of candidate order 0..2 ISM paths ready for one Warp BVH validation launch."""

    n_candidates: int
    mic_idx: np.ndarray  # (N,) int32
    order: np.ndarray  # (N,) int32 in {0, 1, 2}
    # Segment endpoints traced FROM mic toward source:
    #   order 0: p0 (mic) -> p1 (src)
    #   order 1: p0 (mic) -> p1 (bounce on w1) -> p2 (src)
    #   order 2: p0 (mic) -> p1 (bounce on w2) -> p2 (bounce on w1) -> p3 (src)
    p0: np.ndarray  # (N, 3) float32
    p1: np.ndarray  # (N, 3) float32
    p2: np.ndarray  # (N, 3) float32
    p3: np.ndarray  # (N, 3) float32
    # Air-outward wall normals at p1 (for order >= 1) and p2 (for order == 2)
    n1: np.ndarray  # (N, 3) float32
    n2: np.ndarray  # (N, 3) float32
    # Expected room.walls indices at p1 and p2 (-1 when unused)
    w1_id: np.ndarray  # (N,) int32
    w2_id: np.ndarray  # (N,) int32
    # Exact float64 path length, arrival DOA (unit vec from mic toward image), and per-band damping
    dist_m: np.ndarray  # (N,) float64
    doa_at_mic: np.ndarray  # (N, 3) float64
    damping_amp: np.ndarray  # (N, B) float64
    # Image source world coords (for directivity / diagnostics)
    image_pos: np.ndarray  # (N, 3) float64


def enumerate_ism_candidates(
    wall_planes: WallPlaneTable,
    src_pos: np.ndarray,
    mic_positions: np.ndarray,
    *,
    max_order: int = 2,
    aabb_tol: float = 2.0e-3,
) -> ISMCandidateBatch:
    """Enumerate all geometrically plausible order 0..`max_order` ISM paths in `float64`.

    Applies exact half-space visibility checks and tight wall-AABB pruning before
    returning a compact flat batch for exact Warp BVH polygon + 393k-STL validation.
    """
    src = np.asarray(src_pos, dtype=np.float64).reshape(3)
    mics = np.asarray(mic_positions, dtype=np.float64).reshape(-1, 3)
    n_mics = int(mics.shape[0])
    n_bands = int(wall_planes.damping_amp.shape[1]) if wall_planes.n_walls > 0 else 1

    if max_order < 0 or n_mics == 0:
        return ISMCandidateBatch(
            n_candidates=0,
            mic_idx=np.zeros((0,), dtype=np.int32),
            order=np.zeros((0,), dtype=np.int32),
            p0=np.zeros((0, 3), dtype=np.float32),
            p1=np.zeros((0, 3), dtype=np.float32),
            p2=np.zeros((0, 3), dtype=np.float32),
            p3=np.zeros((0, 3), dtype=np.float32),
            n1=np.zeros((0, 3), dtype=np.float32),
            n2=np.zeros((0, 3), dtype=np.float32),
            w1_id=np.zeros((0,), dtype=np.int32),
            w2_id=np.zeros((0,), dtype=np.int32),
            dist_m=np.zeros((0,), dtype=np.float64),
            doa_at_mic=np.zeros((0, 3), dtype=np.float64),
            damping_amp=np.zeros((0, n_bands), dtype=np.float64),
            image_pos=np.zeros((0, 3), dtype=np.float64),
        )

    mic_idx_list: list[np.ndarray] = []
    order_list: list[np.ndarray] = []
    p0_list: list[np.ndarray] = []
    p1_list: list[np.ndarray] = []
    p2_list: list[np.ndarray] = []
    p3_list: list[np.ndarray] = []
    n1_list: list[np.ndarray] = []
    n2_list: list[np.ndarray] = []
    w1_list: list[np.ndarray] = []
    w2_list: list[np.ndarray] = []
    dist_list: list[np.ndarray] = []
    doa_list: list[np.ndarray] = []
    damp_list: list[np.ndarray] = []
    img_list: list[np.ndarray] = []

    # ------------------------------------------------------------------
    # Order 0: Direct path (mic -> src)
    # ------------------------------------------------------------------
    diff0 = src[None, :] - mics  # (M, 3)
    d0 = np.linalg.norm(diff0, axis=1)
    valid0 = d0 > 1e-6
    if np.any(valid0):
        m0 = np.where(valid0)[0].astype(np.int32)
        k0 = len(m0)
        mic_idx_list.append(m0)
        order_list.append(np.zeros((k0,), dtype=np.int32))
        p0_list.append(mics[m0].astype(np.float32))
        p1_list.append(np.broadcast_to(src.astype(np.float32), (k0, 3)).copy())
        p2_list.append(np.zeros((k0, 3), dtype=np.float32))
        p3_list.append(np.zeros((k0, 3), dtype=np.float32))
        n1_list.append(np.zeros((k0, 3), dtype=np.float32))
        n2_list.append(np.zeros((k0, 3), dtype=np.float32))
        w1_list.append(np.full((k0,), -1, dtype=np.int32))
        w2_list.append(np.full((k0,), -1, dtype=np.int32))
        dist_list.append(d0[m0])
        doa_list.append(diff0[m0] / d0[m0, None])
        damp_list.append(np.ones((k0, n_bands), dtype=np.float64))
        img_list.append(np.broadcast_to(src, (k0, 3)).copy())

    # Active reflecting planar walls (exclude open sky & zero-reflectance walls)
    if max_order >= 1 and wall_planes.n_walls > 0:
        active = (~wall_planes.is_open_sky) & (np.max(wall_planes.damping_amp, axis=1) > 1e-6)
        act_idx = np.where(active)[0]
    else:
        act_idx = np.zeros((0,), dtype=np.int64)

    if len(act_idx) > 0:
        origins = wall_planes.origins[act_idx]  # (W, 3)
        normals = wall_planes.normals[act_idx]  # (W, 3) air-outward (air side: dot < 0)
        bmin = wall_planes.aabb_min[act_idx] - aabb_tol
        bmax = wall_planes.aabb_max[act_idx] + aabb_tol
        damps = wall_planes.damping_amp[act_idx]  # (W, B)
        wids = wall_planes.wall_ids[act_idx]  # (W,)

        # Signed distance of src to each wall plane (air side < 0)
        sd_src = np.einsum("ij,ij->i", src[None, :] - origins, normals)  # (W,)
        facing1 = np.where(sd_src < -1e-6)[0]

        if len(facing1) > 0:
            # 1st-order mirror images for every wall facing src
            img1_all = src[None, :] - 2.0 * sd_src[facing1, None] * normals[facing1]  # (W1, 3)

            # Signed distance of every mic to every active wall: (M, W)
            # sd_mic[m, w] = dot(mic[m] - origins[w], normals[w])
            sd_mic_all = mics @ normals.T - np.einsum("ij,ij->i", origins, normals)[None, :]

            # ------------------------------------------------------------------
            # Order 1: src -> w1 -> mic
            # ------------------------------------------------------------------
            sd_mic_1 = sd_mic_all[:, facing1]  # (M, W1)
            m_arr, j1_arr = np.where(sd_mic_1 < -1e-6)
            if len(m_arr) > 0:
                w1_loc = facing1[j1_arr]
                mic_sel = mics[m_arr]  # (K, 3)
                img1_sel = img1_all[j1_arr]  # (K, 3)
                n1_sel = normals[w1_loc]
                o1_sel = origins[w1_loc]

                seg = img1_sel - mic_sel
                denom = np.einsum("ij,ij->i", seg, n1_sel)
                num = np.einsum("ij,ij->i", o1_sel - mic_sel, n1_sel)
                ok = np.abs(denom) > 1e-12
                t1 = np.zeros_like(denom)
                t1[ok] = num[ok] / denom[ok]
                ok &= (t1 > 1e-6) & (t1 < 1.0 - 1e-6)

                if np.any(ok):
                    p1 = mic_sel[ok] + t1[ok, None] * seg[ok]
                    w1_ok = w1_loc[ok]
                    in_bb = np.all((p1 >= bmin[w1_ok]) & (p1 <= bmax[w1_ok]), axis=1)
                    if np.any(in_bb):
                        m_ok = m_arr[ok][in_bb].astype(np.int32)
                        w1_fin = w1_ok[in_bb]
                        p1_fin = p1[in_bb]
                        img1_fin = img1_sel[ok][in_bb]
                        k1 = len(m_ok)

                        diff1 = img1_fin - mics[m_ok]
                        d1 = np.linalg.norm(diff1, axis=1)

                        mic_idx_list.append(m_ok)
                        order_list.append(np.ones((k1,), dtype=np.int32))
                        p0_list.append(mics[m_ok].astype(np.float32))
                        p1_list.append(p1_fin.astype(np.float32))
                        p2_list.append(np.broadcast_to(src.astype(np.float32), (k1, 3)).copy())
                        p3_list.append(np.zeros((k1, 3), dtype=np.float32))
                        n1_list.append(normals[w1_fin].astype(np.float32))
                        n2_list.append(np.zeros((k1, 3), dtype=np.float32))
                        w1_list.append(wids[w1_fin].astype(np.int32))
                        w2_list.append(np.full((k1,), -1, dtype=np.int32))
                        dist_list.append(d1)
                        doa_list.append(diff1 / np.maximum(d1[:, None], 1e-12))
                        damp_list.append(damps[w1_fin])
                        img_list.append(img1_fin)

            # ------------------------------------------------------------------
            # Order 2: src -> w1 -> w2 -> mic
            # ------------------------------------------------------------------
            if max_order >= 2:
                plane_d = np.einsum("ij,ij->i", origins, normals)  # (W,)
                # Precompute min dot(corner_of_w1 - o_w2, n_w2) using AABB of w1:
                # If even the minimum corner of w1 has dot >= +1e-4, w1 is completely behind w2.
                # For axis-aligned box [bmin, bmax], min_x(n_x * x) = n_x * (bmin_x if n_x>=0 else bmax_x)
                w1_bmin = bmin[facing1]  # (W1, 3)
                w1_bmax = bmax[facing1]  # (W1, 3)
                n_pos = np.maximum(normals, 0.0)  # (W, 3)
                n_neg = np.minimum(normals, 0.0)  # (W, 3)
                # min_dot[j1, w2] = dot(w1_bmin[j1], n_pos[w2]) + dot(w1_bmax[j1], n_neg[w2]) - plane_d[w2]
                min_dot_12 = (w1_bmin @ n_pos.T) + (w1_bmax @ n_neg.T) - plane_d[None, :]  # (W1, W)

                # Signed distance of img1[j1] to every wall w2: (W1, W)
                sd_img1_w2 = img1_all @ normals.T - plane_d[None, :]

                # Valid (j1, w2) pairs: w2 != facing1[j1] (and distinct wall_id for double-sided sheets),
                # img1 on air side of w2, w1 has part on air side of w2
                valid_pair = (
                    (sd_img1_w2 < -1e-6)
                    & (min_dot_12 < 1e-4)
                    & (wids[facing1][:, None] != wids[None, :])
                )
                valid_pair[np.arange(len(facing1)), facing1] = False

                j1_p, w2_p = np.where(valid_pair)
                if len(j1_p) > 0:
                    w1_p = facing1[j1_p]
                    sd_12_p = sd_img1_w2[j1_p, w2_p]
                    img1_p = img1_all[j1_p]
                    img2_p = img1_p - 2.0 * sd_12_p[:, None] * normals[w2_p]  # (P, 3)

                    # Loop over mics (n_mics is tiny: 1..8) to keep peak memory small & fast
                    n2_p = normals[w2_p]
                    o2_p = origins[w2_p]
                    bmin2_p = bmin[w2_p]
                    bmax2_p = bmax[w2_p]

                    for m in range(n_mics):
                        mic_m = mics[m]
                        mic_air = sd_mic_all[m, w2_p] < -1e-6
                        if not np.any(mic_air):
                            continue
                        idx_m = np.where(mic_air)[0]

                        # Intersect (mic_m -> img2) with plane w2 -> p2
                        seg2 = img2_p[idx_m] - mic_m[None, :]
                        denom2 = np.einsum("ij,ij->i", seg2, n2_p[idx_m])
                        num2 = np.einsum("ij,ij->i", o2_p[idx_m] - mic_m[None, :], n2_p[idx_m])
                        ok2 = np.abs(denom2) > 1e-12
                        t2 = np.zeros_like(denom2)
                        t2[ok2] = num2[ok2] / denom2[ok2]
                        ok2 &= (t2 > 1e-6) & (t2 < 1.0 - 1e-6)
                        if not np.any(ok2):
                            continue

                        idx_m2 = idx_m[ok2]
                        p2 = mic_m[None, :] + t2[ok2, None] * seg2[ok2]
                        in_bb2 = np.all((p2 >= bmin2_p[idx_m2]) & (p2 <= bmax2_p[idx_m2]), axis=1)
                        if not np.any(in_bb2):
                            continue

                        idx_m2 = idx_m2[in_bb2]
                        p2 = p2[in_bb2]

                        # Intersect (p2 -> img1) with plane w1 -> p1
                        w1_sel = w1_p[idx_m2]
                        n1_sel = normals[w1_sel]
                        o1_sel = origins[w1_sel]
                        seg1 = img1_p[idx_m2] - p2
                        denom1 = np.einsum("ij,ij->i", seg1, n1_sel)
                        num1 = np.einsum("ij,ij->i", o1_sel - p2, n1_sel)
                        ok1 = np.abs(denom1) > 1e-12
                        t1 = np.zeros_like(denom1)
                        t1[ok1] = num1[ok1] / denom1[ok1]
                        # Allow t1 >= -1e-6 for exact dihedral corner-edge bounces where p1 == p2
                        ok1 &= (t1 >= -1e-6) & (t1 < 1.0 - 1e-6)
                        if not np.any(ok1):
                            continue

                        idx_f = idx_m2[ok1]
                        p2_f = p2[ok1]
                        t1_clamped = np.maximum(t1[ok1], 0.0)
                        p1_f = p2_f + t1_clamped[:, None] * seg1[ok1]
                        w1_f = w1_sel[ok1]
                        in_bb1 = np.all((p1_f >= bmin[w1_f]) & (p1_f <= bmax[w1_f]), axis=1)
                        if not np.any(in_bb1):
                            continue

                        idx_f = idx_f[in_bb1]
                        p2_f = p2_f[in_bb1]
                        p1_f = p1_f[in_bb1]
                        w1_f = w1_f[in_bb1]
                        w2_f = w2_p[idx_f]
                        img2_f = img2_p[idx_f]

                        # Deduplicate symmetric dihedral edge paths ((w1,w2) and (w2,w1) share identical img2)
                        if len(idx_f) > 1:
                            edge_keys = np.round(img2_f * 1e4).astype(np.int64)
                            _, uniq_i = np.unique(edge_keys, axis=0, return_index=True)
                            uniq_i = np.sort(uniq_i)
                            idx_f = idx_f[uniq_i]
                            p2_f = p2_f[uniq_i]
                            p1_f = p1_f[uniq_i]
                            w1_f = w1_f[uniq_i]
                            w2_f = w2_f[uniq_i]
                            img2_f = img2_f[uniq_i]

                        k2 = len(idx_f)

                        diff2 = img2_f - mic_m[None, :]
                        d2 = np.linalg.norm(diff2, axis=1)

                        mic_idx_list.append(np.full((k2,), m, dtype=np.int32))
                        order_list.append(np.full((k2,), 2, dtype=np.int32))
                        p0_list.append(np.broadcast_to(mic_m.astype(np.float32), (k2, 3)).copy())
                        p1_list.append(p2_f.astype(np.float32))
                        p2_list.append(p1_f.astype(np.float32))
                        p3_list.append(np.broadcast_to(src.astype(np.float32), (k2, 3)).copy())
                        n1_list.append(normals[w2_f].astype(np.float32))
                        n2_list.append(normals[w1_f].astype(np.float32))
                        w1_list.append(wids[w2_f].astype(np.int32))
                        w2_list.append(wids[w1_f].astype(np.int32))
                        dist_list.append(d2)
                        doa_list.append(diff2 / np.maximum(d2[:, None], 1e-12))
                        damp_list.append(damps[w1_f] * damps[w2_f])
                        img_list.append(img2_f)

    if not mic_idx_list:
        return enumerate_ism_candidates(wall_planes, src, mics, max_order=-1)

    mic_idx_all = np.concatenate(mic_idx_list)
    return ISMCandidateBatch(
        n_candidates=int(mic_idx_all.shape[0]),
        mic_idx=mic_idx_all,
        order=np.concatenate(order_list),
        p0=np.ascontiguousarray(np.vstack(p0_list), dtype=np.float32),
        p1=np.ascontiguousarray(np.vstack(p1_list), dtype=np.float32),
        p2=np.ascontiguousarray(np.vstack(p2_list), dtype=np.float32),
        p3=np.ascontiguousarray(np.vstack(p3_list), dtype=np.float32),
        n1=np.ascontiguousarray(np.vstack(n1_list), dtype=np.float32),
        n2=np.ascontiguousarray(np.vstack(n2_list), dtype=np.float32),
        w1_id=np.concatenate(w1_list),
        w2_id=np.concatenate(w2_list),
        dist_m=np.concatenate(dist_list),
        doa_at_mic=np.vstack(doa_list),
        damping_amp=np.vstack(damp_list),
        image_pos=np.vstack(img_list),
    )


def _eval_mic_directivity(mic_dir: Any, doa_unit: np.ndarray) -> np.ndarray:
    """Evaluate signed scalar directivity gain for arrival unit vectors `(K, 3)`."""
    if mic_dir is None:
        return np.ones((doa_unit.shape[0],), dtype=np.float64)
    if isinstance(mic_dir, CardioidFamily):
        az = float(mic_dir.get_azimuth(degrees=False))
        colat = float(mic_dir.get_colatitude(degrees=False))
        axis = np.array(
            [math.sin(colat) * math.cos(az), math.sin(colat) * math.sin(az), math.cos(colat)],
            dtype=np.float64,
        )
        p = float(mic_dir._p)
        return p + (1.0 - p) * (doa_unit @ axis)
    return np.asarray(mic_dir.get_response_cartesian(doa_unit), dtype=np.float64).reshape(-1)


def synthesize_ism_rirs_for_source(
    batch: ISMCandidateBatch,
    valid_mask: np.ndarray,
    *,
    n_mics: int,
    mic_directivities: list[Any],
    fs: int,
    c: float,
    fdl: int,
    octave_bands: Any | None,
    air_abs_coeffs: np.ndarray | None = None,
    trans_amp: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Synthesize exact sub-sample fractional-delay ISM RIRs for all mics of one source.

    Pure NumPy/SciPy: uses exact analytical Hann-windowed sinc
    kernels (`fdl = 81`, `fdl2 = 40`), `1 / dist` spreading, `exp(-0.5 * alpha_air * d)`
    air attenuation, signed mic directivity, and `octave_bands.combine_bands()`.
    """
    fdl2 = int(fdl) // 2
    k_vec = np.arange(-fdl2, fdl2 + 1, dtype=np.float64)  # (fdl,)
    v_bool = np.asarray(valid_mask, dtype=bool)
    n_bands = int(batch.damping_amp.shape[1]) if batch.n_candidates > 0 else 1

    out: list[np.ndarray] = []
    for m in range(n_mics):
        sel = v_bool & (batch.mic_idx == m)
        if not np.any(sel):
            out.append(np.zeros((fdl,), dtype=np.float64))
            continue

        dists = batch.dist_m[sel]  # (K,)
        amps = batch.damping_amp[sel].T / dists[None, :]  # (B, K)
        if trans_amp is not None:
            amps = amps * np.asarray(trans_amp[sel], dtype=np.float64).T
        doa = batch.doa_at_mic[sel]  # (K, 3)

        if air_abs_coeffs is not None:
            aa = np.asarray(air_abs_coeffs, dtype=np.float64).reshape(-1, 1)
            amps = amps * np.exp(-0.5 * aa * dists[None, :])

        mic_dir = mic_directivities[m] if m < len(mic_directivities) else None
        if mic_dir is not None:
            gains = _eval_mic_directivity(mic_dir, doa)  # (K,)
            amps = amps * gains[None, :]

        # Arrival times shifted by +fdl2 samples (matches pra.simulation.ism.compute_ism_rir)
        t_samp = (dists / float(c)) * float(fs) + float(fdl2)
        i_floor = np.floor(t_samp).astype(np.int64)
        frac = t_samp - i_floor  # in [0, 1)

        n_len = int(np.max(i_floor)) + fdl2 + 2
        # Vectorized Hann-windowed sinc: (K, fdl)
        x = k_vec[None, :] - frac[:, None]
        kernels = np.sinc(x) * (0.5 * (1.0 + np.cos(2.0 * np.pi * x / float(fdl - 1))))

        # Scatter-add into (B, n_len)
        sample_idx = i_floor[:, None] + k_vec.astype(np.int64)[None, :]  # (K, fdl)
        valid_s = (sample_idx >= 0) & (sample_idx < n_len)

        if n_bands == 1:
            ir = np.zeros((n_len,), dtype=np.float64)
            weighted = kernels * amps[0, :, None]
            np.add.at(ir, sample_idx[valid_s], weighted[valid_s])
            out.append(ir)
        else:
            ir_bands = np.zeros((n_bands, n_len), dtype=np.float64)
            flat_idx = sample_idx[valid_s]
            k_valid = kernels[valid_s]
            # Broadcast path index for each valid kernel tap
            path_ids = np.broadcast_to(
                np.arange(len(dists), dtype=np.int64)[:, None], sample_idx.shape
            )[valid_s]
            for b in range(n_bands):
                np.add.at(ir_bands[b], flat_idx, k_valid * amps[b, path_ids])
            out.append(np.asarray(octave_bands.combine_bands(ir_bands), dtype=np.float64))

    return out
