"""NVIDIA Warp (`warp-lang`) BVH acoustic ray-tracing & ISM backend (`warp-cpu` & `warp-gpu`).

Implements:
  1. Standalone exact analytical Image Source Method (orders 0..max_order <= 2)
     validated with Warp BVH shadow/reflection rays against BOTH room walls AND
     all 393,270 full Unitree G1 CAD STL triangles (zero `libroom` calls).
  2. Simultaneous 8-band Schröder & Vorländer (2011) acoustic ray tracing with
     diffuse rain (next-event estimation), unbiased O(1)-variance frequency-
     dependent scattering, exact `1/d^2` energy normalization, and two-mesh BVH:
       - Per-room static `wp.Mesh` (world space, non-robot room shell + obstacles)
       - Cached local-frame full CAD robot `wp.Mesh` queried via rigid transform
         + local AABB slab rejection (zero per-room robot BVH rebuilds).
  3. Analytic `CardioidFamily` directivity mode (exact continuous `g(theta)^2`
     power weighting inside the kernel, 64x smaller histogram buffer, zero
     angular quantization) alongside 64-bin Fibonacci grid mode for
     `MeasuredDirectivity` / HRTF / `libroom` parity.

Runs the exact same `@wp.kernel` source on `device="cpu"` (`warp-cpu`) and
`device="cuda:0"` (`warp-gpu`).
"""

from __future__ import annotations

import math
import os
import tempfile
import time
from typing import Any

import numpy as np
import pyroomacoustics as pra
from pyroomacoustics.directivities import CardioidFamily, MeasuredDirectivity
from pyroomacoustics.room import fibonacci_spherical_sampling

from hlrir.backends.base import BackendConfig, TraceResult, TraceTimings
from hlrir.backends.geometry_pack import (
    FLAG_OPEN_SKY,
    RobotMeshPacket,
    pack_scene_geometry,
)
from hlrir.backends.ism import (
    enumerate_ism_candidates,
    synthesize_ism_rirs_for_source,
)
from hlrir.backends.synthesis import histograms_to_rirs

_WARP_INITIALIZED: bool = False
_WARP_COMPILED_DEVICES: set[str] = set()
_WARP_ROBOT_MESH_CACHE: dict[tuple[str, tuple[Any, ...]], tuple[Any, Any, Any, Any]] = {}


def _ensure_warp_init():
    """Initialize Warp once, ensuring a writable kernel cache directory."""
    global _WARP_INITIALIZED
    import warp as wp  # type: ignore

    if not _WARP_INITIALIZED:
        default_cache = getattr(wp.config, "kernel_cache_dir", None)
        writable = False
        if default_cache:
            try:
                os.makedirs(default_cache, exist_ok=True)
                probe = os.path.join(default_cache, ".hlrir_write_probe")
                with open(probe, "w") as f:
                    f.write("ok")
                os.remove(probe)
                writable = True
            except OSError:
                writable = False
        if not writable:
            fallback = os.path.join(tempfile.gettempdir(), "hlrir_warp_cache")
            os.makedirs(fallback, exist_ok=True)
            wp.config.kernel_cache_dir = fallback
        wp.config.quiet = True
        wp.init()
        _WARP_INITIALIZED = True
    return wp


# ---------------------------------------------------------------------------
# Warp device functions & kernels (lazy-defined on first use)
# ---------------------------------------------------------------------------

_KERNELS_BUILT: bool = False
_TRACE_KERNEL: Any = None
_VALIDATE_ISM_KERNEL: Any = None


def _get_kernels() -> tuple[Any, Any]:
    """Build and return `(trace_acoustic_rays_kernel, validate_ism_paths_kernel)`."""
    global _KERNELS_BUILT, _TRACE_KERNEL, _VALIDATE_ISM_KERNEL
    if _KERNELS_BUILT:
        return _TRACE_KERNEL, _VALIDATE_ISM_KERNEL

    wp = _ensure_warp_init()
    vec8f = wp.types.vector(length=8, dtype=wp.float32)

    @wp.func
    def _world_to_robot_pt(
        p: wp.vec3, cx: float, cy: float, z0: float, cos_y: float, sin_y: float
    ) -> wp.vec3:
        dx = p[0] - cx
        dy = p[1] - cy
        dz = p[2] - z0
        return wp.vec3(cos_y * dx + sin_y * dy, -sin_y * dx + cos_y * dy, dz)

    @wp.func
    def _world_to_robot_dir(d: wp.vec3, cos_y: float, sin_y: float) -> wp.vec3:
        return wp.vec3(cos_y * d[0] + sin_y * d[1], -sin_y * d[0] + cos_y * d[1], d[2])

    @wp.func
    def _robot_to_world_dir(d: wp.vec3, cos_y: float, sin_y: float) -> wp.vec3:
        return wp.vec3(cos_y * d[0] - sin_y * d[1], sin_y * d[0] + cos_y * d[1], d[2])

    @wp.func
    def _ray_hits_aabb(
        o: wp.vec3, d: wp.vec3, bmin: wp.vec3, bmax: wp.vec3, max_t: float
    ) -> int:
        tmin = float(0.0)
        tmax = max_t
        for ax in range(3):
            da = d[ax]
            oa = o[ax]
            if wp.abs(da) < 1.0e-12:
                if oa < bmin[ax] or oa > bmax[ax]:
                    return 0
            else:
                inv_d = 1.0 / da
                t0 = (bmin[ax] - oa) * inv_d
                t1 = (bmax[ax] - oa) * inv_d
                if t0 > t1:
                    tmp = t0
                    t0 = t1
                    t1 = tmp
                if t0 > tmin:
                    tmin = t0
                if t1 < tmax:
                    tmax = t1
                if tmax < tmin:
                    return 0
        return 1

    @wp.func
    def _query_scene_once(
        room_mesh_id: wp.uint64,
        has_robot: int,
        robot_mesh_id: wp.uint64,
        robot_cx: float,
        robot_cy: float,
        robot_z0: float,
        robot_cos_y: float,
        robot_sin_y: float,
        robot_aabb_min: wp.vec3,
        robot_aabb_max: wp.vec3,
        ray_o: wp.vec3,
        ray_d: wp.vec3,
        max_t: float,
    ) -> tuple[int, int, int, float, wp.vec3]:
        hit = int(0)
        hit_mesh = int(-1)
        hit_face = int(-1)
        best_t = max_t
        hit_n = wp.vec3(0.0, 0.0, 1.0)

        q_room = wp.mesh_query_ray(room_mesh_id, ray_o, ray_d, best_t)
        if q_room.result:
            hit = 1
            hit_mesh = 0
            hit_face = q_room.face
            best_t = q_room.t
            hit_n = q_room.normal

        if has_robot != 0:
            o_loc = _world_to_robot_pt(
                ray_o, robot_cx, robot_cy, robot_z0, robot_cos_y, robot_sin_y
            )
            d_loc = _world_to_robot_dir(ray_d, robot_cos_y, robot_sin_y)
            if _ray_hits_aabb(o_loc, d_loc, robot_aabb_min, robot_aabb_max, best_t) != 0:
                q_rob = wp.mesh_query_ray(robot_mesh_id, o_loc, d_loc, best_t)
                if q_rob.result and q_rob.t < best_t:
                    hit = 1
                    hit_mesh = 1
                    hit_face = q_rob.face
                    best_t = q_rob.t
                    hit_n = _robot_to_world_dir(q_rob.normal, robot_cos_y, robot_sin_y)

        return hit, hit_mesh, hit_face, best_t, hit_n

    @wp.func
    def _query_scene_closest(
        room_mesh_id: wp.uint64,
        has_robot: int,
        robot_mesh_id: wp.uint64,
        robot_cx: float,
        robot_cy: float,
        robot_z0: float,
        robot_cos_y: float,
        robot_sin_y: float,
        robot_aabb_min: wp.vec3,
        robot_aabb_max: wp.vec3,
        ray_o: wp.vec3,
        ray_d: wp.vec3,
        max_t: float,
        ignore_mesh: int,
        ignore_face: int,
    ) -> tuple[int, int, int, float, wp.vec3]:
        cur_o = ray_o
        cur_max_t = max_t
        t_accum = float(0.0)
        for _retry in range(3):
            hit, hm, hf, ht, hn = _query_scene_once(
                room_mesh_id,
                has_robot,
                robot_mesh_id,
                robot_cx,
                robot_cy,
                robot_z0,
                robot_cos_y,
                robot_sin_y,
                robot_aabb_min,
                robot_aabb_max,
                cur_o,
                ray_d,
                cur_max_t,
            )
            if hit == 0:
                return 0, -1, -1, max_t, wp.vec3(0.0, 0.0, 1.0)
            if hm == ignore_mesh and hf == ignore_face and (t_accum + ht) < 1.0e-3:
                step = ht + 2.0e-5
                t_accum = t_accum + step
                cur_max_t = cur_max_t - step
                if cur_max_t <= 0.0:
                    return 0, -1, -1, max_t, wp.vec3(0.0, 0.0, 1.0)
                cur_o = cur_o + ray_d * step
                continue
            return 1, hm, hf, t_accum + ht, hn
        return 0, -1, -1, max_t, wp.vec3(0.0, 0.0, 1.0)

    @wp.func
    def _nearest_dir_bin(
        doa: wp.vec3, dir_vectors: wp.array(dtype=wp.vec3), n_dirs: int
    ) -> int:
        if n_dirs <= 1:
            return 0
        best_i = int(0)
        best_dot = float(-2.0)
        for i in range(n_dirs):
            d = wp.dot(doa, dir_vectors[i])
            if d > best_dot:
                best_dot = d
                best_i = i
        return best_i

    @wp.func
    def _sample_cosine_hemisphere(n_air: wp.vec3, rng: wp.uint32) -> tuple[wp.vec3, wp.uint32]:
        u1 = wp.randf(rng)
        u2 = wp.randf(rng)
        phi = 6.283185307179586 * u1
        r_disk = wp.sqrt(u2)
        z_loc = wp.sqrt(wp.max(0.0, 1.0 - u2))
        x_loc = r_disk * wp.cos(phi)
        y_loc = r_disk * wp.sin(phi)

        if wp.abs(n_air[0]) < 0.9:
            ref = wp.vec3(1.0, 0.0, 0.0)
        else:
            ref = wp.vec3(0.0, 1.0, 0.0)
        t1 = wp.normalize(wp.cross(n_air, ref))
        t2 = wp.cross(n_air, t1)
        d = wp.normalize(t1 * x_loc + t2 * y_loc + n_air * z_loc)
        return d, rng

    @wp.kernel
    def validate_ism_paths_kernel(
        room_mesh_id: wp.uint64,
        room_tri_wall_ids: wp.array(dtype=wp.int32),
        has_robot: int,
        robot_mesh_id: wp.uint64,
        robot_cx: float,
        robot_cy: float,
        robot_z0: float,
        robot_cos_y: float,
        robot_sin_y: float,
        robot_aabb_min: wp.vec3,
        robot_aabb_max: wp.vec3,
        cand_order: wp.array(dtype=wp.int32),
        cand_p0: wp.array(dtype=wp.vec3),
        cand_p1: wp.array(dtype=wp.vec3),
        cand_p2: wp.array(dtype=wp.vec3),
        cand_p3: wp.array(dtype=wp.vec3),
        cand_n1: wp.array(dtype=wp.vec3),
        cand_n2: wp.array(dtype=wp.vec3),
        cand_w1: wp.array(dtype=wp.int32),
        cand_w2: wp.array(dtype=wp.int32),
        n_cands: int,
        out_valid: wp.array(dtype=wp.int32),
    ):
        """Validate order 0/1/2 ISM paths against room polygon bounds + full 393k CAD STL."""
        tid = wp.tid()
        if tid >= n_cands:
            return

        ord_k = cand_order[tid]
        p0 = cand_p0[tid]
        p1 = cand_p1[tid]

        # Order 0: direct unoccluded shadow ray p0 (mic) -> p1 (src)
        if ord_k == 0:
            v01 = p1 - p0
            d01 = wp.length(v01)
            if d01 <= 1.0e-5:
                out_valid[tid] = 0
                return
            u01 = v01 / d01
            eps0 = 5.0e-5 * wp.max(
                1.0, wp.max(wp.abs(p0[0]), wp.max(wp.abs(p0[1]), wp.abs(p0[2])))
            )
            sh_t = d01 - 2.0 * eps0
            if sh_t <= 1.0e-5:
                out_valid[tid] = 1
                return
            hit0, m0, f0, t0, n0 = _query_scene_closest(
                room_mesh_id,
                has_robot,
                robot_mesh_id,
                robot_cx,
                robot_cy,
                robot_z0,
                robot_cos_y,
                robot_sin_y,
                robot_aabb_min,
                robot_aabb_max,
                p0 + u01 * eps0,
                u01,
                sh_t,
                -1,
                -1,
            )
            out_valid[tid] = 1 if hit0 == 0 else 0
            return

        # Segment 1 (order 1 & 2): p0 (mic) -> p1 (must hit expected wall w1 at d01)
        v01 = p1 - p0
        d01 = wp.length(v01)
        if d01 <= 1.0e-5:
            out_valid[tid] = 0
            return
        u01 = v01 / d01
        n1 = cand_n1[tid]
        eps1 = 1.0e-4 * wp.max(
            1.0, wp.max(wp.abs(p1[0]), wp.max(wp.abs(p1[1]), wp.abs(p1[2])))
        )
        p2 = cand_p2[tid]
        is_edge_bounce = (ord_k == 2) and (wp.length(p2 - p1) <= 5.0e-4)

        # Exact dihedral corner-edge order-2 bounce (p1 == p2): step strictly into air along -(n1 + n2)
        # so neither segment aims into a zero-width float32 triangle seam.
        if is_edge_bounce:
            n_edge = wp.normalize(n1 + cand_n2[tid])
            p_edge_air = p1 - n_edge * (2.0 * eps1)
            v_me = p_edge_air - p0
            d_me = wp.length(v_me)
            if d_me > 2.0 * eps1:
                u_me = v_me / d_me
                h_me, m_me, f_me, t_me, n_me = _query_scene_closest(
                    room_mesh_id,
                    has_robot,
                    robot_mesh_id,
                    robot_cx,
                    robot_cy,
                    robot_z0,
                    robot_cos_y,
                    robot_sin_y,
                    robot_aabb_min,
                    robot_aabb_max,
                    p0,
                    u_me,
                    d_me - eps1,
                    -1,
                    -1,
                )
                if h_me != 0:
                    out_valid[tid] = 0
                    return
            p3 = cand_p3[tid]
            ve = p3 - p_edge_air
            de = wp.length(ve)
            if de <= 2.0 * eps1:
                out_valid[tid] = 1
                return
            ue = ve / de
            hite, me, fe, te, ne = _query_scene_closest(
                room_mesh_id,
                has_robot,
                robot_mesh_id,
                robot_cx,
                robot_cy,
                robot_z0,
                robot_cos_y,
                robot_sin_y,
                robot_aabb_min,
                robot_aabb_max,
                p_edge_air,
                ue,
                de - eps1,
                -1,
                -1,
            )
            out_valid[tid] = 1 if hite == 0 else 0
            return

        tol1 = wp.max(2.0e-3, 2.0e-4 * d01)
        hit1, hm1, hf1, ht1, hn1 = _query_scene_closest(
            room_mesh_id,
            has_robot,
            robot_mesh_id,
            robot_cx,
            robot_cy,
            robot_z0,
            robot_cos_y,
            robot_sin_y,
            robot_aabb_min,
            robot_aabb_max,
            p0,
            u01,
            d01 + tol1,
            -1,
            -1,
        )
        if hit1 == 0 or hm1 != 0:
            out_valid[tid] = 0
            return
        if room_tri_wall_ids[hf1] != cand_w1[tid] or wp.abs(ht1 - d01) > tol1:
            out_valid[tid] = 0
            return

        # Step off wall w1 into air (-n1 because wall normals point air-outward)
        p1_air = p1 - n1 * eps1

        # Order 1 final segment: p1_air -> p2 (src) must be unoccluded
        if ord_k == 1:
            v12 = p2 - p1_air
            d12 = wp.length(v12)
            if d12 <= 2.0 * eps1:
                out_valid[tid] = 1
                return
            u12 = v12 / d12
            hit2, m2, f2, t2, n2 = _query_scene_closest(
                room_mesh_id,
                has_robot,
                robot_mesh_id,
                robot_cx,
                robot_cy,
                robot_z0,
                robot_cos_y,
                robot_sin_y,
                robot_aabb_min,
                robot_aabb_max,
                p1_air,
                u12,
                d12 - eps1,
                0,
                hf1,
            )
            out_valid[tid] = 1 if hit2 == 0 else 0
            return

        # Order 2 segment 2: p1_air -> p2 (must hit expected wall w2 at d12)
        v12 = p2 - p1_air
        d12 = wp.length(v12)
        if d12 <= 1.0e-5:
            out_valid[tid] = 0
            return
        u12 = v12 / d12
        tol2 = wp.max(2.0e-3, 2.0e-4 * d12)
        hit2, hm2, hf2, ht2, hn2 = _query_scene_closest(
            room_mesh_id,
            has_robot,
            robot_mesh_id,
            robot_cx,
            robot_cy,
            robot_z0,
            robot_cos_y,
            robot_sin_y,
            robot_aabb_min,
            robot_aabb_max,
            p1_air,
            u12,
            d12 + tol2,
            0,
            hf1,
        )
        if hit2 == 0 or hm2 != 0:
            out_valid[tid] = 0
            return
        if room_tri_wall_ids[hf2] != cand_w2[tid] or wp.abs(ht2 - d12) > tol2:
            out_valid[tid] = 0
            return

        # Order 2 final segment: p2_air -> p3 (src) must be unoccluded
        n2 = cand_n2[tid]
        eps2 = 1.0e-4 * wp.max(
            1.0, wp.max(wp.abs(p2[0]), wp.max(wp.abs(p2[1]), wp.abs(p2[2])))
        )
        p2_air = p2 - n2 * eps2
        p3 = cand_p3[tid]
        v23 = p3 - p2_air
        d23 = wp.length(v23)
        if d23 <= 2.0 * eps2:
            out_valid[tid] = 1
            return
        u23 = v23 / d23
        hit3, m3, f3, t3, n3 = _query_scene_closest(
            room_mesh_id,
            has_robot,
            robot_mesh_id,
            robot_cx,
            robot_cy,
            robot_z0,
            robot_cos_y,
            robot_sin_y,
            robot_aabb_min,
            robot_aabb_max,
            p2_air,
            u23,
            d23 - eps2,
            0,
            hf2,
        )
        out_valid[tid] = 1 if hit3 == 0 else 0

    @wp.kernel
    def trace_acoustic_rays_kernel(
        room_mesh_id: wp.uint64,
        room_tri_mat_ids: wp.array(dtype=wp.int32),
        has_robot: int,
        robot_mesh_id: wp.uint64,
        robot_tri_mat_ids: wp.array(dtype=wp.int32),
        robot_cx: float,
        robot_cy: float,
        robot_z0: float,
        robot_cos_y: float,
        robot_sin_y: float,
        robot_aabb_min: wp.vec3,
        robot_aabb_max: wp.vec3,
        mat_absorption: wp.array2d(dtype=wp.float32),
        mat_scattering: wp.array2d(dtype=wp.float32),
        mat_flags: wp.array(dtype=wp.uint32),
        source_pos: wp.vec3,
        ray_dirs: wp.array(dtype=wp.vec3),
        source_energies: wp.array2d(dtype=wp.float32),
        mic_positions: wp.array(dtype=wp.vec3),
        mic_dir_axes: wp.array(dtype=wp.vec3),
        mic_cardioid_p: wp.array(dtype=wp.float32),
        use_analytic_dir: int,
        n_mics: int,
        dir_vectors: wp.array(dtype=wp.vec3),
        n_dirs: int,
        n_rays: int,
        n_bands: int,
        n_bins: int,
        r_recv: float,
        hist_bin_size: float,
        c_sound: float,
        max_dist: float,
        energy_thres: float,
        max_bounces: int,
        max_order: int,
        seed: int,
        hist_out: wp.array(dtype=wp.float32),
    ):
        tid = wp.tid()
        if tid >= n_rays:
            return

        ray_o = source_pos
        ray_d = wp.normalize(ray_dirs[tid])

        # Initialize 8-band ray energy (4 / n_rays gives expected 1 / d^2 on sphere hit)
        energy = vec8f(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        spec_weight = vec8f(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        e_init_max = float(0.0)
        inv_n_rays = 4.0 / float(n_rays)
        for b in range(n_bands):
            val = source_energies[tid, b] * inv_n_rays
            energy[b] = val
            if val > e_init_max:
                e_init_max = val

        e_stop = e_init_max * energy_thres
        inv_r2 = 1.0 / (r_recv * r_recv)
        r_recv2 = r_recv * r_recv

        cum_dist = float(0.0)
        bounce = int(0)
        is_specular_chain = int(1)
        last_was_diffuse = int(0)
        last_mesh = int(-1)
        last_face = int(-1)
        rng = wp.rand_init(seed, tid)

        for _step in range(max_bounces):
            rem_dist = max_dist - cum_dist
            if rem_dist <= 1.0e-6:
                break

            hit, hit_mesh, hit_face, hit_t, hit_n = _query_scene_closest(
                room_mesh_id,
                has_robot,
                robot_mesh_id,
                robot_cx,
                robot_cy,
                robot_z0,
                robot_cos_y,
                robot_sin_y,
                robot_aabb_min,
                robot_aabb_max,
                ray_o,
                ray_d,
                rem_dist,
                last_mesh,
                last_face,
            )

            seg_len = hit_t if hit != 0 else rem_dist

            # A. Receiver sphere intersection on non-diffuse segments (zero double-counting with NEE)
            log_sphere = (
                last_was_diffuse == 0
                and (max_order < 0 or is_specular_chain == 0 or bounce > max_order)
            )
            if log_sphere:
                doa_spec = -ray_d
                d_idx_spec = (
                    0
                    if use_analytic_dir != 0
                    else _nearest_dir_bin(doa_spec, dir_vectors, n_dirs)
                )
                for m in range(n_mics):
                    to_m = mic_positions[m] - ray_o
                    t_proj = wp.dot(to_m, ray_d)
                    if t_proj > 0.0 and t_proj <= seg_len:
                        perp = to_m - ray_d * t_proj
                        if wp.dot(perp, perp) <= r_recv2:
                            t_arr = (cum_dist + t_proj) / c_sound
                            bin_idx = int(wp.floor(t_arr / hist_bin_size))
                            if bin_idx >= 0 and bin_idx < n_bins:
                                if use_analytic_dir != 0:
                                    p_m = mic_cardioid_p[m]
                                    g_m = p_m + (1.0 - p_m) * wp.dot(doa_spec, mic_dir_axes[m])
                                    dir_e = g_m * g_m
                                else:
                                    dir_e = 1.0
                                w_spec = inv_r2 * dir_e
                                base = ((m * n_dirs + d_idx_spec) * n_bands) * n_bins + bin_idx
                                for b in range(n_bands):
                                    wp.atomic_add(
                                        hist_out,
                                        base + b * n_bins,
                                        energy[b] * spec_weight[b] * w_spec,
                                    )

            if hit == 0:
                break

            hit_p = ray_o + ray_d * hit_t
            cum_dist = cum_dist + hit_t
            bounce = bounce + 1

            if hit_mesh == 0:
                mat_id = room_tri_mat_ids[hit_face]
            else:
                mat_id = robot_tri_mat_ids[hit_face]

            m_flag = mat_flags[mat_id]
            # H6: true anechoic open sky terminates ray immediately
            if (m_flag & wp.uint32(FLAG_OPEN_SKY)) != wp.uint32(0):
                break

            # Air-side unit normal opposing incoming ray (handles two-sided CAD STLs cleanly)
            n_u = wp.normalize(hit_n)
            if wp.dot(n_u, ray_d) < 0.0:
                n_air = n_u
            else:
                n_air = -n_u

            coord_scale = wp.max(
                1.0,
                wp.max(wp.abs(hit_p[0]), wp.max(wp.abs(hit_p[1]), wp.abs(hit_p[2]))),
            )
            eps = 5.0e-5 * coord_scale
            p_off = hit_p + n_air * eps

            # Material absorption & scattering statistics across bands
            e_refl = vec8f(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            e_max = float(0.0)
            s_sum = float(0.0)
            s_max = float(0.0)
            s_min = float(1.0)
            for b in range(n_bands):
                a_b = mat_absorption[mat_id, b]
                s_b = mat_scattering[mat_id, b]
                er = energy[b] * wp.max(0.0, 1.0 - a_b)
                e_refl[b] = er
                if er > e_max:
                    e_max = er
                s_sum = s_sum + s_b
                if s_b > s_max:
                    s_max = s_b
                if s_b < s_min:
                    s_min = s_b

            if e_max < e_stop:
                break

            # B. Diffuse rain (next-event estimation) for every visible microphone
            if s_max > 1.0e-6:
                for m in range(n_mics):
                    v = mic_positions[m] - hit_p
                    d_hm = wp.length(v)
                    if d_hm > 1.0e-5 and (cum_dist + d_hm) <= max_dist:
                        u_to_m = v / d_hm
                        cos_t = wp.dot(n_air, u_to_m)
                        if cos_t > 0.0:
                            sh_dist = d_hm - eps
                            occluded = int(0)
                            if sh_dist > 1.0e-5:
                                sh_hit, sh_m, sh_f, sh_t, sh_n = _query_scene_closest(
                                    room_mesh_id,
                                    has_robot,
                                    robot_mesh_id,
                                    robot_cx,
                                    robot_cy,
                                    robot_z0,
                                    robot_cos_y,
                                    robot_sin_y,
                                    robot_aabb_min,
                                    robot_aabb_max,
                                    p_off,
                                    u_to_m,
                                    sh_dist,
                                    hit_mesh,
                                    hit_face,
                                )
                                occluded = sh_hit
                            if occluded == 0:
                                ratio = r_recv / d_hm
                                if ratio >= 1.0:
                                    gamma = 1.0
                                else:
                                    gamma = 1.0 - wp.sqrt(wp.max(0.0, 1.0 - ratio * ratio))
                                doa_diff = -u_to_m
                                if use_analytic_dir != 0:
                                    p_m = mic_cardioid_p[m]
                                    g_m = p_m + (1.0 - p_m) * wp.dot(doa_diff, mic_dir_axes[m])
                                    dir_e = g_m * g_m
                                    d_idx = 0
                                else:
                                    dir_e = 1.0
                                    d_idx = _nearest_dir_bin(doa_diff, dir_vectors, n_dirs)
                                geom_weight = 2.0 * gamma * inv_r2 * cos_t * dir_e
                                t_arr = (cum_dist + d_hm) / c_sound
                                bin_idx = int(wp.floor(t_arr / hist_bin_size))
                                if bin_idx >= 0 and bin_idx < n_bins:
                                    base = ((m * n_dirs + d_idx) * n_bands) * n_bins + bin_idx
                                    for b in range(n_bands):
                                        s_b = mat_scattering[mat_id, b]
                                        if s_b > 0.0:
                                            wp.atomic_add(
                                                hist_out,
                                                base + b * n_bins,
                                                e_refl[b] * s_b * geom_weight,
                                            )

            # C. Unbiased per-band specular vs. Lambertian diffuse branch
            p_d = s_sum / float(n_bands)
            if s_max > 0.0 and s_min < 1.0:
                p_d = wp.clamp(p_d, 0.05, 0.95)

            for b in range(n_bands):
                energy[b] = e_refl[b]

            u_branch = wp.randf(rng)
            if p_d >= 1.0 or (p_d > 0.0 and u_branch < p_d):
                ray_d, rng = _sample_cosine_hemisphere(n_air, rng)
                for b in range(n_bands):
                    spec_weight[b] = 1.0
                last_was_diffuse = 1
                is_specular_chain = 0
            else:
                ray_d = wp.normalize(ray_d - n_air * (2.0 * wp.dot(ray_d, n_air)))
                inv_1mpd = 1.0 / (1.0 - p_d)
                for b in range(n_bands):
                    spec_weight[b] = (1.0 - mat_scattering[mat_id, b]) * inv_1mpd
                last_was_diffuse = 0

            ray_o = p_off
            last_mesh = hit_mesh
            last_face = hit_face

    _TRACE_KERNEL = trace_acoustic_rays_kernel
    _VALIDATE_ISM_KERNEL = validate_ism_paths_kernel
    _KERNELS_BUILT = True
    return _TRACE_KERNEL, _VALIDATE_ISM_KERNEL


def _get_or_build_robot_mesh(wp, robot_pkt: RobotMeshPacket, device: str):
    """Build or retrieve cached local-frame `wp.Mesh` for full CAD STL robot asset."""
    key = (str(device), robot_pkt.cache_key)
    cached = _WARP_ROBOT_MESH_CACHE.get(key)
    if cached is not None:
        return cached, True

    pts_wp = wp.array(robot_pkt.local_vertices, dtype=wp.vec3, device=device)
    idx_wp = wp.array(robot_pkt.local_indices.reshape(-1), dtype=wp.int32, device=device)
    mesh = wp.Mesh(points=pts_wp, indices=idx_wp)
    entry = (mesh, pts_wp, idx_wp, robot_pkt.cache_key)
    if len(_WARP_ROBOT_MESH_CACHE) >= 8:
        _WARP_ROBOT_MESH_CACHE.pop(next(iter(_WARP_ROBOT_MESH_CACHE)))
    _WARP_ROBOT_MESH_CACHE[key] = entry
    return entry, False


def _prepare_directional_setup(
    room: pra.Room, n_dirs: int, directivity_mode: str
) -> tuple[np.ndarray, list[dict[str, Any]], int, int, np.ndarray, np.ndarray]:
    """Prepare receiver directional arrays for either analytic CardioidFamily or Fibonacci grid.

    Returns `(dir_vecs_f32, rt_dir_responses, eff_n_dirs, use_analytic_dir, mic_axes_f32, mic_p_f32)`.
    """
    n_mics = int(room.mic_array.M) if room.mic_array is not None else 0
    if n_mics == 0:
        return (
            np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
            [],
            1,
            0,
            np.zeros((1, 3), dtype=np.float32),
            np.ones((1,), dtype=np.float32),
        )

    mic_dirs = list(room.mic_array.directivity)
    mic_all_omni = all(d is None for d in mic_dirs)
    mic_all_cardioid_or_omni = all(d is None or isinstance(d, CardioidFamily) for d in mic_dirs)

    if mic_all_omni:
        responses = [
            {"response": np.ones(1, dtype=np.float64), "is_impulse_response": False}
            for _ in range(n_mics)
        ]
        return (
            np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
            responses,
            1,
            0,
            np.broadcast_to(np.array([1.0, 0.0, 0.0], dtype=np.float32), (n_mics, 3)).copy(),
            np.ones((n_mics,), dtype=np.float32),
        )

    # Analytic CardioidFamily mode: exact continuous g(theta)^2 in kernel, n_dirs=1 (64x less VRAM)
    if directivity_mode == "analytic" and mic_all_cardioid_or_omni:
        axes = np.zeros((n_mics, 3), dtype=np.float32)
        ps = np.ones((n_mics,), dtype=np.float32)
        for m, d in enumerate(mic_dirs):
            if d is None:
                axes[m] = (1.0, 0.0, 0.0)
                ps[m] = 1.0
            else:
                az = float(d.get_azimuth(degrees=False))
                colat = float(d.get_colatitude(degrees=False))
                axes[m] = (
                    math.sin(colat) * math.cos(az),
                    math.sin(colat) * math.sin(az),
                    math.cos(colat),
                )
                ps[m] = float(d._p)
        responses = [
            {"response": np.ones(1, dtype=np.float64), "is_impulse_response": False}
            for _ in range(n_mics)
        ]
        return (
            np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
            responses,
            1,
            1,
            axes,
            ps,
        )

    # Fibonacci-sphere directional histogram mode (strict libroom parity & MeasuredDirectivity/HRTF)
    default_dirs = fibonacci_spherical_sampling(int(n_dirs)).T
    responses = []
    for directivity in mic_dirs:
        if directivity is None:
            responses.append(
                {
                    "response": np.ones(int(n_dirs), dtype=np.float64),
                    "is_impulse_response": False,
                }
            )
        elif isinstance(directivity, MeasuredDirectivity):
            dv = directivity.get_direction_vectors()
            responses.append(
                {
                    "response": directivity.get_response_cartesian(dv),
                    "is_impulse_response": directivity.is_impulse_response,
                }
            )
        else:
            responses.append(
                {
                    "response": directivity.get_response_cartesian(default_dirs),
                    "is_impulse_response": directivity.is_impulse_response,
                }
            )
    return (
        np.ascontiguousarray(default_dirs, dtype=np.float32),
        responses,
        int(n_dirs),
        0,
        np.broadcast_to(np.array([1.0, 0.0, 0.0], dtype=np.float32), (n_mics, 3)).copy(),
        np.ones((n_mics,), dtype=np.float32),
    )


class WarpBVHBackend:
    """NVIDIA Warp BVH acoustic ray tracer & standalone exact ISM (`warp-cpu` or `warp-gpu`)."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = str(device)
        self.name = "warp-gpu" if self.device.startswith("cuda") else "warp-cpu"

    def is_available(self) -> bool:
        try:
            wp = _ensure_warp_init()
            if self.device.startswith("cuda"):
                return bool(wp.is_cuda_available())
            return True
        except Exception:
            return False

    def compute_rir(
        self, scene_or_room: Any, config: BackendConfig | None = None
    ) -> TraceResult:
        wp = _ensure_warp_init()
        if self.device.startswith("cuda") and not wp.is_cuda_available():
            raise RuntimeError(
                f"Backend {self.name!r} requested device={self.device!r} but CUDA is not available."
            )

        cfg = config or BackendConfig()
        dev = cfg.device or self.device
        is_cuda = dev.startswith("cuda")

        room: pra.Room = (
            scene_or_room.room if hasattr(scene_or_room, "room") else scene_or_room
        )
        timings = TraceTimings()

        # 1. Pack unified room + full CAD STL robot geometry + planar walls for ISM
        pkt = pack_scene_geometry(
            scene_or_room, use_full_cad=bool(cfg.use_full_cad), verify_area=False
        )
        timings.geom_pack_ms = float(pkt.pack_time_ms)

        # Resolve simulation parameters
        n_rays = int(cfg.n_rays if cfg.n_rays is not None else room.rt_args.get("n_rays", 10000))
        r_recv = float(
            cfg.receiver_radius
            if cfg.receiver_radius is not None
            else room.rt_args.get("receiver_radius", 0.10)
        )
        hist_bin_size = float(
            cfg.hist_bin_size
            if cfg.hist_bin_size is not None
            else room.rt_args.get("hist_bin_size", 0.004)
        )
        time_thres = float(
            cfg.time_thres
            if cfg.time_thres is not None
            else room.rt_args.get("time_thres", 3.0)
        )
        energy_thres = float(
            cfg.energy_thres
            if cfg.energy_thres is not None
            else room.rt_args.get("energy_thres", 1e-6)
        )
        n_dirs_req = int(
            cfg.receiver_n_directions
            if cfg.receiver_n_directions is not None
            else room.rt_args.get("receiver_n_directions", 64)
        )
        max_order = int(cfg.max_order if cfg.max_order is not None else room.max_order)
        n_bands = int(pkt.n_bands)
        n_bins = max(1, int(math.ceil(time_thres / hist_bin_size)))
        max_dist = float(pkt.c * time_thres)

        if cfg.seed is not None:
            base_seed = int(cfg.seed)
        elif hasattr(scene_or_room, "spec") and hasattr(scene_or_room.spec, "seed"):
            base_seed = int(scene_or_room.spec.seed)
        else:
            base_seed = 42

        # 2. Build per-room BVH & fetch cached robot CAD BVH (shared by BOTH ISM & RT!)
        t_bvh0 = time.perf_counter()
        room_pts_wp = wp.array(pkt.room_mesh.vertices, dtype=wp.vec3, device=dev)
        room_idx_wp = wp.array(
            pkt.room_mesh.indices.reshape(-1), dtype=wp.int32, device=dev
        )
        room_mesh_wp = wp.Mesh(points=room_pts_wp, indices=room_idx_wp)
        room_mat_ids_wp = wp.array(pkt.room_mesh.tri_mat_ids, dtype=wp.int32, device=dev)
        room_wall_ids_wp = wp.array(pkt.room_mesh.tri_wall_ids, dtype=wp.int32, device=dev)

        robot_cache_hit = False
        if pkt.robot_mesh is not None and pkt.robot_mesh.n_triangles > 0:
            rob_entry, robot_cache_hit = _get_or_build_robot_mesh(wp, pkt.robot_mesh, dev)
            robot_mesh_wp = rob_entry[0]
            robot_mesh_id = robot_mesh_wp.id
            robot_mat_ids_wp = wp.array(
                pkt.robot_mesh.tri_mat_ids, dtype=wp.int32, device=dev
            )
            has_robot = 1
            robot_cx = float(pkt.robot_mesh.center_xy[0])
            robot_cy = float(pkt.robot_mesh.center_xy[1])
            robot_z0 = float(pkt.robot_mesh.z_offset)
            robot_cos_y = float(math.cos(pkt.robot_mesh.yaw_rad))
            robot_sin_y = float(math.sin(pkt.robot_mesh.yaw_rad))
            robot_aabb_min = wp.vec3(*pkt.robot_mesh.local_aabb_min.tolist())
            robot_aabb_max = wp.vec3(*pkt.robot_mesh.local_aabb_max.tolist())
        else:
            robot_mesh_id = wp.uint64(0)
            robot_mat_ids_wp = wp.zeros(1, dtype=wp.int32, device=dev)
            has_robot = 0
            robot_cx = 0.0
            robot_cy = 0.0
            robot_z0 = 0.0
            robot_cos_y = 1.0
            robot_sin_y = 0.0
            robot_aabb_min = wp.vec3(0.0, 0.0, 0.0)
            robot_aabb_max = wp.vec3(0.0, 0.0, 0.0)

        mat_abs_wp = wp.array(pkt.materials.absorption, dtype=wp.float32, device=dev)
        mat_scat_wp = wp.array(pkt.materials.scattering, dtype=wp.float32, device=dev)
        mat_flags_wp = wp.array(pkt.materials.flags, dtype=wp.uint32, device=dev)
        mic_pos_wp = wp.array(pkt.mic_positions, dtype=wp.vec3, device=dev)

        (
            dir_vecs_np,
            rt_dir_responses,
            eff_n_dirs,
            use_analytic_dir,
            mic_axes_np,
            mic_p_np,
        ) = _prepare_directional_setup(room, n_dirs_req, cfg.directivity_mode)
        dir_vecs_wp = wp.array(dir_vecs_np, dtype=wp.vec3, device=dev)
        mic_axes_wp = wp.array(mic_axes_np, dtype=wp.vec3, device=dev)
        mic_p_wp = wp.array(mic_p_np, dtype=wp.float32, device=dev)
        if is_cuda:
            wp.synchronize_device(dev)
        timings.bvh_build_ms = (time.perf_counter() - t_bvh0) * 1000.0

        trace_kernel, validate_ism_kernel = _get_kernels()

        # Separate first-time Warp JIT compilation time from steady-state trace time
        if dev not in _WARP_COMPILED_DEVICES:
            t_comp0 = time.perf_counter()
            wp.load_module(device=dev)
            if is_cuda:
                wp.synchronize_device(dev)
            timings.compile_cold_ms = (time.perf_counter() - t_comp0) * 1000.0
            _WARP_COMPILED_DEVICES.add(dev)

        n_mics = int(pkt.mic_positions.shape[0])
        n_srcs = int(pkt.source_positions.shape[0])
        fdl = int(pra.constants.get("frac_delay_length"))

        # 3. Standalone exact analytical ISM (orders 0..max_order) + Warp full-STL BVH validation
        ism_rirs: list[list[np.ndarray]] | None = None
        ism_total_valid = 0
        ism_total_cands = 0
        if max_order >= 0:
            t_ism0 = time.perf_counter()
            ism_rirs = [[] for _ in range(n_mics)]
            for s_idx in range(n_srcs):
                batch = enumerate_ism_candidates(
                    pkt.wall_planes,
                    pkt.source_positions[s_idx].astype(np.float64),
                    pkt.mic_positions.astype(np.float64),
                    max_order=min(max_order, 2),
                )
                ism_total_cands += batch.n_candidates
                if batch.n_candidates > 0:
                    out_valid_wp = wp.zeros(batch.n_candidates, dtype=wp.int32, device=dev)
                    wp.launch(
                        validate_ism_kernel,
                        dim=batch.n_candidates,
                        inputs=[
                            room_mesh_wp.id,
                            room_wall_ids_wp,
                            has_robot,
                            robot_mesh_id,
                            robot_cx,
                            robot_cy,
                            robot_z0,
                            robot_cos_y,
                            robot_sin_y,
                            robot_aabb_min,
                            robot_aabb_max,
                            wp.array(batch.order, dtype=wp.int32, device=dev),
                            wp.array(batch.p0, dtype=wp.vec3, device=dev),
                            wp.array(batch.p1, dtype=wp.vec3, device=dev),
                            wp.array(batch.p2, dtype=wp.vec3, device=dev),
                            wp.array(batch.p3, dtype=wp.vec3, device=dev),
                            wp.array(batch.n1, dtype=wp.vec3, device=dev),
                            wp.array(batch.n2, dtype=wp.vec3, device=dev),
                            wp.array(batch.w1_id, dtype=wp.int32, device=dev),
                            wp.array(batch.w2_id, dtype=wp.int32, device=dev),
                            batch.n_candidates,
                            out_valid_wp,
                        ],
                        device=dev,
                    )
                    if is_cuda:
                        wp.synchronize_device(dev)
                    valid_mask = out_valid_wp.numpy().astype(bool)
                else:
                    valid_mask = np.zeros((0,), dtype=bool)

                ism_total_valid += int(np.count_nonzero(valid_mask))
                src_ism_rirs = synthesize_ism_rirs_for_source(
                    batch,
                    valid_mask,
                    n_mics=n_mics,
                    mic_directivities=pkt.mic_directivities,
                    fs=pkt.fs,
                    c=pkt.c,
                    fdl=fdl,
                    octave_bands=room.octave_bands,
                    air_abs_coeffs=pkt.air_abs_coeffs,
                )
                for m in range(n_mics):
                    ism_rirs[m].append(src_ism_rirs[m])
            timings.ism_ms = (time.perf_counter() - t_ism0) * 1000.0

        # 4. Ray tracing kernel launch per source
        default_ray_dirs = np.ascontiguousarray(
            fibonacci_spherical_sampling(n_rays).T, dtype=np.float32
        )
        default_ray_dirs_wp = wp.array(default_ray_dirs, dtype=wp.vec3, device=dev)
        default_src_energies_wp = wp.array(
            np.ones((n_rays, n_bands), dtype=np.float32), dtype=wp.float32, device=dev
        )

        hist_flat_len = n_mics * eff_n_dirs * n_bands * n_bins
        hist_wp = wp.zeros(hist_flat_len, dtype=wp.float32, device=dev)
        rt_histograms: list[list[list[np.ndarray]]] = [[] for _ in range(n_mics)]

        t_rt0 = time.perf_counter()
        for s_idx in range(n_srcs):
            hist_wp.zero_()
            src_pos_wp = wp.vec3(*pkt.source_positions[s_idx].tolist())
            src_dir_obj = pkt.source_directivities[s_idx]
            if src_dir_obj is None:
                ray_dirs_wp = default_ray_dirs_wp
                src_en_wp = default_src_energies_wp
            else:
                sd, se = src_dir_obj.sample_rays(n_rays)
                se_b = np.broadcast_to(np.asarray(se, dtype=np.float32), (n_rays, n_bands))
                ray_dirs_wp = wp.array(
                    np.ascontiguousarray(sd, dtype=np.float32), dtype=wp.vec3, device=dev
                )
                src_en_wp = wp.array(np.ascontiguousarray(se_b), dtype=wp.float32, device=dev)

            src_seed = int((base_seed * 1000003 + s_idx * 9176 + 17) & 0x7FFFFFFF)
            wp.launch(
                trace_kernel,
                dim=n_rays,
                inputs=[
                    room_mesh_wp.id,
                    room_mat_ids_wp,
                    has_robot,
                    robot_mesh_id,
                    robot_mat_ids_wp,
                    robot_cx,
                    robot_cy,
                    robot_z0,
                    robot_cos_y,
                    robot_sin_y,
                    robot_aabb_min,
                    robot_aabb_max,
                    mat_abs_wp,
                    mat_scat_wp,
                    mat_flags_wp,
                    src_pos_wp,
                    ray_dirs_wp,
                    src_en_wp,
                    mic_pos_wp,
                    mic_axes_wp,
                    mic_p_wp,
                    use_analytic_dir,
                    n_mics,
                    dir_vecs_wp,
                    eff_n_dirs,
                    n_rays,
                    n_bands,
                    n_bins,
                    r_recv,
                    hist_bin_size,
                    float(pkt.c),
                    max_dist,
                    energy_thres,
                    int(cfg.max_bounces),
                    max_order,
                    src_seed,
                    hist_wp,
                ],
                device=dev,
            )
            if is_cuda:
                wp.synchronize_device(dev)

            hist_np = hist_wp.numpy().reshape(n_mics, eff_n_dirs, n_bands, n_bins)
            for m in range(n_mics):
                rt_histograms[m].append(
                    [hist_np[m, d].astype(np.float64, copy=True) for d in range(eff_n_dirs)]
                )

        timings.ray_trace_ms = (time.perf_counter() - t_rt0) * 1000.0

        if is_cuda:
            try:
                timings.peak_vram_mb = float(wp.get_mempool_used_mem_high(dev)) / (
                    1024.0 * 1024.0
                )
            except Exception:
                timings.peak_vram_mb = 0.0

        # 5. Synthesize time-domain RIRs via shared pra.compute_rt_rir + ISM merge + HPF
        t_syn0 = time.perf_counter()
        hbss = max(1, int(round(hist_bin_size * room.fs)))
        rirs = histograms_to_rirs(
            room,
            rt_histograms,
            rt_dir_responses,
            ism_rirs=ism_rirs,
            volume_m3=pkt.volume_m3,
            hist_bin_size=hist_bin_size,
            hist_bin_size_samples=hbss,
            apply_hpf=True,
        )
        timings.tail_synth_ms = (time.perf_counter() - t_syn0) * 1000.0

        # Populate pra.Room fields for downstream compatibility
        room.rt_histograms = rt_histograms
        room.rt_directional_responses = rt_dir_responses
        room.rir = rirs
        room.simulator_state["ism_done"] = max_order >= 0
        room.simulator_state["rt_done"] = True
        room.simulator_state["rir_done"] = True

        return TraceResult(
            rirs=rirs,
            rt_histograms=rt_histograms,
            rt_directional_responses=rt_dir_responses,
            timings=timings,
            metadata={
                "backend": self.name,
                "device": dev,
                "warp_version": str(getattr(wp, "__version__", "unknown")),
                "use_full_cad": bool(cfg.use_full_cad),
                "directivity_mode": "analytic" if use_analytic_dir else "fibonacci",
                "n_room_triangles": pkt.room_mesh.n_triangles,
                "n_cad_triangles": pkt.robot_mesh.n_triangles if pkt.robot_mesh else 0,
                "robot_bvh_cache_hit": robot_cache_hit,
                "n_rays": n_rays,
                "receiver_radius_m": r_recv,
                "time_thres_s": time_thres,
                "n_dirs": eff_n_dirs,
                "max_order": max_order,
                "ism_candidates": ism_total_cands,
                "ism_valid_paths": ism_total_valid,
            },
        )
