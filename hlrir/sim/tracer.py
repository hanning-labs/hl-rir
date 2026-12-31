"""NVIDIA Warp (`warp-lang`) BVH acoustic ray tracer & exact ISM (`cpu` & `cuda`).

Implements:
  1. Standalone exact analytical Image Source Method (orders 0..max_order <= 2)
     validated with Warp BVH shadow/reflection rays against BOTH room walls AND
     all 393,270 full Unitree G1 CAD STL triangles.
  2. Simultaneous 8-band Schröder & Vorländer (2011) acoustic ray tracing with
     diffuse rain (next-event estimation), unbiased O(1)-variance frequency-
     dependent scattering, exact `1/d^2` energy normalization, and two-mesh BVH:
       - Per-room static `wp.Mesh` (world space, room shell + obstacles)
       - Cached local-frame full CAD robot `wp.Mesh` queried via rigid transform
         + local AABB slab rejection (zero per-room robot BVH rebuilds).
  3. Analytic `CardioidFamily` directivity mode (exact continuous `g(theta)^2`
     power weighting inside the kernel, 64x smaller histogram buffer, zero
     angular quantization) alongside 64-bin Fibonacci grid mode for
     `MeasuredDirectivity` / HRTF patterns.

Runs the exact same `@wp.kernel` source on `device="cpu"` and `device="cuda:0"`.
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

from hlrir.sim.config import SimConfig, TraceResult, TraceTimings, resolve_device
from hlrir.sim.geometry import (
    FLAG_ANECHOIC_PORTAL,
    FLAG_OPEN_SKY,
    FLAG_TRANSMISSIVE_PORTAL,
    MaterialTable,
    RobotMeshPacket,
    RoomMeshPacket,
    SceneGeometryPacket,
    WallPlaneTable,
    pack_scene_geometry,
)
from hlrir.sim.ism import (
    enumerate_ism_candidates,
    synthesize_ism_rirs_for_source,
)
from hlrir.sim.synthesis import histograms_to_rirs_from_packet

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
        room_tri_obj_ids: wp.array(dtype=wp.int32),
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
        ignore_obj_id: int,
        ignore_obj_max_t: float,
    ) -> tuple[int, int, int, float, wp.vec3]:
        cur_o = ray_o
        cur_max_t = max_t
        t_accum = float(0.0)
        for _retry in range(4):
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
            tot_t = t_accum + ht
            skip_face = hm == ignore_mesh and hf == ignore_face and tot_t < 1.0e-3
            skip_obj = (
                ignore_obj_id >= 0
                and hm == 0
                and room_tri_obj_ids[hf] == ignore_obj_id
                and tot_t <= ignore_obj_max_t
            )
            if skip_face or skip_obj:
                step = ht + 5.0e-5
                t_accum = t_accum + step
                cur_max_t = cur_max_t - step
                if cur_max_t <= 0.0:
                    return 0, -1, -1, max_t, wp.vec3(0.0, 0.0, 1.0)
                cur_o = cur_o + ray_d * step
                continue
            return 1, hm, hf, tot_t, hn
        return 0, -1, -1, max_t, wp.vec3(0.0, 0.0, 1.0)

    @wp.func
    def _trace_segment_transmissive(
        room_mesh_id: wp.uint64,
        room_tri_mat_ids: wp.array(dtype=wp.int32),
        room_tri_obj_ids: wp.array(dtype=wp.int32),
        has_robot: int,
        robot_mesh_id: wp.uint64,
        robot_cx: float,
        robot_cy: float,
        robot_z0: float,
        robot_cos_y: float,
        robot_sin_y: float,
        robot_aabb_min: wp.vec3,
        robot_aabb_max: wp.vec3,
        mat_transmission: wp.array2d(dtype=wp.float32),
        mat_flags: wp.array(dtype=wp.uint32),
        ray_o: wp.vec3,
        ray_d: wp.vec3,
        max_t: float,
        n_bands: int,
        ignore_mesh: int,
        ignore_face: int,
        ignore_obj_id: int,
        ignore_obj_near_end_dist: float,
        is_amp: int,
    ) -> tuple[int, vec8f]:
        """Trace shadow/visibility ray stepping across up to 4 transmissive/open portals."""
        trans = vec8f(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        cur_o = ray_o
        cur_max_t = max_t
        t_accum = float(0.0)
        cur_im = ignore_mesh
        cur_if = ignore_face
        for _step in range(5):
            hit, hm, hf, ht, hn = _query_scene_closest(
                room_mesh_id,
                room_tri_obj_ids,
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
                cur_im,
                cur_if,
                -1,
                0.0,
            )
            if hit == 0:
                return 0, trans
            tot_t = t_accum + ht
            if hm == 0:
                # Ignore emitter's own shell only near the source endpoint
                if (
                    ignore_obj_id >= 0
                    and room_tri_obj_ids[hf] == ignore_obj_id
                    and (max_t - tot_t) <= ignore_obj_near_end_dist
                ):
                    step = ht + 5.0e-5
                    t_accum = t_accum + step
                    cur_max_t = cur_max_t - step
                    if cur_max_t <= 1.0e-5:
                        return 0, trans
                    cur_o = cur_o + ray_d * step
                    cur_im = 0
                    cur_if = hf
                    continue

                m_id = room_tri_mat_ids[hf]
                m_flag = mat_flags[m_id]
                if (m_flag & wp.uint32(FLAG_ANECHOIC_PORTAL)) != wp.uint32(0):
                    step = ht + 5.0e-5
                    t_accum = t_accum + step
                    cur_max_t = cur_max_t - step
                    if cur_max_t <= 1.0e-5:
                        return 0, trans
                    cur_o = cur_o + ray_d * step
                    cur_im = 0
                    cur_if = hf
                    continue

                if (m_flag & wp.uint32(FLAG_TRANSMISSIVE_PORTAL)) != wp.uint32(0):
                    t_max = float(0.0)
                    for b in range(n_bands):
                        tb = wp.max(0.0, mat_transmission[m_id, b])
                        factor = wp.sqrt(tb) if is_amp != 0 else tb
                        trans[b] = trans[b] * factor
                        if trans[b] > t_max:
                            t_max = trans[b]
                    if t_max <= 1.0e-6:
                        return 1, trans
                    step = ht + 5.0e-5
                    t_accum = t_accum + step
                    cur_max_t = cur_max_t - step
                    if cur_max_t <= 1.0e-5:
                        return 0, trans
                    cur_o = cur_o + ray_d * step
                    cur_im = 0
                    cur_if = hf
                    continue

            return 1, trans
        return 1, trans

    @wp.func
    def _query_to_expected_wall(
        room_mesh_id: wp.uint64,
        room_tri_wall_ids: wp.array(dtype=wp.int32),
        room_tri_mat_ids: wp.array(dtype=wp.int32),
        room_tri_obj_ids: wp.array(dtype=wp.int32),
        has_robot: int,
        robot_mesh_id: wp.uint64,
        robot_cx: float,
        robot_cy: float,
        robot_z0: float,
        robot_cos_y: float,
        robot_sin_y: float,
        robot_aabb_min: wp.vec3,
        robot_aabb_max: wp.vec3,
        mat_transmission: wp.array2d(dtype=wp.float32),
        mat_flags: wp.array(dtype=wp.uint32),
        ray_o: wp.vec3,
        ray_d: wp.vec3,
        expected_d: float,
        tol: float,
        expected_w: int,
        n_bands: int,
        ignore_mesh: int,
        ignore_face: int,
    ) -> tuple[int, int, vec8f]:
        """Trace ISM bounce segment to expected wall, stepping across intervening portals."""
        trans = vec8f(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        cur_o = ray_o
        cur_max_t = expected_d + tol
        t_accum = float(0.0)
        cur_im = ignore_mesh
        cur_if = ignore_face
        for _step in range(4):
            hit, hm, hf, ht, hn = _query_scene_closest(
                room_mesh_id,
                room_tri_obj_ids,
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
                cur_im,
                cur_if,
                -1,
                0.0,
            )
            if hit == 0:
                return 0, -1, trans
            tot_t = t_accum + ht
            if hm == 0 and room_tri_wall_ids[hf] == expected_w and wp.abs(tot_t - expected_d) <= tol:
                return 1, hf, trans
            if hm == 0:
                m_id = room_tri_mat_ids[hf]
                m_flag = mat_flags[m_id]
                if (m_flag & wp.uint32(FLAG_ANECHOIC_PORTAL)) != wp.uint32(0):
                    step = ht + 5.0e-5
                    t_accum = t_accum + step
                    cur_max_t = cur_max_t - step
                    if cur_max_t <= 1.0e-5:
                        return 0, -1, trans
                    cur_o = cur_o + ray_d * step
                    cur_im = 0
                    cur_if = hf
                    continue
                if (m_flag & wp.uint32(FLAG_TRANSMISSIVE_PORTAL)) != wp.uint32(0):
                    t_max = float(0.0)
                    for b in range(n_bands):
                        trans[b] = trans[b] * wp.sqrt(wp.max(0.0, mat_transmission[m_id, b]))
                        if trans[b] > t_max:
                            t_max = trans[b]
                    if t_max <= 1.0e-6:
                        return 0, -1, trans
                    step = ht + 5.0e-5
                    t_accum = t_accum + step
                    cur_max_t = cur_max_t - step
                    if cur_max_t <= 1.0e-5:
                        return 0, -1, trans
                    cur_o = cur_o + ray_d * step
                    cur_im = 0
                    cur_if = hf
                    continue
            return 0, -1, trans
        return 0, -1, trans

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
        room_tri_mat_ids: wp.array(dtype=wp.int32),
        room_tri_obj_ids: wp.array(dtype=wp.int32),
        has_robot: int,
        robot_mesh_id: wp.uint64,
        robot_cx: float,
        robot_cy: float,
        robot_z0: float,
        robot_cos_y: float,
        robot_sin_y: float,
        robot_aabb_min: wp.vec3,
        robot_aabb_max: wp.vec3,
        mat_transmission: wp.array2d(dtype=wp.float32),
        mat_flags: wp.array(dtype=wp.uint32),
        n_bands: int,
        source_obj_id: int,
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
        out_trans_amp: wp.array2d(dtype=wp.float32),
    ):
        """Validate order 0/1/2 ISM paths against room bounds, portals & full CAD STL."""
        tid = wp.tid()
        if tid >= n_cands:
            return

        ord_k = cand_order[tid]
        p0 = cand_p0[tid]
        p1 = cand_p1[tid]
        self_excl = float(0.15)

        # Order 0: direct path p0 (mic) -> p1 (src)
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
                for b in range(n_bands):
                    out_trans_amp[tid, b] = 1.0
                return
            blk0, tr0 = _trace_segment_transmissive(
                room_mesh_id, room_tri_mat_ids, room_tri_obj_ids,
                has_robot, robot_mesh_id,
                robot_cx, robot_cy, robot_z0, robot_cos_y, robot_sin_y,
                robot_aabb_min, robot_aabb_max,
                mat_transmission, mat_flags,
                p0 + u01 * eps0, u01, sh_t, n_bands,
                -1, -1, source_obj_id, self_excl, 1,
            )
            if blk0 == 0:
                out_valid[tid] = 1
                for b in range(n_bands):
                    out_trans_amp[tid, b] = tr0[b]
            else:
                out_valid[tid] = 0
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

        # Exact dihedral corner-edge order-2 bounce (p1 == p2)
        if is_edge_bounce:
            tr_tot = vec8f(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
            n_edge = wp.normalize(n1 + cand_n2[tid])
            p_edge_air = p1 - n_edge * (2.0 * eps1)
            v_me = p_edge_air - p0
            d_me = wp.length(v_me)
            if d_me > 2.0 * eps1:
                u_me = v_me / d_me
                blk_me, tr_me = _trace_segment_transmissive(
                    room_mesh_id, room_tri_mat_ids, room_tri_obj_ids,
                    has_robot, robot_mesh_id,
                    robot_cx, robot_cy, robot_z0, robot_cos_y, robot_sin_y,
                    robot_aabb_min, robot_aabb_max,
                    mat_transmission, mat_flags,
                    p0, u_me, d_me - eps1, n_bands,
                    -1, -1, -1, 0.0, 1,
                )
                if blk_me != 0:
                    out_valid[tid] = 0
                    return
                for b in range(n_bands):
                    tr_tot[b] = tr_tot[b] * tr_me[b]
            p3 = cand_p3[tid]
            ve = p3 - p_edge_air
            de = wp.length(ve)
            if de > 2.0 * eps1:
                ue = ve / de
                blke, tre = _trace_segment_transmissive(
                    room_mesh_id, room_tri_mat_ids, room_tri_obj_ids,
                    has_robot, robot_mesh_id,
                    robot_cx, robot_cy, robot_z0, robot_cos_y, robot_sin_y,
                    robot_aabb_min, robot_aabb_max,
                    mat_transmission, mat_flags,
                    p_edge_air, ue, de - eps1, n_bands,
                    -1, -1, source_obj_id, self_excl, 1,
                )
                if blke != 0:
                    out_valid[tid] = 0
                    return
                for b in range(n_bands):
                    tr_tot[b] = tr_tot[b] * tre[b]
            out_valid[tid] = 1
            for b in range(n_bands):
                out_trans_amp[tid, b] = tr_tot[b]
            return

        tol1 = wp.max(2.0e-3, 2.0e-4 * d01)
        ok1, hf1, tr1 = _query_to_expected_wall(
            room_mesh_id, room_tri_wall_ids, room_tri_mat_ids, room_tri_obj_ids,
            has_robot, robot_mesh_id,
            robot_cx, robot_cy, robot_z0, robot_cos_y, robot_sin_y,
            robot_aabb_min, robot_aabb_max,
            mat_transmission, mat_flags,
            p0, u01, d01, tol1, cand_w1[tid], n_bands, -1, -1,
        )
        if ok1 == 0:
            out_valid[tid] = 0
            return

        p1_air = p1 - n1 * eps1

        # Order 1 final segment: p1_air -> p2 (src)
        if ord_k == 1:
            v12 = p2 - p1_air
            d12 = wp.length(v12)
            if d12 <= 2.0 * eps1:
                out_valid[tid] = 1
                for b in range(n_bands):
                    out_trans_amp[tid, b] = tr1[b]
                return
            u12 = v12 / d12
            blk2, tr2 = _trace_segment_transmissive(
                room_mesh_id, room_tri_mat_ids, room_tri_obj_ids,
                has_robot, robot_mesh_id,
                robot_cx, robot_cy, robot_z0, robot_cos_y, robot_sin_y,
                robot_aabb_min, robot_aabb_max,
                mat_transmission, mat_flags,
                p1_air, u12, d12 - eps1, n_bands,
                0, hf1, source_obj_id, self_excl, 1,
            )
            if blk2 == 0:
                out_valid[tid] = 1
                for b in range(n_bands):
                    out_trans_amp[tid, b] = tr1[b] * tr2[b]
            else:
                out_valid[tid] = 0
            return

        # Order 2 segment 2: p1_air -> p2 (must hit expected wall w2 at d12)
        v12 = p2 - p1_air
        d12 = wp.length(v12)
        if d12 <= 1.0e-5:
            out_valid[tid] = 0
            return
        u12 = v12 / d12
        tol2 = wp.max(2.0e-3, 2.0e-4 * d12)
        ok2, hf2, tr2 = _query_to_expected_wall(
            room_mesh_id, room_tri_wall_ids, room_tri_mat_ids, room_tri_obj_ids,
            has_robot, robot_mesh_id,
            robot_cx, robot_cy, robot_z0, robot_cos_y, robot_sin_y,
            robot_aabb_min, robot_aabb_max,
            mat_transmission, mat_flags,
            p1_air, u12, d12, tol2, cand_w2[tid], n_bands, 0, hf1,
        )
        if ok2 == 0:
            out_valid[tid] = 0
            return

        # Order 2 final segment: p2_air -> p3 (src)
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
            for b in range(n_bands):
                out_trans_amp[tid, b] = tr1[b] * tr2[b]
            return
        u23 = v23 / d23
        blk3, tr3 = _trace_segment_transmissive(
            room_mesh_id, room_tri_mat_ids, room_tri_obj_ids,
            has_robot, robot_mesh_id,
            robot_cx, robot_cy, robot_z0, robot_cos_y, robot_sin_y,
            robot_aabb_min, robot_aabb_max,
            mat_transmission, mat_flags,
            p2_air, u23, d23 - eps2, n_bands,
            0, hf2, source_obj_id, self_excl, 1,
        )
        if blk3 == 0:
            out_valid[tid] = 1
            for b in range(n_bands):
                out_trans_amp[tid, b] = tr1[b] * tr2[b] * tr3[b]
        else:
            out_valid[tid] = 0

    @wp.kernel
    def trace_acoustic_rays_kernel(
        room_mesh_id: wp.uint64,
        room_tri_mat_ids: wp.array(dtype=wp.int32),
        room_tri_obj_ids: wp.array(dtype=wp.int32),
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
        mat_transmission: wp.array2d(dtype=wp.float32),
        mat_flags: wp.array(dtype=wp.uint32),
        source_pos: wp.vec3,
        source_obj_id: int,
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

            cur_ignore_obj = source_obj_id if bounce == 0 else -1
            cur_ignore_max_t = float(0.15) if bounce == 0 else float(0.0)
            hit, hit_mesh, hit_face, hit_t, hit_n = _query_scene_closest(
                room_mesh_id,
                room_tri_obj_ids,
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
                cur_ignore_obj,
                cur_ignore_max_t,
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

            # One-way anechoic open portal: exiting rays escape, entering exterior rays pass through
            if (m_flag & wp.uint32(FLAG_ANECHOIC_PORTAL)) != wp.uint32(0):
                if wp.dot(n_u, ray_d) > 0.0:
                    break
                bounce = bounce - 1
                ray_o = hit_p + ray_d * eps
                last_mesh = hit_mesh
                last_face = hit_face
                continue

            p_off = hit_p + n_air * eps

            # Material absorption, reflection & optional transmission across bands
            is_tx_portal = (m_flag & wp.uint32(FLAG_TRANSMISSIVE_PORTAL)) != wp.uint32(0)
            e_refl = vec8f(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            e_trans = vec8f(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            e_refl_max = float(0.0)
            e_trans_max = float(0.0)
            r_sum = float(0.0)
            t_sum = float(0.0)
            s_sum = float(0.0)
            s_max = float(0.0)
            s_min = float(1.0)
            for b in range(n_bands):
                a_b = mat_absorption[mat_id, b]
                s_b = mat_scattering[mat_id, b]
                t_b = mat_transmission[mat_id, b] if is_tx_portal else float(0.0)
                r_b = wp.max(0.0, 1.0 - a_b - t_b)
                er = energy[b] * r_b
                et = energy[b] * t_b
                e_refl[b] = er
                e_trans[b] = et
                if er > e_refl_max:
                    e_refl_max = er
                if et > e_trans_max:
                    e_trans_max = et
                r_sum = r_sum + r_b
                t_sum = t_sum + t_b
                s_sum = s_sum + s_b
                if s_b > s_max:
                    s_max = s_b
                if s_b < s_min:
                    s_min = s_b

            if wp.max(e_refl_max, e_trans_max) < e_stop:
                break

            # B. Diffuse rain (next-event estimation) for every visible microphone
            if s_max > 1.0e-6 and e_refl_max >= e_stop:
                for m in range(n_mics):
                    v = mic_positions[m] - hit_p
                    d_hm = wp.length(v)
                    if d_hm > 1.0e-5 and (cum_dist + d_hm) <= max_dist:
                        u_to_m = v / d_hm
                        cos_t = wp.dot(n_air, u_to_m)
                        if cos_t > 0.0:
                            sh_dist = d_hm - eps
                            occluded = int(0)
                            nee_tr = vec8f(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
                            if sh_dist > 1.0e-5:
                                occluded, nee_tr = _trace_segment_transmissive(
                                    room_mesh_id,
                                    room_tri_mat_ids,
                                    room_tri_obj_ids,
                                    has_robot,
                                    robot_mesh_id,
                                    robot_cx,
                                    robot_cy,
                                    robot_z0,
                                    robot_cos_y,
                                    robot_sin_y,
                                    robot_aabb_min,
                                    robot_aabb_max,
                                    mat_transmission,
                                    mat_flags,
                                    p_off,
                                    u_to_m,
                                    sh_dist,
                                    n_bands,
                                    hit_mesh,
                                    hit_face,
                                    -1,
                                    0.0,
                                    0,
                                )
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
                                                e_refl[b] * s_b * nee_tr[b] * geom_weight,
                                            )

            # B2. Unbiased reflection vs. straight-through transmission on transmissive portals
            if is_tx_portal and t_sum > 1.0e-6:
                p_tx = t_sum / wp.max(r_sum + t_sum, 1.0e-8)
                if r_sum > 1.0e-6:
                    p_tx = wp.clamp(p_tx, 0.05, 0.95)
                u_tx = wp.randf(rng)
                if p_tx >= 1.0 or u_tx < p_tx:
                    inv_ptx = 1.0 / p_tx
                    tx_max = float(0.0)
                    for b in range(n_bands):
                        ev = e_trans[b] * inv_ptx
                        energy[b] = ev
                        if ev > tx_max:
                            tx_max = ev
                    if tx_max < e_stop:
                        break
                    bounce = bounce - 1
                    ray_o = hit_p - n_air * eps
                    last_mesh = hit_mesh
                    last_face = hit_face
                    continue
                inv_1mptx = 1.0 / (1.0 - p_tx)
                for b in range(n_bands):
                    e_refl[b] = e_refl[b] * inv_1mptx

            # C. Unbiased per-band specular vs. Lambertian diffuse branch
            p_d = s_sum / float(n_bands)
            if s_max > 0.0 and s_min < 1.0:
                p_d = wp.clamp(p_d, 0.05, 0.95)

            e_cont_max = float(0.0)
            for b in range(n_bands):
                energy[b] = e_refl[b]
                if e_refl[b] > e_cont_max:
                    e_cont_max = e_refl[b]
            if e_cont_max < e_stop:
                break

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
    mic_directivities: list[Any], n_dirs: int, directivity_mode: str
) -> tuple[np.ndarray, list[dict[str, Any]], int, int, np.ndarray, np.ndarray]:
    """Prepare receiver directional arrays for either analytic CardioidFamily or Fibonacci grid.

    Returns `(dir_vecs_f32, rt_dir_responses, eff_n_dirs, use_analytic_dir, mic_axes_f32, mic_p_f32)`.
    """
    n_mics = len(mic_directivities)
    if n_mics == 0:
        return (
            np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
            [],
            1,
            0,
            np.zeros((1, 3), dtype=np.float32),
            np.ones((1,), dtype=np.float32),
        )

    mic_dirs = list(mic_directivities)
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

    # Fibonacci-sphere directional histogram mode (MeasuredDirectivity / HRTF support)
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


class SceneTraceSession:
    """Resident Warp BVH session for tracing many robot poses/emitters in one static scene."""

    def __init__(
        self,
        *,
        room_mesh: RoomMeshPacket,
        wall_planes: WallPlaneTable,
        materials: MaterialTable,
        volume_m3: float,
        fs: int = 32000,
        c: float = 343.0,
        octave_bands: Any | None = None,
        air_abs_coeffs: np.ndarray | None = None,
        max_order: int = 2,
        rt_args: dict[str, Any] | None = None,
        device: str = "auto",
    ) -> None:
        self._wp = _ensure_warp_init()
        self.device = resolve_device(device)
        self.is_cuda = self.device.startswith("cuda")
        if self.is_cuda and not self._wp.is_cuda_available():
            raise RuntimeError(f"Requested CUDA device={self.device!r} but CUDA is not available.")

        self.room_mesh = room_mesh
        self.wall_planes = wall_planes
        self.materials = materials
        self.volume_m3 = float(volume_m3)
        self.fs = int(fs)
        self.c = float(c)
        self.max_order = int(max_order)
        self.rt_args = dict(rt_args or {})
        self.air_abs_coeffs = air_abs_coeffs
        self.n_bands = max(1, int(materials.n_bands))
        if octave_bands is None and self.n_bands > 1:
            from hlrir.envs.materials import make_octave_bands

            octave_bands = make_octave_bands(self.fs)
        self.octave_bands = octave_bands

        t0 = time.perf_counter()
        wp = self._wp
        dev = self.device
        self._room_pts_wp = wp.array(room_mesh.vertices, dtype=wp.vec3, device=dev)
        self._room_idx_wp = wp.array(room_mesh.indices.reshape(-1), dtype=wp.int32, device=dev)
        self._room_mesh_wp = wp.Mesh(points=self._room_pts_wp, indices=self._room_idx_wp)
        self._room_mat_ids_wp = wp.array(room_mesh.tri_mat_ids, dtype=wp.int32, device=dev)
        self._room_wall_ids_wp = wp.array(room_mesh.tri_wall_ids, dtype=wp.int32, device=dev)
        self._has_obj_ids = room_mesh.tri_obj_ids is not None
        self._room_obj_ids_wp = (
            wp.array(room_mesh.tri_obj_ids, dtype=wp.int32, device=dev)
            if room_mesh.tri_obj_ids is not None
            else wp.zeros(1, dtype=wp.int32, device=dev)
        )
        self._mat_abs_wp = wp.array(materials.absorption, dtype=wp.float32, device=dev)
        self._mat_scat_wp = wp.array(materials.scattering, dtype=wp.float32, device=dev)
        self._mat_trans_wp = wp.array(
            materials.effective_transmission(), dtype=wp.float32, device=dev
        )
        self._mat_flags_wp = wp.array(materials.flags, dtype=wp.uint32, device=dev)
        if self.is_cuda:
            wp.synchronize_device(dev)
        self.bvh_build_ms = (time.perf_counter() - t0) * 1000.0
        self._n_traces = 0

    @classmethod
    def from_packet(
        cls, packet: SceneGeometryPacket, *, device: str = "auto"
    ) -> "SceneTraceSession":
        return cls(
            room_mesh=packet.room_mesh,
            wall_planes=packet.wall_planes,
            materials=packet.materials,
            volume_m3=packet.volume_m3,
            fs=packet.fs,
            c=packet.c,
            octave_bands=packet.octave_bands,
            air_abs_coeffs=packet.air_abs_coeffs,
            max_order=packet.max_order,
            rt_args=packet.rt_args,
            device=device,
        )

    def trace(
        self,
        mic_positions: np.ndarray,
        source_positions: np.ndarray,
        *,
        robot_mesh: RobotMeshPacket | None = None,
        mic_directivities: list[Any] | None = None,
        source_directivities: list[Any] | None = None,
        source_obj_ids: np.ndarray | None = None,
        max_order: int | None = None,
        rt_args: dict[str, Any] | None = None,
        config: SimConfig | None = None,
        base_seed: int = 42,
        geom_pack_ms: float = 0.0,
    ) -> TraceResult:
        """Trace one `(mic_positions, source_positions, robot_mesh)` query against the resident BVH."""
        wp = self._wp
        dev = self.device
        cfg = config or SimConfig()
        rta = dict(self.rt_args)
        if rt_args:
            rta.update(rt_args)

        timings = TraceTimings(
            geom_pack_ms=float(geom_pack_ms),
            bvh_build_ms=self.bvh_build_ms if self._n_traces == 0 else 0.0,
        )
        self._n_traces += 1

        mics_f32 = np.ascontiguousarray(mic_positions, dtype=np.float32).reshape(-1, 3)
        srcs_f32 = np.ascontiguousarray(source_positions, dtype=np.float32).reshape(-1, 3)
        n_mics, n_srcs = int(mics_f32.shape[0]), int(srcs_f32.shape[0])
        mic_dirs = list(mic_directivities) if mic_directivities is not None else [None] * n_mics
        src_dirs = list(source_directivities) if source_directivities is not None else [None] * n_srcs
        src_objs = (
            np.asarray(source_obj_ids, dtype=np.int32).reshape(n_srcs)
            if (source_obj_ids is not None and self._has_obj_ids)
            else np.full((n_srcs,), -1, dtype=np.int32)
        )

        n_rays = int(cfg.n_rays if cfg.n_rays is not None else rta.get("n_rays", 10000))
        r_recv = float(
            cfg.receiver_radius if cfg.receiver_radius is not None else rta.get("receiver_radius", 0.10)
        )
        hist_bin_size = float(
            cfg.hist_bin_size if cfg.hist_bin_size is not None else rta.get("hist_bin_size", 0.004)
        )
        time_thres = float(
            cfg.time_thres if cfg.time_thres is not None else rta.get("time_thres", 3.0)
        )
        energy_thres = float(
            cfg.energy_thres if cfg.energy_thres is not None else rta.get("energy_thres", 1e-6)
        )
        n_dirs_req = int(
            cfg.receiver_n_directions
            if cfg.receiver_n_directions is not None
            else rta.get("receiver_n_directions", 64)
        )
        eff_max_order = int(
            cfg.max_order
            if cfg.max_order is not None
            else (max_order if max_order is not None else self.max_order)
        )
        n_bands = self.n_bands
        n_bins = max(1, int(math.ceil(time_thres / hist_bin_size)))
        max_dist = float(self.c * time_thres)
        seed_use = int(cfg.seed) if cfg.seed is not None else int(base_seed)

        # Attach cached robot CAD BLAS if present (zero rebuild across poses)
        robot_cache_hit = False
        if robot_mesh is not None and robot_mesh.n_triangles > 0:
            rob_entry, robot_cache_hit = _get_or_build_robot_mesh(wp, robot_mesh, dev)
            robot_mesh_id = rob_entry[0].id
            robot_mat_ids_wp = wp.array(robot_mesh.tri_mat_ids, dtype=wp.int32, device=dev)
            has_robot = 1
            robot_cx, robot_cy = float(robot_mesh.center_xy[0]), float(robot_mesh.center_xy[1])
            robot_z0 = float(robot_mesh.z_offset)
            robot_cos_y, robot_sin_y = float(math.cos(robot_mesh.yaw_rad)), float(math.sin(robot_mesh.yaw_rad))
            robot_aabb_min = wp.vec3(*robot_mesh.local_aabb_min.tolist())
            robot_aabb_max = wp.vec3(*robot_mesh.local_aabb_max.tolist())
        else:
            robot_mesh_id = wp.uint64(0)
            robot_mat_ids_wp = wp.zeros(1, dtype=wp.int32, device=dev)
            has_robot = 0
            robot_cx = robot_cy = robot_z0 = 0.0
            robot_cos_y, robot_sin_y = 1.0, 0.0
            robot_aabb_min = wp.vec3(0.0, 0.0, 0.0)
            robot_aabb_max = wp.vec3(0.0, 0.0, 0.0)

        mic_pos_wp = wp.array(mics_f32, dtype=wp.vec3, device=dev)
        (
            dir_vecs_np,
            rt_dir_responses,
            eff_n_dirs,
            use_analytic_dir,
            mic_axes_np,
            mic_p_np,
        ) = _prepare_directional_setup(mic_dirs, n_dirs_req, cfg.directivity_mode)
        dir_vecs_wp = wp.array(dir_vecs_np, dtype=wp.vec3, device=dev)
        mic_axes_wp = wp.array(mic_axes_np, dtype=wp.vec3, device=dev)
        mic_p_wp = wp.array(mic_p_np, dtype=wp.float32, device=dev)

        trace_kernel, validate_ism_kernel = _get_kernels()
        if dev not in _WARP_COMPILED_DEVICES:
            t_comp0 = time.perf_counter()
            wp.load_module(device=dev)
            if self.is_cuda:
                wp.synchronize_device(dev)
            timings.compile_cold_ms = (time.perf_counter() - t_comp0) * 1000.0
            _WARP_COMPILED_DEVICES.add(dev)

        fdl = int(pra.constants.get("frac_delay_length"))

        # 1. Exact analytical ISM (orders 0..eff_max_order) + Warp BVH validation
        ism_rirs: list[list[np.ndarray]] | None = None
        ism_total_valid = 0
        ism_total_cands = 0
        if eff_max_order >= 0:
            t_ism0 = time.perf_counter()
            ism_rirs = [[] for _ in range(n_mics)]
            for s_idx in range(n_srcs):
                batch = enumerate_ism_candidates(
                    self.wall_planes,
                    srcs_f32[s_idx].astype(np.float64),
                    mics_f32.astype(np.float64),
                    max_order=min(eff_max_order, 2),
                )
                ism_total_cands += batch.n_candidates
                if batch.n_candidates > 0:
                    out_valid_wp = wp.zeros(batch.n_candidates, dtype=wp.int32, device=dev)
                    out_trans_wp = wp.zeros((batch.n_candidates, n_bands), dtype=wp.float32, device=dev)
                    wp.launch(
                        validate_ism_kernel,
                        dim=batch.n_candidates,
                        inputs=[
                            self._room_mesh_wp.id,
                            self._room_wall_ids_wp,
                            self._room_mat_ids_wp,
                            self._room_obj_ids_wp,
                            has_robot,
                            robot_mesh_id,
                            robot_cx,
                            robot_cy,
                            robot_z0,
                            robot_cos_y,
                            robot_sin_y,
                            robot_aabb_min,
                            robot_aabb_max,
                            self._mat_trans_wp,
                            self._mat_flags_wp,
                            n_bands,
                            int(src_objs[s_idx]),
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
                            out_trans_wp,
                        ],
                        device=dev,
                    )
                    if self.is_cuda:
                        wp.synchronize_device(dev)
                    valid_mask = out_valid_wp.numpy().astype(bool)
                    trans_amp_np = out_trans_wp.numpy().astype(np.float64)
                else:
                    valid_mask = np.zeros((0,), dtype=bool)
                    trans_amp_np = None

                ism_total_valid += int(np.count_nonzero(valid_mask))
                src_ism_rirs = synthesize_ism_rirs_for_source(
                    batch,
                    valid_mask,
                    n_mics=n_mics,
                    mic_directivities=mic_dirs,
                    fs=self.fs,
                    c=self.c,
                    fdl=fdl,
                    octave_bands=self.octave_bands,
                    air_abs_coeffs=self.air_abs_coeffs,
                    trans_amp=trans_amp_np,
                )
                for m in range(n_mics):
                    ism_rirs[m].append(src_ism_rirs[m])
            timings.ism_ms = (time.perf_counter() - t_ism0) * 1000.0

        # 2. 8-band ray tracing kernel launch per source
        default_ray_dirs = np.ascontiguousarray(fibonacci_spherical_sampling(n_rays).T, dtype=np.float32)
        default_ray_dirs_wp = wp.array(default_ray_dirs, dtype=wp.vec3, device=dev)
        default_src_energies_wp = wp.array(
            np.ones((n_rays, n_bands), dtype=np.float32), dtype=wp.float32, device=dev
        )

        hist_wp = wp.zeros(n_mics * eff_n_dirs * n_bands * n_bins, dtype=wp.float32, device=dev)
        rt_histograms: list[list[list[np.ndarray]]] = [[] for _ in range(n_mics)]

        t_rt0 = time.perf_counter()
        for s_idx in range(n_srcs):
            hist_wp.zero_()
            src_pos_wp = wp.vec3(*srcs_f32[s_idx].tolist())
            src_dir_obj = src_dirs[s_idx]
            if src_dir_obj is None:
                ray_dirs_wp = default_ray_dirs_wp
                src_en_wp = default_src_energies_wp
            else:
                sd, se = src_dir_obj.sample_rays(n_rays)
                se_b = np.broadcast_to(np.asarray(se, dtype=np.float32), (n_rays, n_bands))
                ray_dirs_wp = wp.array(np.ascontiguousarray(sd, dtype=np.float32), dtype=wp.vec3, device=dev)
                src_en_wp = wp.array(np.ascontiguousarray(se_b), dtype=wp.float32, device=dev)

            src_seed = int((seed_use * 1000003 + s_idx * 9176 + 17) & 0x7FFFFFFF)
            wp.launch(
                trace_kernel,
                dim=n_rays,
                inputs=[
                    self._room_mesh_wp.id,
                    self._room_mat_ids_wp,
                    self._room_obj_ids_wp,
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
                    self._mat_abs_wp,
                    self._mat_scat_wp,
                    self._mat_trans_wp,
                    self._mat_flags_wp,
                    src_pos_wp,
                    int(src_objs[s_idx]),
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
                    float(self.c),
                    max_dist,
                    energy_thres,
                    int(cfg.max_bounces),
                    eff_max_order,
                    src_seed,
                    hist_wp,
                ],
                device=dev,
            )
            if self.is_cuda:
                wp.synchronize_device(dev)

            hist_np = hist_wp.numpy().reshape(n_mics, eff_n_dirs, n_bands, n_bins)
            for m in range(n_mics):
                rt_histograms[m].append(
                    [hist_np[m, d].astype(np.float64, copy=True) for d in range(eff_n_dirs)]
                )
        timings.ray_trace_ms = (time.perf_counter() - t_rt0) * 1000.0

        if self.is_cuda:
            try:
                timings.peak_vram_mb = float(wp.get_mempool_used_mem_high(dev)) / (1024.0 * 1024.0)
            except Exception:
                timings.peak_vram_mb = 0.0

        # 3. Synthesize time-domain RIRs via packet-native synthesis + ISM merge + HPF
        t_syn0 = time.perf_counter()
        hbss = max(1, int(round(hist_bin_size * self.fs)))
        rirs = histograms_to_rirs_from_packet(
            mic_positions=mics_f32,
            source_positions=srcs_f32,
            rt_histograms=rt_histograms,
            rt_directional_responses=rt_dir_responses,
            ism_rirs=ism_rirs,
            volume_m3=self.volume_m3,
            hist_bin_size=hist_bin_size,
            hist_bin_size_samples=hbss,
            c=self.c,
            fs=self.fs,
            octave_bands=self.octave_bands,
            air_abs_coeffs=self.air_abs_coeffs,
            apply_hpf=True,
        )
        timings.tail_synth_ms = (time.perf_counter() - t_syn0) * 1000.0

        return TraceResult(
            rirs=rirs,
            rt_histograms=rt_histograms,
            rt_directional_responses=rt_dir_responses,
            timings=timings,
            metadata={
                "device": dev,
                "warp_version": str(getattr(wp, "__version__", "unknown")),
                "directivity_mode": "analytic" if use_analytic_dir else "fibonacci",
                "n_room_triangles": self.room_mesh.n_triangles,
                "n_cad_triangles": robot_mesh.n_triangles if robot_mesh else 0,
                "robot_bvh_cache_hit": robot_cache_hit,
                "n_rays": n_rays,
                "receiver_radius_m": r_recv,
                "time_thres_s": time_thres,
                "n_dirs": eff_n_dirs,
                "max_order": eff_max_order,
                "ism_candidates": ism_total_cands,
                "ism_valid_paths": ism_total_valid,
            },
        )


def trace_scene(
    scene_or_room: Any,
    *,
    device: str = "auto",
    config: SimConfig | None = None,
) -> TraceResult:
    """Run exact order 0..2 ISM + 8-band Warp BVH RT on `EnvironmentScene`, `pra.Room`, or `SceneGeometryPacket`."""
    cfg = config or SimConfig()
    dev = cfg.device if cfg.device is not None else device

    if isinstance(scene_or_room, SceneGeometryPacket):
        pkt = scene_or_room
        room: pra.Room | None = None
        base_seed = 42
    else:
        room = scene_or_room.room if hasattr(scene_or_room, "room") else scene_or_room
        pkt = pack_scene_geometry(scene_or_room, verify_area=False)
        base_seed = (
            int(scene_or_room.spec.seed)
            if (hasattr(scene_or_room, "spec") and hasattr(scene_or_room.spec, "seed"))
            else 42
        )

    session = SceneTraceSession.from_packet(pkt, device=dev)
    res = session.trace(
        pkt.mic_positions,
        pkt.source_positions,
        robot_mesh=pkt.robot_mesh,
        mic_directivities=pkt.mic_directivities,
        source_directivities=pkt.source_directivities,
        source_obj_ids=pkt.source_obj_ids,
        max_order=pkt.max_order,
        rt_args=pkt.rt_args,
        config=cfg,
        base_seed=base_seed,
        geom_pack_ms=pkt.pack_time_ms,
    )

    if room is not None:
        room.rt_histograms = res.rt_histograms
        room.rt_directional_responses = res.rt_directional_responses
        room.rir = res.rirs
        room.simulator_state["ism_done"] = res.metadata["max_order"] >= 0
        room.simulator_state["rt_done"] = True
        room.simulator_state["rir_done"] = True

    return res
