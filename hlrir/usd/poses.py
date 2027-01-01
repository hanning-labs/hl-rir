"""Multi-room robot pose sampling & Warp BVH source-visibility classification for USD scenes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from hlrir.envs.geometry import rot2d
from hlrir.envs.robot import (
    _compute_stl_ego_local_sources,
    _compute_stl_mic_local_coords,
    make_mic_directivity,
    resolve_robot_profile,
)
from hlrir.envs.stl_robot import RobotMeshAsset
from hlrir.sim.geometry import (
    FLAG_ANECHOIC_PORTAL,
    FLAG_TRANSMISSIVE_PORTAL,
    RobotMeshPacket,
)
from hlrir.sim.tracer import SceneTraceSession, _ensure_warp_init, _get_or_build_robot_mesh
from hlrir.usd.schema import CompiledAcousticScene


@dataclass
class RobotPoseSample:
    """One collision-free robot pose with surface-hugging CAD mic array & ego sources."""

    pose_id: int
    center_xy: tuple[float, float]
    yaw_rad: float
    floor_z: float
    level_id: int
    room: str
    mic_positions: np.ndarray  # (N, 3) float32
    mic_directivities: list[Any]
    layout: str
    directivity_pattern: str
    ring_radius: float | None
    ego_positions: np.ndarray  # (E, 3) float32
    ego_labels: list[str]
    z_clearance: float = 0.003
    form_factor: str = ""

    @property
    def z_offset(self) -> float:
        return float(self.floor_z + self.z_clearance)

    @property
    def mic_centroid(self) -> np.ndarray:
        return np.mean(self.mic_positions, axis=0).astype(np.float32)


def _mic_local_azimuths(local_xyz: np.ndarray, layout: str) -> list[float]:
    """Compute outward-facing local azimuth per mic matching `hlrir.envs.robot`."""
    n = len(local_xyz)
    if layout == "front_linear":
        return [0.0] * n
    if layout == "head_and_chest" and n >= 2:
        n_head = max(1, n // 2)
        ctr_h = np.mean(local_xyz[:n_head, :2], axis=0)
        az = [
            float(math.atan2(local_xyz[i, 1] - ctr_h[1], local_xyz[i, 0] - ctr_h[0]))
            for i in range(n_head)
        ]
        az.extend([0.0] * (n - n_head))
        return az
    ctr = np.mean(local_xyz[:, :2], axis=0)
    return [float(math.atan2(local_xyz[i, 1] - ctr[1], local_xyz[i, 0] - ctr[0])) for i in range(n)]


def sample_robot_poses(
    compiled: CompiledAcousticScene,
    *,
    n_poses: int,
    robot_asset: RobotMeshAsset,
    n_mics: int = 6,
    layout: str = "head_and_chest",
    directivity: str = "subcardioid",
    rng: np.random.Generator | None = None,
    min_pose_sep_m: float = 0.80,
    mic_offset_m: float = 0.015,
    preferred_clearance_m: float = 0.55,
    emitter_positions: np.ndarray | None = None,
    min_emitter_dist_m: float = 0.65,
    yaw_policy: str = "open_space",  # "open_space" | "uniform"
) -> list[RobotPoseSample]:
    """Sample spatially diverse, interior-weighted robot poses with wall-aware headings."""
    rng = rng if rng is not None else np.random.default_rng(42)
    if n_poses <= 0 or not compiled.levels:
        return []

    # Collect valid walkable cells across levels (level_id=0 in v1; multi-floor ready)
    cand_xy: list[np.ndarray] = []
    cand_z: list[np.ndarray] = []
    cand_lvl: list[np.ndarray] = []
    cand_room: list[list[str]] = []
    cand_clr: list[np.ndarray] = []
    for lv in compiled.levels:
        rr, cc = np.where(lv.walkable_mask)
        if rr.size == 0:
            continue
        xs = lv.grid_origin_xy[0] + (cc + 0.5) * lv.cell_size_m
        ys = lv.grid_origin_xy[1] + (rr + 0.5) * lv.cell_size_m
        cand_xy.append(np.column_stack([xs, ys]).astype(np.float64))
        cand_z.append(np.full(rr.size, lv.floor_z, dtype=np.float64))
        cand_lvl.append(np.full(rr.size, lv.level_id, dtype=np.int32))
        rids = lv.room_id_grid[rr, cc]
        cand_room.append(
            [lv.room_names[int(rid)] if 0 <= int(rid) < len(lv.room_names) else "unknown" for rid in rids]
        )
        cand_clr.append(lv.clearance_m[rr, cc].astype(np.float64))

    if not cand_xy:
        return []

    pts_xy = np.vstack(cand_xy)
    pts_z = np.concatenate(cand_z)
    pts_lvl = np.concatenate(cand_lvl)
    pts_clr = np.concatenate(cand_clr)
    pts_room = [r for grp in cand_room for r in grp]
    n_cands = len(pts_xy)

    # Resolve form-factor profile, native layout/directivity, and footprint clearance
    profile = resolve_robot_profile(robot_asset.name)
    eff_layout = (
        profile.default_3d_layout
        if (layout in ("auto", "3d") and profile is not None)
        else ("head_and_chest" if layout in ("auto", "3d") else layout)
    )
    eff_dir = (
        profile.default_directivity
        if (directivity == "auto" and profile is not None)
        else ("subcardioid" if directivity == "auto" else directivity)
    )
    placement_mode = profile.placement_mode if profile is not None else "floor"
    eff_pref_clr = (
        max(float(preferred_clearance_m), float(profile.min_clearance_m) + 0.12)
        if profile is not None
        else float(preferred_clearance_m)
    )

    # Emitter clearance filter: keep robot away from emitter anchors when possible
    if emitter_positions is not None and len(emitter_positions) > 0:
        em_xy = np.asarray(emitter_positions, dtype=np.float64).reshape(-1, 3)[:, :2]
        em_d2 = np.min(np.sum((pts_xy[:, None, :] - em_xy[None, :, :]) ** 2, axis=-1), axis=1)
        em_clear = em_d2 >= float(min_emitter_dist_m) ** 2
    else:
        em_clear = np.ones(n_cands, dtype=bool)
    pref_clr = pts_clr >= eff_pref_clr

    # Round-robin across rooms with clearance-weighted interior spacing (avoids dead-end corners)
    by_room: dict[str, np.ndarray] = {}
    for idx, rm in enumerate(pts_room):
        by_room.setdefault(rm, []).append(idx)  # type: ignore[arg-type]
    room_keys = sorted(by_room.keys())
    room_arrays = {k: np.asarray(v, dtype=np.int64) for k, v in by_room.items()}

    chosen_idx: list[int] = []
    min_sep2 = float(min_pose_sep_m) ** 2
    d2_all = np.full(n_cands, np.inf, dtype=np.float64)

    def _filter_pool(pool: np.ndarray, require_sep: bool) -> np.ndarray:
        sep_ok = (d2_all[pool] >= min_sep2) if require_sep else np.ones(len(pool), dtype=bool)
        for extra in (em_clear[pool] & pref_clr[pool], em_clear[pool], pref_clr[pool], np.ones(len(pool), dtype=bool)):
            sub = pool[sep_ok & extra]
            if sub.size > 0:
                return sub
        return np.zeros((0,), dtype=np.int64)

    for step in range(n_poses):
        rkey = room_keys[step % len(room_keys)]
        pool = room_arrays[rkey]
        if not chosen_idx:
            valid = _filter_pool(pool, require_sep=False)
            top_k = valid[np.argsort(-pts_clr[valid])[: max(1, min(64, len(valid) // 3))]]
            pick = int(rng.choice(top_k))
        else:
            valid = _filter_pool(pool, require_sep=True)
            if valid.size == 0:
                valid = _filter_pool(np.arange(n_cands, dtype=np.int64), require_sep=True)
            if valid.size == 0:
                pick = int(np.argmax(d2_all))
            else:
                # Cap distance reward at 3.0 m & weight by clearance^1.5 to stay in open interiors
                scores = np.minimum(np.sqrt(d2_all[valid]), 3.0) * (pts_clr[valid] ** 1.5)
                top_n = min(12, valid.size)
                top_pool = valid[np.argsort(-scores)[:top_n]]
                pick = int(rng.choice(top_pool))
        chosen_idx.append(pick)
        d2_new = np.sum((pts_xy - pts_xy[pick]) ** 2, axis=1)
        d2_all = np.minimum(d2_all, d2_new)

    # Precompute robot-local CAD mic & ego coordinates once (profile-aware)
    local_mics, ring_r = _compute_stl_mic_local_coords(robot_asset, n_mics, eff_layout, mic_offset_m)
    local_az = _mic_local_azimuths(local_mics, eff_layout)
    ego_local = _compute_stl_ego_local_sources(robot_asset, profile=profile)
    ego_labels = [lbl for lbl, _ in ego_local]
    ego_local_xyz = np.asarray([pos for _, pos in ego_local], dtype=np.float64)

    # Optional tabletop surfaces (table / desk / counter) for tabletop manipulators in USD scenes
    primary_floor_z = float(compiled.levels[0].floor_z)
    mean_ceil = max(2.2, float(compiled.qa.mean_ceiling_height_m))
    tabletop_anchors: list[tuple[float, float, float, str]] = []
    if placement_mode == "tabletop":
        for o in compiled.objects:
            if o.label not in ("table", "desk", "counter"):
                continue
            sx, sy = float(o.size[0]), float(o.size[1])
            top_z = float(o.bbox_max[2])
            rel_z = top_z - primary_floor_z
            if sx >= 0.35 and sy >= 0.35 and 0.50 <= rel_z <= 1.25 and (mean_ceil - rel_z) >= (robot_asset.height + 0.15):
                tabletop_anchors.append((float(o.center[0]), float(o.center[1]), rel_z + 0.005, o.room))

    # Subsample walkable points once for fast local open-sightline yaw estimation
    stride = max(1, n_cands // 1500)
    ref_xy = pts_xy[::stride]
    ref_clr = pts_clr[::stride]

    poses: list[RobotPoseSample] = []
    for pid, ci in enumerate(chosen_idx):
        if placement_mode == "tabletop" and pid < len(tabletop_anchors):
            cx, cy, z_clr, room_name = tabletop_anchors[pid]
            fz = primary_floor_z
            lvl_id = 0
        else:
            cx, cy = float(pts_xy[ci, 0]), float(pts_xy[ci, 1])
            fz = float(pts_z[ci])
            lvl_id = int(pts_lvl[ci])
            room_name = pts_room[ci]
            if placement_mode == "hover" and profile is not None:
                z_lo = float(profile.z_clearance_range[0])
                z_hi = min(4.5, max(z_lo, mean_ceil - robot_asset.height - 0.55))
                z_clr = float(rng.uniform(z_lo, z_hi)) if z_hi > z_lo + 1e-4 else z_lo
            elif placement_mode == "tabletop" and profile is not None:
                z_lo, z_hi = profile.z_clearance_range
                z_cap = max(0.003, mean_ceil - robot_asset.height - 0.25)
                z_clr = float(rng.uniform(min(z_lo, z_cap), min(z_hi, z_cap)))
            else:
                z_clr = 0.003

        z0 = fz + z_clr
        if yaw_policy == "open_space":
            diffs = ref_xy - np.array([cx, cy])
            d2_ref = np.einsum("ij,ij->i", diffs, diffs)
            near = (d2_ref > 0.04) & (d2_ref <= 6.25)  # 0.2..2.5 m neighborhood
            if np.any(near):
                w_near = ref_clr[near]
                open_vec = np.sum(diffs[near] * w_near[:, None], axis=0) / max(float(np.sum(w_near)), 1e-9)
                if float(np.linalg.norm(open_vec)) >= 0.18:
                    base_yaw = math.atan2(float(open_vec[1]), float(open_vec[0]))
                    yaw = base_yaw + float(rng.uniform(-math.radians(70.0), math.radians(70.0)))
                    yaw = math.atan2(math.sin(yaw), math.cos(yaw))
                else:
                    yaw = float(rng.uniform(-math.pi, math.pi))
            else:
                yaw = float(rng.uniform(-math.pi, math.pi))
        else:
            yaw = float(rng.uniform(-math.pi, math.pi))
        R = rot2d(yaw)

        m_xy = local_mics[:, :2] @ R.T + np.array([cx, cy])
        m_world = np.column_stack([m_xy, local_mics[:, 2] + z0]).astype(np.float32)
        m_dirs = [
            make_mic_directivity(eff_dir, azimuth_rad=yaw + az_i, colatitude_rad=math.pi / 2.0)
            for az_i in local_az
        ]

        e_xy = ego_local_xyz[:, :2] @ R.T + np.array([cx, cy])
        e_world = np.column_stack([e_xy, ego_local_xyz[:, 2] + z0]).astype(np.float32)

        poses.append(
            RobotPoseSample(
                pose_id=pid,
                center_xy=(cx, cy),
                yaw_rad=yaw,
                floor_z=fz,
                level_id=lvl_id,
                room=room_name,
                mic_positions=np.ascontiguousarray(m_world, dtype=np.float32),
                mic_directivities=m_dirs,
                layout=eff_layout,
                directivity_pattern=eff_dir,
                ring_radius=ring_r,
                ego_positions=np.ascontiguousarray(e_world, dtype=np.float32),
                ego_labels=list(ego_labels),
                z_clearance=float(z_clr),
                form_factor=robot_asset.name,
            )
        )
    return poses


_VIS_KERNEL_BUILT: bool = False
_VIS_KERNEL: Any = None


def _get_visibility_kernel():
    global _VIS_KERNEL_BUILT, _VIS_KERNEL
    if _VIS_KERNEL_BUILT:
        return _VIS_KERNEL

    wp = _ensure_warp_init()

    @wp.kernel
    def classify_visibility_kernel(
        room_mesh_id: wp.uint64,
        room_tri_mat_ids: wp.array(dtype=wp.int32),
        room_tri_obj_ids: wp.array(dtype=wp.int32),
        has_obj_ids: int,
        has_robot: int,
        robot_mesh_id: wp.uint64,
        robot_cx: float,
        robot_cy: float,
        robot_z0: float,
        robot_cos_y: float,
        robot_sin_y: float,
        mat_flags: wp.array(dtype=wp.uint32),
        mic_centroid: wp.vec3,
        src_positions: wp.array(dtype=wp.vec3),
        src_obj_ids: wp.array(dtype=wp.int32),
        n_srcs: int,
        out_hit_kind: wp.array(dtype=wp.int32),  # 0=los, 1=portal, 2=room_solid, 3=robot
        out_hit_obj: wp.array(dtype=wp.int32),
    ):
        tid = wp.tid()
        if tid >= n_srcs:
            return
        sp = src_positions[tid]
        v = sp - mic_centroid
        dist = wp.length(v)
        if dist <= 1.0e-4:
            out_hit_kind[tid] = 0
            out_hit_obj[tid] = -1
            return
        u = v / dist
        sobj = src_obj_ids[tid]
        cur_o = mic_centroid + u * 1.0e-3
        cur_max = dist - 2.0e-3
        t_accum = float(1.0e-3)

        # Check robot CAD first along full segment
        rob_t = cur_max + 1.0
        if has_robot != 0:
            dx0 = cur_o[0] - robot_cx
            dy0 = cur_o[1] - robot_cy
            dz0 = cur_o[2] - robot_z0
            o_loc = wp.vec3(robot_cos_y * dx0 + robot_sin_y * dy0, -robot_sin_y * dx0 + robot_cos_y * dy0, dz0)
            d_loc = wp.vec3(robot_cos_y * u[0] + robot_sin_y * u[1], -robot_sin_y * u[0] + robot_cos_y * u[1], u[2])
            qr = wp.mesh_query_ray(robot_mesh_id, o_loc, d_loc, cur_max)
            if qr.result:
                rob_t = qr.t

        for _retry in range(4):
            q = wp.mesh_query_ray(room_mesh_id, cur_o, u, cur_max)
            if not q.result:
                if rob_t < cur_max:
                    out_hit_kind[tid] = 3
                    out_hit_obj[tid] = -1
                else:
                    out_hit_kind[tid] = 0
                    out_hit_obj[tid] = -1
                return
            tot_t = t_accum + q.t
            oid = room_tri_obj_ids[q.face] if has_obj_ids != 0 else -1
            if sobj >= 0 and oid == sobj and (dist - tot_t) <= 0.15:
                step = q.t + 5.0e-5
                t_accum = t_accum + step
                cur_max = cur_max - step
                if cur_max <= 1.0e-4:
                    out_hit_kind[tid] = 0
                    out_hit_obj[tid] = -1
                    return
                cur_o = cur_o + u * step
                continue
            if rob_t < tot_t:
                out_hit_kind[tid] = 3
                out_hit_obj[tid] = -1
                return
            mf = mat_flags[room_tri_mat_ids[q.face]]
            if (mf & wp.uint32(FLAG_TRANSMISSIVE_PORTAL | FLAG_ANECHOIC_PORTAL)) != wp.uint32(0):
                out_hit_kind[tid] = 1
            else:
                out_hit_kind[tid] = 2
            out_hit_obj[tid] = oid
            return

        out_hit_kind[tid] = 0
        out_hit_obj[tid] = -1

    _VIS_KERNEL = classify_visibility_kernel
    _VIS_KERNEL_BUILT = True
    return _VIS_KERNEL


def classify_source_visibilities(
    session: SceneTraceSession,
    compiled: CompiledAcousticScene,
    mic_centroid: np.ndarray,
    source_positions: np.ndarray,
    source_obj_ids: np.ndarray | None = None,
    robot_mesh: RobotMeshPacket | None = None,
) -> list[dict[str, str]]:
    """Classify each `(mic_centroid -> source_pos)` path via Warp BVH raycast."""
    srcs = np.ascontiguousarray(source_positions, dtype=np.float32).reshape(-1, 3)
    n_srcs = int(srcs.shape[0])
    if n_srcs == 0:
        return []

    wp = session._wp
    dev = session.device
    vis_kernel = _get_visibility_kernel()

    if robot_mesh is not None and robot_mesh.n_triangles > 0:
        rob_entry, _ = _get_or_build_robot_mesh(wp, robot_mesh, dev)
        rob_id = rob_entry[0].id
        has_rob = 1
        rcx, rcy, rz0 = float(robot_mesh.center_xy[0]), float(robot_mesh.center_xy[1]), float(robot_mesh.z_offset)
        rcos, rsin = float(math.cos(robot_mesh.yaw_rad)), float(math.sin(robot_mesh.yaw_rad))
    else:
        rob_id = wp.uint64(0)
        has_rob = 0
        rcx = rcy = rz0 = 0.0
        rcos, rsin = 1.0, 0.0

    sobj = (
        np.ascontiguousarray(source_obj_ids, dtype=np.int32).reshape(n_srcs)
        if source_obj_ids is not None
        else np.full((n_srcs,), -1, dtype=np.int32)
    )
    out_kind_wp = wp.zeros(n_srcs, dtype=wp.int32, device=dev)
    out_obj_wp = wp.full(n_srcs, -1, dtype=wp.int32, device=dev)

    mc = np.asarray(mic_centroid, dtype=np.float32).reshape(3)
    wp.launch(
        vis_kernel,
        dim=n_srcs,
        inputs=[
            session._room_mesh_wp.id,
            session._room_mat_ids_wp,
            session._room_obj_ids_wp,
            1 if session._has_obj_ids else 0,
            has_rob,
            rob_id,
            rcx,
            rcy,
            rz0,
            rcos,
            rsin,
            session._mat_flags_wp,
            wp.vec3(*mc.tolist()),
            wp.array(srcs, dtype=wp.vec3, device=dev),
            wp.array(sobj, dtype=wp.int32, device=dev),
            n_srcs,
            out_kind_wp,
            out_obj_wp,
        ],
        device=dev,
    )
    if session.is_cuda:
        wp.synchronize_device(dev)

    kinds = out_kind_wp.numpy()
    objs = out_obj_wp.numpy()
    obj_by_id = {int(o.obj_id): o for o in compiled.objects}

    out: list[dict[str, str]] = []
    for i in range(n_srcs):
        k = int(kinds[i])
        oid = int(objs[i])
        if k == 0:
            out.append({"visibility": "los", "occluder": ""})
        elif k == 3:
            out.append({"visibility": "robot_occluded", "occluder": "robot"})
        elif k == 1:
            o = obj_by_id.get(oid)
            out.append({"visibility": "portal_coupled", "occluder": o.label if o else "portal"})
        else:
            o = obj_by_id.get(oid)
            if o is not None and o.role in ("furniture", "appliance", "fixture", "clutter"):
                out.append({"visibility": "furniture_occluded", "occluder": o.label})
            else:
                out.append({"visibility": "wall_nlos", "occluder": o.label if o else "wall"})
    return out
