"""Unified, deduplicated triangle & material packet extractor for NVIDIA Warp.

Converts either an `EnvironmentScene` or a raw `pyroomacoustics.Room` into a
flat, `float32`-packed `SceneGeometryPacket` with:
  1. Static room + obstacle triangles (`RoomMeshPacket`) triangulated via exact
     ear-clipping (handling concave 6-/12-vertex floor/ceiling polygons).
  2. Cached local-frame full CAD robot STL buffers (`RobotMeshPacket`, e.g.
     393,270 triangles for Unitree G1) paired with rigid pose `(center_xy,
     yaw_rad, z_offset)` so Warp can cache one `wp.Mesh` BLAS across all rooms.
  3. Compact per-material `(M, B)` absorption/scattering tables matching the
     room's exact resampled octave bands and H3/H6 open-boundary flags.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyroomacoustics as pra

from hlrir.envs.geometry import triangulate_polygon_3d

# Per-triangle / per-material bitflags
FLAG_NONE: int = 0
FLAG_ROOM_WALL: int = 1 << 0
FLAG_OBSTACLE: int = 1 << 1
FLAG_OPEN_SKY: int = 1 << 2
FLAG_OPEN_PORTAL: int = 1 << 3
FLAG_ROBOT_CAD: int = 1 << 4
FLAG_TRANSMISSIVE_PORTAL: int = 1 << 5
FLAG_DOUBLE_SIDED: int = 1 << 6
FLAG_NO_ISM: int = 1 << 7
FLAG_ANECHOIC_PORTAL: int = 1 << 8

_DARK_HINTS: frozenset[str] = frozenset({"black", "rubber", "dark"})


@dataclass
class MaterialTable:
    """Compact `(M, B)` float32 acoustic surface absorption, scattering & transmission table."""

    absorption: np.ndarray  # (M, B) float32 in [0, 1]
    scattering: np.ndarray  # (M, B) float32 in [0, 1]
    flags: np.ndarray  # (M,) uint32
    names: list[str] = field(default_factory=list)
    transmission: np.ndarray | None = None  # optional (M, B) float32 energy transmission in [0, 1 - alpha]

    @property
    def n_materials(self) -> int:
        return int(self.absorption.shape[0])

    @property
    def n_bands(self) -> int:
        return int(self.absorption.shape[1]) if self.absorption.ndim == 2 else 0

    def effective_transmission(self) -> np.ndarray:
        """Return contiguous `(M, B)` float32 energy transmission clipped to `[0, 1 - alpha]`."""
        if self.transmission is None:
            return np.zeros_like(self.absorption, dtype=np.float32)
        t = np.asarray(self.transmission, dtype=np.float32)
        if t.shape != self.absorption.shape:
            raise ValueError(
                f"MaterialTable.transmission shape {t.shape} != absorption shape {self.absorption.shape}"
            )
        return np.ascontiguousarray(
            np.clip(t, 0.0, np.maximum(0.0, 1.0 - self.absorption)), dtype=np.float32
        )


@dataclass
class RoomMeshPacket:
    """World-space triangulated static room shell and architectural obstacles."""

    vertices: np.ndarray  # (V, 3) float32
    indices: np.ndarray  # (T, 3) int32
    normals: np.ndarray  # (T, 3) float32 (air-outward convention)
    tri_mat_ids: np.ndarray  # (T,) int32 -> MaterialTable row
    tri_flags: np.ndarray  # (T,) uint32
    tri_wall_ids: np.ndarray  # (T,) int32 -> ISM plane/wall patch id (-1 for non-ISM clutter)
    tri_obj_ids: np.ndarray | None = None  # optional (T,) int32 semantic object id (-1 untagged)

    @property
    def n_triangles(self) -> int:
        return int(self.indices.shape[0])

    @property
    def tri_plane_ids(self) -> np.ndarray:
        """Alias for `tri_wall_ids` (ISM planar patch id per triangle, -1 if excluded)."""
        return self.tri_wall_ids


@dataclass
class RobotMeshPacket:
    """Local-frame full CAD STL robot mesh + rigid world placement for cached BLAS."""

    name: str
    cache_key: tuple[str, str, int, tuple[float, float, float], tuple[float, float, float]]
    local_vertices: np.ndarray  # (3*T, 3) float32
    local_indices: np.ndarray  # (T, 3) int32
    tri_mat_ids: np.ndarray  # (T,) int32 -> MaterialTable row
    center_xy: tuple[float, float]
    yaw_rad: float
    z_offset: float
    local_aabb_min: np.ndarray  # (3,) float32
    local_aabb_max: np.ndarray  # (3,) float32
    part_names: list[str] = field(default_factory=list)

    @property
    def n_triangles(self) -> int:
        return int(self.local_indices.shape[0])


@dataclass
class WallPlaneTable:
    """Planar wall metadata for standalone exact analytical ISM (orders 0..2)."""

    wall_ids: np.ndarray  # (W,) int32 -> original room.walls index (matches RoomMeshPacket.tri_wall_ids)
    origins: np.ndarray  # (W, 3) float64 -> corners[0]
    normals: np.ndarray  # (W, 3) float64 -> unit air-outward normal (pointing INTO solid)
    aabb_min: np.ndarray  # (W, 3) float64
    aabb_max: np.ndarray  # (W, 3) float64
    damping_amp: np.ndarray  # (W, B) float64 -> sqrt((1 - alpha_b) * (1 - s_b))
    is_open_sky: np.ndarray  # (W,) bool

    @property
    def n_walls(self) -> int:
        return int(self.wall_ids.shape[0])


@dataclass
class SceneGeometryPacket:
    """Complete backend-ready geometric, material, and acoustic packet."""

    room_mesh: RoomMeshPacket
    robot_mesh: RobotMeshPacket | None
    wall_planes: WallPlaneTable
    materials: MaterialTable
    mic_positions: np.ndarray  # (N_m, 3) float32
    mic_directivities: list[Any]  # pra directivity objects or None, len N_m
    mic_directivity_meta: list[dict[str, Any]] | None
    source_positions: np.ndarray  # (N_s, 3) float32
    source_directivities: list[Any]
    octave_band_centers: np.ndarray  # (B,) float32
    air_abs_coeffs: np.ndarray | None  # (B,) float32 or None
    volume_m3: float
    c: float
    fs: int
    max_order: int
    is_semi_outdoor: bool
    rt_args: dict[str, Any]
    pack_time_ms: float = 0.0
    source_obj_ids: np.ndarray | None = None  # optional (N_s,) int32 for bounce-0 self-exclusion
    octave_bands: Any | None = None  # AntoniOctaveFilterBank when n_bands > 1

    @property
    def total_triangles(self) -> int:
        return self.room_mesh.n_triangles + (
            self.robot_mesh.n_triangles if self.robot_mesh is not None else 0
        )

    @property
    def n_bands(self) -> int:
        return self.materials.n_bands

    @classmethod
    def from_scene(
        cls,
        scene_or_room: Any,
        *,
        verify_area: bool = True,
    ) -> "SceneGeometryPacket":
        """Extract a deduplicated `SceneGeometryPacket` from `EnvironmentScene` or `pra.Room`."""
        return pack_scene_geometry(scene_or_room, verify_area=verify_area)

    @classmethod
    def from_mesh(cls, **kwargs: Any) -> "SceneGeometryPacket":
        """Build a mesh-first `SceneGeometryPacket` directly from triangles and materials."""
        return build_mesh_scene_packet(**kwargs)


_LOCAL_ROBOT_BUFFER_CACHE: dict[
    tuple[str, str, int, tuple[float, float, float], tuple[float, float, float]],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
] = {}


def _cached_local_robot_buffers(
    cache_key: tuple[str, str, int, tuple[float, float, float], tuple[float, float, float]],
    asset: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack and cache `(local_verts, local_indices, is_dark_tri, aabb_min, aabb_max)` once per asset."""
    cached = _LOCAL_ROBOT_BUFFER_CACHE.get(cache_key)
    if cached is not None:
        return cached
    tris_f32, part_ids, hints = asset.full_triangles_with_parts(dtype=np.float32)
    n_tris = int(tris_f32.shape[0])
    local_verts = np.ascontiguousarray(tris_f32.reshape(n_tris * 3, 3), dtype=np.float32)
    local_indices = np.arange(n_tris * 3, dtype=np.int32).reshape(n_tris, 3)
    part_is_dark = np.array([h in _DARK_HINTS for h in hints], dtype=bool)
    is_dark_tri = part_is_dark[part_ids] if n_tris > 0 else np.zeros((0,), dtype=bool)
    if n_tris > 0:
        aabb_min = np.min(local_verts, axis=0).astype(np.float32)
        aabb_max = np.max(local_verts, axis=0).astype(np.float32)
    else:
        aabb_min = np.zeros(3, dtype=np.float32)
        aabb_max = np.zeros(3, dtype=np.float32)
    res = (local_verts, local_indices, is_dark_tri, aabb_min, aabb_max)
    if len(_LOCAL_ROBOT_BUFFER_CACHE) >= 16:
        _LOCAL_ROBOT_BUFFER_CACHE.pop(next(iter(_LOCAL_ROBOT_BUFFER_CACHE)))
    _LOCAL_ROBOT_BUFFER_CACHE[cache_key] = res
    return res


def _detect_n_bands(room: pra.Room) -> tuple[int, np.ndarray]:
    if getattr(room, "is_multi_band", False) and getattr(room, "octave_bands", None) is not None:
        centers = np.asarray(room.octave_bands.centers, dtype=np.float32)
        return int(centers.size), centers
    if room.walls:
        n_b = int(np.atleast_1d(room.walls[0].absorption).size)
        return n_b, np.zeros((n_b,), dtype=np.float32)
    return 1, np.zeros((1,), dtype=np.float32)


def _pad_or_tile_coeffs(arr: Any, n_bands: int) -> np.ndarray:
    a = np.atleast_1d(np.asarray(arr, dtype=np.float32)).reshape(-1)
    if a.size == n_bands:
        return a
    if a.size == 1:
        return np.full((n_bands,), float(a[0]), dtype=np.float32)
    raise ValueError(f"Expected material with 1 or {n_bands} bands, got {a.size}")


def pack_scene_geometry(
    scene_or_room: Any,
    *,
    verify_area: bool = True,
) -> SceneGeometryPacket:
    """Build a deduplicated `SceneGeometryPacket` from an `EnvironmentScene` or `pra.Room`."""
    t0 = time.perf_counter()

    if hasattr(scene_or_room, "room") and hasattr(scene_or_room, "spec"):
        room: pra.Room = scene_or_room.room
        spec = scene_or_room.spec
        wall_tags = list(spec.wall_tags)
        robot_spec = spec.robot_mesh
        is_semi_outdoor = bool(spec.is_semi_outdoor)
        mic_dir_meta = (
            list(spec.mic_array.directivities)
            if (spec.mic_array is not None and spec.mic_array.directivities is not None)
            else None
        )
    else:
        room = scene_or_room
        spec = None
        wall_tags = []
        robot_spec = None
        is_semi_outdoor = False
        mic_dir_meta = None

    has_cad_robot = bool(
        robot_spec is not None and getattr(robot_spec, "asset", None) is not None
    )
    n_bands, band_centers = _detect_n_bands(room)
    tag_by_idx = {int(t.wall_index): t for t in wall_tags}

    # Material deduplication table (rounded key -> mat_id)
    mat_abs_list: list[np.ndarray] = []
    mat_scat_list: list[np.ndarray] = []
    mat_flags_list: list[int] = []
    mat_names_list: list[str] = []
    mat_lookup: dict[tuple[bytes, bytes, int], int] = {}

    def _intern_material(
        abs_c: np.ndarray, scat_c: np.ndarray, flag: int, name: str
    ) -> int:
        a_f32 = _pad_or_tile_coeffs(abs_c, n_bands)
        s_f32 = _pad_or_tile_coeffs(scat_c, n_bands)
        key = (a_f32.tobytes(), s_f32.tobytes(), int(flag))
        existing = mat_lookup.get(key)
        if existing is not None:
            return existing
        mid = len(mat_abs_list)
        mat_abs_list.append(a_f32)
        mat_scat_list.append(s_f32)
        mat_flags_list.append(int(flag))
        mat_names_list.append(str(name))
        mat_lookup[key] = mid
        return mid

    # 1. Static room shell + architectural obstacles
    verts_chunks: list[np.ndarray] = []
    idx_chunks: list[np.ndarray] = []
    norm_chunks: list[np.ndarray] = []
    mat_chunks: list[np.ndarray] = []
    flag_chunks: list[np.ndarray] = []
    wall_id_chunks: list[np.ndarray] = []
    v_offset = 0

    wp_wall_ids: list[int] = []
    wp_origins: list[np.ndarray] = []
    wp_normals: list[np.ndarray] = []
    wp_aabb_min: list[np.ndarray] = []
    wp_aabb_max: list[np.ndarray] = []
    wp_damp: list[np.ndarray] = []
    wp_open_sky: list[bool] = []

    for wi, wall in enumerate(room.walls):
        tag = tag_by_idx.get(wi)
        role = tag.role if tag is not None else ""

        corners = np.asarray(wall.corners, dtype=np.float64).T  # (K, 3)
        w_normal = np.asarray(wall.normal, dtype=np.float64).reshape(3)
        n_norm = float(np.linalg.norm(w_normal))
        if n_norm > 1e-12:
            w_normal = w_normal / n_norm

        local_tris = triangulate_polygon_3d(corners, w_normal)
        if len(local_tris) == 0:
            continue

        # Enforce triangle winding aligns with wall.normal (air-outward)
        v0 = corners[local_tris[:, 0]]
        v1 = corners[local_tris[:, 1]]
        v2 = corners[local_tris[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        flip = np.einsum("ij,j->i", cross, w_normal) < 0.0
        if np.any(flip):
            local_tris = local_tris.copy()
            local_tris[flip] = local_tris[flip][:, [0, 2, 1]]

        if verify_area and len(corners) > 3:
            tri_area = float(0.5 * np.sum(np.linalg.norm(cross, axis=1)))
            wall_area = float(wall.area())
            if abs(tri_area - wall_area) > max(1e-4, 1e-3 * wall_area):
                raise ValueError(
                    f"Triangulation area mismatch on wall {wi} ({wall.name}): "
                    f"tri_area={tri_area:.6f} vs wall_area={wall_area:.6f}"
                )

        abs_c = np.atleast_1d(np.asarray(wall.absorption, dtype=np.float32))
        scat_c = np.atleast_1d(np.asarray(wall.scatter, dtype=np.float32))
        if role == "open_sky" or (tag is not None and tag.is_open and float(np.min(abs_c)) >= 0.999):
            w_flag = FLAG_OPEN_SKY
        elif role == "open_portal":
            w_flag = FLAG_OPEN_PORTAL
        elif (tag is not None and tag.obstacle_name is not None) or role in (
            "obstacle",
            "robot_chassis",
            "robot_turret",
        ):
            w_flag = FLAG_OBSTACLE
        else:
            w_flag = FLAG_ROOM_WALL

        m_name = tag.material_name if tag is not None else str(getattr(wall, "name", f"wall_{wi}"))
        mat_id = _intern_material(abs_c, scat_c, w_flag, m_name)

        n_t = int(local_tris.shape[0])
        verts_chunks.append(corners.astype(np.float32))
        idx_chunks.append((local_tris + v_offset).astype(np.int32))
        norm_chunks.append(np.broadcast_to(w_normal.astype(np.float32), (n_t, 3)).copy())
        mat_chunks.append(np.full((n_t,), mat_id, dtype=np.int32))
        flag_chunks.append(np.full((n_t,), w_flag, dtype=np.uint32))
        wall_id_chunks.append(np.full((n_t,), wi, dtype=np.int32))
        v_offset += int(corners.shape[0])

        # Record planar wall metadata for standalone exact ISM (orders 0..2)
        a_f64 = _pad_or_tile_coeffs(abs_c, n_bands).astype(np.float64)
        s_f64 = _pad_or_tile_coeffs(scat_c, n_bands).astype(np.float64)
        damp_amp = np.sqrt(np.maximum(0.0, (1.0 - a_f64) * (1.0 - s_f64)))
        wp_wall_ids.append(int(wi))
        wp_origins.append(corners[0].copy())
        wp_normals.append(w_normal.copy())
        wp_aabb_min.append(np.min(corners, axis=0))
        wp_aabb_max.append(np.max(corners, axis=0))
        wp_damp.append(damp_amp)
        wp_open_sky.append(bool(w_flag == FLAG_OPEN_SKY))

    if verts_chunks:
        room_mesh = RoomMeshPacket(
            vertices=np.ascontiguousarray(np.vstack(verts_chunks), dtype=np.float32),
            indices=np.ascontiguousarray(np.vstack(idx_chunks), dtype=np.int32),
            normals=np.ascontiguousarray(np.vstack(norm_chunks), dtype=np.float32),
            tri_mat_ids=np.ascontiguousarray(np.concatenate(mat_chunks), dtype=np.int32),
            tri_flags=np.ascontiguousarray(np.concatenate(flag_chunks), dtype=np.uint32),
            tri_wall_ids=np.ascontiguousarray(np.concatenate(wall_id_chunks), dtype=np.int32),
        )
    else:
        room_mesh = RoomMeshPacket(
            vertices=np.zeros((0, 3), dtype=np.float32),
            indices=np.zeros((0, 3), dtype=np.int32),
            normals=np.zeros((0, 3), dtype=np.float32),
            tri_mat_ids=np.zeros((0,), dtype=np.int32),
            tri_flags=np.zeros((0,), dtype=np.uint32),
            tri_wall_ids=np.zeros((0,), dtype=np.int32),
        )

    # 2. Cached full CAD robot STL mesh (local frame + rigid pose)
    robot_packet: RobotMeshPacket | None = None
    if has_cad_robot and robot_spec is not None:
        asset = robot_spec.asset
        cache_key = (
            str(asset.source_path),
            str(asset.keyframe),
            int(asset.total_triangles),
            tuple(round(float(v), 6) for v in asset.bounds_min),
            tuple(round(float(v), 6) for v in asset.bounds_max),
        )
        local_verts, local_indices, is_dark_tri, aabb_min, aabb_max = _cached_local_robot_buffers(
            cache_key, asset
        )

        # Resolve exact per-group robot materials from RobotMeshSpec.part_materials
        pm = getattr(robot_spec, "part_materials", None) or {}
        if "metal" in pm and "dark" in pm:
            metal_abs = np.asarray(pm["metal"]["absorption"], dtype=np.float32)
            metal_scat = np.asarray(pm["metal"]["scattering"], dtype=np.float32)
            dark_abs = np.asarray(pm["dark"]["absorption"], dtype=np.float32)
            dark_scat = np.asarray(pm["dark"]["scattering"], dtype=np.float32)
        else:
            metal_abs = np.full((n_bands,), 0.06, dtype=np.float32)
            metal_scat = np.full((n_bands,), 0.25, dtype=np.float32)
            dark_abs = np.full((n_bands,), 0.09, dtype=np.float32)
            dark_scat = np.full((n_bands,), 0.30, dtype=np.float32)

        mat_metal_id = _intern_material(
            metal_abs, metal_scat, FLAG_ROBOT_CAD, "robot_chassis_metal"
        )
        mat_dark_id = _intern_material(
            dark_abs, dark_scat, FLAG_ROBOT_CAD, "robot_rubber_tire"
        )
        tri_mat_ids = np.where(is_dark_tri, mat_dark_id, mat_metal_id).astype(np.int32)

        robot_packet = RobotMeshPacket(
            name=str(robot_spec.name),
            cache_key=cache_key,
            local_vertices=local_verts,
            local_indices=local_indices,
            tri_mat_ids=tri_mat_ids,
            center_xy=(float(robot_spec.center_xy[0]), float(robot_spec.center_xy[1])),
            yaw_rad=float(robot_spec.yaw_rad),
            z_offset=float(robot_spec.z_offset),
            local_aabb_min=aabb_min,
            local_aabb_max=aabb_max,
            part_names=list(robot_spec.part_names),
        )

    materials = MaterialTable(
        absorption=np.ascontiguousarray(
            np.vstack(mat_abs_list) if mat_abs_list else np.zeros((0, n_bands), dtype=np.float32),
            dtype=np.float32,
        ),
        scattering=np.ascontiguousarray(
            np.vstack(mat_scat_list) if mat_scat_list else np.zeros((0, n_bands), dtype=np.float32),
            dtype=np.float32,
        ),
        flags=np.asarray(mat_flags_list, dtype=np.uint32),
        names=mat_names_list,
    )

    # 3. Microphones, sources, acoustics
    if getattr(room, "mic_array", None) is not None and room.mic_array.R.size > 0:
        mic_positions = np.ascontiguousarray(room.mic_array.R.T, dtype=np.float32)
        mic_directivities = list(room.mic_array.directivity)
    else:
        mic_positions = np.zeros((0, 3), dtype=np.float32)
        mic_directivities = []

    if room.sources:
        source_positions = np.ascontiguousarray(
            np.vstack([np.asarray(s.position, dtype=np.float32).reshape(1, 3) for s in room.sources]),
            dtype=np.float32,
        )
        source_directivities = [getattr(s, "directivity", None) for s in room.sources]
    else:
        source_positions = np.zeros((0, 3), dtype=np.float32)
        source_directivities = []

    air_abs = (
        np.asarray(room.air_absorption, dtype=np.float32)
        if getattr(room, "air_absorption", None) is not None
        else None
    )

    try:
        volume_m3 = float(room.get_volume())
    except Exception:
        volume_m3 = float(spec.acoustics.volume_m3) if (spec and spec.acoustics.volume_m3) else 100.0

    if wp_wall_ids:
        wall_planes = WallPlaneTable(
            wall_ids=np.asarray(wp_wall_ids, dtype=np.int32),
            origins=np.ascontiguousarray(np.vstack(wp_origins), dtype=np.float64),
            normals=np.ascontiguousarray(np.vstack(wp_normals), dtype=np.float64),
            aabb_min=np.ascontiguousarray(np.vstack(wp_aabb_min), dtype=np.float64),
            aabb_max=np.ascontiguousarray(np.vstack(wp_aabb_max), dtype=np.float64),
            damping_amp=np.ascontiguousarray(np.vstack(wp_damp), dtype=np.float64),
            is_open_sky=np.asarray(wp_open_sky, dtype=bool),
        )
    else:
        wall_planes = WallPlaneTable(
            wall_ids=np.zeros((0,), dtype=np.int32),
            origins=np.zeros((0, 3), dtype=np.float64),
            normals=np.zeros((0, 3), dtype=np.float64),
            aabb_min=np.zeros((0, 3), dtype=np.float64),
            aabb_max=np.zeros((0, 3), dtype=np.float64),
            damping_amp=np.zeros((0, n_bands), dtype=np.float64),
            is_open_sky=np.zeros((0,), dtype=bool),
        )

    pack_ms = (time.perf_counter() - t0) * 1000.0
    return SceneGeometryPacket(
        room_mesh=room_mesh,
        robot_mesh=robot_packet,
        wall_planes=wall_planes,
        materials=materials,
        mic_positions=mic_positions,
        mic_directivities=mic_directivities,
        mic_directivity_meta=mic_dir_meta,
        source_positions=source_positions,
        source_directivities=source_directivities,
        octave_band_centers=band_centers,
        air_abs_coeffs=air_abs,
        volume_m3=volume_m3,
        c=float(room.c),
        fs=int(room.fs),
        max_order=int(room.max_order),
        is_semi_outdoor=is_semi_outdoor,
        rt_args=dict(getattr(room, "rt_args", {})),
        pack_time_ms=pack_ms,
        octave_bands=getattr(room, "octave_bands", None),
    )


def pack_robot_asset_packet(
    asset: Any,
    *,
    center_xy: tuple[float, float],
    yaw_rad: float,
    z_offset: float,
    materials: MaterialTable,
    part_materials: dict[str, dict[str, Any]] | None = None,
    name: str | None = None,
) -> tuple[RobotMeshPacket, MaterialTable]:
    """Attach a cached local-frame CAD `RobotMeshAsset` to an existing `MaterialTable`."""
    n_bands = max(1, materials.n_bands)
    cache_key = (
        str(asset.source_path),
        str(asset.keyframe),
        int(asset.total_triangles),
        tuple(round(float(v), 6) for v in asset.bounds_min),
        tuple(round(float(v), 6) for v in asset.bounds_max),
    )
    local_verts, local_indices, is_dark_tri, aabb_min, aabb_max = _cached_local_robot_buffers(
        cache_key, asset
    )
    pm = part_materials or {}
    if "metal" in pm and "dark" in pm:
        metal_abs = _pad_or_tile_coeffs(pm["metal"]["absorption"], n_bands)
        metal_scat = _pad_or_tile_coeffs(pm["metal"]["scattering"], n_bands)
        dark_abs = _pad_or_tile_coeffs(pm["dark"]["absorption"], n_bands)
        dark_scat = _pad_or_tile_coeffs(pm["dark"]["scattering"], n_bands)
    else:
        metal_abs = np.full((n_bands,), 0.06, dtype=np.float32)
        metal_scat = np.full((n_bands,), 0.25, dtype=np.float32)
        dark_abs = np.full((n_bands,), 0.09, dtype=np.float32)
        dark_scat = np.full((n_bands,), 0.30, dtype=np.float32)

    base_m = materials.n_materials
    mat_metal_id = base_m
    mat_dark_id = base_m + 1
    new_abs = np.vstack([materials.absorption, metal_abs[None, :], dark_abs[None, :]]).astype(np.float32)
    new_scat = np.vstack([materials.scattering, metal_scat[None, :], dark_scat[None, :]]).astype(np.float32)
    new_flags = np.concatenate(
        [materials.flags, np.array([FLAG_ROBOT_CAD, FLAG_ROBOT_CAD], dtype=np.uint32)]
    )
    new_names = list(materials.names) + ["robot_chassis_metal", "robot_rubber_tire"]
    new_trans = (
        np.vstack([materials.effective_transmission(), np.zeros((2, n_bands), dtype=np.float32)])
        if materials.transmission is not None
        else None
    )
    out_materials = MaterialTable(
        absorption=np.ascontiguousarray(new_abs, dtype=np.float32),
        scattering=np.ascontiguousarray(new_scat, dtype=np.float32),
        flags=np.ascontiguousarray(new_flags, dtype=np.uint32),
        names=new_names,
        transmission=np.ascontiguousarray(new_trans, dtype=np.float32) if new_trans is not None else None,
    )
    tri_mat_ids = np.where(is_dark_tri, mat_dark_id, mat_metal_id).astype(np.int32)
    part_names = [str(p.name) for p in getattr(asset, "parts", ())]
    robot_pkt = RobotMeshPacket(
        name=str(name or getattr(asset, "name", "robot")),
        cache_key=cache_key,
        local_vertices=local_verts,
        local_indices=local_indices,
        tri_mat_ids=tri_mat_ids,
        center_xy=(float(center_xy[0]), float(center_xy[1])),
        yaw_rad=float(yaw_rad),
        z_offset=float(z_offset),
        local_aabb_min=aabb_min,
        local_aabb_max=aabb_max,
        part_names=part_names,
    )
    return robot_pkt, out_materials


def build_mesh_scene_packet(
    *,
    vertices: np.ndarray,
    indices: np.ndarray,
    tri_mat_ids: np.ndarray,
    materials: MaterialTable,
    mic_positions: np.ndarray,
    source_positions: np.ndarray,
    tri_flags: np.ndarray | None = None,
    tri_obj_ids: np.ndarray | None = None,
    tri_plane_ids: np.ndarray | None = None,
    wall_planes: WallPlaneTable | None = None,
    extract_planes: bool = True,
    plane_config: Any | None = None,
    robot_mesh: RobotMeshPacket | None = None,
    robot_asset: Any | None = None,
    robot_pose: tuple[float, float, float, float] | None = None,  # (cx, cy, yaw_rad, z_offset)
    robot_part_materials: dict[str, dict[str, Any]] | None = None,
    mic_directivities: list[Any] | None = None,
    mic_directivity_meta: list[dict[str, Any]] | None = None,
    source_directivities: list[Any] | None = None,
    source_obj_ids: np.ndarray | None = None,
    fs: int = 32000,
    c: float = 343.0,
    max_order: int = 2,
    volume_m3: float | None = None,
    is_semi_outdoor: bool = False,
    air_abs_coeffs: np.ndarray | None = None,
    octave_bands: Any | None = None,
    rt_args: dict[str, Any] | None = None,
) -> SceneGeometryPacket:
    """Build a solver-ready `SceneGeometryPacket` directly from a triangle mesh (no `pra.Room`)."""
    t0 = time.perf_counter()

    verts_f32 = np.ascontiguousarray(vertices, dtype=np.float32).reshape(-1, 3)
    idx_i32 = np.ascontiguousarray(indices, dtype=np.int32).reshape(-1, 3)
    n_tris = int(idx_i32.shape[0])
    mat_ids_i32 = np.ascontiguousarray(tri_mat_ids, dtype=np.int32).reshape(n_tris)

    if tri_flags is None:
        flags_u32 = np.ascontiguousarray(materials.flags[mat_ids_i32], dtype=np.uint32)
    else:
        flags_u32 = np.ascontiguousarray(tri_flags, dtype=np.uint32).reshape(n_tris)

    obj_ids_i32 = (
        np.ascontiguousarray(tri_obj_ids, dtype=np.int32).reshape(n_tris)
        if tri_obj_ids is not None
        else None
    )

    # Geometric unit normals (float32) from triangle winding
    if n_tris > 0:
        v64 = verts_f32.astype(np.float64)
        cross = np.cross(v64[idx_i32[:, 1]] - v64[idx_i32[:, 0]], v64[idx_i32[:, 2]] - v64[idx_i32[:, 0]])
        lens = np.linalg.norm(cross, axis=1, keepdims=True)
        normals_f32 = np.ascontiguousarray(
            np.where(lens > 1e-12, cross / np.maximum(lens, 1e-12), np.array([[0.0, 0.0, 1.0]])),
            dtype=np.float32,
        )
    else:
        normals_f32 = np.zeros((0, 3), dtype=np.float32)

    n_bands = max(1, materials.n_bands)
    if wall_planes is None:
        if extract_planes and max_order >= 1 and n_tris > 0:
            from hlrir.sim.planes import extract_major_planes

            res = extract_major_planes(
                verts_f32, idx_i32, mat_ids_i32, materials, tri_flags=flags_u32, config=plane_config
            )
            wall_planes = res.wall_planes
            plane_ids_i32 = res.tri_plane_ids
        else:
            wall_planes = WallPlaneTable(
                wall_ids=np.zeros((0,), dtype=np.int32),
                origins=np.zeros((0, 3), dtype=np.float64),
                normals=np.zeros((0, 3), dtype=np.float64),
                aabb_min=np.zeros((0, 3), dtype=np.float64),
                aabb_max=np.zeros((0, 3), dtype=np.float64),
                damping_amp=np.zeros((0, n_bands), dtype=np.float64),
                is_open_sky=np.zeros((0,), dtype=bool),
            )
            plane_ids_i32 = (
                np.ascontiguousarray(tri_plane_ids, dtype=np.int32).reshape(n_tris)
                if tri_plane_ids is not None
                else np.full((n_tris,), -1, dtype=np.int32)
            )
    else:
        plane_ids_i32 = (
            np.ascontiguousarray(tri_plane_ids, dtype=np.int32).reshape(n_tris)
            if tri_plane_ids is not None
            else np.full((n_tris,), -1, dtype=np.int32)
        )

    out_materials = materials
    out_robot = robot_mesh
    if out_robot is None and robot_asset is not None:
        cx, cy, yaw_r, z0 = robot_pose if robot_pose is not None else (0.0, 0.0, 0.0, 0.003)
        out_robot, out_materials = pack_robot_asset_packet(
            robot_asset,
            center_xy=(cx, cy),
            yaw_rad=yaw_r,
            z_offset=z0,
            materials=out_materials,
            part_materials=robot_part_materials,
        )

    mics_f32 = np.ascontiguousarray(mic_positions, dtype=np.float32).reshape(-1, 3)
    srcs_f32 = np.ascontiguousarray(source_positions, dtype=np.float32).reshape(-1, 3)
    n_mics = int(mics_f32.shape[0])
    n_srcs = int(srcs_f32.shape[0])

    mic_dirs = list(mic_directivities) if mic_directivities is not None else [None] * n_mics
    src_dirs = list(source_directivities) if source_directivities is not None else [None] * n_srcs
    src_objs = (
        np.ascontiguousarray(source_obj_ids, dtype=np.int32).reshape(n_srcs)
        if source_obj_ids is not None
        else None
    )

    if octave_bands is None and n_bands > 1:
        from hlrir.envs.materials import make_octave_bands

        octave_bands = make_octave_bands(int(fs))
    if octave_bands is not None and n_bands > 1 and int(len(octave_bands.centers)) != n_bands:
        raise ValueError(
            f"MaterialTable has {n_bands} bands but fs={fs} Hz octave filter bank has "
            f"{len(octave_bands.centers)} bands"
        )
    band_centers = (
        np.asarray(octave_bands.centers, dtype=np.float32)
        if octave_bands is not None
        else np.zeros((n_bands,), dtype=np.float32)
    )

    if volume_m3 is None:
        if verts_f32.size > 0:
            span = np.max(verts_f32, axis=0) - np.min(verts_f32, axis=0)
            volume_m3 = max(10.0, float(span[0] * span[1] * span[2]))
        else:
            volume_m3 = 100.0

    room_mesh = RoomMeshPacket(
        vertices=verts_f32,
        indices=idx_i32,
        normals=normals_f32,
        tri_mat_ids=mat_ids_i32,
        tri_flags=flags_u32,
        tri_wall_ids=plane_ids_i32,
        tri_obj_ids=obj_ids_i32,
    )

    return SceneGeometryPacket(
        room_mesh=room_mesh,
        robot_mesh=out_robot,
        wall_planes=wall_planes,
        materials=out_materials,
        mic_positions=mics_f32,
        mic_directivities=mic_dirs,
        mic_directivity_meta=mic_directivity_meta,
        source_positions=srcs_f32,
        source_directivities=src_dirs,
        octave_band_centers=band_centers,
        air_abs_coeffs=(
            np.ascontiguousarray(air_abs_coeffs, dtype=np.float32)
            if air_abs_coeffs is not None
            else None
        ),
        volume_m3=float(volume_m3),
        c=float(c),
        fs=int(fs),
        max_order=int(max_order),
        is_semi_outdoor=bool(is_semi_outdoor),
        rt_args=dict(rt_args or {}),
        pack_time_ms=(time.perf_counter() - t0) * 1000.0,
        source_obj_ids=src_objs,
        octave_bands=octave_bands,
    )
