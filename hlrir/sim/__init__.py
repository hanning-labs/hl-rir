"""NVIDIA Warp BVH acoustic simulation engine (`hlrir.sim`).

Provides:
  - `trace_scene(scene_or_room_or_packet, device="auto", config=None)`: Full 8-band
    Warp BVH ray tracing + standalone exact analytical ISM (orders 0..2) over
    procedural rooms, arbitrary triangle meshes, portals, and full CAD STL robots.
  - `SceneTraceSession`: Resident apartment BVH session for multi-pose robot tracing.
  - `extract_major_planes`, `PlaneExtractionConfig`, `PlaneExtractionResult`:
    coplanar major-plane extractor for Hybrid ISM on arbitrary triangle soups.
  - `build_mesh_scene_packet`, `pack_robot_asset_packet`, `pack_scene_geometry`,
    `SceneGeometryPacket`: mesh-first and `pra.Room` geometry packers.
  - `SimConfig`, `TraceResult`, `TraceTimings`, `populate_rt_args`, `resolve_device`.
"""

from __future__ import annotations

from hlrir.sim.config import (
    DEVICES,
    SimConfig,
    TraceResult,
    TraceTimings,
    is_cuda_available,
    populate_rt_args,
    resolve_device,
)
from hlrir.sim.geometry import (
    FLAG_ANECHOIC_PORTAL,
    FLAG_DOUBLE_SIDED,
    FLAG_NO_ISM,
    FLAG_NONE,
    FLAG_OBSTACLE,
    FLAG_OPEN_PORTAL,
    FLAG_OPEN_SKY,
    FLAG_ROBOT_CAD,
    FLAG_ROOM_WALL,
    FLAG_TRANSMISSIVE_PORTAL,
    MaterialTable,
    RobotMeshPacket,
    RoomMeshPacket,
    SceneGeometryPacket,
    WallPlaneTable,
    build_mesh_scene_packet,
    pack_robot_asset_packet,
    pack_scene_geometry,
)
from hlrir.sim.ism import (
    ISMCandidateBatch,
    enumerate_ism_candidates,
    synthesize_ism_rirs_for_source,
)
from hlrir.sim.planes import (
    PlaneExtractionConfig,
    PlaneExtractionResult,
    PlaneExtractionStats,
    extract_major_planes,
)
from hlrir.sim.synthesis import histograms_to_rirs, histograms_to_rirs_from_packet
from hlrir.sim.tracer import SceneTraceSession, trace_scene

__all__ = [
    "DEVICES",
    "FLAG_ANECHOIC_PORTAL",
    "FLAG_DOUBLE_SIDED",
    "FLAG_NO_ISM",
    "FLAG_NONE",
    "FLAG_OBSTACLE",
    "FLAG_OPEN_PORTAL",
    "FLAG_OPEN_SKY",
    "FLAG_ROBOT_CAD",
    "FLAG_ROOM_WALL",
    "FLAG_TRANSMISSIVE_PORTAL",
    "ISMCandidateBatch",
    "MaterialTable",
    "PlaneExtractionConfig",
    "PlaneExtractionResult",
    "PlaneExtractionStats",
    "RobotMeshPacket",
    "RoomMeshPacket",
    "SceneGeometryPacket",
    "SceneTraceSession",
    "SimConfig",
    "TraceResult",
    "TraceTimings",
    "WallPlaneTable",
    "build_mesh_scene_packet",
    "enumerate_ism_candidates",
    "extract_major_planes",
    "histograms_to_rirs",
    "histograms_to_rirs_from_packet",
    "is_cuda_available",
    "pack_robot_asset_packet",
    "pack_scene_geometry",
    "populate_rt_args",
    "resolve_device",
    "synthesize_ism_rirs_for_source",
    "trace_scene",
]
