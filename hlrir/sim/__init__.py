"""NVIDIA Warp BVH acoustic simulation engine (`hlrir.sim`).

Provides:
  - `trace_scene(scene_or_room, device="auto", config=None)`: Full 8-band Warp BVH
    ray tracing + standalone exact analytical ISM (orders 0..2) over room walls,
    architectural obstacles, and full CAD STL robot meshes on CPU or CUDA GPU.
  - `SimConfig`, `TraceResult`, `TraceTimings`, `populate_rt_args`: simulation config & telemetry.
  - `resolve_device()`, `is_cuda_available()`, `DEVICES`: device selection (`auto`, `cpu`, `cuda`).
  - `pack_scene_geometry()`, `SceneGeometryPacket`: room + full CAD STL geometry packer.
  - `enumerate_ism_candidates()`, `synthesize_ism_rirs_for_source()`: standalone ISM.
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
    FLAG_NONE,
    FLAG_OBSTACLE,
    FLAG_OPEN_PORTAL,
    FLAG_OPEN_SKY,
    FLAG_ROBOT_CAD,
    FLAG_ROOM_WALL,
    MaterialTable,
    RobotMeshPacket,
    RoomMeshPacket,
    SceneGeometryPacket,
    WallPlaneTable,
    pack_scene_geometry,
)
from hlrir.sim.ism import (
    ISMCandidateBatch,
    enumerate_ism_candidates,
    synthesize_ism_rirs_for_source,
)
from hlrir.sim.synthesis import histograms_to_rirs
from hlrir.sim.tracer import trace_scene

__all__ = [
    "DEVICES",
    "FLAG_NONE",
    "FLAG_OBSTACLE",
    "FLAG_OPEN_PORTAL",
    "FLAG_OPEN_SKY",
    "FLAG_ROBOT_CAD",
    "FLAG_ROOM_WALL",
    "ISMCandidateBatch",
    "MaterialTable",
    "RobotMeshPacket",
    "RoomMeshPacket",
    "SceneGeometryPacket",
    "SimConfig",
    "TraceResult",
    "TraceTimings",
    "WallPlaneTable",
    "enumerate_ism_candidates",
    "histograms_to_rirs",
    "is_cuda_available",
    "pack_scene_geometry",
    "populate_rt_args",
    "resolve_device",
    "synthesize_ism_rirs_for_source",
    "trace_scene",
]
