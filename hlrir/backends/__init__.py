"""Acoustic ray-tracing backend registry (`warp-cpu`, `warp-gpu`, `auto`)."""

from __future__ import annotations

from hlrir.backends.base import (
    AcousticBackend,
    BackendConfig,
    TraceResult,
    TraceTimings,
    populate_warp_rt_args,
)
from hlrir.backends.geometry_pack import (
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
from hlrir.backends.ism import (
    ISMCandidateBatch,
    enumerate_ism_candidates,
    synthesize_ism_rirs_for_source,
)
from hlrir.backends.synthesis import histograms_to_rirs

BACKEND_NAMES: tuple[str, ...] = ("warp-cpu", "warp-gpu", "auto")


def is_warp_available() -> bool:
    try:
        import warp  # noqa: F401

        return True
    except Exception:
        return False


def is_cuda_available() -> bool:
    try:
        import warp as wp  # type: ignore

        return bool(wp.is_cuda_available())
    except Exception:
        return False


def resolve_backend_name(name: str = "auto") -> str:
    """Resolve `'auto'` (`warp-gpu` -> `warp-cpu`) or validate an explicit backend name."""
    norm = str(name).strip().lower()
    if norm not in BACKEND_NAMES:
        raise ValueError(
            f"Unknown acoustic backend {name!r}; expected one of {BACKEND_NAMES}"
        )
    if norm == "auto":
        return "warp-gpu" if is_cuda_available() else "warp-cpu"
    return norm


def get_backend(name: str = "auto") -> AcousticBackend:
    """Instantiate the requested NVIDIA Warp `AcousticBackend`."""
    resolved = resolve_backend_name(name)
    from hlrir.backends.warp_bvh import WarpBVHBackend

    if resolved == "warp-cpu":
        return WarpBVHBackend(device="cpu")
    if resolved == "warp-gpu":
        return WarpBVHBackend(device="cuda:0")
    raise ValueError(f"Unknown acoustic backend {name!r}")


def list_backends() -> list[str]:
    """Return available Warp backend names on the current host."""
    out: list[str] = []
    if is_warp_available():
        out.append("warp-cpu")
    if is_cuda_available():
        out.append("warp-gpu")
    return out


__all__ = [
    "AcousticBackend",
    "BACKEND_NAMES",
    "BackendConfig",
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
    "TraceResult",
    "TraceTimings",
    "WallPlaneTable",
    "enumerate_ism_candidates",
    "get_backend",
    "histograms_to_rirs",
    "is_cuda_available",
    "is_warp_available",
    "list_backends",
    "pack_scene_geometry",
    "populate_warp_rt_args",
    "resolve_backend_name",
    "synthesize_ism_rirs_for_source",
]
