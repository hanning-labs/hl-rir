"""Hanning Labs Room Impulse Response (`hlrir`) package.

Top-level re-exports for:
  - `hlrir.envs`: 10 realistic architectural RIR environments, rotated robot
    N-mic array overlay, shared cavity/mesh DSP, and `SceneSpec`/`EnvironmentScene`.
  - `hlrir.viz`: universal 2D/3D acoustic visualization, wavefront/orbit MP4/GIF
    animation, and zero-CDN offline interactive 3D HTML export.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("hl-rir")
except PackageNotFoundError:
    __version__ = "0.1.0"

from hlrir.backends import (
    BACKEND_NAMES,
    AcousticBackend,
    BackendConfig,
    SceneGeometryPacket,
    TraceResult,
    TraceTimings,
    get_backend,
    list_backends,
    pack_scene_geometry,
)
from hlrir.envs import (
    ALL_ENVS,
    ALL_OBJECT_TYPES,
    ENV_CATEGORIES,
    CavityFilterSpec,
    EnvironmentScene,
    MicArraySpec,
    ObjectSpec,
    ObstacleSpec,
    SceneSpec,
    SourceSpec,
    WallTag,
    add_object,
    attach_robot_array,
    build_robot_scene,
    build_scene,
    compute_source_doa,
    get_env_info,
    get_object_template,
    list_envs,
    list_objects,
    populate_objects,
    process_mono_rir,
    process_n_ch_rir,
    sample_cavity_filter,
)
from hlrir.viz import (
    animate_orbit,
    animate_wavefront,
    compute_acoustic_metrics,
    export_interactive_html,
    load_manifest_scene,
    normalize_scene,
    visualize_env,
)

__all__ = [
    "__version__",
    # Backends & geometry packing
    "BACKEND_NAMES",
    "AcousticBackend",
    "BackendConfig",
    "SceneGeometryPacket",
    "TraceResult",
    "TraceTimings",
    "get_backend",
    "list_backends",
    "pack_scene_geometry",
    # Environments, objects & robot array
    "ALL_ENVS",
    "ALL_OBJECT_TYPES",
    "ENV_CATEGORIES",
    "CavityFilterSpec",
    "EnvironmentScene",
    "MicArraySpec",
    "ObjectSpec",
    "ObstacleSpec",
    "SceneSpec",
    "SourceSpec",
    "WallTag",
    "add_object",
    "attach_robot_array",
    "build_robot_scene",
    "build_scene",
    "compute_source_doa",
    "get_env_info",
    "get_object_template",
    "list_envs",
    "list_objects",
    "populate_objects",
    "process_mono_rir",
    "process_n_ch_rir",
    "sample_cavity_filter",
    # Visualization, animation & interactive HTML
    "animate_orbit",
    "animate_wavefront",
    "compute_acoustic_metrics",
    "export_interactive_html",
    "load_manifest_scene",
    "normalize_scene",
    "visualize_env",
]
