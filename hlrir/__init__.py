"""Hanning Labs Room Impulse Response (`hlrir`) package.

Top-level re-exports for:
  - `hlrir.envs`: 10 realistic architectural RIR environments, rotated robot
    N-mic array overlay, shared cavity/mesh DSP, and `SceneSpec`/`EnvironmentScene`.
  - `hlrir.viz`: universal 2D/3D acoustic visualization, wavefront/orbit MP4/GIF
    animation, and zero-CDN offline interactive 3D HTML export.
"""

from __future__ import annotations

from hlrir.envs import (
    ALL_ENVS,
    ENV_CATEGORIES,
    CavityFilterSpec,
    EnvironmentScene,
    MicArraySpec,
    ObstacleSpec,
    SceneSpec,
    SourceSpec,
    WallTag,
    attach_robot_array,
    build_robot_scene,
    build_scene,
    get_env_info,
    list_envs,
    process_mono_rir,
    process_n_ch_rir,
    sample_cavity_filter,
)

__all__ = [
    # Environments & robot array
    "ALL_ENVS",
    "ENV_CATEGORIES",
    "CavityFilterSpec",
    "EnvironmentScene",
    "MicArraySpec",
    "ObstacleSpec",
    "SceneSpec",
    "SourceSpec",
    "WallTag",
    "attach_robot_array",
    "build_robot_scene",
    "build_scene",
    "get_env_info",
    "list_envs",
    "process_mono_rir",
    "process_n_ch_rir",
    "sample_cavity_filter",
]

try:
    from hlrir.viz import (
        animate_orbit,
        animate_wavefront,
        compute_acoustic_metrics,
        export_interactive_html,
        load_manifest_scene,
        normalize_scene,
        visualize_env,
    )

    __all__ += [
        "animate_orbit",
        "animate_wavefront",
        "compute_acoustic_metrics",
        "export_interactive_html",
        "load_manifest_scene",
        "normalize_scene",
        "visualize_env",
    ]
except ImportError:
    pass
