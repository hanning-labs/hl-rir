"""hlrir.viz — Publication-grade visualization, animation, and interactive 3D
inspection for ANY acoustic environment.

Works seamlessly on:
  - Any raw `pyroomacoustics.Room` / `pra.ShoeBox` (2D or 3D, convex or non-convex,
    arbitrary internal walls/obstacles, 0..N mics, with or without computed RIRs)
  - `EnvironmentScene` / `SceneSpec` from `hlrir.envs`
  - Saved manifest row dicts (`data/rir_robot_v1_manifest.jsonl`) and `.npz` files

Quick start (1-3 lines):
    from hlrir.viz import (
        visualize_env,
        animate_wavefront,
        animate_orbit,
        export_interactive_html,
    )

    visualize_env(room, "diagnostic_sheet.png")
    animate_wavefront(room, "wavefront.mp4")
    animate_orbit(room, "orbit.mp4")
    export_interactive_html(room, "viewer.html")
"""

from .acoustics import (
    AcousticMetrics,
    SpecularPath,
    WavefrontRay,
    compute_acoustic_metrics,
    sabine_rt60_estimate,
    trace_specular_paths,
    trace_wavefront_rays,
)
from .animate import animate_orbit, animate_wavefront
from .interactive import export_interactive_html
from .palette import HANNING_DARK_THEME, get_theme, set_theme, use_theme
from .scene import (
    MicSpec,
    ObstacleSpec,
    RirBundle,
    RobotSpec,
    SourceSpec,
    VizScene,
    WallMesh,
    load_manifest_scene,
    normalize_scene,
)
from .static_sheet import visualize_env
from .wavefield import WavefieldSimulation, simulate_wavefield_2d

__all__ = [
    "visualize_env",
    "animate_wavefront",
    "animate_orbit",
    "export_interactive_html",
    "HANNING_DARK_THEME",
    "get_theme",
    "set_theme",
    "use_theme",
    "normalize_scene",
    "load_manifest_scene",
    "compute_acoustic_metrics",
    "sabine_rt60_estimate",
    "trace_specular_paths",
    "trace_wavefront_rays",
    "WavefieldSimulation",
    "simulate_wavefield_2d",
    "VizScene",
    "WallMesh",
    "ObstacleSpec",
    "SourceSpec",
    "MicSpec",
    "RobotSpec",
    "RirBundle",
    "AcousticMetrics",
    "SpecularPath",
    "WavefrontRay",
]
