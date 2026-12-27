"""Command-line interface for `hl-rir` (`hlrir`).

Subcommands:
    hl-rir list       [--category ...] [--json]
    hl-rir gen-mono   [bank generation flags]
    hl-rir gen-robot  [robot bank generation flags]
    hl-rir viz        <env> --out <png> [--seed ...] [--robot] [--n-mics ...] [--layout ...]
    hl-rir animate    <env> --out <mp4|gif> [--mode wavefront|orbit] [--seed ...] [--robot] ...
    hl-rir html       <env> --out <html> [--seed ...] [--robot] [--n-mics ...] [--layout ...]
"""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from hlrir import __version__
from hlrir.banks import (
    add_backend_args,
    add_robot_args,
    add_synth_args,
    backend_config_from_args,
    run_robot,
    run_synth,
)
from hlrir.envs import (
    ALL_ENVS,
    DIRECTIVITY_PATTERNS,
    ENV_CATEGORIES,
    ROBOT_FORM_FACTORS,
    build_scene,
    get_env_info,
    list_envs,
)
from hlrir.viz import (
    animate_orbit,
    animate_wavefront,
    export_interactive_html,
    use_theme,
    visualize_env,
)


def _add_scene_args(parser: argparse.ArgumentParser, *, ray_flag_conflict: bool = False) -> None:
    parser.add_argument(
        "env",
        choices=list(ALL_ENVS),
        help="Registered realistic architectural environment name",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default 42)")
    parser.add_argument("--fs", type=int, default=32000, help="Sample rate in Hz (default 32000)")
    parser.add_argument(
        "--robot",
        action="store_true",
        help="Attach rotated robot chassis + N-mic array + ego-noise source",
    )
    parser.add_argument(
        "--n-mics",
        "--n_mics",
        dest="n_mics",
        type=int,
        default=None,
        help="Number of robot mics when --robot is set (default Uniform{2..8})",
    )
    parser.add_argument(
        "--form-factor",
        "--form_factor",
        "--robot-stl",
        "--robot_stl",
        dest="form_factor",
        default="unitree_g1",
        help=(
            "Built-in robot name (e.g. unitree_g1) or path to any .stl, .obj, "
            "MuJoCo .xml, or mujoco_menagerie robot folder (default unitree_g1)"
        ),
    )
    parser.add_argument(
        "--directivity",
        choices=list(DIRECTIVITY_PATTERNS),
        default=None,
        help="Optional mic directivity override when --robot is set",
    )
    parser.add_argument(
        "--layout",
        default=None,
        help="Robot mic array layout when --robot is set",
    )
    parser.add_argument(
        "--no-rir",
        action="store_true",
        help="Skip RIR computation (geometry-only render)",
    )
    add_backend_args(parser, ray_flag_conflict=ray_flag_conflict)


def _cmd_list(args: argparse.Namespace) -> None:
    envs = list_envs(args.category)
    if args.json:
        payload = [
            {
                "name": name,
                "title": get_env_info(name).title,
                "category": get_env_info(name).category,
                "is_semi_outdoor": get_env_info(name).is_semi_outdoor,
                "description": get_env_info(name).description,
            }
            for name in envs
        ]
        print(json.dumps(payload, indent=2))
        return
    for name in envs:
        info = get_env_info(name)
        print(f"{info.name:22s}  [{info.category:15s}]  {info.title}")


def _cmd_viz(args: argparse.Namespace) -> None:
    scene = build_scene(
        args.env,
        seed=args.seed,
        fs=args.fs,
        robot=args.robot,
        n_mics=args.n_mics,
        layout=args.layout,
        form_factor=args.form_factor,
        directivity=args.directivity,
        compute_rir=not args.no_rir,
        backend=args.backend,
        backend_config=backend_config_from_args(args),
    )
    with use_theme(args.theme):
        visualize_env(scene, out=args.out, dpi=args.dpi)
    print(f"[viz] wrote {args.out}")


def _cmd_animate(args: argparse.Namespace) -> None:
    scene = build_scene(
        args.env,
        seed=args.seed,
        fs=args.fs,
        robot=args.robot,
        n_mics=args.n_mics,
        layout=args.layout,
        form_factor=args.form_factor,
        directivity=args.directivity,
        compute_rir=not args.no_rir,
        backend=args.backend,
        backend_config=backend_config_from_args(args),
    )
    with use_theme(args.theme):
        if args.mode == "wavefront":
            duration_s = (args.t_max_ms / 1000.0) if args.t_max_ms is not None else None
            n_frames = args.n_frames if args.n_frames is not None else 180
            out = animate_wavefront(
                scene,
                out=args.out,
                fps=args.fps,
                n_frames=n_frames,
                n_rays=args.n_rays,
                style=args.style,
                grid_res=args.grid_res,
                reflected_arcs=not args.no_reflected_arcs,
                duration_s=duration_s,
                view=args.view,
                elev=args.elev,
                azim=args.azim,
                orbit_deg=args.orbit_deg,
                preview_out=args.preview_out,
            )
        else:
            n_frames = args.n_frames if args.n_frames is not None else 72
            out = animate_orbit(
                scene,
                out=args.out,
                fps=args.fps,
                n_frames=n_frames,
                preview_out=args.preview_out,
            )
    print(f"[animate:{args.mode}] wrote {out}")


def _cmd_html(args: argparse.Namespace) -> None:
    scene = build_scene(
        args.env,
        seed=args.seed,
        fs=args.fs,
        robot=args.robot,
        n_mics=args.n_mics,
        layout=args.layout,
        form_factor=args.form_factor,
        directivity=args.directivity,
        compute_rir=not args.no_rir,
        backend=args.backend,
        backend_config=backend_config_from_args(args),
    )
    out = export_interactive_html(scene, out=args.out)
    print(f"[html] wrote {out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hl-rir",
        description=(
            "Hanning Labs Room Impulse Response (hl-rir) CLI: realistic "
            "architectural RIR synthesis, robot mic-array banks, and acoustic "
            "visualization/animation."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"hl-rir {__version__}",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # list
    p_list = sub.add_parser("list", help="List available realistic architectural environments")
    p_list.add_argument(
        "--category",
        choices=list(ENV_CATEGORIES),
        default=None,
        help="Optional environment category filter",
    )
    p_list.add_argument("--json", action="store_true", help="Output JSON array")
    p_list.set_defaults(func=_cmd_list)

    # gen-mono
    p_mono = sub.add_parser(
        "gen-mono",
        help="Generate multi-environment mono RIR bank (WAV + NPZ + manifest)",
    )
    add_synth_args(p_mono)
    p_mono.set_defaults(func=lambda a: run_synth(a, parser=p_mono))

    # gen-robot
    p_robot = sub.add_parser(
        "gen-robot",
        help="Generate spatially coherent N-channel robot mic-array RIR bank (robot_v2)",
    )
    add_robot_args(p_robot)
    p_robot.set_defaults(func=lambda a: run_robot(a, parser=p_robot))

    # viz
    p_viz = sub.add_parser(
        "viz",
        help="Render a multi-panel architectural & acoustic diagnostic sheet (PNG)",
    )
    _add_scene_args(p_viz)
    p_viz.add_argument("--out", "-o", required=True, help="Output image path (e.g. sheet.png)")
    p_viz.add_argument("--dpi", type=int, default=150, help="Output DPI (default 150)")
    p_viz.add_argument(
        "--theme",
        choices=["light", "hanning_dark"],
        default="light",
        help="Color theme (default light)",
    )
    p_viz.set_defaults(func=_cmd_viz)

    # animate
    p_anim = sub.add_parser(
        "animate",
        help="Render a synchronized wavefront propagation or 3D cutaway orbit animation (MP4/GIF)",
    )
    _add_scene_args(p_anim, ray_flag_conflict=True)
    p_anim.add_argument("--out", "-o", required=True, help="Output animation path (.mp4 or .gif)")
    p_anim.add_argument(
        "--mode",
        choices=["wavefront", "orbit"],
        default="wavefront",
        help="Animation type (default wavefront)",
    )
    p_anim.add_argument("--fps", type=int, default=30, help="Frames per second (default 30)")
    p_anim.add_argument(
        "--n-frames",
        dest="n_frames",
        type=int,
        default=None,
        help="Frame count (default 180 for wavefront, 72 for orbit)",
    )
    p_anim.add_argument(
        "--n-rays",
        dest="n_rays",
        type=int,
        default=None,
        help="Wavefront ray count (wavefront mode only; default 240 in 2D, 540 in 3D)",
    )
    p_anim.add_argument(
        "--style",
        choices=["particles", "wavefield"],
        default="particles",
        help="Wavefront visual style: discrete ray particles or continuous 2D FDTD pressure wavefield (default particles)",
    )
    p_anim.add_argument(
        "--grid-res",
        dest="grid_res",
        type=int,
        default=220,
        help="FDTD grid resolution along longest room axis for --style wavefield (default 220)",
    )
    p_anim.add_argument(
        "--no-reflected-arcs",
        dest="no_reflected_arcs",
        action="store_true",
        help="Disable coherent 1st/2nd-order reflected wavefront arc stitching",
    )
    p_anim.add_argument(
        "--theme",
        choices=["light", "hanning_dark"],
        default="light",
        help="Color theme (default light)",
    )
    p_anim.add_argument(
        "--t-max-ms",
        dest="t_max_ms",
        type=float,
        default=None,
        help="Wavefront propagation window in ms (wavefront mode only)",
    )
    p_anim.add_argument(
        "--view",
        choices=["auto", "xy", "xz", "yz", "3d"],
        default="auto",
        help="Wavefront projection mode: auto, xy, xz, yz, or 3d cutaway (default auto)",
    )
    p_anim.add_argument(
        "--elev",
        type=float,
        default=26.0,
        help="3D camera elevation angle in degrees (wavefront --view 3d, default 26)",
    )
    p_anim.add_argument(
        "--azim",
        type=float,
        default=-54.0,
        help="3D camera azimuth angle in degrees (wavefront --view 3d, default -54)",
    )
    p_anim.add_argument(
        "--orbit-deg",
        dest="orbit_deg",
        type=float,
        default=0.0,
        help="Optional 3D camera azimuth sweep in degrees during wavefront playback (default 0)",
    )
    p_anim.add_argument(
        "--preview-out",
        dest="preview_out",
        default=None,
        help="Optional PNG path to save a representative keyframe preview",
    )
    p_anim.set_defaults(func=_cmd_animate)

    # html
    p_html = sub.add_parser(
        "html",
        help="Export a self-contained zero-CDN interactive 3D HTML viewer",
    )
    _add_scene_args(p_html)
    p_html.add_argument("--out", "-o", required=True, help="Output HTML path (e.g. viewer.html)")
    p_html.set_defaults(func=_cmd_html)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
