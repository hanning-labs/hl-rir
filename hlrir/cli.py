"""Command-line interface for `hl-rir` (`hlrir`).

Subcommands:
    hl-rir list             [--category ...] [--json]
    hl-rir list-robots      [--json]
    hl-rir gen-mono         [bank generation flags]
    hl-rir gen-robot  [robot bank generation flags]
    hl-rir gen-usd          <usd_or_dir>... --out-dir <dir> [USD bank flags]
    hl-rir gen-infinirooms  --domain industrial|domestic|both --out-dir <dir> [flags]
    hl-rir viz              <env> --out <png> [--seed ...] [--robot] [--n-mics ...] [--layout ...]
    hl-rir animate    <env> --out <mp4|gif> [--mode wavefront|orbit] [--seed ...] [--robot] ...
    hl-rir html       <env> --out <html> [--seed ...] [--robot] [--n-mics ...] [--layout ...]
"""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from hlrir import __version__
from hlrir.banks import (
    add_robot_args,
    add_sim_args,
    add_synth_args,
    run_robot,
    run_synth,
    sim_config_from_args,
)
from hlrir.envs import (
    ALL_ENVS,
    DIRECTIVITY_PATTERNS,
    ENV_CATEGORIES,
    MENAGERIE_CATALOG,
    ROBOT_FORM_FACTORS,
    ROBOT_PROFILES,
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
    add_sim_args(parser, ray_flag_conflict=ray_flag_conflict)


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


def _cmd_list_robots(args: argparse.Namespace) -> None:
    if args.json:
        payload = {
            "builtin": [
                {
                    "name": p.name,
                    "title": p.title,
                    "category": p.category,
                    "placement_mode": p.placement_mode,
                    "default_layout": p.default_3d_layout,
                    "default_directivity": p.default_directivity,
                    "housing_filter": p.housing_filter,
                    "z_clearance_range": list(p.z_clearance_range),
                    "description": p.description,
                }
                for p in ROBOT_PROFILES.values()
            ],
            "menagerie": [
                {
                    "spec": f"menagerie:{m.name}",
                    "profile_archetype": m.profile_archetype,
                    "keyframe": m.keyframe,
                    "description": m.description,
                }
                for m in MENAGERIE_CATALOG.values()
            ],
        }
        print(json.dumps(payload, indent=2))
        return
    print("Built-in Robot Form Factors:")
    for p in ROBOT_PROFILES.values():
        print(
            f"  {p.name:22s} [{p.category:11s} | {p.placement_mode:8s}]  "
            f"layout={p.default_3d_layout:14s} dir={p.default_directivity:11s} "
            f"filter={p.housing_filter:14s}  {p.title}"
        )
    print("\nOptional MuJoCo Menagerie Real-CAD Models (auto-downloaded on use):")
    for m in MENAGERIE_CATALOG.values():
        print(f"  menagerie:{m.name:22s} -> {m.profile_archetype:20s}  {m.description}")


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
        device=args.device,
        sim_config=sim_config_from_args(args),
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
        device=args.device,
        sim_config=sim_config_from_args(args),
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
        device=args.device,
        sim_config=sim_config_from_args(args),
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

    # list-robots
    p_lrob = sub.add_parser("list-robots", help="List built-in robot form factors & MuJoCo Menagerie CAD catalog")
    p_lrob.add_argument("--json", action="store_true", help="Output JSON payload")
    p_lrob.set_defaults(func=_cmd_list_robots)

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

    # gen-usd
    p_usd = sub.add_parser(
        "gen-usd",
        help="Generate a multi-pose robot RIR bank & clean injection manifest from OpenUSD scenes",
    )
    p_usd.add_argument("inputs", nargs="+", help="One or more .usd/.usdc/.usda files, folders, or compiled caches")
    p_usd.add_argument("--out-dir", "--out_dir", dest="out_dir", required=True, help="Output bank directory")
    p_usd.add_argument("--cache-dir", "--cache_dir", dest="cache_dir", default=None, help="Optional compiled scene cache dir")
    p_usd.add_argument("--poses-per-scene", dest="poses_per_scene", type=int, default=8, help="Robot poses per apartment (default 8)")
    p_usd.add_argument("--fs", type=int, default=32000, help="Sample rate in Hz (default 32000)")
    p_usd.add_argument("--n-mics", dest="n_mics", type=int, default=6, help="Robot mic count (default 6)")
    p_usd.add_argument("--layout", default="auto", help="Robot mic layout or 'auto' per form factor (default auto)")
    p_usd.add_argument("--directivity", choices=["auto", *DIRECTIVITY_PATTERNS], default="auto", help="Mic directivity or 'auto' per form factor (default auto)")
    p_usd.add_argument("--form-factor", dest="form_factor", default="unitree_g1", help="Single robot model or STL/MJCF/menagerie:<name> (default unitree_g1)")
    p_usd.add_argument("--form-factors", "--form_factors", dest="form_factors", nargs="+", default=None, help="Optional mixed-fleet list of form factors or 'all'")
    p_usd.add_argument("--housing-filter", dest="housing_filter", default="auto", help="Housing DSP preset or 'auto' per form factor (default auto)")
    p_usd.add_argument("--door-policy", dest="door_policy", choices=["keep_as_modeled", "open_interior_doors", "randomize_open_angle"], default="open_interior_doors")
    p_usd.add_argument("--semi-open-prob", dest="semi_open_prob", type=float, default=0.35, help="Probability of semi-open window portals (default 0.35)")
    p_usd.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default 42)")
    p_usd.add_argument("--no-resume", dest="resume", action="store_false", help="Overwrite existing pose NPZs instead of resuming")
    add_sim_args(p_usd)
    p_usd.set_defaults(func=_cmd_gen_usd)

    # gen-infinirooms
    p_inf = sub.add_parser(
        "gen-infinirooms",
        help="Generate domestic (Infinigen Indoors) and/or industrial (pure-OpenUSD) USD scenes & optional robot RIR banks",
    )
    p_inf.add_argument(
        "--domain",
        choices=["industrial", "domestic", "both"],
        default="industrial",
        help="Scene domain to generate (default industrial)",
    )
    p_inf.add_argument("--out-dir", "--out_dir", dest="out_dir", required=True, help="Output scene directory")
    p_inf.add_argument("--count", type=int, default=2, help="Scenes per archetype/recipe (default 2)")
    p_inf.add_argument("--archetypes", nargs="+", default=None, help="Subset of industrial archetypes to generate")
    p_inf.add_argument("--recipes", nargs="+", default=None, help="Subset of domestic Infinigen recipes to generate")
    p_inf.add_argument("--variants", type=int, default=0, help="Expand each scene into K cached acoustic variants (default 0 = disabled)")
    p_inf.add_argument("--infinigen-python", dest="infinigen_python", default="python", help="Python executable for Infinigen Indoors (default python)")
    p_inf.add_argument("--infinigen-dir", dest="infinigen_dir", default=None, help="Working directory of Infinigen repo on homelab")
    p_inf.add_argument("--export-resolution", dest="export_resolution", type=int, default=256, help="Infinigen texture export resolution (default 256)")
    p_inf.add_argument("--dry-run", dest="dry_run", action="store_true", help="Plan domestic Infinigen commands & write homelab script without running Blender")
    p_inf.add_argument("--no-verify-qa", dest="verify_qa", action="store_false", help="Skip compile-time Warp Acoustic QA validation")
    p_inf.add_argument("--no-resume", dest="resume", action="store_false", help="Overwrite existing scenes/variants/NPZs")
    p_inf.add_argument("--fs", type=int, default=32000, help="Sample rate in Hz (default 32000)")
    p_inf.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default 42)")
    p_inf.add_argument("--build-bank", dest="build_bank", action="store_true", help="Immediately trace & export a multi-pose robot RIR bank from generated scenes")
    p_inf.add_argument("--bank-out", dest="bank_out", default=None, help="Output bank directory when --build-bank is set (default <out-dir>/bank)")
    p_inf.add_argument("--poses-per-scene", dest="poses_per_scene", type=int, default=6, help="Robot poses per scene/variant when --build-bank is set (default 6)")
    p_inf.add_argument("--n-mics", dest="n_mics", type=int, default=6, help="Robot mic count (default 6)")
    p_inf.add_argument("--layout", default="auto", help="Robot mic layout or 'auto' per form factor (default auto)")
    p_inf.add_argument("--directivity", choices=["auto", *DIRECTIVITY_PATTERNS], default="auto", help="Mic directivity or 'auto' per form factor (default auto)")
    p_inf.add_argument("--form-factor", dest="form_factor", default="unitree_g1", help="Single robot model or STL/MJCF/menagerie:<name> (default unitree_g1)")
    p_inf.add_argument("--form-factors", "--form_factors", dest="form_factors", nargs="+", default=None, help="Optional mixed-fleet list of form factors or 'all'")
    p_inf.add_argument("--housing-filter", dest="housing_filter", default="auto", help="Housing DSP preset or 'auto' per form factor (default auto)")
    add_sim_args(p_inf)
    p_inf.set_defaults(func=_cmd_gen_infinirooms)

    return parser


def _cmd_gen_usd(args: argparse.Namespace) -> None:
    from hlrir.usd import DoorConfig, PortalConfig, USDBankConfig, USDCompileConfig, generate_usd_robot_bank

    compile_cfg = USDCompileConfig(
        fs=args.fs,
        seed=args.seed,
        door=DoorConfig(policy=args.door_policy, seed=args.seed),
        portal=PortalConfig(semi_open_prob=args.semi_open_prob, seed=args.seed),
    )
    bank_cfg = USDBankConfig(
        out_dir=args.out_dir,
        poses_per_scene=args.poses_per_scene,
        fs=args.fs,
        n_mics=args.n_mics,
        layout=args.layout,
        directivity=args.directivity,
        form_factor=args.form_factor,
        form_factors=args.form_factors,
        housing_filter=args.housing_filter,
        device=args.device,
        sim_config=sim_config_from_args(args),
        compile_config=compile_cfg,
        cache_dir=args.cache_dir,
        seed=args.seed,
        resume=args.resume,
    )
    rows = generate_usd_robot_bank(args.inputs, bank_cfg)
    print(f"[gen-usd] total manifest rows: {len(rows)} -> {args.out_dir}/manifest.jsonl")


def _cmd_gen_infinirooms(args: argparse.Namespace) -> None:
    from pathlib import Path

    from hlrir.infinirooms import (
        expand_batch_variants,
        generate_industrial_batch,
        generate_infinigen_batch,
    )

    out_root = Path(args.out_dir).resolve()
    usd_paths: list[Path] = []

    if args.domain in ("industrial", "both"):
        ind_dir = out_root / "industrial" if args.domain == "both" else out_root
        ind_recs = generate_industrial_batch(
            ind_dir,
            archetypes=args.archetypes,
            count_per_archetype=args.count,
            seed=args.seed,
            verify_qa=args.verify_qa,
            fs=args.fs,
            resume=args.resume,
        )
        passed = [r for r in ind_recs if r.get("qa_passed", True)]
        usd_paths.extend(Path(r["usd_path"]) for r in passed if Path(r["usd_path"]).is_file())
        print(f"[gen-infinirooms:industrial] generated {len(ind_recs)} scenes ({len(passed)} QA passed) -> {ind_dir}")

    if args.domain in ("domestic", "both"):
        dom_dir = out_root / "domestic" if args.domain == "both" else out_root
        dom_recs = generate_infinigen_batch(
            dom_dir,
            recipes=args.recipes,
            count_per_recipe=args.count,
            seed=args.seed,
            infinigen_python=args.infinigen_python,
            infinigen_dir=args.infinigen_dir,
            export_resolution=args.export_resolution,
            verify_qa=args.verify_qa,
            fs=args.fs,
            dry_run=args.dry_run,
            resume=args.resume,
        )
        if args.dry_run:
            print(f"[gen-infinirooms:domestic] planned {len(dom_recs)} scenes -> {dom_dir}/run_infinigen_homelab.sh")
        else:
            passed = [r for r in dom_recs if r.get("qa_passed", True)]
            usd_paths.extend(Path(r["usd_path"]) for r in passed if Path(r["usd_path"]).is_file())
            print(f"[gen-infinirooms:domestic] generated {len(dom_recs)} scenes ({len(passed)} QA passed) -> {dom_dir}")

    bank_inputs: list[Path] = usd_paths
    if args.variants > 0 and usd_paths:
        var_dir = out_root / "variants"
        bank_inputs = expand_batch_variants(
            usd_paths,
            var_dir,
            n_variants=args.variants,
            seed=args.seed,
            fs=args.fs,
            resume=args.resume,
        )
        print(f"[gen-infinirooms:variants] expanded {len(usd_paths)} scenes -> {len(bank_inputs)} cached variants in {var_dir}")

    if args.build_bank and bank_inputs:
        from hlrir.usd import USDBankConfig, USDCompileConfig, generate_usd_robot_bank

        bank_out = Path(args.bank_out).resolve() if args.bank_out else (out_root / "bank")
        bank_cfg = USDBankConfig(
            out_dir=bank_out,
            poses_per_scene=args.poses_per_scene,
            fs=args.fs,
            n_mics=args.n_mics,
            layout=args.layout,
            directivity=args.directivity,
            form_factor=args.form_factor,
            form_factors=args.form_factors,
            housing_filter=args.housing_filter,
            device=args.device,
            sim_config=sim_config_from_args(args),
            compile_config=USDCompileConfig(fs=args.fs, seed=args.seed),
            seed=args.seed,
            resume=args.resume,
        )
        rows = generate_usd_robot_bank(bank_inputs, bank_cfg)
        print(f"[gen-infinirooms:bank] total manifest rows: {len(rows)} -> {bank_out}/manifest.jsonl")


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
