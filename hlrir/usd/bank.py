"""Scene-amortized USD Robot RIR Bank generator (`hlrir_usd_robot_v1`).

Compiles (or loads cached) OpenUSD indoor apartments, extracts semantic emitters,
builds ONE resident Warp BVH `SceneTraceSession` per apartment + cached full-CAD
robot BLAS, sweeps across spatially diverse robot poses, applies a shared per-pose
housing cavity filter across all emitters and ego sources, and writes compact
`.npz` RIR tensors + clean, `hl-sed`-ready `manifest.jsonl` rows.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from hlrir.envs.robot import (
    DEFAULT_ROBOT_MODEL,
    ROBOT_FORM_FACTORS,
    process_n_ch_rir,
    resolve_robot_profile,
    sample_housing_filter,
)
from hlrir.envs.schema import (
    compute_drr_db,
    compute_source_doa,
    measure_rir_rt60,
)
from hlrir.envs.stl_robot import load_robot_mesh
from hlrir.sim.config import SimConfig
from hlrir.sim.geometry import pack_robot_asset_packet
from hlrir.sim.tracer import SceneTraceSession
from hlrir.usd.compiler import USDCompileConfig, compile_usd_scene
from hlrir.usd.emitters import EmitterSpec, extract_scene_emitters
from hlrir.usd.poses import classify_source_visibilities, sample_robot_poses
from hlrir.usd.schema import CompiledAcousticScene

USD_BANK_GENERATOR_TAG: str = "hlrir_usd_robot_v1"
USD_BANK_DESIGN_VERSION: int = 1
_USD_EXTS: frozenset[str] = frozenset({".usd", ".usdc", ".usda"})


@dataclass
class USDBankConfig:
    """Configuration for `generate_usd_robot_bank()`."""

    out_dir: str | Path
    poses_per_scene: int = 8
    fs: int = 32000
    n_mics: int = 6
    layout: str = "auto"
    directivity: str = "auto"
    form_factor: str | Path = DEFAULT_ROBOT_MODEL
    form_factors: Sequence[str | Path] | None = None  # optional mixed-fleet list or ("all",)
    housing_filter: str = "auto"
    device: str = "auto"
    sim_config: SimConfig | None = None
    compile_config: USDCompileConfig | None = None
    cache_dir: str | Path | None = None
    n_speech: int = 2
    n_footsteps: int = 1
    include_outdoor_portals: bool = True
    max_object_emitters: int = 12
    min_pose_sep_m: float = 0.80
    max_order: int = 2
    seed: int = 42
    resume: bool = True
    skip_failed_qa: bool = True


def _discover_inputs(paths: Sequence[str | Path]) -> list[Path]:
    """Expand files, pre-compiled cache dirs, or folders of USD files into a sorted list."""
    out: list[Path] = []
    for raw in paths:
        p = Path(raw).resolve()
        if p.is_file() and p.suffix.lower() in _USD_EXTS:
            out.append(p)
        elif p.is_dir():
            if (p / "scene.json").is_file() and (p / "scene.npz").is_file():
                out.append(p)
            else:
                cached = sorted(
                    d.parent
                    for d in p.rglob("scene.json")
                    if (d.parent / "scene.npz").is_file()
                )
                usd_files = sorted(
                    f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in _USD_EXTS
                )
                out.extend(cached if cached else usd_files)
        else:
            raise FileNotFoundError(f"USD input path not found or unsupported: {p}")
    return out


def _load_or_compile(
    inp: Path,
    cfg: USDBankConfig,
) -> CompiledAcousticScene:
    if inp.is_dir() and (inp / "scene.json").is_file():
        return CompiledAcousticScene.load(inp)
    scene_id = inp.stem
    if cfg.cache_dir is not None:
        cdir = Path(cfg.cache_dir) / scene_id
        if (cdir / "scene.json").is_file() and (cdir / "scene.npz").is_file():
            return CompiledAcousticScene.load(cdir)
        ccfg = cfg.compile_config or USDCompileConfig(fs=cfg.fs, seed=cfg.seed)
        compiled = compile_usd_scene(inp, config=ccfg, scene_id=scene_id)
        compiled.save(cdir)
        return compiled
    ccfg = cfg.compile_config or USDCompileConfig(fs=cfg.fs, seed=cfg.seed)
    return compile_usd_scene(inp, config=ccfg, scene_id=scene_id)


def _doa_summary(src_pos: np.ndarray, mic_coords: np.ndarray, yaw_rad: float) -> dict[str, Any]:
    d = compute_source_doa(src_pos, mic_coords, yaw_rad=yaw_rad)
    return {
        "azimuth_deg": round(float(d["azimuth_deg"]), 2),
        "elevation_deg": round(float(d["elevation_deg"]), 2),
        "azimuth_rad": round(float(d["azimuth_rad"]), 6),
        "elevation_rad": round(float(d["elevation_rad"]), 6),
        "xyz": [round(float(v), 6) for v in d["xyz"]],
        "distance_m": round(float(d["distance_m"]), 4),
    }


def _stack_rirs(rirs: list[np.ndarray], n_mics: int) -> tuple[np.ndarray, np.ndarray]:
    if not rirs:
        return np.zeros((0, n_mics, 1), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    lens = np.array([int(r.shape[1]) for r in rirs], dtype=np.int32)
    max_l = int(np.max(lens))
    out = np.zeros((len(rirs), n_mics, max_l), dtype=np.float32)
    for i, r in enumerate(rirs):
        out[i, :, : r.shape[1]] = r.astype(np.float32, copy=False)
    return out, lens


def _resolve_fleet_sources(cfg: USDBankConfig) -> list[str | Path]:
    if not cfg.form_factors:
        return [cfg.form_factor]
    out: list[str | Path] = []
    for item in cfg.form_factors:
        s = str(item).strip()
        if s.lower() == "all":
            out.extend(ROBOT_FORM_FACTORS)
        elif "," in s:
            out.extend(tok.strip() for tok in s.split(",") if tok.strip())
        elif s:
            out.append(item)
    return out or [cfg.form_factor]


def _trace_and_export_scene(
    compiled: CompiledAcousticScene,
    cfg: USDBankConfig,
    fleet_assets: list[tuple[str, Any, Any]],
    out_dir: Path,
    existing_ids: set[str],
    scene_seed: int,
) -> list[dict[str, Any]]:
    """Run one resident `SceneTraceSession` across all poses, form factors & emitters of `compiled`."""
    rng_sc = np.random.default_rng(scene_seed)
    emitters: list[EmitterSpec] = extract_scene_emitters(
        compiled,
        rng=rng_sc,
        n_speech=cfg.n_speech,
        n_footsteps=cfg.n_footsteps,
        include_outdoor_portals=cfg.include_outdoor_portals,
        max_object_emitters=cfg.max_object_emitters,
    )
    if not emitters or not fleet_assets:
        return []

    em_pos = np.asarray([e.position for e in emitters], dtype=np.float32)

    # Distribute `poses_per_scene` cleanly across the robot fleet (round-robin counts)
    n_fleet = len(fleet_assets)
    counts = [cfg.poses_per_scene // n_fleet + (1 if i < (cfg.poses_per_scene % n_fleet) else 0) for i in range(n_fleet)]

    # Pack every robot asset onto the SAME extended MaterialTable so ONE SceneTraceSession serves all
    mats_shared = compiled.materials
    rob_templates: dict[str, Any] = {}
    pose_jobs: list[tuple[int, str, Any, Any]] = []  # (global_pose_id, ff_label, profile, pose)
    g_pid = 0
    for (ff_label, asset, prof), n_p in zip(fleet_assets, counts):
        if n_p <= 0:
            continue
        tpl, mats_shared = pack_robot_asset_packet(
            asset,
            center_xy=(0.0, 0.0),
            yaw_rad=0.0,
            z_offset=0.0,
            materials=mats_shared,
        )
        rob_templates[ff_label] = tpl
        poses_ff = sample_robot_poses(
            compiled,
            n_poses=n_p,
            robot_asset=asset,
            n_mics=cfg.n_mics,
            layout=cfg.layout,
            directivity=cfg.directivity,
            rng=rng_sc,
            min_pose_sep_m=cfg.min_pose_sep_m,
            emitter_positions=em_pos,
        )
        for p in poses_ff:
            pose_jobs.append((g_pid, ff_label, prof, p))
            g_pid += 1

    if not pose_jobs:
        return []

    default_rt_args = {
        "n_rays": 20000,
        "receiver_radius": 0.08,
        "hist_bin_size": 0.004,
        "time_thres": 2.0,
        "energy_thres": 1e-6,
    }
    session = SceneTraceSession(
        room_mesh=compiled.room_mesh,
        wall_planes=compiled.wall_planes,
        materials=mats_shared,
        volume_m3=compiled.volume_m3,
        fs=compiled.fs,
        c=compiled.c,
        max_order=cfg.max_order,
        rt_args=default_rt_args,
        device=cfg.device,
    )

    em_objs = np.asarray([e.source_obj_id for e in emitters], dtype=np.int32)
    n_em = len(emitters)
    npz_dir = out_dir / "npz"
    npz_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for g_id, ff_label, prof, pose in pose_jobs:
        rid = f"{compiled.scene_id}_p{g_id:03d}"
        npz_rel = f"npz/{rid}.npz"
        if cfg.resume and rid in existing_ids and (out_dir / npz_rel).is_file():
            continue

        rob_p = replace(
            rob_templates[ff_label],
            center_xy=pose.center_xy,
            yaw_rad=pose.yaw_rad,
            z_offset=pose.z_offset,
        )
        n_egos = int(pose.ego_positions.shape[0])
        all_src_pos = np.vstack([em_pos, pose.ego_positions]) if n_egos > 0 else em_pos
        all_src_objs = (
            np.concatenate([em_objs, np.full((n_egos,), -1, dtype=np.int32)])
            if n_egos > 0
            else em_objs
        )

        pose_seed = int((scene_seed * 1009 + g_id * 97 + 13) & 0x7FFFFFFF)
        tr = session.trace(
            pose.mic_positions,
            all_src_pos,
            robot_mesh=rob_p,
            mic_directivities=pose.mic_directivities,
            source_obj_ids=all_src_objs,
            max_order=cfg.max_order,
            config=cfg.sim_config,
            base_seed=pose_seed,
        )

        # Warp raycast visibility ground truth per scene emitter
        vis_list = classify_source_visibilities(
            session, compiled, pose.mic_centroid, em_pos, em_objs, robot_mesh=rob_p
        )

        # Shared per-pose robot housing filter (C4/C5) across all emitters + egos
        rng_pose = np.random.default_rng(pose_seed)
        n_mics = int(pose.mic_positions.shape[0])
        eff_housing = (
            prof.housing_filter
            if (cfg.housing_filter == "auto" and prof is not None)
            else ("metal_cavity" if cfg.housing_filter == "auto" else cfg.housing_filter)
        )
        housing = sample_housing_filter(n_mics, compiled.fs, rng_pose, preset=eff_housing)
        diffs_m = pose.mic_positions[:, None, :] - pose.mic_positions[None, :, :]
        ap_m = float(np.max(np.linalg.norm(diffs_m, axis=-1))) if n_mics > 1 else 0.0

        proc_em_rirs: list[np.ndarray] = []
        source_rows: list[dict[str, Any]] = []
        doas_xyz: list[list[float]] = []
        az_el_rads: list[list[float]] = []
        rt60_vals: list[float] = []

        for s_i, em in enumerate(emitters):
            raw_ch = [np.asarray(tr.rirs[m][s_i], dtype=np.float64) for m in range(n_mics)]
            d_min = float(np.min(np.linalg.norm(pose.mic_positions - em_pos[s_i][None, :], axis=1)))
            t_min_s = d_min / float(compiled.c)
            proc = process_n_ch_rir(
                raw_ch,
                compiled.fs,
                apply_cavity=True,
                cavity_spec=housing,
                aperture_m=ap_m,
                c=compiled.c,
                t_min_s=t_min_s,
            ).astype(np.float32)
            proc_em_rirs.append(proc)

            doa = _doa_summary(em_pos[s_i], pose.mic_positions, pose.yaw_rad)
            doas_xyz.append(doa["xyz"])
            az_el_rads.append([doa["azimuth_rad"], doa["elevation_rad"]])
            drr_db = compute_drr_db(raw_ch[0], compiled.fs, t_min_s=t_min_s)
            rt60_s = measure_rir_rt60(raw_ch[0], compiled.fs)
            if rt60_s is not None and np.isfinite(rt60_s):
                rt60_vals.append(float(rt60_s))

            same_room = bool(
                pose.room != "unknown" and em.room != "unknown" and pose.room == em.room
            )
            source_rows.append(
                {
                    "index": s_i,
                    "source_id": em.source_id,
                    "label": em.label,
                    "kind": em.kind,
                    "behavior": em.behavior,
                    "room": em.room,
                    "same_room": same_room,
                    "portal_state": em.portal_state,
                    "level_id": int(em.level_id),
                    "position": [round(float(v), 4) for v in em.position],
                    "emitting_normal": [round(float(v), 4) for v in em.emitting_normal],
                    "doa": doa,
                    "visibility": vis_list[s_i]["visibility"],
                    "occluder": vis_list[s_i]["occluder"],
                    "t_min_s": round(float(t_min_s), 6),
                    "drr_db": round(float(drr_db), 2),
                    "rt60_s": round(float(rt60_s), 3) if rt60_s is not None else None,
                    "rir_length": int(proc.shape[1]),
                    "raw_prim": em.raw_prim,
                }
            )

        proc_ego_rirs: list[np.ndarray] = []
        ego_doas: list[dict[str, Any]] = []
        for e_i in range(n_egos):
            s_idx = n_em + e_i
            raw_ch = [np.asarray(tr.rirs[m][s_idx], dtype=np.float64) for m in range(n_mics)]
            d_min = float(
                np.min(np.linalg.norm(pose.mic_positions - pose.ego_positions[e_i][None, :], axis=1))
            )
            proc = process_n_ch_rir(
                raw_ch,
                compiled.fs,
                apply_cavity=True,
                cavity_spec=housing,
                aperture_m=ap_m,
                c=compiled.c,
                t_min_s=d_min / float(compiled.c),
            ).astype(np.float32)
            proc_ego_rirs.append(proc)
            ego_doas.append(_doa_summary(pose.ego_positions[e_i], pose.mic_positions, pose.yaw_rad))

        src_stack, src_lens = _stack_rirs(proc_em_rirs, n_mics)
        ego_stack, ego_lens = _stack_rirs(proc_ego_rirs, n_mics)

        np.savez_compressed(
            out_dir / npz_rel,
            source_rirs=src_stack,
            source_rir_lengths=src_lens,
            source_positions=em_pos,
            source_doas_xyz=np.asarray(doas_xyz, dtype=np.float32),
            source_az_el_rads=np.asarray(az_el_rads, dtype=np.float32),
            source_labels=np.array([e.label for e in emitters]),
            ego_rirs=ego_stack,
            ego_rir_lengths=ego_lens,
            ego_labels=np.array(pose.ego_labels),
            mic_coords=pose.mic_positions,
            mic_centroid=pose.mic_centroid,
            robot_center=np.array([pose.center_xy[0], pose.center_xy[1], pose.z_offset], dtype=np.float32),
            yaw_rad=np.float32(pose.yaw_rad),
            form_factor=np.array(ff_label),
        )

        row = {
            "id": rid,
            "generator": USD_BANK_GENERATOR_TAG,
            "design_version": USD_BANK_DESIGN_VERSION,
            "scene_id": compiled.scene_id,
            "profile": compiled.profile,
            "npz": npz_rel,
            "fs": int(compiled.fs),
            "n_mics": n_mics,
            "n_sources": n_em,
            "array_layout": pose.layout,
            "directivity": pose.directivity_pattern,
            "housing_filter": eff_housing,
            "form_factor": ff_label,
            "level_id": int(pose.level_id),
            "robot_room": pose.room,
            "robot_center": [round(pose.center_xy[0], 4), round(pose.center_xy[1], 4), round(pose.z_offset, 4)],
            "yaw_deg": round(float(np.degrees(pose.yaw_rad)), 2),
            "mic_coords": [[round(float(v), 4) for v in m] for m in pose.mic_positions],
            "rt60_s": round(float(np.median(rt60_vals)), 3) if rt60_vals else None,
            "volume_m3": round(float(compiled.volume_m3), 2),
            "sources": source_rows,
            "egos": {
                "labels": list(pose.ego_labels),
                "rir_lengths": ego_lens.tolist(),
                "doas": ego_doas,
            },
            "qa": compiled.qa.to_dict(),
            "sim": {
                "device": tr.metadata["device"],
                "n_room_triangles": tr.metadata["n_room_triangles"],
                "n_cad_triangles": tr.metadata["n_cad_triangles"],
                "robot_bvh_cache_hit": tr.metadata["robot_bvh_cache_hit"],
                "ism_valid_paths": tr.metadata["ism_valid_paths"],
                "bvh_build_ms": round(float(tr.timings.bvh_build_ms), 3),
                "ray_trace_ms": round(float(tr.timings.ray_trace_ms), 3),
            },
            "seed": pose_seed,
        }
        rows.append(row)
    return rows


def generate_usd_robot_bank(
    usd_paths: Sequence[str | Path],
    config: USDBankConfig,
) -> list[dict[str, Any]]:
    """Generate a resumable multi-pose robot RIR bank from one or more USD scenes."""
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    existing_rows: list[dict[str, Any]] = []
    existing_ids: set[str] = set()
    if config.resume and manifest_path.is_file():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                row = json.loads(s)
                existing_rows.append(row)
                if "id" in row:
                    existing_ids.add(str(row["id"]))

    inputs = _discover_inputs(usd_paths)
    fleet_assets: list[tuple[str, Any, Any]] = []
    for src in _resolve_fleet_sources(config):
        prof = resolve_robot_profile(src)
        kf = prof.keyframe if prof is not None else "stand"
        asset = load_robot_mesh(src, keyframe=kf)
        fleet_assets.append((asset.name, asset, prof))
    new_rows: list[dict[str, Any]] = []

    with open(manifest_path, "a", encoding="utf-8") as mf:
        for s_idx, inp in enumerate(inputs):
            compiled = _load_or_compile(inp, config)
            if config.skip_failed_qa and not compiled.qa.passed:
                continue
            scene_seed = int((config.seed * 7919 + s_idx * 131 + 7) & 0x7FFFFFFF)
            rows = _trace_and_export_scene(
                compiled, config, fleet_assets, out_dir, existing_ids, scene_seed
            )
            for row in rows:
                mf.write(json.dumps(row) + "\n")
                mf.flush()
                existing_ids.add(row["id"])
                new_rows.append(row)

    return existing_rows + new_rows
