#!/usr/bin/env python
"""Comprehensive standalone geometry, physics, DSP, and CLI tests for `hlrir.envs`.

Covers the 10 active realistic architectural environments in mono and robot modes,
verifies complete removal of legacy ShoeBox environments, exercises all physics &
DSP safeguards (C1-C5, H1-H6, M1/M3/M4/M5, L1/L3, optical-shadow diffraction
bypass, sparse semi-outdoor RT60 guard, CLI smoke + resume), and validates the
output WAV/NPZ/manifest contract via pure numpy/scipy convolution (zero external
dependency on `hl-sed` or `torch`).

Uses stdlib `unittest` so it runs cleanly with `.venv/bin/python tests/test_envs.py`,
`python -m unittest tests/test_envs.py`, or `pytest`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pyroomacoustics as pra
from scipy.signal import fftconvolve

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import hlrir
import hlrir.envs as rir_envs
from hlrir.envs import (
    ALL_ENVS,
    ENV_CATEGORIES,
    ENV_OFFSETS,
    ROBOT_LAYOUTS,
    OrientedBox,
    attach_robot_array,
    build_scene,
    get_env_info,
    list_envs,
    polygon_area,
    process_mono_rir,
    process_n_ch_rir,
    rect_inside_polygon_2d,
    sample_cavity_filter,
    signed_distance_to_polygon_2d,
)
from hlrir.envs.schema import _apply_optical_shadow_diffraction_floor

EXPECTED_ACTIVE_ENVS: tuple[str, ...] = (
    "l_shaped_apartment",
    "domestic_kitchen",
    "hospital_corridor",
    "warehouse_aisles",
    "open_plan_office",
    "retail_supermarket",
    "parking_deck_pillars",
    "transit_concourse",
    "stairwell_atrium",
    "urban_street_canyon",
    "suburban_campus_courtyard",
    "loading_bay_threshold",
    "bedroom_ensuite_coupled",
    "cafe_restaurant_dining",
    "cnc_manufacturing_floor",
    "vehicle_cabin_interior",
    "vaulted_gym_hangar",
)

REMOVED_LEGACY_ENVS: tuple[str, ...] = (
    "industrial",
    "office",
    "outdoor_yard",
    "classroom",
    "restaurant",
    "parking_garage",
    "worship_hall",
    "residential",
    "workshop_gym",
    "corridor",
)


def assert_scene_geometry_valid(
    tc: unittest.TestCase, sc, *, min_src_mic_dist: float = 0.25
) -> None:
    room = sc.room
    spec = sc.spec
    tc.assertEqual(len(spec.wall_tags), len(room.walls))

    # 1. Exact air volume: outer prism minus sum of solid obstacle volumes (box, prism, or STL mesh)
    outer_vol = polygon_area(spec.footprint_xy) * spec.height
    obs_vol = 0.0
    for o in spec.obstacles:
        if o.volume_m3 is not None:
            obs_vol += float(o.volume_m3)
        elif len(o.wall_indices) == 10:  # 8-sided OrientedPrism (bottom + top + 8 sides)
            rad = 0.5 * o.size[0]
            obs_vol += 0.5 * 8 * (rad ** 2) * np.sin(2.0 * np.pi / 8.0) * o.size[2]
        else:
            obs_vol += o.size[0] * o.size[1] * o.size[2]
    expected_vol = outer_vol - obs_vol
    actual_vol = float(room.get_volume())
    tc.assertLess(
        abs(actual_vol - expected_vol),
        max(0.25, 0.005 * expected_vol),
        f"{spec.env_name} seed={spec.seed}: volume mismatch {actual_vol:.3f} vs {expected_vol:.3f}",
    )

    # 2. H3 check: every non-open wall has absorption >= 0.01 across all octave bands
    for tag in spec.wall_tags:
        w = room.walls[tag.wall_index]
        if tag.is_open:
            min_req = 0.90 if tag.role == "open_portal" else 0.999
            tc.assertGreaterEqual(float(np.min(w.absorption)), min_req)
        else:
            tc.assertGreaterEqual(
                float(np.min(w.absorption)),
                0.0099,
                f"{spec.env_name}: H3 zero-absorption band on {tag.wall_name} ({tag.material_name})",
            )

    # 3. Every obstacle box/prism has INWARD (= air-outward) normals,
    #    and solid box/prism interiors are rejected by `scene.is_inside_air` (C1, C2)
    boxes = []
    for obs in spec.obstacles:
        box = OrientedBox(obs.name, obs.kind, obs.center, obs.size, obs.yaw_rad, obs.material_name)
        boxes.append(box)
        is_stl_mesh = obs.volume_m3 is not None
        if not is_stl_mesh:
            tc.assertFalse(
                sc.is_inside_air(obs.center),
                f"{spec.env_name}: solid obstacle center {obs.name} reported inside air!",
            )
            expected_verts = box.vertices_3d
            for wi in obs.wall_indices:
                w = room.walls[wi]
                w_center = np.mean(w.corners, axis=1)
                outward_from_box = w_center - np.asarray(obs.center, dtype=float)
                tc.assertLess(
                    float(np.dot(w.normal, outward_from_box)),
                    0.0,
                    f"{spec.env_name}: obstacle {obs.name} wall {w.name} has inverted normal",
                )
                if len(obs.wall_indices) == 6:
                    for corner in w.corners.T:
                        d_min = float(np.min(np.linalg.norm(expected_verts - corner[None, :], axis=1)))
                        tc.assertLess(
                            d_min,
                            1e-5,
                            f"{spec.env_name}: obstacle {obs.name} corner mismatch d={d_min}",
                        )

    # 4. All microphones strictly inside room polygon, free air, and outside all obstacles
    def _obs_contains(obs, box: OrientedBox, pt: np.ndarray) -> bool:
        if obs.volume_m3 is not None:
            return False
        if len(obs.wall_indices) == 10:
            loc = box.world_to_local(pt)
            r = 0.5 * box.size[0] - 1e-4
            hz = 0.5 * box.size[2] - 1e-4
            return abs(loc[2]) <= hz and float(np.hypot(loc[0], loc[1])) <= r
        return box.contains_point(pt, pad=-1e-4)

    tc.assertIsNotNone(spec.mic_array)
    mic_pts = spec.mic_array.positions
    for m_i, mp in enumerate(mic_pts):
        tc.assertGreater(
            signed_distance_to_polygon_2d(mp[:2], spec.footprint_xy),
            0.0,
            f"{spec.env_name}: mic {m_i} outside polygon",
        )
        tc.assertTrue(0.0 < mp[2] < spec.height)
        tc.assertTrue(sc.is_inside_air(mp), f"{spec.env_name}: mic {m_i} failed is_inside_air")
        for obs, b in zip(spec.obstacles, boxes):
            tc.assertFalse(
                _obs_contains(obs, b, mp),
                f"{spec.env_name}: mic {m_i} inside obstacle {b.name}",
            )

    # 5. All sources strictly inside room polygon, free air, outside obstacles,
    #    and event/noise maintain minimum separation from every mic (H5)
    for src in spec.sources:
        sp = np.asarray(src.position, dtype=float)
        tc.assertGreater(
            signed_distance_to_polygon_2d(sp[:2], spec.footprint_xy),
            0.0,
            f"{spec.env_name}: source {src.role} outside polygon",
        )
        tc.assertTrue(0.0 < sp[2] < spec.height)
        tc.assertTrue(sc.is_inside_air(sp), f"{spec.env_name}: source {src.role} failed is_inside_air")
        for obs, b in zip(spec.obstacles, boxes):
            tc.assertFalse(
                _obs_contains(obs, b, sp),
                f"{spec.env_name}: source {src.role} inside obstacle {b.name}",
            )
        if src.role in ("event", "noise"):
            min_d = float(np.min(np.linalg.norm(mic_pts - sp[None, :], axis=1)))
            tc.assertGreaterEqual(
                min_d,
                min_src_mic_dist,
                f"{spec.env_name}: {src.role} too close to mic ({min_d:.3f} m)",
            )

    # 6. All RIRs finite & non-degenerate
    tc.assertTrue(sc.rirs_computed)
    for m_i in range(spec.mic_array.n_mics):
        for s_i in range(len(spec.sources)):
            rir = np.asarray(room.rir[m_i][s_i])
            tc.assertGreaterEqual(rir.size, 16)
            tc.assertTrue(bool(np.isfinite(rir).all()))
            tc.assertGreater(float(np.max(np.abs(rir))), 0.0)


class TestRirEnvs(unittest.TestCase):
    def test_top_level_package_exports(self):
        self.assertEqual(hlrir.ALL_ENVS, EXPECTED_ACTIVE_ENVS)
        self.assertIs(hlrir.build_scene, build_scene)
        self.assertIs(hlrir.list_envs, list_envs)
        self.assertIs(hlrir.attach_robot_array, attach_robot_array)

    def test_registry_completeness_and_legacy_removed(self):
        self.assertEqual(len(ALL_ENVS), 17)
        self.assertEqual(ALL_ENVS, EXPECTED_ACTIVE_ENVS)
        self.assertEqual(set(ENV_OFFSETS.keys()), set(EXPECTED_ACTIVE_ENVS))

        self.assertFalse(hasattr(rir_envs, "LEGACY_ENVS"))
        self.assertFalse(hasattr(rir_envs, "NEW_ENVS"))
        self.assertEqual(list_envs("legacy"), [])
        self.assertEqual(list_envs(), list(EXPECTED_ACTIVE_ENVS))

        cat_union = set()
        for cat in ENV_CATEGORIES:
            cat_envs = list_envs(cat)
            self.assertGreater(len(cat_envs), 0)
            cat_union.update(cat_envs)
        self.assertEqual(cat_union, set(EXPECTED_ACTIVE_ENVS))
        self.assertIn("l_shaped_apartment", list_envs("non_convex"))
        self.assertIn("hospital_corridor", list_envs("non_convex"))
        self.assertIn("warehouse_aisles", list_envs("cluttered"))
        self.assertIn("urban_street_canyon", list_envs("semi_outdoor"))

        for name in ALL_ENVS:
            info = get_env_info(name)
            self.assertEqual(info.name, name)
            self.assertTrue(info.title)
            self.assertTrue(info.description)

        for old_name in REMOVED_LEGACY_ENVS:
            with self.assertRaises(KeyError):
                get_env_info(old_name)
            with self.assertRaises(KeyError):
                build_scene(old_name, seed=1, fs=16000, compute_rir=False)

    def test_scene_spec_serialization_and_tags(self):
        sc = build_scene(
            "l_shaped_apartment",
            seed=123,
            fs=32000,
            robot=True,
            n_mics=4,
            layout="head_ring",
        )
        self.assertTrue(sc.rirs_computed)
        self.assertFalse(sc.spec.is_convex)
        self.assertEqual(len(sc.wall_tags), len(sc.room.walls))
        self.assertIsNotNone(sc.mic_array)
        self.assertEqual(sc.mic_array.n_mics, 4)
        self.assertEqual(sc.mic_array.form_factor, "unitree_g1")
        self.assertIsNotNone(sc.mic_array.ring_radius)
        self.assertIsNotNone(sc.robot_mesh)
        self.assertEqual(sc.robot_mesh.name, "unitree_g1")
        self.assertEqual(sc.robot_mesh.total_cad_triangles, 393270)
        self.assertEqual(sc.robot_mesh.world_triangles().shape, (393270, 3, 3))
        self.assertLessEqual(float(sc.room.rt_args["receiver_radius"]), 0.20 + 1e-9)

        for obs in sc.obstacles:
            self.assertGreaterEqual(len(obs.wall_indices), 4)
            for wi in obs.wall_indices:
                self.assertTrue(0 <= wi < len(sc.room.walls))
                self.assertEqual(sc.wall_tags[wi].obstacle_name, obs.name)

        payload = json.dumps(sc.to_dict())
        parsed = json.loads(payload)
        self.assertEqual(parsed["env_name"], "l_shaped_apartment")
        self.assertFalse(parsed["is_convex"])
        self.assertEqual(parsed["robot_mesh"]["name"], "unitree_g1")
        self.assertEqual(parsed["robot_mesh"]["total_cad_triangles"], 393270)
        self.assertGreaterEqual(len(parsed["obstacles"]), 4)
        self.assertGreaterEqual(len(parsed["objects"]), 1)

    def test_custom_arbitrary_stl_robot_placement(self):
        """General-purpose STL loader places any standalone binary .STL file into a room."""
        import struct

        # Synthesize a watertight 0.40 x 0.30 x 0.60 m robot box binary STL
        hx, hy, hz = 0.20, 0.15, 0.30
        verts = np.array(
            [
                [-hx, -hy, 0.0], [hx, -hy, 0.0], [hx, hy, 0.0], [-hx, hy, 0.0],
                [-hx, -hy, 2 * hz], [hx, -hy, 2 * hz], [hx, hy, 2 * hz], [-hx, hy, 2 * hz],
            ],
            dtype=np.float32,
        )
        # Outward CCW triangles (12 tris)
        faces = [
            (0, 3, 2), (0, 2, 1), (4, 5, 6), (4, 6, 7),
            (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
            (3, 0, 4), (3, 4, 7), (1, 2, 6), (1, 6, 5),
        ]
        with tempfile.TemporaryDirectory() as td:
            stl_path = Path(td) / "custom_bot.stl"
            buf = bytearray(b"hl-rir test binary STL".ljust(80, b"\x00"))
            buf += struct.pack("<I", len(faces))
            for a, b, c in faces:
                v0, v1, v2 = verts[a], verts[b], verts[c]
                n = np.cross(v1 - v0, v2 - v0)
                n = n / max(float(np.linalg.norm(n)), 1e-12)
                buf += struct.pack("<3f", *n)
                buf += struct.pack("<3f", *v0)
                buf += struct.pack("<3f", *v1)
                buf += struct.pack("<3f", *v2)
                buf += struct.pack("<H", 0)
            stl_path.write_bytes(bytes(buf))

            sc = build_scene(
                "domestic_kitchen",
                seed=77,
                fs=16000,
                robot=True,
                robot_stl=str(stl_path),
                n_mics=4,
                layout="head_and_chest",
                compute_rir=True,
            )
            assert_scene_geometry_valid(self, sc)
            self.assertEqual(sc.robot_mesh.name, "custom_bot")
            self.assertEqual(sc.robot_mesh.total_cad_triangles, 12)
            self.assertEqual(sc.spec.extra["backend"]["n_cad_triangles"], 12)
            self.assertEqual(sc.mic_array.n_mics, 4)

    def test_rotated_chassis_all_layouts_and_tight_corridor_clearance(self):
        """H4: Stress tight non-convex `hospital_corridor` across all STL robot layouts & yaws."""
        for layout in ROBOT_LAYOUTS:
            for i, yaw_deg in enumerate([0.0, 45.0, 135.0]):
                sc = build_scene(
                    "hospital_corridor",
                    seed=7000 + i * 13,
                    fs=16000,
                    robot=False,
                    add_default_sources=False,
                    compute_rir=False,
                )
                rng = np.random.default_rng(9000 + i)
                attach_robot_array(
                    sc,
                    rng,
                    n_mics=6,
                    layout=layout,
                    yaw_rad=float(np.radians(yaw_deg)),
                )
                sc.compute_rir()
                assert_scene_geometry_valid(self, sc)
                assert sc.robot_mesh is not None
                cx, cy = sc.robot_mesh.center_xy
                L, W, H = sc.robot_mesh.size_lwh
                rob_box = OrientedBox(
                    "robot", "robot_chassis", (cx, cy, 0.5 * H), (L, W, H), sc.robot_mesh.yaw_rad
                )
                self.assertTrue(
                    rect_inside_polygon_2d(rob_box.footprint_xy, sc.footprint_xy, margin=0.05)
                )

    def test_rotated_robot_chassis_produces_real_shadowing_ild(self):
        """C1/C2: Front mic sees direct path and has >= 2.5 dB ILD over shadowed rear mic."""
        sc = build_scene(
            "transit_concourse",
            seed=555,
            fs=32000,
            robot=False,
            add_default_sources=False,
            compute_rir=False,
        )
        L, _ = sc.spec.room_dim[0], sc.spec.room_dim[1]
        cx, cy = 0.5 * L, 2.2
        yaw = float(np.radians(35.0))
        rng = np.random.default_rng(1234)
        attach_robot_array(
            sc,
            rng,
            n_mics=4,
            layout="perimeter",
            robot_center_xy=(cx, cy),
            yaw_rad=yaw,
            directivity="omni",
            add_ego_source=False,
            add_event_noise_sources=False,
        )
        mic_z = float(sc.mic_array.positions[0, 2])
        src_xy = np.array([cx, cy]) + 1.6 * np.array([np.cos(yaw), np.sin(yaw)])
        sc.room.add_source([float(src_xy[0]), float(src_xy[1]), mic_z])
        sc.compute_rir()

        r_front = np.asarray(sc.room.rir[0][0], dtype=float)
        r_rear = np.asarray(sc.room.rir[2][0], dtype=float)
        self.assertEqual(sc.spec.extra["backend"]["n_cad_triangles"], 393_270)
        pk_ild_db = 20.0 * np.log10(
            (float(np.max(np.abs(r_front))) + 1e-12) / (float(np.max(np.abs(r_rear))) + 1e-12)
        )
        self.assertGreaterEqual(pk_ild_db, 3.5, f"Expected direct shadowing peak ILD >= 3.5 dB, got {pk_ild_db:.2f} dB")

        ild_total_db = 20.0 * np.log10(
            (np.linalg.norm(r_front) + 1e-12) / (np.linalg.norm(r_rear) + 1e-12)
        )
        self.assertGreaterEqual(
            ild_total_db,
            2.5,
            f"Expected strong chassis shadowing ILD >= 2.5 dB, got {ild_total_db:.2f} dB",
        )

    def test_ego_source_couples_to_room_reverb_c3(self):
        """C3 fix: ego_rir duration must scale with room RT60 (not stuck at ~0.25 s)."""
        fs = 16000
        sc_short = build_scene(
            "l_shaped_apartment", seed=401, fs=fs, robot=True, n_mics=4, compute_rir=True
        )
        sc_long = build_scene(
            "parking_deck_pillars", seed=401, fs=fs, robot=True, n_mics=4, compute_rir=True
        )

        ego_short = process_n_ch_rir(
            [sc_short.room.rir[m][2] for m in range(4)],
            fs,
            apply_cavity=False,
            t_min_s=sc_short.min_propagation_time_s(2),
        )
        ego_long = process_n_ch_rir(
            [sc_long.room.rir[m][2] for m in range(4)],
            fs,
            apply_cavity=False,
            t_min_s=sc_long.min_propagation_time_s(2),
        )
        dur_short = ego_short.shape[1] / fs
        dur_long = ego_long.shape[1] / fs
        self.assertGreater(
            dur_long,
            dur_short * 2.0,
            f"Expected ego duration to scale with room RT60: long={dur_long:.2f}s vs short={dur_short:.2f}s",
        )
        self.assertGreater(dur_long, 0.75)

    def test_geometric_onset_alignment_preserves_fdl2_preringing_c5(self):
        """C5 fix: geometric onset slicing puts unshadowed direct peak right at fdl2,
        and deep NLOS rooms keep bounded normalized amplitudes (no 1e6 blowup)."""
        fs = 32000
        fdl2 = int(pra.constants.get("frac_delay_length")) // 2  # 40 samples
        sc = build_scene(
            "domestic_kitchen",
            seed=88,
            fs=fs,
            robot=False,
            add_default_sources=False,
            compute_rir=False,
        )
        cx, cy = 0.5 * sc.spec.room_dim[0], 0.5 * sc.spec.room_dim[1]
        sc.room.add_microphone([cx - 0.5, cy - 0.3, 1.5])
        sc.room.add_source([cx + 0.5, cy + 0.3, 1.5])
        sc.room.compute_rir()
        d_los = float(np.hypot(1.0, 0.6))
        t_ev = d_los / float(sc.room.c)
        ev_rir, _ = process_mono_rir(sc.room.rir[0][0], fs, t_min_s=t_ev)
        peak_idx = int(np.argmax(np.abs(ev_rir[: fdl2 + 64])))
        self.assertLessEqual(
            abs(peak_idx - fdl2),
            2,
            f"Direct peak expected at fdl2={fdl2} +-2, got {peak_idx}",
        )

        for nlos_env in ("hospital_corridor", "warehouse_aisles"):
            sc_n = build_scene(nlos_env, seed=1000, fs=fs, robot=True, n_mics=4, compute_rir=True)
            proc = process_n_ch_rir(
                [sc_n.room.rir[m][0] for m in range(4)],
                fs,
                apply_cavity=False,
                t_min_s=sc_n.min_propagation_time_s(0),
            )
            self.assertTrue(bool(np.isfinite(proc).all()))
            self.assertLess(
                float(np.max(np.abs(proc))),
                50.0,
                f"NLOS normalized RIR blew up in {nlos_env}: peak={np.max(np.abs(proc))}",
            )
            self.assertGreater(sc_n.acoustics.event_drr_db, -35.0)

    def test_semi_outdoor_true_anechoic_diffraction_floor_and_rt60_guard(self):
        """H6 + optical-shadow diffraction floor & sparse RT60 guard on `urban_street_canyon`."""
        from hlrir.backends import FLAG_OPEN_SKY, pack_scene_geometry

        sc = build_scene("urban_street_canyon", seed=77, fs=16000, robot=False, compute_rir=True)
        open_wall_indices = {t.wall_index for t in sc.wall_tags if t.is_open}
        self.assertGreater(len(open_wall_indices), 0)
        pkt = pack_scene_geometry(sc)
        for wi in open_wall_indices:
            self.assertTrue(np.allclose(sc.room.walls[wi].absorption, 1.0))
            self.assertTrue(bool(pkt.wall_planes.is_open_sky[wi]))
        self.assertTrue(any(int(f) & FLAG_OPEN_SKY for f in pkt.materials.flags))

        for seed in (6900, 6903, 6906, 6907, 6912, 6918):
            sc_r = build_scene("urban_street_canyon", seed=seed, fs=32000, robot=True, compute_rir=True)
            for m in range(sc_r.mic_array.n_mics):
                for s in range(len(sc_r.sources)):
                    pk = float(np.max(np.abs(sc_r.room.rir[m][s])))
                    self.assertGreater(
                        pk, 1e-7, f"urban_street_canyon robot seed={seed} m={m} s={s} dead channel"
                    )
            raw_dur_s = len(sc_r.room.rir[0][0]) / 32000.0
            self.assertLess(
                sc_r.acoustics.rt60_s,
                max(1.5, 2.0 * raw_dur_s),
                f"urban_street_canyon seed={seed}: bogus RT60={sc_r.acoustics.rt60_s:.3f}s on {raw_dur_s:.3f}s RIR",
            )

        sc_f = build_scene("urban_street_canyon", seed=6906, fs=32000, robot=True, n_mics=4, compute_rir=True)
        sc_f.room.rir[2][0] = np.zeros(2000, dtype=np.float64)
        _apply_optical_shadow_diffraction_floor(sc_f)
        self.assertGreater(float(np.max(np.abs(sc_f.room.rir[2][0]))), 1e-6)

    def test_non_convex_and_obstacle_direct_occlusion(self):
        from hlrir.backends import BackendConfig

        sc = build_scene(
            "l_shaped_apartment",
            seed=42,
            fs=16000,
            robot=False,
            add_default_sources=False,
            compute_rir=False,
        )
        xmax, ymax = sc.spec.bounds_max[0], sc.spec.bounds_max[1]
        src = [xmax - 0.6, 0.8, 1.4]
        mic = [0.8, ymax - 0.8, 1.4]
        self.assertTrue(sc.is_inside_air(src))
        self.assertTrue(sc.is_inside_air(mic))
        sc.room.add_source(src)
        sc.room.add_microphone(mic)
        sc.compute_rir(backend_config=BackendConfig(max_order=0, n_rays=1, energy_thres=2.0, time_thres=0.001))
        # Direct order-0 path around the L-corner must be occluded in Warp BVH
        self.assertEqual(sc.spec.extra["backend"]["ism_valid_paths"], 0)

        # Full hybrid Warp simulation still receives reverberant/diffracted energy around the corner
        sc.compute_rir(force=True)
        self.assertGreater(float(np.max(np.abs(sc.room.rir[0][0]))), 0.0)

    def test_acoustic_regime_ordering_and_realistic_bounds(self):
        small_soft = [
            build_scene("l_shaped_apartment", seed=10 + i, fs=16000, compute_rir=True).acoustics.rt60_s
            for i in range(3)
        ]
        large_hard = [
            build_scene("warehouse_aisles", seed=10 + i, fs=16000, compute_rir=True).acoustics.rt60_s
            for i in range(3)
        ]
        semi_outdoor = [
            build_scene("urban_street_canyon", seed=10 + i, fs=16000, robot=True, compute_rir=True).acoustics.rt60_s
            for i in range(3)
        ]
        self.assertLess(float(np.median(small_soft)), float(np.median(large_hard)))
        self.assertLess(float(np.median(small_soft)), 1.0)
        self.assertLess(float(np.median(large_hard)), 6.0)
        self.assertLess(float(np.median(semi_outdoor)), 1.5)

    def test_shared_cavity_filter_consistency_and_itd_preservation(self):
        fs = 32000
        rng = np.random.default_rng(77)
        cavity = sample_cavity_filter(n_mics=4, fs=fs, rng=rng)

        raw = []
        delays = [200, 206, 214, 222]
        for d in delays:
            imp = np.zeros(2000, dtype=np.float32)
            imp[d] = 1.0
            raw.append(imp)

        p_event = process_n_ch_rir(raw, fs, cavity_spec=cavity)
        p_noise = process_n_ch_rir(raw, fs, cavity_spec=cavity)
        self.assertTrue(np.array_equal(p_event, p_noise))

        peaks = [int(np.argmax(np.abs(p_event[ch]))) for ch in range(4)]
        for ch in range(1, 4):
            expected_lag = delays[ch] - delays[0]
            got_lag = peaks[ch] - peaks[0]
            self.assertLessEqual(abs(got_lag - expected_lag), 1)

        mono_out, drr = process_mono_rir(raw[0], fs)
        self.assertEqual(mono_out.ndim, 1)
        self.assertGreater(mono_out.size, 0)
        self.assertTrue(np.isfinite(drr))

    def test_determinism_across_reruns(self):
        for env_name, robot in [
            ("warehouse_aisles", True),
            ("l_shaped_apartment", False),
            ("urban_street_canyon", True),
        ]:
            s1 = build_scene(env_name, seed=2026, fs=16000, robot=robot, compute_rir=True)
            s2 = build_scene(env_name, seed=2026, fs=16000, robot=robot, compute_rir=True)
            self.assertTrue(np.array_equal(s1.mic_array.positions, s2.mic_array.positions))
            for m in range(s1.mic_array.n_mics):
                for k in range(len(s1.sources)):
                    self.assertTrue(np.array_equal(s1.room.rir[m][k], s2.room.rir[m][k]))

    def test_material_logging_accuracy_all_envs_m1(self):
        for env_name in ALL_ENVS:
            sc = build_scene(env_name, seed=314, fs=16000, compute_rir=False)
            self.assertIn("floor", sc.spec.materials_used)
            self.assertIn("ceiling", sc.spec.materials_used)
            for k, v in sc.spec.materials_used.items():
                self.assertIs(type(k), str)
                self.assertIs(type(v), str, f"{env_name}: non-str material {k}={v!r}")
            for tag in sc.wall_tags:
                self.assertTrue(tag.material_name, f"{env_name}: empty wall_tag material")

    def test_cli_bank_generators_smoke_and_npz_contract(self):
        """End-to-end smoke test of both bank scripts + --help cleanup + M4 resume + NPZ contract."""
        py = sys.executable

        for script_name in ("gen_synth_rir_bank.py", "gen_robot_rir_bank.py"):
            h = subprocess.run(
                [py, str(REPO_ROOT / "scripts" / script_name), "--help"],
                capture_output=True,
                text=True,
                check=True,
            )
            for old_flag in ("--outdoor", "--industrial", "--parking_garage", "--worship_hall", "--include_new"):
                self.assertNotIn(old_flag, h.stdout, f"{script_name} --help still exposes {old_flag}")

        with tempfile.TemporaryDirectory() as td:
            synth_dir = Path(td) / "synth"
            robot_dir = Path(td) / "robot"

            # 1. Mono bank generator on realistic envs
            r1 = subprocess.run(
                [
                    py,
                    str(REPO_ROOT / "scripts" / "gen_synth_rir_bank.py"),
                    "--out_dir",
                    str(synth_dir),
                    "--fs",
                    "16000",
                    "--only_envs",
                    "l_shaped_apartment,warehouse_aisles",
                    "--l_shaped_apartment",
                    "1",
                    "--warehouse_aisles",
                    "1",
                    "--workers",
                    "1",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr + r1.stdout)
            self.assertTrue(
                (synth_dir / "wav" / "l_shaped_apartment" / "l_shaped_apartment_00000.wav").exists()
            )
            self.assertTrue(
                (synth_dir / "wav" / "warehouse_aisles" / "warehouse_aisles_00000.wav").exists()
            )

            # M4 resume check: add 1 domestic_kitchen and verify summary.csv keeps ALL 3 envs!
            r1b = subprocess.run(
                [
                    py,
                    str(REPO_ROOT / "scripts" / "gen_synth_rir_bank.py"),
                    "--out_dir",
                    str(synth_dir),
                    "--fs",
                    "16000",
                    "--only_envs",
                    "l_shaped_apartment,warehouse_aisles,domestic_kitchen",
                    "--l_shaped_apartment",
                    "1",
                    "--warehouse_aisles",
                    "1",
                    "--domestic_kitchen",
                    "1",
                    "--workers",
                    "1",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r1b.returncode, 0, r1b.stderr + r1b.stdout)
            summary_txt = (synth_dir / "summary.csv").read_text()
            for e in ("l_shaped_apartment", "warehouse_aisles", "domestic_kitchen"):
                self.assertIn(e, summary_txt)

            # Legacy env rejected cleanly
            r_bad = subprocess.run(
                [
                    py,
                    str(REPO_ROOT / "scripts" / "gen_robot_rir_bank.py"),
                    "--out_dir",
                    str(robot_dir),
                    "--rooms",
                    "1",
                    "--envs",
                    "office",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(r_bad.returncode, 0)

            # 2. Robot bank generator + standalone NPZ / numpy-scipy spatial convolution contract
            r2 = subprocess.run(
                [
                    py,
                    str(REPO_ROOT / "scripts" / "gen_robot_rir_bank.py"),
                    "--out_dir",
                    str(robot_dir),
                    "--fs",
                    "32000",
                    "--rooms",
                    "3",
                    "--envs",
                    "domestic_kitchen,urban_street_canyon,l_shaped_apartment",
                    "--workers",
                    "1",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr + r2.stdout)

            manifest_rows = [
                json.loads(line)
                for line in (robot_dir / "manifest.jsonl").read_text().splitlines()
                if line.strip()
            ]
            self.assertEqual(len(manifest_rows), 3)

            required_keys = {
                "event_rir",
                "noise_rir",
                "ego_rir",
                "room_dim",
                "footprint_xy",
                "mic_coords",
                "event_src",
                "noise_src",
                "ego_src",
                "robot_center",
                "array_layout",
            }
            rng = np.random.default_rng(123)
            T = 16000
            dry_event = rng.normal(0.0, 0.05, T).astype(np.float32)
            dry_noise = rng.normal(0.0, 0.05, T).astype(np.float32)
            dry_ego = rng.normal(0.0, 0.05, T).astype(np.float32)

            for row in manifest_rows:
                npz_path = robot_dir / row["npz"]
                self.assertTrue(npz_path.exists())
                with np.load(npz_path) as d:
                    self.assertTrue(required_keys.issubset(set(d.files)))
                    ev = d["event_rir"]
                    nz = d["noise_rir"]
                    eg = d["ego_rir"]
                    n_mics = row["n_mics"]
                    for arr in (ev, nz, eg):
                        self.assertEqual(arr.dtype, np.float32)
                        self.assertEqual(arr.ndim, 2)
                        self.assertEqual(arr.shape[0], n_mics)
                        self.assertGreater(arr.shape[1], 16)
                        self.assertTrue(bool(np.isfinite(arr).all()))
                        # Every mic channel is non-degenerate
                        self.assertTrue(bool(np.all(np.max(np.abs(arr), axis=1) > 1e-4)))
                    self.assertEqual(d["mic_coords"].shape, (n_mics, 3))

                    # Pure numpy/scipy N-channel convolution + SNR mixing + peak cap (hl-sed spatial contract)
                    wet_ev = np.stack([fftconvolve(dry_event, ev[m], mode="full")[:T] for m in range(n_mics)])
                    wet_nz = np.stack([fftconvolve(dry_noise, nz[m], mode="full")[:T] for m in range(n_mics)])
                    wet_eg = np.stack([fftconvolve(dry_ego, eg[m], mode="full")[:T] for m in range(n_mics)])
                    ev_rms = float(np.sqrt(np.mean(wet_ev**2)))
                    nz_rms = float(np.sqrt(np.mean(wet_nz**2))) + 1e-8
                    eg_rms = float(np.sqrt(np.mean(wet_eg**2))) + 1e-8
                    mix = (
                        wet_ev
                        + wet_nz * (ev_rms / (10.0 ** (5.0 / 20.0)) / nz_rms)
                        + wet_eg * (ev_rms / (10.0 ** (10.0 / 20.0)) / eg_rms)
                    )
                    peak = float(np.max(np.abs(mix))) + 1e-8
                    if peak > 0.99:
                        mix = mix * (0.99 / peak)
                    self.assertEqual(mix.shape, (n_mics, T))
                    self.assertTrue(bool(np.isfinite(mix).all()))
                    self.assertLessEqual(float(np.max(np.abs(mix))), 0.99 + 1e-6)

    def test_all_10_envs_mono_and_robot_geometry_and_rirs(self):
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            for env_name in ALL_ENVS:
                with self.subTest(env=env_name):
                    for seed in (101, 202):
                        sc_mono = build_scene(
                            env_name, seed=seed, fs=32000, robot=False, compute_rir=True
                        )
                        assert_scene_geometry_valid(self, sc_mono)
                        self.assertIsNotNone(sc_mono.acoustics.rt60_s)
                        self.assertTrue(0.02 <= sc_mono.acoustics.rt60_s <= 10.0)

                        sc_rob = build_scene(
                            env_name, seed=seed + 500, fs=32000, robot=True, compute_rir=True
                        )
                        assert_scene_geometry_valid(self, sc_rob)
                        self.assertIsNotNone(sc_rob.mic_array)
                        self.assertTrue(2 <= sc_rob.mic_array.n_mics <= 8)
                        self.assertLessEqual(float(sc_rob.room.rt_args["receiver_radius"]), 0.20 + 1e-9)
                        self.assertIsNotNone(sc_rob.robot_mesh)
                        self.assertEqual(sc_rob.robot_mesh.total_cad_triangles, 393270)
                        self.assertTrue(any(s.role == "ego" for s in sc_rob.sources))

            ray_warns = [w for w in ws if "100000" in str(w.message)]
            self.assertEqual(ray_warns, [], f"Unexpected >100k ray warnings: {ray_warns}")

    def test_package_version_and_hl_rir_cli_subcommands(self):
        """Verify `hlrir.__version__`, top-level exports, and all `hl-rir` CLI subcommands."""
        self.assertIsInstance(hlrir.__version__, str)
        self.assertTrue(len(hlrir.__version__) > 0)
        for sym in (
            "build_scene",
            "list_envs",
            "visualize_env",
            "animate_wavefront",
            "animate_orbit",
            "export_interactive_html",
        ):
            self.assertTrue(hasattr(hlrir, sym), f"hlrir missing top-level export {sym}")

        # Prefer installed console script in the active venv, falling back to `python -m hlrir.cli`
        cli_bin = Path(sys.executable).parent / "hl-rir"
        cli_cmd = [str(cli_bin)] if cli_bin.exists() else [sys.executable, "-m", "hlrir.cli"]

        r_ver = subprocess.run(cli_cmd + ["--version"], capture_output=True, text=True, check=False)
        self.assertEqual(r_ver.returncode, 0, r_ver.stderr + r_ver.stdout)
        self.assertIn(hlrir.__version__, r_ver.stdout)

        r_list = subprocess.run(cli_cmd + ["list"], capture_output=True, text=True, check=False)
        self.assertEqual(r_list.returncode, 0, r_list.stderr + r_list.stdout)
        for env_name in EXPECTED_ACTIVE_ENVS:
            self.assertIn(env_name, r_list.stdout)

        r_json = subprocess.run(
            cli_cmd + ["list", "--category", "cluttered", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r_json.returncode, 0, r_json.stderr + r_json.stdout)
        rows = json.loads(r_json.stdout)
        self.assertEqual(len(rows), len(list_envs("cluttered")))
        self.assertTrue(all(r["category"] == "cluttered" for r in rows))

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # gen-mono
            mono_dir = td_path / "mono"
            r_mono = subprocess.run(
                cli_cmd
                + [
                    "gen-mono",
                    "--out_dir",
                    str(mono_dir),
                    "--fs",
                    "16000",
                    "--only_envs",
                    "domestic_kitchen",
                    "--domestic_kitchen",
                    "1",
                    "--workers",
                    "1",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_mono.returncode, 0, r_mono.stderr + r_mono.stdout)
            self.assertTrue((mono_dir / "wav" / "domestic_kitchen" / "domestic_kitchen_00000.wav").exists())

            # gen-robot
            robot_dir = td_path / "robot"
            r_robot = subprocess.run(
                cli_cmd
                + [
                    "gen-robot",
                    "--out_dir",
                    str(robot_dir),
                    "--fs",
                    "16000",
                    "--rooms",
                    "1",
                    "--envs",
                    "l_shaped_apartment",
                    "--workers",
                    "1",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_robot.returncode, 0, r_robot.stderr + r_robot.stdout)
            self.assertTrue((robot_dir / "manifest.jsonl").exists())

            # viz
            sheet_png = td_path / "sheet.png"
            r_viz = subprocess.run(
                cli_cmd
                + [
                    "viz",
                    "domestic_kitchen",
                    "--seed",
                    "42",
                    "--fs",
                    "16000",
                    "--robot",
                    "--n-mics",
                    "4",
                    "--dpi",
                    "90",
                    "--out",
                    str(sheet_png),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_viz.returncode, 0, r_viz.stderr + r_viz.stdout)
            self.assertTrue(sheet_png.exists() and sheet_png.stat().st_size > 10_000)
            self.assertIn(str(sheet_png), r_viz.stdout)

            # animate (wavefront GIF)
            wf_gif = td_path / "wf.gif"
            r_anim = subprocess.run(
                cli_cmd
                + [
                    "animate",
                    "domestic_kitchen",
                    "--mode",
                    "wavefront",
                    "--seed",
                    "42",
                    "--fs",
                    "16000",
                    "--n-frames",
                    "6",
                    "--fps",
                    "10",
                    "--t-max-ms",
                    "30",
                    "--out",
                    str(wf_gif),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_anim.returncode, 0, r_anim.stderr + r_anim.stdout)
            self.assertTrue(wf_gif.exists() and wf_gif.stat().st_size > 5_000)

            # animate (orbit GIF)
            orb_gif = td_path / "orbit.gif"
            r_orb = subprocess.run(
                cli_cmd
                + [
                    "animate",
                    "domestic_kitchen",
                    "--mode",
                    "orbit",
                    "--seed",
                    "42",
                    "--fs",
                    "16000",
                    "--n-frames",
                    "6",
                    "--fps",
                    "10",
                    "--no-rir",
                    "--out",
                    str(orb_gif),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_orb.returncode, 0, r_orb.stderr + r_orb.stdout)
            self.assertTrue(orb_gif.exists() and orb_gif.stat().st_size > 5_000)

            # html (zero-CDN interactive 3D viewer)
            viewer_html = td_path / "viewer.html"
            r_html = subprocess.run(
                cli_cmd
                + [
                    "html",
                    "l_shaped_apartment",
                    "--seed",
                    "42",
                    "--fs",
                    "16000",
                    "--robot",
                    "--out",
                    str(viewer_html),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_html.returncode, 0, r_html.stderr + r_html.stdout)
            html_txt = viewer_html.read_text()
            self.assertGreater(len(html_txt), 20_000)
            self.assertNotIn("https://cdn", html_txt)
            self.assertNotIn("unpkg.com", html_txt)

    def test_all_composite_object_templates_physics(self):
        from hlrir.envs import (
            ALL_OBJECT_TYPES,
            OrientedPrism,
            append_object_to_room,
            build_extruded_room,
            build_object_primitives,
            make_material,
            point_in_room_air,
        )

        self.assertGreaterEqual(len(ALL_OBJECT_TYPES), 20)
        rng = np.random.default_rng(1234)
        poly = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], dtype=float)
        H = 6.0
        outer_vol = 10.0 * 10.0 * H

        for obj_type in ALL_OBJECT_TYPES:
            _, prims, _ = build_object_primitives(obj_type, name=obj_type, center_xy=(5.0, 5.0), yaw_rad=0.45)
            boxes = [p.bounding_box if isinstance(p, OrientedPrism) else p for p, _ in prims]
            for i in range(len(boxes)):
                self.assertGreaterEqual(boxes[i].z_min, 0.0029, f"{obj_type}:{boxes[i].name}")
                for j in range(i + 1, len(boxes)):
                    self.assertFalse(
                        boxes[i].overlaps_3d(boxes[j], pad_xy=-1e-4, pad_z=-1e-4),
                        f"{obj_type}: sub-parts overlap ({boxes[i].name} vs {boxes[j].name})",
                    )

            mat = make_material("gypsum_drywall", rng)
            room, wtags = build_extruded_room(
                poly, H,
                [("wall", "gypsum_drywall", mat)] * 4,
                floor_spec=("poured_concrete", make_material("poured_concrete", rng)),
                ceiling_spec=("gypsum_drywall", mat),
                fs=16000, max_order=1, ray_tracing=False,
            )
            obstacles, objects = [], []
            obj_spec = append_object_to_room(
                room, obj_type, rng, wtags, obstacles, objects,
                name=obj_type, center_xy=(5.0, 5.0), yaw_rad=0.45,
            )
            self.assertEqual(len(objects), 1)
            self.assertEqual(len(obj_spec.part_names), len(obstacles))
            obs_vol = 0.0
            for o in obstacles:
                self.assertEqual(o.object_id, obj_type)
                self.assertFalse(
                    point_in_room_air(o.center, poly, H, obstacles),
                    f"{obj_type}: {o.name} center inside air",
                )
                if len(o.wall_indices) == 10:
                    r = 0.5 * o.size[0]
                    obs_vol += 0.5 * 8 * (r ** 2) * np.sin(2.0 * np.pi / 8.0) * o.size[2]
                else:
                    obs_vol += o.size[0] * o.size[1] * o.size[2]
            self.assertLess(abs(float(room.get_volume()) - (outer_vol - obs_vol)), 1e-3, obj_type)

    def test_dynamic_add_and_populate_objects(self):
        # Test adding multi-part objects dynamically onto a live robot scene & recomputing RIR
        sc = build_scene(
            "vaulted_gym_hangar",
            seed=99,
            fs=16000,
            robot=True,
            n_mics=4,
            form_factor="unitree_g1",
            compute_rir=False,
        )
        n_obs_before = len(sc.obstacles)
        vol_before = float(sc.room.get_volume())
        sofa = sc.add_object("sofa", yaw_rad=0.3)
        self.assertEqual(sofa.object_type, "sofa")
        self.assertEqual(len(sofa.part_names), 5)
        self.assertGreater(len(sc.obstacles), n_obs_before)

        added = sc.populate_objects(["cafe_bistro_set", "potted_plant", "human_standing"])
        self.assertEqual(len(added), 3)
        self.assertLess(float(sc.room.get_volume()), vol_before - 0.5)
        sc.compute_rir(force=True)
        assert_scene_geometry_valid(self, sc)

        # Verify built-in composite rooms carry ObjectSpec entries
        for env_name in (
            "l_shaped_apartment",
            "bedroom_ensuite_coupled",
            "cafe_restaurant_dining",
            "open_plan_office",
            "suburban_campus_courtyard",
            "loading_bay_threshold",
        ):
            s_env = build_scene(env_name, seed=42, fs=16000, robot=False, compute_rir=False)
            self.assertGreaterEqual(len(s_env.objects), 1, f"{env_name} should include composite objects")
            d = s_env.to_dict()
            self.assertEqual(len(d["objects"]), len(s_env.objects))

    def test_configurable_n_mics_any_form_factor(self):
        from hlrir.banks import generate_robot_task, parse_n_mics_spec
        from hlrir.cli import build_parser

        # Parser accepts single int, range, list, None
        self.assertIsNone(parse_n_mics_spec(None))
        self.assertEqual(parse_n_mics_spec(6), (6,))
        self.assertEqual(parse_n_mics_spec("1"), (1,))
        self.assertEqual(parse_n_mics_spec("2-5"), (2, 3, 4, 5))
        self.assertEqual(parse_n_mics_spec("3:4"), (3, 4))
        self.assertEqual(parse_n_mics_spec("1, 4, 12"), (1, 4, 12))
        self.assertEqual(parse_n_mics_spec([2, 8]), (2, 8))
        for bad in (0, -1, "", "5-2", "0-4", "1-2-3", "abc", "4,0"):
            with self.assertRaises(ValueError, msg=f"should reject {bad!r}"):
                parse_n_mics_spec(bad)

        # CLI exposes --n-mics on gen-robot
        args = build_parser().parse_args(["gen-robot", "--n-mics", "2,4,10", "--rooms", "1"])
        self.assertEqual(args.n_mics, "2,4,10")

        # Explicit n_mics outside default range works cleanly on Unitree G1 STL
        for ff, n in (("unitree_g1", 1), ("unitree_g1", 10)):
            sc = build_scene(
                "l_shaped_apartment",
                seed=77,
                fs=16000,
                robot=True,
                form_factor=ff,
                n_mics=n,
                compute_rir=False,
            )
            self.assertEqual(sc.mic_array.n_mics, n)
            self.assertEqual(sc.mic_array.positions.shape, (n, 3))

        # generate_robot_task honors explicit n_mics_choices override
        import os

        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "npz"), exist_ok=True)
            row = generate_robot_task(
                ("robot_00000", 0, 16000, tmp, 42, ("l_shaped_apartment",), ("unitree_g1",), (10,))
            )
            self.assertEqual(row["form_factor"], "unitree_g1")
            self.assertEqual(row["n_mics"], 10)
            with np.load(os.path.join(tmp, row["npz"])) as d:
                self.assertEqual(d["event_rir"].shape[0], 10)
                self.assertEqual(d["mic_coords"].shape, (10, 3))

    def test_compute_source_doa_math(self):
        from hlrir import compute_source_doa

        mics = np.array([[1.0, 2.0, 1.0], [1.0, 2.0, 1.0]], dtype=float)

        # World +X with yaw=0 -> forward (az=0, el=0)
        d = compute_source_doa((3.0, 2.0, 1.0), mics, yaw_rad=0.0)
        self.assertAlmostEqual(d["azimuth_rad"], 0.0, places=6)
        self.assertAlmostEqual(d["elevation_rad"], 0.0, places=6)
        self.assertAlmostEqual(d["distance_m"], 2.0, places=6)
        np.testing.assert_allclose(d["xyz"], [1.0, 0.0, 0.0], atol=1e-6)

        # World +Y with yaw=0 -> left (+90 deg); with yaw=+90 deg -> forward (0 deg)
        d_left = compute_source_doa((1.0, 4.0, 1.0), mics, yaw_rad=0.0)
        self.assertAlmostEqual(d_left["azimuth_deg"], 90.0, places=5)
        np.testing.assert_allclose(d_left["xyz"], [0.0, 1.0, 0.0], atol=1e-6)

        d_rot = compute_source_doa((1.0, 4.0, 1.0), mics, yaw_rad=float(np.pi / 2.0))
        self.assertAlmostEqual(d_rot["azimuth_deg"], 0.0, places=5)
        np.testing.assert_allclose(d_rot["xyz"], [1.0, 0.0, 0.0], atol=1e-6)

        # 45 deg elevation ahead and -45 deg below
        d_up = compute_source_doa((2.0, 2.0, 2.0), mics, yaw_rad=0.0)
        self.assertAlmostEqual(d_up["azimuth_deg"], 0.0, places=5)
        self.assertAlmostEqual(d_up["elevation_deg"], 45.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(d_up["xyz"])), 1.0, places=6)

        d_down = compute_source_doa((2.0, 2.0, 0.0), mics, yaw_rad=0.0)
        self.assertAlmostEqual(d_down["elevation_deg"], -45.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(d_down["xyz"])), 1.0, places=6)

    def test_localization_multi_event_scene_and_bank(self):
        import os

        from hlrir import build_robot_scene, compute_source_doa
        from hlrir.banks import generate_robot_task
        from hlrir.cli import build_parser

        # CLI defaults for gen-robot: all envs, all form factors, 3d layout
        default_args = build_parser().parse_args(["gen-robot", "--rooms", "1800"])
        self.assertEqual(default_args.envs, "all")
        self.assertEqual(default_args.form_factors, "all")
        self.assertEqual(default_args.layout, "3d")
        self.assertEqual(default_args.n_events, 1)

        # CLI flags for SELD / localization bank generation
        args = build_parser().parse_args(
            ["gen-robot", "--n-events", "4", "--layout", "head_and_chest", "--rooms", "1"]
        )
        self.assertEqual(args.n_events, 4)
        self.assertEqual(args.layout, "head_and_chest")

        # 3D-aperture multi-event scene
        sc = build_robot_scene(
            "l_shaped_apartment",
            seed=101,
            fs=16000,
            form_factor="unitree_g1",
            layout="head_and_chest",
            n_mics=4,
            n_events=3,
            compute_rir=True,
        )
        assert_scene_geometry_valid(self, sc)
        self.assertGreater(sc.mic_array.z_aperture_m, 0.02)
        self.assertIsNotNone(sc.mic_array.centroid)

        ev_sources = [s for s in sc.sources if s.role == "event"]
        self.assertEqual(len(ev_sources), 3)
        for s in sc.sources:
            self.assertIsNotNone(s.azimuth_rad)
            self.assertIsNotNone(s.elevation_rad)
            self.assertIsNotNone(s.doa_xyz)
            self.assertAlmostEqual(float(np.linalg.norm(s.doa_xyz)), 1.0, places=5)
            self.assertGreater(s.distance_m, 0.0)

        # Bank deliverable: NPZ + manifest contain complete DOA & multi-event RIRs
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "npz"), exist_ok=True)
            row = generate_robot_task(
                (
                    "robot_00000",
                    0,
                    16000,
                    tmp,
                    101,
                    ("l_shaped_apartment",),
                    ("unitree_g1",),
                    (4,),
                    3,
                    "head_and_chest",
                )
            )
            self.assertEqual(row["n_events"], 3)
            self.assertEqual(row["array_layout"], "head_and_chest")
            self.assertGreater(row["z_aperture_m"], 0.02)
            self.assertEqual(len(row["event_doas"]), 3)
            self.assertEqual(len(row["event_srcs"]), 3)
            self.assertEqual(len(row["rir_lengths"]["events"]), 3)
            self.assertIn("azimuth_deg", row["event_doa"])
            self.assertIn("elevation_deg", row["event_doa"])

            with np.load(os.path.join(tmp, row["npz"])) as d:
                self.assertEqual(d["event_rir"].shape[0], 4)
                self.assertEqual(d["event_rirs"].shape[:2], (3, 4))
                self.assertEqual(d["event_rir_lengths"].shape, (3,))
                self.assertEqual(d["event_srcs"].shape, (3, 3))
                self.assertEqual(d["event_doas_xyz"].shape, (3, 3))
                self.assertEqual(d["event_az_el_rads"].shape, (3, 2))
                self.assertEqual(d["event_doa_xyz"].shape, (3,))
                self.assertEqual(d["event_az_el_rad"].shape, (2,))
                self.assertEqual(d["noise_doa_xyz"].shape, (3,))
                self.assertEqual(d["ego_doa_xyz"].shape, (3,))
                self.assertGreater(float(d["z_aperture_m"]), 0.02)

                # Legacy event_rir matches event_rirs[0] exactly
                L0 = int(d["event_rir_lengths"][0])
                np.testing.assert_array_equal(d["event_rir"], d["event_rirs"][0, :, :L0])

                # Stored DOA matches recomputation from saved geometry + yaw_rad
                for k in range(3):
                    ref = compute_source_doa(
                        d["event_srcs"][k], d["mic_coords"], yaw_rad=float(d["yaw_rad"])
                    )
                    np.testing.assert_allclose(d["event_doas_xyz"][k], ref["xyz"], atol=1e-5)
                    np.testing.assert_allclose(
                        d["event_az_el_rads"][k],
                        [ref["azimuth_rad"], ref["elevation_rad"]],
                        atol=1e-5,
                    )

    def test_azimuth_elevation_all_envs_and_form_factors_matrix(self):
        import os

        from hlrir import ALL_ENVS, build_robot_scene
        from hlrir.banks import generate_synth_task
        from hlrir.envs import ROBOT_FORM_FACTORS, ROBOT_PROFILES

        # 1. Every combination of all 17 envs x all built-in STL robot models with layout='3d'
        #    produces valid 3D vertical aperture (z_aperture_m > 0.02 m) and valid
        #    azimuth/elevation DOA ground truth for every source.
        self.assertEqual(len(ALL_ENVS), 17)
        self.assertEqual(ROBOT_FORM_FACTORS, ("unitree_g1",))

        for e_idx, env_name in enumerate(ALL_ENVS):
            for f_idx, ff in enumerate(ROBOT_FORM_FACTORS):
                sc = build_robot_scene(
                    env_name,
                    seed=5000 + e_idx * 31 + f_idx,
                    fs=16000,
                    form_factor=ff,
                    layout="3d",
                    n_mics=4,
                    n_events=2,
                    compute_rir=False,
                )
                self.assertEqual(
                    sc.mic_array.layout,
                    ROBOT_PROFILES[ff].default_3d_layout,
                    f"{env_name} x {ff}: layout='3d' did not resolve to default_3d_layout",
                )
                self.assertGreater(
                    sc.mic_array.z_aperture_m,
                    0.02,
                    f"{env_name} x {ff}: expected 3D z_aperture_m > 0.02 m, got {sc.mic_array.z_aperture_m}",
                )
                ev_sources = [s for s in sc.sources if s.role == "event"]
                self.assertEqual(len(ev_sources), 2, f"{env_name} x {ff}: expected 2 events")
                for src in sc.sources:
                    self.assertIsNotNone(src.azimuth_rad)
                    self.assertIsNotNone(src.elevation_rad)
                    self.assertIsNotNone(src.doa_xyz)
                    self.assertTrue(-np.pi - 1e-6 <= src.azimuth_rad <= np.pi + 1e-6)
                    self.assertTrue(-np.pi / 2 - 1e-6 <= src.elevation_rad <= np.pi / 2 + 1e-6)
                    self.assertAlmostEqual(float(np.linalg.norm(src.doa_xyz)), 1.0, places=5)
                    self.assertGreater(src.distance_m, 0.0)

        # 2. Mono bank generator (`gen-mono`) also emits azimuth/elevation DOA in NPZ + manifest
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "wav", "domestic_kitchen"), exist_ok=True)
            os.makedirs(os.path.join(tmp, "npz", "domestic_kitchen"), exist_ok=True)
            row = generate_synth_task(
                ("domestic_kitchen_00000", "domestic_kitchen", 0, 16000, tmp, 42)
            )
            self.assertIn("event_doa", row)
            self.assertIn("noise_doa", row)
            self.assertIn("azimuth_deg", row["event_doa"])
            self.assertIn("elevation_deg", row["event_doa"])
            with np.load(os.path.join(tmp, row["npz"])) as d:
                self.assertEqual(d["event_doa_xyz"].shape, (3,))
                self.assertEqual(d["event_az_el_rad"].shape, (2,))
                self.assertEqual(d["noise_doa_xyz"].shape, (3,))
                self.assertEqual(d["noise_az_el_rad"].shape, (2,))
                self.assertAlmostEqual(float(np.linalg.norm(d["event_doa_xyz"])), 1.0, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
