#!/usr/bin/env python3
"""Tests for semantic emitters, pose sampling, visibility ground truth & USD robot RIR banks."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HAS_PXR = importlib.util.find_spec("pxr") is not None
APT_1122_USDC = (
    REPO_ROOT
    / "data"
    / "usd_samples"
    / "raresense_apt_0000"
    / "scan"
    / "apartment_1122_textured"
    / "apartment_1122.usdc"
)

from hlrir.cli import main as cli_main
from hlrir.envs.stl_robot import load_robot_mesh
from hlrir.sim import SimConfig, pack_robot_asset_packet
from hlrir.usd import (
    USD_BANK_GENERATOR_TAG,
    DoorConfig,
    PortalConfig,
    USDBankConfig,
    USDCompileConfig,
    classify_source_visibilities,
    compile_usd_scene,
    extract_scene_emitters,
    generate_usd_robot_bank,
    sample_robot_poses,
)


def _define_box(stage, path: str, bmin, bmax, *, double_sided=False):
    from pxr import Gf, UsdGeom, Vt  # type: ignore

    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    pts = [
        Gf.Vec3f(x0, y0, z0), Gf.Vec3f(x1, y0, z0), Gf.Vec3f(x1, y1, z0), Gf.Vec3f(x0, y1, z0),
        Gf.Vec3f(x0, y0, z1), Gf.Vec3f(x1, y0, z1), Gf.Vec3f(x1, y1, z1), Gf.Vec3f(x0, y1, z1),
    ]
    faces = [
        (0, 3, 2), (0, 2, 1), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
        (3, 0, 4), (3, 4, 7), (1, 2, 6), (1, 6, 5),
    ]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([i for tri in faces for i in tri]))
    mesh.CreateDoubleSidedAttr(bool(double_sided))
    return mesh


def _define_quad(stage, path: str, corners, *, double_sided=True):
    from pxr import Gf, UsdGeom, Vt  # type: ignore

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*c) for c in corners]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
    mesh.CreateDoubleSidedAttr(bool(double_sided))
    return mesh


def _write_furnished_apartment_usda(path: Path) -> None:
    """Create a 2-room Z-up meter apartment with multi-part fridge, sink/faucet, TV, sofa, door & window."""
    from pxr import Usd, UsdGeom  # type: ignore

    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.Xform.Define(st, "/Root")

    # 8 x 5 x 3 m shell with east window
    _define_quad(st, "/Root/floor_0", [(0, 0, 0), (8, 0, 0), (8, 5, 0), (0, 5, 0)], double_sided=False)
    _define_quad(st, "/Root/ceiling_0", [(0, 0, 3), (0, 5, 3), (8, 5, 3), (8, 0, 3)], double_sided=False)
    _define_quad(st, "/Root/wall_west", [(0, 0, 0), (0, 5, 0), (0, 5, 3), (0, 0, 3)], double_sided=False)
    _define_quad(st, "/Root/wall_south", [(0, 0, 0), (8, 0, 0), (8, 0, 3), (0, 0, 3)], double_sided=False)
    _define_quad(st, "/Root/wall_north", [(8, 5, 0), (0, 5, 0), (0, 5, 3), (8, 5, 3)], double_sided=False)
    _define_quad(st, "/Root/window_0", [(8, 0, 0), (8, 5, 0), (8, 5, 3), (8, 0, 3)], double_sided=False)

    # Interior double-sided partition at x = 4.2 with doorway y in [2.0, 3.0], z in [0, 2.2]
    _define_quad(st, "/Root/wall_part_a", [(4.2, 0, 0), (4.2, 2.0, 0), (4.2, 2.0, 3), (4.2, 0, 3)], double_sided=True)
    _define_quad(st, "/Root/wall_part_b", [(4.2, 3.0, 0), (4.2, 5.0, 0), (4.2, 5.0, 3), (4.2, 3.0, 3)], double_sided=True)
    _define_quad(st, "/Root/wall_part_t", [(4.2, 2.0, 2.2), (4.2, 3.0, 2.2), (4.2, 3.0, 3), (4.2, 2.0, 3)], double_sided=True)
    _define_box(st, "/Root/door_0001", (4.16, 2.0, 0.0), (4.24, 3.0, 2.2))

    # Kitchen (west room): multi-part fridge (3 overlapping parts) + sink + faucet
    UsdGeom.Xform.Define(st, "/Root/kitchen_01")
    _define_box(st, "/Root/kitchen_01/r24i1_fridge_surround", (0.1, 0.2, 0.0), (0.8, 0.9, 1.9))
    _define_box(st, "/Root/kitchen_01/r34i1_fresh_door", (0.8, 0.22, 0.7), (0.86, 0.88, 1.85))
    _define_box(st, "/Root/kitchen_01/r34i1_freezer_door", (0.8, 0.22, 0.05), (0.86, 0.88, 0.68))
    _define_box(st, "/Root/kitchen_01/r27i1_sink", (0.1, 3.8, 0.7), (0.7, 4.5, 0.92))
    _define_box(st, "/Root/kitchen_01/r28i1_faucet", (0.2, 4.1, 0.92), (0.4, 4.2, 1.18))

    # Living room (east room): TV + sofa
    UsdGeom.Xform.Define(st, "/Root/living_room_01")
    _define_box(st, "/Root/living_room_01/r160i1_tv", (5.2, 4.7, 0.9), (6.5, 4.85, 1.65))
    _define_box(st, "/Root/living_room_01/r143i1_sofa", (5.0, 0.3, 0.0), (6.8, 1.15, 0.85))

    st.GetRootLayer().Save()


@unittest.skipUnless(HAS_PXR, "usd-core (`pxr`) not installed")
class TestUSDBanks(unittest.TestCase):
    def test_emitter_deduplication_surface_anchoring_and_visibility(self):
        """Multi-part fridge deduplicates to 1 emitter; anchors face open room; visibility matches geometry."""
        with tempfile.TemporaryDirectory() as td:
            usd_path = Path(td) / "apt.usda"
            _write_furnished_apartment_usda(usd_path)
            compiled = compile_usd_scene(
                usd_path,
                config=USDCompileConfig(
                    door=DoorConfig(policy="open_interior_doors", open_angle_deg=90.0),
                    portal=PortalConfig(semi_open_prob=1.0, open_aperture_frac=0.5),
                ),
            )
            self.assertTrue(compiled.qa.passed, f"QA errors: {compiled.qa.errors}")

            emitters = extract_scene_emitters(compiled, rng=np.random.default_rng(7), n_speech=2, n_footsteps=1)
            labels = [e.label for e in emitters]
            # 3 fridge parts merged -> exactly 1 fridge emitter; sink suppressed by nearby faucet
            self.assertEqual(labels.count("fridge"), 1)
            self.assertEqual(labels.count("faucet"), 1)
            self.assertEqual(labels.count("sink"), 0)
            self.assertIn("tv", labels)
            self.assertIn("door", labels)
            self.assertEqual(labels.count("speech"), 2)
            self.assertEqual(labels.count("footsteps"), 1)
            self.assertEqual(labels.count("outdoor_ambient"), 1)

            # Fridge anchor sits strictly outside its room-facing (+X or +Y) bbox face
            fridge_em = next(e for e in emitters if e.label == "fridge")
            self.assertTrue(
                fridge_em.position[0] > 0.86 or fridge_em.position[1] > 0.90,
                f"Fridge anchor not outside room-facing bbox: {fridge_em.position}",
            )
            self.assertTrue(
                fridge_em.emitting_normal[0] > 0.5 or fridge_em.emitting_normal[1] > 0.5,
                f"Fridge normal not facing into room: {fridge_em.emitting_normal}",
            )

            # Outdoor ambient sits strictly outside the east window (x > 8.4)
            out_em = next(e for e in emitters if e.label == "outdoor_ambient")
            self.assertGreater(out_em.position[0], 8.4)
            self.assertEqual(out_em.portal_state, "semi_open")

            # Pose sampling & Warp visibility ground truth
            g1 = load_robot_mesh("unitree_g1")
            em_pos = np.asarray([e.position for e in emitters], dtype=np.float32)
            poses = sample_robot_poses(
                compiled, n_poses=3, robot_asset=g1, n_mics=4, layout="head_and_chest",
                directivity="subcardioid", rng=np.random.default_rng(11), min_pose_sep_m=0.8,
                emitter_positions=em_pos, min_emitter_dist_m=0.65,
            )
            self.assertEqual(len(poses), 3)
            for i in range(len(poses)):
                for j in range(i + 1, len(poses)):
                    d = float(np.hypot(poses[i].center_xy[0] - poses[j].center_xy[0], poses[i].center_xy[1] - poses[j].center_xy[1]))
                    self.assertGreaterEqual(d, 0.79)
                # Robot stays well clear of emitter anchors
                d_em = float(np.min(np.linalg.norm(em_pos[:, :2] - np.array(poses[i].center_xy)[None, :], axis=1)))
                self.assertGreaterEqual(d_em, 0.64)

            # Check exact visibility classes from living room mic (6.0, 2.5, 1.2):
            #   - LOS to (6.0, 3.8, 1.2)
            #   - wall_nlos to (2.0, 0.8, 1.2) behind solid partition wall at x=4.2
            #   - portal_coupled to (8.8, 2.5, 1.2) outside east window at x=8.0
            #   - furniture_occluded to (5.9, 0.2, 0.4) behind sofa at y in [0.3, 1.15]
            #   - robot_occluded to (5.0, 2.5, 1.0) when G1 stands at (5.5, 2.5)
            rob_pkt, mats_r = pack_robot_asset_packet(
                g1, center_xy=(5.5, 2.5), yaw_rad=0.0, z_offset=0.003, materials=compiled.materials
            )
            compiled.materials = mats_r
            sess = compiled.to_session(device="cpu")
            test_srcs = np.array(
                [
                    [6.0, 3.8, 1.2],  # los
                    [2.0, 0.8, 1.2],  # wall_nlos
                    [8.8, 2.5, 1.2],  # portal_coupled
                    [5.9, 0.2, 0.4],  # furniture_occluded (sofa)
                    [4.8, 2.5, 1.0],  # robot_occluded (G1 at 5.5, 2.5)
                ],
                dtype=np.float32,
            )
            vis = classify_source_visibilities(
                sess, compiled, np.array([6.0, 2.5, 1.0], dtype=np.float32), test_srcs, robot_mesh=rob_pkt
            )
            self.assertEqual(vis[0]["visibility"], "los")
            self.assertEqual(vis[1]["visibility"], "wall_nlos")
            self.assertEqual(vis[2]["visibility"], "portal_coupled")
            self.assertEqual(vis[3]["visibility"], "furniture_occluded")
            self.assertEqual(vis[3]["occluder"], "sofa")
            self.assertEqual(vis[4]["visibility"], "robot_occluded")

    def test_bank_generation_cache_resume_amortization_and_cli(self):
        """End-to-end bank generation, BVH amortization, manifest schema, resume & `hl-rir gen-usd` CLI."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            usd_path = td_p / "apt_bank.usda"
            _write_furnished_apartment_usda(usd_path)
            out_dir = td_p / "bank_out"
            cache_dir = td_p / "scene_cache"

            cfg = USDBankConfig(
                out_dir=out_dir,
                poses_per_scene=2,
                fs=32000,
                n_mics=4,
                layout="head_and_chest",
                directivity="subcardioid",
                device="cpu",
                sim_config=SimConfig(n_rays=4000, time_thres=0.5, seed=42),
                cache_dir=cache_dir,
                seed=42,
            )
            rows = generate_usd_robot_bank([usd_path], cfg)
            self.assertEqual(len(rows), 2)
            # Compiled cache was written
            self.assertTrue((cache_dir / "apt_bank" / "scene.json").is_file())
            # BVH amortized: built on pose 0, 0.0 ms on pose 1
            self.assertGreater(rows[0]["sim"]["bvh_build_ms"], 0.0)
            self.assertEqual(rows[1]["sim"]["bvh_build_ms"], 0.0)
            self.assertTrue(rows[1]["sim"]["robot_bvh_cache_hit"])

            # Verify manifest & NPZ contract alignment
            for row in rows:
                self.assertEqual(row["generator"], USD_BANK_GENERATOR_TAG)
                self.assertEqual(row["n_mics"], 4)
                self.assertEqual(row["sim"]["n_cad_triangles"], 393_270)
                npz_p = out_dir / row["npz"]
                self.assertTrue(npz_p.is_file())
                with np.load(npz_p) as z:
                    n_s = row["n_sources"]
                    self.assertEqual(z["source_rirs"].shape[0], n_s)
                    self.assertEqual(z["source_rirs"].shape[1], 4)
                    self.assertEqual(z["source_doas_xyz"].shape, (n_s, 3))
                    self.assertEqual(z["source_labels"].shape, (n_s,))
                    self.assertEqual(z["ego_rirs"].shape[0], 2)
                    self.assertTrue(bool(np.isfinite(z["source_rirs"]).all()))
                    self.assertTrue(bool(np.isfinite(z["ego_rirs"]).all()))
                self.assertEqual(len(row["sources"]), row["n_sources"])
                for s_row in row["sources"]:
                    for key in ("label", "kind", "behavior", "room", "doa", "visibility", "occluder", "drr_db"):
                        self.assertIn(key, s_row)

            # Resume adds 0 duplicate rows
            rows_resumed = generate_usd_robot_bank([usd_path], cfg)
            self.assertEqual(len(rows_resumed), 2)
            lines = (out_dir / "manifest.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)

            # CLI `hl-rir gen-usd` smoke test (reading from compiled cache dir!)
            cli_out = td_p / "cli_bank"
            cli_main(
                [
                    "gen-usd",
                    str(cache_dir / "apt_bank"),
                    "--out-dir",
                    str(cli_out),
                    "--poses-per-scene",
                    "1",
                    "--n-mics",
                    "4",
                    "--device",
                    "cpu",
                    "--n-rays",
                    "3000",
                ]
            )
            cli_lines = (cli_out / "manifest.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(cli_lines), 1)
            self.assertEqual(json.loads(cli_lines[0])["scene_id"], "apt_bank")

    @unittest.skipUnless(APT_1122_USDC.is_file(), "Local sample apartment_1122.usdc not downloaded")
    def test_real_apartment_1122_usdc_multipose_bank(self):
        """Real 336k-tri apartment_1122.usdc -> 2-pose 6-mic Unitree G1 bank with clean injection metadata."""
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "apt1122_bank"
            cfg = USDBankConfig(
                out_dir=out_dir,
                poses_per_scene=2,
                fs=32000,
                n_mics=6,
                layout="head_and_chest",
                directivity="subcardioid",
                device="cpu",
                sim_config=SimConfig(n_rays=4000, receiver_radius=0.10, time_thres=0.8, seed=42),
                seed=42,
            )
            rows = generate_usd_robot_bank([APT_1122_USDC], cfg)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]["sim"]["bvh_build_ms"], 0.0)
            labels = [s["label"] for s in rows[0]["sources"]]
            self.assertEqual(labels.count("fridge"), 1)  # 3 fridge parts cleanly deduplicated
            self.assertIn("tv", labels)
            self.assertIn("faucet", labels)
            self.assertIn("speech", labels)
            self.assertIn("outdoor_ambient", labels)
            with np.load(out_dir / rows[0]["npz"]) as z:
                self.assertEqual(z["source_rirs"].shape[1], 6)
                self.assertTrue(bool(np.isfinite(z["source_rirs"]).all()))
                self.assertGreater(float(np.max(np.abs(z["source_rirs"]))), 1e-4)


if __name__ == "__main__":
    unittest.main()
