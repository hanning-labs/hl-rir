#!/usr/bin/env python3
"""Stage 1 tests for `hlrir.backends`: geometry packing, dedup, triangulation, and synthesis."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyroomacoustics as pra
import pyroomacoustics.random as pra_random

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import hlrir
from hlrir.backends import (
    FLAG_OPEN_PORTAL,
    FLAG_OPEN_SKY,
    FLAG_ROBOT_CAD,
    get_backend,
    histograms_to_rirs,
    pack_scene_geometry,
)
from hlrir.envs import ALL_ENVS, build_scene
from hlrir.envs.geometry import triangulate_polygon_3d as envs_triangulate
from hlrir.viz.geometry import triangulate_polygon_3d as viz_triangulate


class TestBackendsGeometry(unittest.TestCase):
    def test_shared_triangulation_deduplicated(self):
        self.assertIs(envs_triangulate, viz_triangulate)

    def test_all_17_envs_mono_and_g1_pack_cleanly_without_double_counting(self):
        for env_name in ALL_ENVS:
            # 1. Mono scene
            sc_mono = build_scene(env_name, seed=42, fs=32000, robot=False, compute_rir=False)
            pkt_m = pack_scene_geometry(sc_mono, use_full_cad=True, verify_area=True)
            self.assertIsNone(pkt_m.robot_mesh)
            self.assertEqual(pkt_m.room_mesh.excluded_wall_indices, [])
            self.assertEqual(pkt_m.n_bands, 8)
            self.assertGreater(pkt_m.room_mesh.n_triangles, 0)
            self.assertEqual(pkt_m.mic_positions.shape, (1, 3))
            self.assertEqual(pkt_m.source_positions.shape, (2, 3))

            # Verify open-sky and solid material H3/H6 invariants
            for m_id in range(pkt_m.materials.n_materials):
                flag = int(pkt_m.materials.flags[m_id])
                abs_row = pkt_m.materials.absorption[m_id]
                if flag & FLAG_OPEN_SKY:
                    self.assertTrue(np.allclose(abs_row, 1.0, atol=1e-5))
                elif flag & FLAG_OPEN_PORTAL:
                    self.assertGreaterEqual(float(np.min(abs_row)), 0.90)
                else:
                    self.assertGreaterEqual(float(np.min(abs_row)), 0.0099)

            # Verify every room triangle geometric normal matches libroom wall.normal
            v = pkt_m.room_mesh.vertices
            idx = pkt_m.room_mesh.indices
            cross = np.cross(v[idx[:, 1]] - v[idx[:, 0]], v[idx[:, 2]] - v[idx[:, 0]])
            norms = np.linalg.norm(cross, axis=1, keepdims=True)
            unit_geo = cross / np.maximum(norms, 1e-12)
            dots = np.einsum("ij,ij->i", unit_geo, pkt_m.room_mesh.normals)
            self.assertTrue(
                bool(np.all(dots > 0.999)),
                f"{env_name}: flipped room triangle normal (min dot={float(np.min(dots)):.4f})",
            )

        # 2. Robot scenes across concave, cluttered, and semi-outdoor archetypes
        for env_name in (
            "l_shaped_apartment",
            "hospital_corridor",
            "domestic_kitchen",
            "warehouse_aisles",
            "urban_street_canyon",
        ):
            sc = build_scene(
                env_name,
                seed=42,
                fs=32000,
                robot=True,
                n_mics=6,
                layout="head_and_chest",
                compute_rir=False,
            )
            pkt = pack_scene_geometry(sc, use_full_cad=True, verify_area=True)

            # Robot proxy walls excluded from room_mesh -> zero double-counting
            robot_wall_ids = {
                t.wall_index for t in sc.wall_tags if t.role in ("robot_chassis", "robot_turret")
            }
            self.assertGreater(len(robot_wall_ids), 100)
            self.assertEqual(set(pkt.room_mesh.excluded_wall_indices), robot_wall_ids)
            packed_wall_ids = set(pkt.room_mesh.tri_wall_ids.tolist())
            self.assertTrue(packed_wall_ids.isdisjoint(robot_wall_ids))

            # Full 393,270-triangle Unitree G1 CAD mesh attached
            self.assertIsNotNone(pkt.robot_mesh)
            assert pkt.robot_mesh is not None
            self.assertEqual(pkt.robot_mesh.n_triangles, 393_270)
            self.assertEqual(pkt.robot_mesh.local_vertices.shape, (393_270 * 3, 3))
            self.assertEqual(pkt.robot_mesh.local_indices.shape, (393_270, 3))
            self.assertEqual(pkt.robot_mesh.tri_mat_ids.shape, (393_270,))
            self.assertEqual(pkt.robot_mesh.local_vertices.dtype, np.float32)
            self.assertEqual(pkt.robot_mesh.local_indices.dtype, np.int32)
            self.assertEqual(pkt.total_triangles, pkt.room_mesh.n_triangles + 393_270)

            # Both G1 material groups (metal & dark) present and bit-matched to room.walls
            robot_mat_ids = set(np.unique(pkt.robot_mesh.tri_mat_ids).tolist())
            self.assertEqual(len(robot_mat_ids), 2)
            for mid in robot_mat_ids:
                self.assertEqual(int(pkt.materials.flags[mid]), FLAG_ROBOT_CAD)

            metal_wall = next(
                sc.room.walls[t.wall_index]
                for t in sc.wall_tags
                if t.role in ("robot_chassis", "robot_turret")
                and t.material_name == "robot_chassis_metal"
            )
            dark_wall = next(
                sc.room.walls[t.wall_index]
                for t in sc.wall_tags
                if t.role in ("robot_chassis", "robot_turret")
                and t.material_name == "robot_rubber_tire"
            )
            by_name = {pkt.materials.names[m]: m for m in robot_mat_ids}
            self.assertTrue(
                np.allclose(
                    pkt.materials.absorption[by_name["robot_chassis_metal"]],
                    metal_wall.absorption,
                    atol=1e-6,
                )
            )
            self.assertTrue(
                np.allclose(
                    pkt.materials.absorption[by_name["robot_rubber_tire"]],
                    dark_wall.absorption,
                    atol=1e-6,
                )
            )

            # Matched-proxy parity mode (`use_full_cad=False`) keeps all walls in room_mesh
            pkt_proxy = pack_scene_geometry(sc, use_full_cad=False, verify_area=True)
            self.assertIsNone(pkt_proxy.robot_mesh)
            self.assertEqual(pkt_proxy.room_mesh.excluded_wall_indices, [])
            self.assertTrue(robot_wall_ids.issubset(set(pkt_proxy.room_mesh.tri_wall_ids.tolist())))

    def test_world_triangles_with_parts_matches_world_triangles(self):
        sc = build_scene(
            "domestic_kitchen", seed=7, fs=16000, robot=True, n_mics=4, compute_rir=False
        )
        assert sc.robot_mesh is not None
        w64 = sc.robot_mesh.world_triangles()
        w32, part_ids, hints = sc.robot_mesh.world_triangles_with_parts(dtype=np.float32)
        self.assertEqual(w32.shape, w64.shape)
        self.assertEqual(part_ids.shape, (w64.shape[0],))
        self.assertEqual(len(hints), len(sc.robot_mesh.part_names))
        self.assertTrue(np.allclose(w32, w64.astype(np.float32), atol=1e-5))

    def test_custom_binary_stl_pack(self):
        hx, hy, hz = 0.20, 0.15, 0.30
        verts = np.array(
            [
                [-hx, -hy, 0.0], [hx, -hy, 0.0], [hx, hy, 0.0], [-hx, hy, 0.0],
                [-hx, -hy, 2 * hz], [hx, -hy, 2 * hz], [hx, hy, 2 * hz], [-hx, hy, 2 * hz],
            ],
            dtype=np.float32,
        )
        faces = [
            (0, 3, 2), (0, 2, 1), (4, 5, 6), (4, 6, 7),
            (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
            (3, 0, 4), (3, 4, 7), (1, 2, 6), (1, 6, 5),
        ]
        with tempfile.TemporaryDirectory() as td:
            stl_path = Path(td) / "mini_bot.stl"
            buf = bytearray(b"test binary STL".ljust(80, b"\x00"))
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
                compute_rir=False,
            )
            pkt = pack_scene_geometry(sc, use_full_cad=True, verify_area=True)
            assert pkt.robot_mesh is not None
            self.assertEqual(pkt.robot_mesh.n_triangles, 12)
            self.assertGreater(len(pkt.room_mesh.excluded_wall_indices), 0)

    def test_raw_shoebox_pack_and_bit_exact_synthesis_parity(self):
        # 1. Pack raw ShoeBox (single-band)
        pra_random.seed(numpy=42, libroom=42)
        pra.constants.set("num_threads", 1)
        r1 = pra.ShoeBox(
            [6.0, 5.0, 3.0],
            fs=16000,
            materials=pra.Material(0.2, 0.3),
            max_order=-1,
            ray_tracing=True,
            air_absorption=False,
        )
        r1.set_ray_tracing(n_rays=5000, receiver_radius=0.30, time_thres=0.5, hist_bin_size=0.004)
        r1.add_source([1.5, 2.5, 1.5])
        r1.add_microphone([4.5, 2.5, 1.5])

        pkt = pack_scene_geometry(r1, use_full_cad=True, verify_area=True)
        self.assertEqual(pkt.room_mesh.n_triangles, 12)
        self.assertEqual(pkt.n_bands, 1)
        self.assertAlmostEqual(pkt.volume_m3, 90.0, places=3)

        # 2. Verify `histograms_to_rirs` matches `pra.Room.compute_rir()` bit-for-bit
        r1.ray_tracing()
        pra_random.seed(numpy=999, libroom=999)
        r1.compute_rir()
        ref_ir = np.asarray(r1.rir[0][0], dtype=np.float64)

        pra_random.seed(numpy=999, libroom=999)
        syn_rirs = histograms_to_rirs(
            r1,
            r1.rt_histograms,
            r1.rt_directional_responses,
            volume_m3=r1.get_volume(),
        )
        self.assertTrue(
            np.array_equal(syn_rirs[0][0], ref_ir),
            f"max abs diff = {float(np.max(np.abs(syn_rirs[0][0] - ref_ir)))}",
        )

    def test_backend_registry_and_scene_metadata(self):
        sc = build_scene(
            "domestic_kitchen", seed=12, fs=16000, robot=True, n_mics=4, backend="libroom"
        )
        self.assertTrue(sc.rirs_computed)
        self.assertIn("backend", sc.spec.extra)
        self.assertEqual(sc.spec.extra["backend"]["backend"], "libroom")
        self.assertIn("timings", sc.spec.extra["backend"])

        self.assertEqual(get_backend("warp-cpu").name, "warp-cpu")
        self.assertEqual(get_backend("warp-gpu").name, "warp-gpu")
        with self.assertRaises(ValueError):
            get_backend("does-not-exist")


if __name__ == "__main__":
    unittest.main()
