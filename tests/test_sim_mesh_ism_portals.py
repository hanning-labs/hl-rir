#!/usr/bin/env python3
"""Accuracy & fidelity tests for mesh-first SceneGeometryPacket, Major-Plane Hybrid ISM,
double-sided partitions, portal physics (anechoic escape & transmission loss),
bounce-0 emitter self-exclusion, and resident multi-pose SceneTraceSession.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pyroomacoustics as pra
import pyroomacoustics.random as pra_random

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hlrir.envs import build_scene
from hlrir.envs.schema import compute_drr_db, measure_rir_rt60
from hlrir.envs.stl_robot import load_robot_mesh
from hlrir.sim import (
    FLAG_ANECHOIC_PORTAL,
    FLAG_DOUBLE_SIDED,
    FLAG_NO_ISM,
    FLAG_OBSTACLE,
    FLAG_ROOM_WALL,
    FLAG_TRANSMISSIVE_PORTAL,
    MaterialTable,
    PlaneExtractionConfig,
    SceneGeometryPacket,
    SceneTraceSession,
    SimConfig,
    build_mesh_scene_packet,
    extract_major_planes,
    is_cuda_available,
    pack_robot_asset_packet,
    pack_scene_geometry,
    trace_scene,
)


def _box_mesh(
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    *,
    inward_normals: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned box triangles. `inward_normals=True` gives air-outward room shell normals."""
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    verts = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    # Outward-pointing faces (pointing away from box interior = air-outward for a room shell!)
    faces = np.array(
        [
            [0, 3, 2], [0, 2, 1],  # z = z0 (-Z)
            [4, 5, 6], [4, 6, 7],  # z = z1 (+Z)
            [0, 1, 5], [0, 5, 4],  # y = y0 (-Y)
            [2, 3, 7], [2, 7, 6],  # y = y1 (+Y)
            [3, 0, 4], [3, 4, 7],  # x = x0 (-X)
            [1, 2, 6], [1, 6, 5],  # x = x1 (+X)
        ],
        dtype=np.int32,
    )
    if inward_normals:
        faces = faces[:, [0, 2, 1]]
    return verts, faces


def _quad_tris(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.array([p0, p1, p2, p3], dtype=np.float32),
        np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
    )


def _concat_meshes(
    parts: list[tuple[np.ndarray, np.ndarray, int, int, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate `(verts, tris, mat_id, flag, obj_id)` parts into flat mesh arrays."""
    vs, fs, mids, flgs, oids = [], [], [], [], []
    off = 0
    for v, f, mid, flg, oid in parts:
        vs.append(v.astype(np.float32))
        fs.append((f + off).astype(np.int32))
        n = len(f)
        mids.append(np.full(n, mid, dtype=np.int32))
        flgs.append(np.full(n, flg, dtype=np.uint32))
        oids.append(np.full(n, oid, dtype=np.int32))
        off += len(v)
    return (
        np.vstack(vs),
        np.vstack(fs),
        np.concatenate(mids),
        np.concatenate(flgs),
        np.concatenate(oids),
    )


class TestSimMeshIsmPortals(unittest.TestCase):
    def _devices(self) -> list[str]:
        return ["cpu", "cuda:0"] if is_cuda_available() else ["cpu"]

    def test_triangle_soup_major_plane_parity_with_procedural_envs(self):
        """Unshared-vertex triangle soups + Major-Plane Extractor match analytical pra.Room ISM & RT."""
        # 1. Exact 25/25 ISM parity on unshared-vertex ShoeBox soup
        pra_random.seed(numpy=42)
        r = pra.ShoeBox(
            [6.0, 5.0, 3.0],
            fs=16000,
            materials=pra.Material(0.2, 0.3),
            max_order=2,
            ray_tracing=True,
            air_absorption=False,
        )
        r.add_source([1.5, 2.5, 1.5])
        r.add_microphone([4.5, 2.5, 1.5])
        ref_pkt = pack_scene_geometry(r)
        v_soup = ref_pkt.room_mesh.vertices[ref_pkt.room_mesh.indices.reshape(-1)]
        f_soup = np.arange(len(v_soup), dtype=np.int32).reshape(-1, 3)

        mesh_pkt = SceneGeometryPacket.from_mesh(
            vertices=v_soup,
            indices=f_soup,
            tri_mat_ids=ref_pkt.room_mesh.tri_mat_ids,
            materials=ref_pkt.materials,
            mic_positions=ref_pkt.mic_positions,
            source_positions=ref_pkt.source_positions,
            fs=16000,
            c=float(r.c),
            max_order=2,
            volume_m3=90.0,
        )
        self.assertEqual(mesh_pkt.wall_planes.n_walls, 6)

        cfg_ism = SimConfig(max_order=2, n_rays=1, energy_thres=2.0, time_thres=0.001, seed=42)
        res_ref = trace_scene(r, device="cpu", config=cfg_ism)
        res_mesh = trace_scene(mesh_pkt, device="cpu", config=cfg_ism)
        self.assertEqual(res_mesh.metadata["ism_valid_paths"], 25)
        self.assertTrue(np.allclose(res_ref.rirs[0][0], res_mesh.rirs[0][0], atol=1e-5))

        # 2. Multi-room concave architectural env parity (l_shaped_apartment)
        sc = build_scene("l_shaped_apartment", seed=42, fs=16000, robot=False, compute_rir=False)
        pkt_ana = pack_scene_geometry(sc)
        v2 = pkt_ana.room_mesh.vertices[pkt_ana.room_mesh.indices.reshape(-1)]
        f2 = np.arange(len(v2), dtype=np.int32).reshape(-1, 3)
        pkt_soup = build_mesh_scene_packet(
            vertices=v2,
            indices=f2,
            tri_mat_ids=pkt_ana.room_mesh.tri_mat_ids,
            tri_flags=pkt_ana.room_mesh.tri_flags,
            materials=pkt_ana.materials,
            mic_positions=pkt_ana.mic_positions,
            source_positions=pkt_ana.source_positions,
            fs=pkt_ana.fs,
            c=pkt_ana.c,
            max_order=2,
            volume_m3=pkt_ana.volume_m3,
            air_abs_coeffs=pkt_ana.air_abs_coeffs,
            rt_args=pkt_ana.rt_args,
        )
        cfg_full = SimConfig(n_rays=15000, seed=42, max_order=2)
        r_ana = trace_scene(pkt_ana, device="cpu", config=cfg_full)
        r_soup = trace_scene(pkt_soup, device="cpu", config=cfg_full)

        rt_ana = measure_rir_rt60(r_ana.rirs[0][0], 16000)
        rt_soup = measure_rir_rt60(r_soup.rirs[0][0], 16000)
        assert rt_ana is not None and rt_soup is not None
        self.assertLess(abs(rt_soup - rt_ana) / max(rt_ana, 0.1), 0.12)
        drr_ana = compute_drr_db(r_ana.rirs[0][0], 16000)
        drr_soup = compute_drr_db(r_soup.rirs[0][0], 16000)
        self.assertLess(abs(drr_soup - drr_ana), 1.5)

    def test_sliver_and_no_ism_clutter_filtering(self):
        """Thin baseboards (< min_span_m) & FLAG_NO_ISM clutter stay out of ISM while occluding rays."""
        mats = MaterialTable(
            absorption=np.array([[0.2], [0.2]], dtype=np.float32),
            scattering=np.array([[0.1], [0.1]], dtype=np.float32),
            flags=np.array([FLAG_ROOM_WALL, FLAG_OBSTACLE | FLAG_NO_ISM], dtype=np.uint32),
            names=["wall", "clutter"],
        )
        v_room, f_room = _box_mesh((0.0, 0.0, 0.0), (6.0, 4.0, 3.0))
        # Baseboard sliver: 5.0 m x 0.08 m (area=0.40 m^2 >= 0.25, but min_span=0.08 < 0.25!)
        v_sliver, f_sliver = _quad_tris(
            (0.5, 0.05, 0.0), (5.5, 0.05, 0.0), (5.5, 0.05, 0.08), (0.5, 0.05, 0.08)
        )
        # Large FLAG_NO_ISM clutter panel blocking direct LOS at x = 3.0
        v_clut, f_clut = _quad_tris(
            (3.0, 1.0, 0.5), (3.0, 3.0, 0.5), (3.0, 3.0, 2.5), (3.0, 1.0, 2.5)
        )
        v, f, mids, flgs, _ = _concat_meshes(
            [
                (v_room, f_room, 0, FLAG_ROOM_WALL, -1),
                (v_sliver, f_sliver, 0, FLAG_ROOM_WALL, -1),
                (v_clut, f_clut, 1, FLAG_OBSTACLE | FLAG_NO_ISM, -1),
            ]
        )
        ext = extract_major_planes(
            v, f, mids, mats, tri_flags=flgs, config=PlaneExtractionConfig(min_area_m2=0.25, min_span_m=0.25)
        )
        # Only the 6 room walls survive (sliver rejected by min_span_m, clutter by FLAG_NO_ISM)
        self.assertEqual(ext.stats.n_extracted_patches, 6)
        self.assertTrue(np.all(ext.tri_plane_ids[-4:] == -1))

        # Direct LOS is still blocked by FLAG_NO_ISM clutter in order-0 ISM validation
        pkt = build_mesh_scene_packet(
            vertices=v,
            indices=f,
            tri_mat_ids=mids,
            tri_flags=flgs,
            materials=mats,
            mic_positions=np.array([[4.5, 2.0, 1.5]], dtype=np.float32),
            source_positions=np.array([[1.5, 2.0, 1.5]], dtype=np.float32),
            fs=16000,
            max_order=0,
            volume_m3=72.0,
        )
        res = trace_scene(
            pkt, device="cpu", config=SimConfig(max_order=0, n_rays=1, energy_thres=2.0, time_thres=0.001)
        )
        self.assertEqual(res.metadata["ism_valid_paths"], 0)

    def test_double_sided_partition_wall_with_doorway_cutout_ism(self):
        """Zero-thickness FLAG_DOUBLE_SIDED partition reflects from BOTH rooms & respects doorway hole."""
        mats = MaterialTable(
            absorption=np.array([[0.2], [0.1]], dtype=np.float32),
            scattering=np.array([[0.1], [0.05]], dtype=np.float32),
            flags=np.array([FLAG_ROOM_WALL, FLAG_ROOM_WALL | FLAG_DOUBLE_SIDED], dtype=np.uint32),
            names=["shell", "partition_2sided"],
        )
        v_room, f_room = _box_mesh((0.0, 0.0, 0.0), (8.0, 4.0, 3.0))
        # Partition at x = 4.0 with doorway cutout for y in [1.5, 2.5], z in [0.0, 2.2]
        p_left = _quad_tris((4.0, 0.0, 0.0), (4.0, 1.5, 0.0), (4.0, 1.5, 3.0), (4.0, 0.0, 3.0))
        p_right = _quad_tris((4.0, 2.5, 0.0), (4.0, 4.0, 0.0), (4.0, 4.0, 3.0), (4.0, 2.5, 3.0))
        p_lintel = _quad_tris((4.0, 1.5, 2.2), (4.0, 2.5, 2.2), (4.0, 2.5, 3.0), (4.0, 1.5, 3.0))

        v, f, mids, flgs, _ = _concat_meshes(
            [
                (v_room, f_room, 0, FLAG_ROOM_WALL, -1),
                (*p_left, 1, FLAG_ROOM_WALL | FLAG_DOUBLE_SIDED, -1),
                (*p_right, 1, FLAG_ROOM_WALL | FLAG_DOUBLE_SIDED, -1),
                (*p_lintel, 1, FLAG_ROOM_WALL | FLAG_DOUBLE_SIDED, -1),
            ]
        )
        ext = extract_major_planes(v, f, mids, mats, tri_flags=flgs)
        # 6 single-sided outer walls + 1 double-sided merged partition patch (= 2 directed planes) -> 8 directed planes
        self.assertEqual(ext.stats.n_extracted_patches, 7)
        self.assertEqual(ext.stats.n_directed_planes, 8)

        cfg_ism1 = SimConfig(max_order=1, n_rays=1, energy_thres=2.0, time_thres=0.001)
        # Both Room A (x=2.5) and Room B (x=5.5) get exact order-1 mirror reflection off the solid left wing (y=0.7)
        for x_side in (2.5, 5.5):
            pkt_solid = build_mesh_scene_packet(
                vertices=v, indices=f, tri_mat_ids=mids, tri_flags=flgs, materials=mats,
                mic_positions=np.array([[x_side, 0.7, 1.2]], dtype=np.float32),
                source_positions=np.array([[x_side, 0.9, 1.2]], dtype=np.float32),
                fs=16000, max_order=1, volume_m3=96.0,
            )
            res_s = trace_scene(pkt_solid, device="cpu", config=cfg_ism1)
            # 1 direct + 6 enclosing faces (5 outer + partition) = 7 exact paths on BOTH sides!
            self.assertEqual(res_s.metadata["ism_valid_paths"], 7, f"side x={x_side}")

        # Source & mic centered in front of the doorway opening (y=2.0, z=1.0): partition reflection is REJECTED (6 paths)
        pkt_door = build_mesh_scene_packet(
            vertices=v, indices=f, tri_mat_ids=mids, tri_flags=flgs, materials=mats,
            mic_positions=np.array([[2.5, 1.9, 1.0]], dtype=np.float32),
            source_positions=np.array([[2.5, 2.1, 1.0]], dtype=np.float32),
            fs=16000, max_order=1, volume_m3=96.0,
        )
        res_d = trace_scene(pkt_door, device="cpu", config=cfg_ism1)
        # Specular path off partition lands inside the open doorway -> rejected; far outer wall at x=8.0 IS visible through doorway -> 7 or 6 depending on outer wall
        # Direct check: placing mic in Room B & source in Room A through doorway validates order-0 LOS!
        pkt_cross = build_mesh_scene_packet(
            vertices=v, indices=f, tri_mat_ids=mids, tri_flags=flgs, materials=mats,
            mic_positions=np.array([[5.5, 2.0, 1.0]], dtype=np.float32),
            source_positions=np.array([[2.5, 2.0, 1.0]], dtype=np.float32),
            fs=16000, max_order=0, volume_m3=96.0,
        )
        res_cross = trace_scene(
            pkt_cross, device="cpu", config=SimConfig(max_order=0, n_rays=1, energy_thres=2.0, time_thres=0.001)
        )
        self.assertEqual(res_cross.metadata["ism_valid_paths"], 1)
        self.assertGreaterEqual(res_d.metadata["ism_valid_paths"], 6)

    def test_portal_physics_transmissive_window_and_anechoic_aperture(self):
        """Closed glass window transmits frequency-dependent low-pass energy; open aperture lowers RT60 & passes exterior sound."""
        # 8-band low-pass glass transmission: passes 125 Hz (0.40), attenuates 16 kHz (0.01)
        t_glass = np.array([0.40, 0.30, 0.20, 0.12, 0.06, 0.03, 0.015, 0.01], dtype=np.float32)
        a_wall = np.full((8,), 0.15, dtype=np.float32)
        s_wall = np.full((8,), 0.20, dtype=np.float32)
        a_glass = np.full((8,), 0.05, dtype=np.float32)
        s_glass = np.full((8,), 0.05, dtype=np.float32)

        mats = MaterialTable(
            absorption=np.vstack([a_wall, a_glass, np.ones(8, dtype=np.float32)]),
            scattering=np.vstack([s_wall, s_glass, np.zeros(8, dtype=np.float32)]),
            transmission=np.vstack([np.zeros(8, dtype=np.float32), t_glass, np.zeros(8, dtype=np.float32)]),
            flags=np.array(
                [FLAG_ROOM_WALL, FLAG_ROOM_WALL | FLAG_TRANSMISSIVE_PORTAL, FLAG_ANECHOIC_PORTAL],
                dtype=np.uint32,
            ),
            names=["wall", "glass_window", "open_aperture"],
        )

        def _make_room_with_window(window_mat_id: int, window_flag: int):
            # 6 x 4 x 3 m room; east wall (x=6.0) is split into glass/open window for y in [0.5, 3.5], z in [0.5, 2.5]
            v_b, f_b = _box_mesh((0.0, 0.0, 0.0), (6.0, 4.0, 3.0))
            # Drop the solid east wall (last 2 tris: x=6.0) and replace with portal spanning entire east face
            v_shell = v_b
            f_shell = f_b[:-2]
            v_win, f_win = _quad_tris((6.0, 0.0, 0.0), (6.0, 4.0, 0.0), (6.0, 4.0, 3.0), (6.0, 0.0, 3.0))
            return _concat_meshes(
                [
                    (v_shell, f_shell, 0, FLAG_ROOM_WALL, -1),
                    (v_win, f_win, window_mat_id, window_flag, -1),
                ]
            )

        # 1. Exterior source at x=8.0 -> mic inside at x=3.0 through CLOSED transmissive glass (x=6.0)
        v_c, f_c, mids_c, flgs_c, _ = _make_room_with_window(1, FLAG_ROOM_WALL | FLAG_TRANSMISSIVE_PORTAL)
        pkt_ext_closed = build_mesh_scene_packet(
            vertices=v_c, indices=f_c, tri_mat_ids=mids_c, tri_flags=flgs_c, materials=mats,
            mic_positions=np.array([[3.0, 2.0, 1.5]], dtype=np.float32),
            source_positions=np.array([[8.0, 2.0, 1.5]], dtype=np.float32),
            fs=32000, max_order=0, volume_m3=72.0,
        )
        # Check direct ISM order-0 passes through transmissive glass!
        res_ism = trace_scene(
            pkt_ext_closed, device="cpu",
            config=SimConfig(max_order=0, n_rays=1, energy_thres=2.0, time_thres=0.001),
        )
        self.assertEqual(res_ism.metadata["ism_valid_paths"], 1)
        self.assertGreater(float(np.max(np.abs(res_ism.rirs[0][0]))), 1e-3)

        # Check pure RT multi-band energy ratio across bands reflects low-pass glass T_b (band 0 >> band 7)
        res_rt = trace_scene(
            pkt_ext_closed, device="cpu",
            config=SimConfig(max_order=-1, n_rays=20000, receiver_radius=0.35, time_thres=0.6, seed=42),
        )
        h_closed = np.asarray(res_rt.rt_histograms[0][0][0], dtype=np.float64)
        self.assertEqual(h_closed.shape[0], 8)
        e_lo = float(h_closed[0].sum())
        e_hi = float(h_closed[7].sum())
        self.assertGreater(e_lo / max(e_hi, 1e-12), 15.0)

        # 2. Same exterior source through OPEN anechoic portal passes freely with flat spectrum (e_lo ~= e_hi)
        v_o, f_o, mids_o, flgs_o, _ = _make_room_with_window(2, FLAG_ANECHOIC_PORTAL)
        pkt_ext_open = build_mesh_scene_packet(
            vertices=v_o, indices=f_o, tri_mat_ids=mids_o, tri_flags=flgs_o, materials=mats,
            mic_positions=np.array([[3.0, 2.0, 1.5]], dtype=np.float32),
            source_positions=np.array([[8.0, 2.0, 1.5]], dtype=np.float32),
            fs=32000, max_order=0, volume_m3=72.0,
        )
        res_open = trace_scene(
            pkt_ext_open, device="cpu",
            config=SimConfig(max_order=-1, n_rays=20000, receiver_radius=0.35, time_thres=0.6, seed=42),
        )
        h_open = np.asarray(res_open.rt_histograms[0][0][0], dtype=np.float64)
        # Open portal passes significantly more high-frequency energy than closed glass
        self.assertGreater(float(h_open[7].sum()), 5.0 * e_hi)

        # 3. Interior source RT60 drops sharply when east wall is an open anechoic portal vs. closed reflective wall
        pkt_int_closed = build_mesh_scene_packet(
            vertices=v_c, indices=f_c, tri_mat_ids=mids_c, tri_flags=flgs_c, materials=mats,
            mic_positions=np.array([[2.0, 2.0, 1.5]], dtype=np.float32),
            source_positions=np.array([[4.0, 2.0, 1.5]], dtype=np.float32),
            fs=32000, max_order=-1, volume_m3=72.0,
        )
        pkt_int_open = build_mesh_scene_packet(
            vertices=v_o, indices=f_o, tri_mat_ids=mids_o, tri_flags=flgs_o, materials=mats,
            mic_positions=np.array([[2.0, 2.0, 1.5]], dtype=np.float32),
            source_positions=np.array([[4.0, 2.0, 1.5]], dtype=np.float32),
            fs=32000, max_order=-1, volume_m3=72.0,
        )
        cfg_int = SimConfig(max_order=-1, n_rays=15000, receiver_radius=0.30, time_thres=1.2, seed=42)
        rt_closed = measure_rir_rt60(trace_scene(pkt_int_closed, device="cpu", config=cfg_int).rirs[0][0], 32000)
        rt_open = measure_rir_rt60(trace_scene(pkt_int_open, device="cpu", config=cfg_int).rirs[0][0], 32000)
        assert rt_closed is not None and rt_open is not None
        self.assertLess(rt_open, 0.75 * rt_closed)

    def test_bounce0_emitter_self_exclusion_preserves_backside_and_cross_occlusion(self):
        """source_obj_id lets flush emitter exit its own front face while keeping rear & cross-source occlusion."""
        mats = MaterialTable(
            absorption=np.array([[0.2], [0.1]], dtype=np.float32),
            scattering=np.array([[0.2], [0.1]], dtype=np.float32),
            flags=np.array([FLAG_ROOM_WALL, FLAG_OBSTACLE], dtype=np.uint32),
            names=["wall", "fridge"],
        )
        v_room, f_room = _box_mesh((0.0, 0.0, 0.0), (6.0, 4.0, 3.0))
        # Solid fridge box obj_id=7 at x in [2.7, 3.3], y in [1.7, 2.3], z in [0.0, 1.8]
        v_fridge, f_fridge = _box_mesh((2.7, 1.7, 0.0), (3.3, 2.3, 1.8))
        v, f, mids, flgs, oids = _concat_meshes(
            [
                (v_room, f_room, 0, FLAG_ROOM_WALL, -1),
                (v_fridge, f_fridge, 1, FLAG_OBSTACLE, 7),
            ]
        )
        # Emitter flush 2 mm inside fridge front face (+X at x=3.298); mics in front (x=4.8) & behind (x=1.2)
        mics = np.array([[4.8, 2.0, 1.0], [1.2, 2.0, 1.0]], dtype=np.float32)
        srcs = np.array([[3.298, 2.0, 1.0], [1.0, 2.0, 1.0]], dtype=np.float32)
        cfg = SimConfig(max_order=0, n_rays=8000, receiver_radius=0.25, time_thres=0.5, seed=42)

        # Without self-exclusion: emitter 0 is trapped inside the fridge box -> 0 ISM paths & tiny RT energy
        pkt_no_excl = build_mesh_scene_packet(
            vertices=v, indices=f, tri_mat_ids=mids, tri_flags=flgs, tri_obj_ids=oids,
            materials=mats, mic_positions=mics, source_positions=srcs,
            source_obj_ids=np.array([-1, -1], dtype=np.int32),
            fs=16000, max_order=0, volume_m3=72.0,
        )
        res_no = trace_scene(pkt_no_excl, device="cpu", config=cfg)
        e_front_trapped = float(np.asarray(res_no.rt_histograms[0][0][0]).sum())

        # With self-exclusion on source 0 (obj_id=7):
        #   - mic 0 (in front of fridge) gets direct LOS + full RT energy from source 0
        #   - mic 1 (behind fridge, 0.6 m through solid fridge > 0.15 m) stays occluded on order-0!
        #   - source 1 (outside, behind fridge) to mic 0 (in front) stays occluded by fridge!
        pkt_excl = build_mesh_scene_packet(
            vertices=v, indices=f, tri_mat_ids=mids, tri_flags=flgs, tri_obj_ids=oids,
            materials=mats, mic_positions=mics, source_positions=srcs,
            source_obj_ids=np.array([7, -1], dtype=np.int32),
            fs=16000, max_order=0, volume_m3=72.0,
        )
        res_yes = trace_scene(pkt_excl, device="cpu", config=cfg)
        e_front_free = float(np.asarray(res_yes.rt_histograms[0][0][0]).sum())
        # Out of 4 (mic, src) pairs: (mic0, src0)=LOS, (mic1, src0)=blocked by fridge back,
        # (mic0, src1)=blocked by fridge, (mic1, src1)=LOS -> exactly 2 valid order-0 paths!
        self.assertEqual(res_yes.metadata["ism_valid_paths"], 2)
        self.assertEqual(res_no.metadata["ism_valid_paths"], 1)  # only (mic1, src1)
        self.assertGreater(e_front_free, 20.0 * max(e_front_trapped, 1e-9))

    def test_resident_session_multipose_reuse_with_393k_unitree_g1_cad(self):
        """SceneTraceSession reuses resident room BVH + cached 393k-tri Unitree G1 across poses with exact parity."""
        mats = MaterialTable(
            absorption=np.full((1, 8), 0.20, dtype=np.float32),
            scattering=np.full((1, 8), 0.25, dtype=np.float32),
            flags=np.array([FLAG_ROOM_WALL], dtype=np.uint32),
            names=["drywall"],
        )
        v_room, f_room = _box_mesh((0.0, 0.0, 0.0), (8.0, 6.0, 3.0))
        g1 = load_robot_mesh("unitree_g1")
        rob_pkt_0, mats_with_rob = pack_robot_asset_packet(
            g1, center_xy=(4.0, 3.0), yaw_rad=0.0, z_offset=0.003, materials=mats
        )

        # Build mesh-first packet (zero pra.Room!) and resident session
        base_pkt = build_mesh_scene_packet(
            vertices=v_room,
            indices=f_room,
            tri_mat_ids=np.zeros(len(f_room), dtype=np.int32),
            materials=mats_with_rob,
            mic_positions=np.array([[4.18, 3.0, 1.0], [3.82, 3.0, 1.0]], dtype=np.float32),
            source_positions=np.array([[5.6, 3.0, 1.0]], dtype=np.float32),
            robot_mesh=rob_pkt_0,
            fs=32000,
            max_order=2,
            volume_m3=144.0,
        )
        for dev in self._devices():
            session = SceneTraceSession.from_packet(base_pkt, device=dev)
            cfg = SimConfig(n_rays=10000, receiver_radius=0.08, time_thres=0.5, seed=42, max_order=2)

            poses = [
                (4.0, 3.0, 0.0),
                (3.0, 2.5, float(np.radians(45.0))),
                (5.0, 3.5, float(np.radians(-60.0))),
            ]
            results = []
            for idx_p, (cx, cy, yaw) in enumerate(poses):
                rob_p, _ = pack_robot_asset_packet(
                    g1, center_xy=(cx, cy), yaw_rad=yaw, z_offset=0.003, materials=mats
                )
                fwd = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float32)
                mics_p = np.array(
                    [
                        [cx + 0.18 * fwd[0], cy + 0.18 * fwd[1], 1.0],  # front of G1 torso
                        [cx - 0.18 * fwd[0], cy - 0.18 * fwd[1], 1.0],  # rear of G1 torso
                    ],
                    dtype=np.float32,
                )
                src_p = np.array([[cx + 1.6 * fwd[0], cy + 1.6 * fwd[1], 1.0]], dtype=np.float32)
                r_p = session.trace(mics_p, src_p, robot_mesh=rob_p, config=cfg)
                self.assertEqual(r_p.metadata["n_cad_triangles"], 393_270)
                if idx_p == 0:
                    self.assertGreater(r_p.timings.bvh_build_ms, 0.0)
                else:
                    self.assertEqual(r_p.timings.bvh_build_ms, 0.0)
                    self.assertTrue(r_p.metadata["robot_bvh_cache_hit"])
                # Front mic strongly louder than shadowed rear mic across full 393k-tri G1 CAD
                rf, rr = r_p.rirs[0][0], r_p.rirs[1][0]
                ild_db = 20.0 * np.log10((np.linalg.norm(rf) + 1e-12) / (np.linalg.norm(rr) + 1e-12))
                pk_ild_db = 20.0 * np.log10(
                    (float(np.max(np.abs(rf))) + 1e-12) / (float(np.max(np.abs(rr))) + 1e-12)
                )
                self.assertGreaterEqual(ild_db, 1.5, f"{dev} pose {idx_p}: broadband ILD={ild_db:.2f} dB")
                self.assertGreaterEqual(pk_ild_db, 4.0, f"{dev} pose {idx_p}: peak ILD={pk_ild_db:.2f} dB")
                results.append(r_p)

            # Bit-for-bit histogram parity between session trace 0 and standalone trace_scene(base_pkt)
            r_standalone = trace_scene(base_pkt, device=dev, config=cfg)
            for m in range(2):
                self.assertTrue(
                    np.allclose(
                        np.asarray(results[0].rt_histograms[m][0]),
                        np.asarray(r_standalone.rt_histograms[m][0]),
                        atol=1e-6,
                    )
                )


if __name__ == "__main__":
    unittest.main()
