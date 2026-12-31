#!/usr/bin/env python3
"""Unit & real-world integration tests for the OpenUSD Scene Compiler (`hlrir.usd`)."""

from __future__ import annotations

import importlib.util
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

from hlrir.envs.schema import measure_rir_rt60
from hlrir.envs.stl_robot import load_robot_mesh
from hlrir.sim import (
    FLAG_ANECHOIC_PORTAL,
    FLAG_TRANSMISSIVE_PORTAL,
    SimConfig,
    pack_robot_asset_packet,
    trace_scene,
)
from hlrir.usd import (
    CompiledAcousticScene,
    DoorConfig,
    PortalConfig,
    USDCompileConfig,
    classify_object,
    compile_usd_scene,
)
from hlrir.viz import export_interactive_html, normalize_scene


def _define_box_prim(stage, path: str, bmin, bmax, *, double_sided=False, left_handed=False, scale=1.0):
    """Author a triangulated box `UsdGeom.Mesh` on `stage` (in stage units)."""
    from pxr import Gf, UsdGeom, Vt  # type: ignore

    x0, y0, z0 = [v * scale for v in bmin]
    x1, y1, z1 = [v * scale for v in bmax]
    pts = [
        Gf.Vec3f(x0, y0, z0), Gf.Vec3f(x1, y0, z0), Gf.Vec3f(x1, y1, z0), Gf.Vec3f(x0, y1, z0),
        Gf.Vec3f(x0, y0, z1), Gf.Vec3f(x1, y0, z1), Gf.Vec3f(x1, y1, z1), Gf.Vec3f(x0, y1, z1),
    ]
    faces = [
        (0, 3, 2), (0, 2, 1),
        (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4),
        (2, 3, 7), (2, 7, 6),
        (3, 0, 4), (3, 4, 7),
        (1, 2, 6), (1, 6, 5),
    ]
    if left_handed:
        faces = [(a, c, b) for a, b, c in faces]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([i for tri in faces for i in tri]))
    mesh.CreateDoubleSidedAttr(bool(double_sided))
    mesh.CreateOrientationAttr(UsdGeom.Tokens.leftHanded if left_handed else UsdGeom.Tokens.rightHanded)
    return mesh


def _define_quad_prim(stage, path: str, corners, *, double_sided=True):
    from pxr import Gf, UsdGeom, Vt  # type: ignore

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*c) for c in corners]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
    mesh.CreateDoubleSidedAttr(bool(double_sided))
    return mesh


@unittest.skipUnless(HAS_PXR, "usd-core (`pxr`) not installed")
class TestUSDCompiler(unittest.TestCase):
    def test_geometry_guarded_classification(self):
        """Distinguish real doors/windows/fridges from cabinet doors, drinking glasses & panels."""
        cases = [
            ("/root/r1i1_glass/obj", "r1i1_glass", None, [0, 0, 0.8], [0.04, 0.80, 2.4], ("window", "portal_window")),
            ("/root/r171i1_glass/obj", "r171i1_glass", None, [0, 0, 0.8], [0.08, 0.08, 0.14], ("clutter", "clutter")),
            ("/root/r24i1_tall_panel/obj", "r24i1_tall_panel", None, [0, 0, 0.0], [0.06, 0.68, 2.3], ("cabinet", "furniture")),
            ("/root/r11i1_leaf/obj", "r11i1_leaf", None, [0, 0, 0.01], [0.18, 0.92, 2.13], ("door", "portal_door")),
            ("/root/r25i1_door/obj", "r25i1_door", None, [0, 0, 0.1], [0.04, 0.45, 0.85], ("cabinet", "furniture")),
            ("/root/r64i1_fridge_top_item/obj", "r64i1_fridge_top_item", None, [0, 0, 1.9], [0.2, 0.2, 2.1], ("clutter", "clutter")),
            ("/root/r34i1_fresh_door/obj", "r34i1_fresh_door", None, [0, 0, 0.6], [0.08, 0.70, 1.9], ("fridge", "appliance")),
            ("/root/RefrigeratorFactory_0/mesh", "RefrigeratorFactory_0", None, [0, 0, 0.0], [0.7, 0.7, 1.8], ("fridge", "appliance")),
        ]
        for path, name, sem, bmin, bmax, expected in cases:
            got = classify_object(
                prim_path=path,
                name=name,
                semantic_data=sem,
                bbox_min=np.array(bmin, dtype=float),
                bbox_max=np.array(bmax, dtype=float),
                scene_z_min=0.0,
                scene_z_max=2.8,
            )
            self.assertEqual(got, expected, f"Failed for {name}: got {got}")

    def test_yup_cm_mirror_winding_visibility_and_material_inheritance(self):
        """Y-up cm stage, negative scale, leftHanded, invisible/inactive/proxy filtering & material resolution."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade  # type: ignore

        with tempfile.TemporaryDirectory() as td:
            usd_file = Path(td) / "test_yup_cm.usda"
            stage = Usd.Stage.CreateNew(str(usd_file))
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
            UsdGeom.SetStageMetersPerUnit(stage, 0.01)  # centimeters!

            root = UsdGeom.Xform.Define(stage, "/World")
            stage.SetDefaultPrim(root.GetPrim())

            # Parent material with strongerThanDescendants (pbr_parquet_wood -> wood)
            mat_wood = UsdShade.Material.Define(stage, "/World/Looks/pbr_parquet_wood")
            mat_hash = UsdShade.Material.Define(stage, "/World/Looks/MI_530d982ae4b074e6429be7a2")

            # 6 x 3 x 5 m room in Y-up cm: X=[0,600], Y(up)=[0,300], Z=[-500,0] -> Z-up meters: X=[0,6], Y=[0,5], Z=[0,3]
            room_x = UsdGeom.Xform.Define(stage, "/World/living_room")
            _define_box_prim(stage, "/World/living_room/wall_shell", (0, 0, -5), (6, 3, 0), scale=100.0)

            # Mirrored (negative X scale) + leftHanded sofa with opaque hash material + SemanticsAPI
            sofa_x = UsdGeom.Xform.Define(stage, "/World/living_room/sofa_0001")
            sofa_x.AddScaleOp().Set(Gf.Vec3f(-1.0, 1.0, 1.0))
            sofa_m = _define_box_prim(
                stage, "/World/living_room/sofa_0001/mesh_0", (-2.0, 0.0, -3.0), (-0.8, 0.85, -2.0),
                left_handed=True, scale=100.0,
            )
            sofa_x.GetPrim().CreateAttribute("semantic:Semantics:params:semanticData", Sdf.ValueTypeNames.String).Set("sofa")
            UsdShade.MaterialBindingAPI.Apply(sofa_m.GetPrim()).Bind(mat_hash)

            # Table inheriting strongerThanDescendants wood material from parent Xform
            tbl_x = UsdGeom.Xform.Define(stage, "/World/living_room/table_0001")
            UsdShade.MaterialBindingAPI.Apply(tbl_x.GetPrim()).Bind(
                mat_wood, bindingStrength=UsdShade.Tokens.strongerThanDescendants
            )
            _define_box_prim(stage, "/World/living_room/table_0001/mesh_0", (3.5, 0.0, -2.5), (4.5, 0.75, -1.5), scale=100.0)

            # Micro-clutter (< 8 cm) that should be pruned
            _define_box_prim(stage, "/World/living_room/spoon_0001", (3.8, 0.75, -2.0), (3.85, 0.77, -1.96), scale=100.0)

            # Inactive, invisible & proxy duplicates that must be ignored
            inact = _define_box_prim(stage, "/World/living_room/ghost_inactive", (1, 0, -2), (2, 1, -1), scale=100.0)
            inact.GetPrim().SetActive(False)
            invis = _define_box_prim(stage, "/World/living_room/ghost_invisible", (1, 0, -2), (2, 1, -1), scale=100.0)
            invis.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
            proxy = _define_box_prim(stage, "/World/living_room/ghost_proxy", (1, 0, -2), (2, 1, -1), scale=100.0)
            proxy.CreatePurposeAttr(UsdGeom.Tokens.proxy)

            stage.GetRootLayer().Save()

            compiled = compile_usd_scene(usd_file, config=USDCompileConfig(fs=32000))
            self.assertEqual(compiled.metadata["up_axis_source"], "Y")
            self.assertAlmostEqual(compiled.metadata["meters_per_unit_source"], 0.01)
            self.assertEqual(compiled.metadata["n_skipped_micro_clutter"], 1)

            # Bounds normalized cleanly into Z-up meters: [0..6, 0..5, 0..3]
            self.assertTrue(np.allclose(compiled.qa.bounds_min, (0.0, 0.0, 0.0), atol=1e-3))
            self.assertTrue(np.allclose(compiled.qa.bounds_max, (6.0, 5.0, 3.0), atol=1e-3))
            self.assertTrue(compiled.qa.passed, f"QA errors: {compiled.qa.errors}")

            # Only wall_shell, sofa_0001, table_0001 survived (no ghosts, no micro-spoon)
            names = {o.name for o in compiled.objects}
            self.assertEqual(names, {"wall_shell", "sofa_0001", "table_0001"})
            by_name = {o.name: o for o in compiled.objects}
            # Opaque hash fell back to SemanticsAPI/label -> upholstered_furniture
            self.assertEqual(by_name["sofa_0001"].material_preset, "upholstered_furniture")
            # Parent strongerThanDescendants wood material resolved cleanly
            self.assertEqual(by_name["table_0001"].material_preset, "db:wood_16mm")
            self.assertEqual(by_name["sofa_0001"].room, "living_room")

            # Walkable level 0 excludes sofa & table footprints
            lv0 = compiled.primary_level
            assert lv0 is not None
            self.assertEqual(lv0.level_id, 0)
            r_tbl, c_tbl = lv0.xy_to_cell(4.0, 2.0)
            self.assertFalse(bool(lv0.walkable_mask[r_tbl, c_tbl]))
            self.assertGreater(lv0.walkable_area_m2, 5.0)

    def test_door_articulation_and_semi_open_window_acoustics(self):
        """Opening an interior door restores cross-room LOS; semi-open window creates transmissive + anechoic split."""
        from pxr import Usd, UsdGeom  # type: ignore

        with tempfile.TemporaryDirectory() as td:
            usd_file = Path(td) / "coupled_apt.usda"
            stage = Usd.Stage.CreateNew(str(usd_file))
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            UsdGeom.Xform.Define(stage, "/Root")

            # 8 x 4 x 3 m outer shell with east wall split: window covers east wall (x=8.0, y in [0.5,3.5], z in [0.5,2.5])
            _define_quad_prim(stage, "/Root/floor_0", [(0, 0, 0), (8, 0, 0), (8, 4, 0), (0, 4, 0)], double_sided=False)
            _define_quad_prim(stage, "/Root/ceiling_0", [(0, 0, 3), (0, 4, 3), (8, 4, 3), (8, 0, 3)], double_sided=False)
            _define_quad_prim(stage, "/Root/wall_west", [(0, 0, 0), (0, 4, 0), (0, 4, 3), (0, 0, 3)], double_sided=False)
            _define_quad_prim(stage, "/Root/wall_south", [(0, 0, 0), (8, 0, 0), (8, 0, 3), (0, 0, 3)], double_sided=False)
            _define_quad_prim(stage, "/Root/wall_north", [(8, 4, 0), (0, 4, 0), (0, 4, 3), (8, 4, 3)], double_sided=False)
            # East wall frame + full-face window for crisp portal test
            _define_quad_prim(stage, "/Root/window_0", [(8, 0, 0), (8, 4, 0), (8, 4, 3), (8, 0, 3)], double_sided=False)

            # Interior double-sided partition at x=4 with doorway y in [1.5, 2.5], z in [0, 2.2]
            _define_quad_prim(stage, "/Root/wall_part_l", [(4, 0, 0), (4, 1.5, 0), (4, 1.5, 3), (4, 0, 3)], double_sided=True)
            _define_quad_prim(stage, "/Root/wall_part_r", [(4, 2.5, 0), (4, 4, 0), (4, 4, 3), (4, 2.5, 3)], double_sided=True)
            _define_quad_prim(stage, "/Root/wall_part_t", [(4, 1.5, 2.2), (4, 2.5, 2.2), (4, 2.5, 3), (4, 1.5, 3)], double_sided=True)
            # Closed interior door leaf filling doorway y in [1.5, 2.5], z in [0, 2.2]
            _define_box_prim(stage, "/Root/door_0001", (3.96, 1.5, 0.0), (4.04, 2.5, 2.2))
            stage.GetRootLayer().Save()

            # 1. Closed door vs. Open door
            sc_closed = compile_usd_scene(
                usd_file,
                config=USDCompileConfig(
                    door=DoorConfig(policy="keep_as_modeled"),
                    portal=PortalConfig(force_all_closed=True),
                ),
            )
            sc_open = compile_usd_scene(
                usd_file,
                config=USDCompileConfig(
                    door=DoorConfig(policy="open_interior_doors", open_angle_deg=90.0),
                    portal=PortalConfig(semi_open_prob=1.0, open_aperture_frac=0.5),
                ),
            )
            self.assertTrue(sc_closed.qa.passed)
            self.assertTrue(sc_open.qa.passed)
            self.assertEqual(sc_closed.qa.n_doors, 1)
            self.assertEqual(sc_closed.qa.n_windows, 1)

            # Verify semi-open window created BOTH transmissive glass and anechoic open aperture triangles
            self.assertTrue(bool(np.any((sc_open.room_mesh.tri_flags & FLAG_TRANSMISSIVE_PORTAL) != 0)))
            self.assertTrue(bool(np.any((sc_open.room_mesh.tri_flags & FLAG_ANECHOIC_PORTAL) != 0)))

            # Cross-room direct path through doorway (x=2 -> x=6 at y=2.0, z=1.1):
            # open door gives unattenuated LOS (much stronger peak than closed transmissive wood door!)
            mic = np.array([[2.0, 2.0, 1.1]], dtype=np.float32)
            src = np.array([[6.0, 2.0, 1.1]], dtype=np.float32)
            cfg_ism = SimConfig(max_order=0, n_rays=1, energy_thres=2.0, time_thres=0.001)
            r_cl = trace_scene(sc_closed.to_packet(mic, src, max_order=0), device="cpu", config=cfg_ism)
            r_op = trace_scene(sc_open.to_packet(mic, src, max_order=0), device="cpu", config=cfg_ism)
            pk_cl = float(np.max(np.abs(r_cl.rirs[0][0])))
            pk_op = float(np.max(np.abs(r_op.rirs[0][0])))
            self.assertGreater(pk_op, 2.5 * pk_cl)

    def test_qa_catches_missing_ceiling_and_cache_roundtrip_with_g1(self):
        """Missing ceiling fails QA; save/load is bit-exact; compiled scene exports HTML & traces Unitree G1."""
        from pxr import Usd, UsdGeom  # type: ignore

        with tempfile.TemporaryDirectory() as td:
            # 1. Broken roofless scene -> QA fails
            bad_file = Path(td) / "no_ceiling.usda"
            st_bad = Usd.Stage.CreateNew(str(bad_file))
            UsdGeom.SetStageUpAxis(st_bad, UsdGeom.Tokens.z)
            _define_quad_prim(st_bad, "/Root/floor_0", [(0, 0, 0), (5, 0, 0), (5, 4, 0), (0, 4, 0)], double_sided=True)
            _define_quad_prim(st_bad, "/Root/wall_0", [(0, 0, 0), (5, 0, 0), (5, 0, 3), (0, 0, 3)], double_sided=True)
            st_bad.GetRootLayer().Save()
            sc_bad = compile_usd_scene(bad_file)
            self.assertFalse(sc_bad.qa.passed)

            # 2. Valid closed room -> save/load round-trip + viz + G1 trace
            ok_file = Path(td) / "good_room.usda"
            st_ok = Usd.Stage.CreateNew(str(ok_file))
            UsdGeom.SetStageUpAxis(st_ok, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(st_ok, 1.0)
            _define_box_prim(st_ok, "/Root/wall_shell", (0, 0, 0), (6, 5, 3))
            _define_box_prim(st_ok, "/Root/RefrigeratorFactory_0", (0.2, 0.2, 0.0), (0.9, 0.9, 1.8))
            st_ok.GetRootLayer().Save()

            sc = compile_usd_scene(ok_file)
            self.assertEqual(sc.profile, "infinigen")
            self.assertTrue(sc.qa.passed)

            cache_dir = Path(td) / "compiled_cache"
            sc.save(cache_dir)
            sc2 = CompiledAcousticScene.load(cache_dir)
            self.assertTrue(np.array_equal(sc.room_mesh.vertices, sc2.room_mesh.vertices))
            self.assertTrue(np.array_equal(sc.room_mesh.tri_wall_ids, sc2.room_mesh.tri_wall_ids))
            self.assertTrue(np.array_equal(sc.primary_level.walkable_mask, sc2.primary_level.walkable_mask))
            self.assertEqual(len(sc.objects), len(sc2.objects))

            # Interactive 3D HTML diagnostic export works directly on CompiledAcousticScene
            viz_sc = normalize_scene(sc2)
            self.assertGreater(len(viz_sc.walls), 0)
            html_out = Path(td) / "diag.html"
            export_interactive_html(sc2, html_out)
            self.assertGreater(html_out.stat().st_size, 5000)

            # Resident session trace with full 393,270-triangle Unitree G1 CAD
            g1 = load_robot_mesh("unitree_g1")
            rob_pkt, mats_r = pack_robot_asset_packet(
                g1, center_xy=(3.0, 2.5), yaw_rad=0.0, z_offset=0.003, materials=sc2.materials
            )
            sc2.materials = mats_r
            sess = sc2.to_session(device="cpu")
            mics = np.array([[3.18, 2.5, 1.0], [2.82, 2.5, 1.0]], dtype=np.float32)
            srcs = np.array([[5.0, 2.5, 1.0]], dtype=np.float32)
            res = sess.trace(
                mics, srcs, robot_mesh=rob_pkt, config=SimConfig(n_rays=6000, time_thres=0.5, seed=42)
            )
            self.assertEqual(res.metadata["n_cad_triangles"], 393_270)
            self.assertTrue(bool(np.isfinite(res.rirs[0][0]).all()))
            self.assertGreater(float(np.max(np.abs(res.rirs[0][0]))), 1e-3)

    @unittest.skipUnless(APT_1122_USDC.is_file(), "Local sample apartment_1122.usdc not downloaded")
    def test_real_apartment_1122_usdc_compile_and_g1_trace(self):
        """Real 336k-tri Blender `.usdc` apartment compiles cleanly, passes QA & traces Unitree G1."""
        sc = compile_usd_scene(APT_1122_USDC, config=USDCompileConfig(fs=32000))
        self.assertTrue(sc.qa.passed, f"QA errors: {sc.qa.errors}")
        self.assertEqual(sc.qa.n_doors, 5)
        self.assertEqual(sc.qa.n_windows, 2)
        self.assertGreaterEqual(sc.wall_planes.n_walls, 80)
        self.assertGreaterEqual(sc.qa.walkable_area_m2, 10.0)

        # Pick highest-clearance walkable point for Unitree G1
        lv = sc.primary_level
        assert lv is not None
        best_idx = int(np.argmax(lv.clearance_m))
        r_b, c_b = np.unravel_index(best_idx, lv.clearance_m.shape)
        cx, cy = lv.cell_to_xy(int(r_b), int(c_b))

        # Place emitter at the real kitchen faucet or TV object
        target_obj = next((o for o in sc.objects if o.label in ("tv", "faucet", "fridge")), None)
        assert target_obj is not None
        src_pos = np.array([[*target_obj.center]], dtype=np.float32)

        g1 = load_robot_mesh("unitree_g1")
        rob_pkt, mats_r = pack_robot_asset_packet(
            g1, center_xy=(cx, cy), yaw_rad=0.0, z_offset=lv.floor_z + 0.003, materials=sc.materials
        )
        sc.materials = mats_r
        sess = sc.to_session(device="cpu")
        mics = np.array(
            [[cx + 0.18, cy, lv.floor_z + 1.0], [cx - 0.18, cy, lv.floor_z + 1.0]], dtype=np.float32
        )
        res = sess.trace(
            mics,
            src_pos,
            robot_mesh=rob_pkt,
            source_obj_ids=np.array([target_obj.obj_id], dtype=np.int32),
            config=SimConfig(n_rays=8000, receiver_radius=0.10, time_thres=0.8, seed=42),
        )
        self.assertEqual(res.metadata["n_cad_triangles"], 393_270)
        for m in range(2):
            self.assertTrue(bool(np.isfinite(res.rirs[m][0]).all()))
            self.assertGreater(float(np.max(np.abs(res.rirs[m][0]))), 1e-4)
        rt60 = measure_rir_rt60(res.rirs[0][0], 32000)
        assert rt60 is not None
        self.assertTrue(0.10 < rt60 < 2.5, f"Unexpected RT60={rt60:.3f} s in apartment_1122")


if __name__ == "__main__":
    unittest.main()
