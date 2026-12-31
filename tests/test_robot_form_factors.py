"""Verification suite for expanded robot form factors, Menagerie catalog, and mixed-fleet banks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hlrir.cli import main as cli_main
from hlrir.envs import (
    MENAGERIE_CATALOG,
    ROBOT_FORM_FACTORS,
    ROBOT_PROFILES,
    build_scene,
    infer_menagerie_archetype,
    list_builtin_robots,
    load_robot_mesh,
    resolve_robot_profile,
)
from hlrir.envs.stl_robot import signed_mesh_volume
from hlrir.sim.config import SimConfig


def test_all_seven_builtin_robot_meshes_and_profiles() -> None:
    expected = {
        "unitree_g1",
        "tall_humanoid",
        "quadruped_dog",
        "warehouse_amr",
        "home_rover",
        "quadrotor_uav",
        "tabletop_manipulator",
    }
    assert set(ROBOT_FORM_FACTORS) == expected
    assert set(list_builtin_robots()) == expected

    for name in ROBOT_FORM_FACTORS:
        prof = ROBOT_PROFILES[name]
        asset = load_robot_mesh(name)
        assert asset.name == name
        assert asset.total_triangles > 0
        assert len(asset.parts) >= 3
        assert abs(asset.bounds_min[2]) < 1e-6
        assert signed_mesh_volume(asset.full_triangles_local()) > 0.0
        assert prof.default_3d_layout in prof.layouts

    assert load_robot_mesh("tall_humanoid").height >= 1.70
    assert load_robot_mesh("home_rover").height <= 0.20
    assert 0.35 <= load_robot_mesh("quadruped_dog").height <= 0.55
    assert 0.80 <= load_robot_mesh("warehouse_amr").height <= 1.05


def test_all_seven_form_factors_trace_in_procedural_env() -> None:
    expected_egos = {
        "unitree_g1": {"ego_torso_fan", "ego_pelvis_actuator"},
        "tall_humanoid": {"ego_torso_fan", "ego_pelvis_actuator"},
        "quadruped_dog": {"ego_body_fan", "ego_hip_front", "ego_hip_rear"},
        "warehouse_amr": {"ego_drive_motor_l", "ego_drive_motor_r", "ego_compute_fan"},
        "home_rover": {"ego_drive_motor", "ego_vacuum_blower"},
        "quadrotor_uav": {"ego_rotor_fl", "ego_rotor_fr", "ego_rotor_rl", "ego_rotor_rr"},
        "tabletop_manipulator": {"ego_base_fan", "ego_arm_servo"},
    }

    for ff in ROBOT_FORM_FACTORS:
        prof = ROBOT_PROFILES[ff]
        sc = build_scene(
            "l_shaped_apartment",
            seed=42,
            robot=True,
            form_factor=ff,
            n_mics=4,
            layout="auto",
            directivity="auto",
            compute_rir=True,
            device="cpu",
            sim_config=SimConfig(n_rays=1200, receiver_radius=0.10),
        )
        ma = sc.spec.mic_array
        assert ma is not None
        assert ma.form_factor == ff
        assert ma.layout == prof.default_3d_layout
        assert ma.housing_filter == prof.housing_filter
        assert ma.positions.shape == (4, 3)

        egos = {s.label for s in sc.spec.sources if s.role == "ego"}
        assert egos == expected_egos[ff]

        if ff == "quadrotor_uav":
            assert ma.chassis_z_clearance >= 1.0
        elif ff == "tabletop_manipulator":
            assert ma.chassis_z_clearance >= 0.70
        else:
            assert ma.chassis_z_clearance == pytest.approx(0.003, abs=1e-4)

        # Verify finite nonzero traced RIRs across all mics & sources
        for m in range(4):
            for s_idx in range(len(sc.spec.sources)):
                r = np.asarray(sc.room.rir[m][s_idx], dtype=np.float64)
                assert r.size > 0 and np.all(np.isfinite(r)) and float(np.max(np.abs(r))) > 0.0


def test_menagerie_catalog_and_profile_inheritance() -> None:
    assert "unitree_go2" in MENAGERIE_CATALOG
    assert "skydio_x2" in MENAGERIE_CATALOG
    assert infer_menagerie_archetype("menagerie:unitree_go2") == "quadruped_dog"
    assert infer_menagerie_archetype("menagerie:skydio_x2") == "quadrotor_uav"
    assert infer_menagerie_archetype("/opt/mujoco_menagerie/boston_dynamics_spot/spot.xml") == "quadruped_dog"
    assert infer_menagerie_archetype("/opt/mujoco_menagerie/franka_emika_panda/panda.xml") == "tabletop_manipulator"

    prof_uav = resolve_robot_profile("menagerie:skydio_x2")
    assert prof_uav is not None
    assert prof_uav.category == "uav"
    assert prof_uav.placement_mode == "hover"
    assert prof_uav.housing_filter == "foam_windscreen"


def test_mixed_fleet_usd_bank_warehouse_and_tabletop_anchoring(tmp_path: Path) -> None:
    pytest.importorskip("pxr")
    from hlrir.infinirooms import generate_industrial_usd
    from hlrir.infinirooms.industrial import _USDStageBuilder
    from hlrir.usd import (
        USDBankConfig,
        compile_usd_scene,
        generate_usd_robot_bank,
        sample_robot_poses,
    )

    # 1. Mixed-fleet all-7 bank in high-bay warehouse (1 resident SceneTraceSession)
    wh_usd = generate_industrial_usd("high_bay_warehouse", tmp_path / "wh.usdc", seed=42)
    bank_dir = tmp_path / "fleet_bank"
    cfg = USDBankConfig(
        out_dir=bank_dir,
        poses_per_scene=7,
        fs=32000,
        n_mics=4,
        layout="auto",
        directivity="auto",
        housing_filter="auto",
        form_factors=("all",),
        device="cpu",
        sim_config=SimConfig(n_rays=1500, receiver_radius=0.10),
        seed=42,
    )
    rows = generate_usd_robot_bank([wh_usd], cfg)
    assert len(rows) == 7
    seen_ff = {r["form_factor"] for r in rows}
    assert seen_ff == set(ROBOT_FORM_FACTORS)

    by_ff = {r["form_factor"]: r for r in rows}
    assert by_ff["quadrotor_uav"]["robot_center"][2] >= 1.10
    assert by_ff["quadrotor_uav"]["housing_filter"] == "foam_windscreen"
    assert len(by_ff["quadrotor_uav"]["egos"]["labels"]) == 4
    assert by_ff["quadruped_dog"]["array_layout"] == "dorsal_ring"
    assert by_ff["warehouse_amr"]["array_layout"] == "mast_ring"
    assert by_ff["home_rover"]["housing_filter"] == "flush_boundary"

    for r in rows:
        npz = np.load(bank_dir / r["npz"])
        assert str(npz["form_factor"]) == r["form_factor"]
        assert np.all(np.isfinite(npz["source_rirs"]))
        assert float(np.max(np.abs(npz["source_rirs"]))) > 0.0

    # 2. Verify tabletop_manipulator anchors directly onto a USD table top when present
    study_usd = tmp_path / "study.usdc"
    b = _USDStageBuilder(study_usd, doc="hl-rir test study room")
    b.add_room_shell(
        "/World/study", x0=0.0, x1=5.0, y0=0.0, y1=4.0, z0=0.0, z1=2.8,
        floor_mat="db:wood_16mm", wall_mat="gypsum_drywall", ceil_mat="gypsum_drywall",
    )
    b.add_box(
        "/World/study", "desk_0", center_xy=(2.5, 3.2), sx=1.4, sy=0.75, z0=0.0, z1=0.75,
        material="wood_furniture", semantic="desk",
    )
    b.save()

    compiled_study = compile_usd_scene(study_usd)
    assert compiled_study.qa.passed
    arm = load_robot_mesh("tabletop_manipulator")
    poses = sample_robot_poses(compiled_study, n_poses=1, robot_asset=arm, n_mics=4, layout="auto", directivity="auto")
    assert len(poses) == 1
    assert poses[0].center_xy[0] == pytest.approx(2.5, abs=0.05)
    assert poses[0].center_xy[1] == pytest.approx(3.2, abs=0.05)
    assert poses[0].z_offset == pytest.approx(0.755, abs=0.02)
    assert poses[0].layout == "base_ring"


def test_cli_list_robots_and_mixed_fleet_infinirooms(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cli_main(["list-robots", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["builtin"]) == 7
    assert len(payload["menagerie"]) == len(MENAGERIE_CATALOG)

    pytest.importorskip("pxr")
    out_dir = tmp_path / "fleet_cli"
    cli_main(
        [
            "gen-infinirooms",
            "--domain",
            "industrial",
            "--out-dir",
            str(out_dir),
            "--archetypes",
            "mechanical_plant_room",
            "--count",
            "1",
            "--build-bank",
            "--poses-per-scene",
            "3",
            "--form-factors",
            "quadruped_dog",
            "warehouse_amr",
            "quadrotor_uav",
            "--n-mics",
            "4",
            "--device",
            "cpu",
            "--n-rays",
            "1200",
        ]
    )
    manifest = out_dir / "bank" / "manifest.jsonl"
    assert manifest.is_file()
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 3
    assert {r["form_factor"] for r in rows} == {"quadruped_dog", "warehouse_amr", "quadrotor_uav"}
