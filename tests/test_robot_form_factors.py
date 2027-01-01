"""Verification suite for MuJoCo Menagerie robot form factors & mixed-fleet banks."""

from __future__ import annotations

import json
import struct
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
    is_menagerie_cached,
    list_builtin_robots,
    list_menagerie_robots,
    load_robot_mesh,
    resolve_robot_profile,
)
from hlrir.sim.config import SimConfig


def _write_box_stl(path: Path, sx: float, sy: float, sz: float) -> None:
    """Write a minimal watertight binary STL box centered in XY and spanning [0, sz]."""
    hx, hy = 0.5 * sx, 0.5 * sy
    v = np.array(
        [
            [-hx, -hy, 0.0], [hx, -hy, 0.0], [hx, hy, 0.0], [-hx, hy, 0.0],
            [-hx, -hy, sz], [hx, -hy, sz], [hx, hy, sz], [-hx, hy, sz],
        ],
        dtype=np.float32,
    )
    tris = [
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
        (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
    ]
    buf = bytearray(b"hlrir_test_stl".ljust(80, b"\x00"))
    buf += struct.pack("<I", len(tris))
    for i0, i1, i2 in tris:
        buf += struct.pack("<3f", 0.0, 0.0, 1.0)
        for idx in (i0, i1, i2):
            buf += struct.pack("<3f", *v[idx].tolist())
        buf += struct.pack("<H", 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def _make_mock_menagerie_dir(
    root: Path,
    model_name: str,
    xml_name: str,
    size_lwh: tuple[float, float, float],
    *,
    use_assetdir: bool = False,
    cm_default_scale: bool = False,
) -> Path:
    """Create a minimal offline MuJoCo Menagerie folder mirroring real upstream XML layout."""
    mdir = root / model_name
    scale_factor = 100.0 if cm_default_scale else 1.0
    _write_box_stl(
        mdir / "assets" / "body.stl",
        size_lwh[0] * scale_factor,
        size_lwh[1] * scale_factor,
        size_lwh[2] * scale_factor,
    )
    dir_attr = 'assetdir="assets"' if use_assetdir else 'meshdir="assets"'
    def_block = (
        '<default><default class="x2"><mesh scale="0.01 0.01 0.01"/></default></default>'
        if cm_default_scale
        else ""
    )
    mesh_cls = 'class="x2"' if cm_default_scale else ""
    xml = f"""<mujoco model="{model_name}">
  <compiler {dir_attr}/>
  {def_block}
  <asset>
    <mesh {mesh_cls} name="body" file="body.stl"/>
  </asset>
  <worldbody>
    <body name="base">
      <geom type="mesh" class="visual" mesh="body"/>
    </body>
  </worldbody>
</mujoco>
"""
    xml_path = mdir / xml_name
    xml_path.write_text(xml, encoding="utf-8")
    return xml_path


def test_only_mujoco_menagerie_models_registered() -> None:
    assert set(ROBOT_FORM_FACTORS) == set(MENAGERIE_CATALOG.keys())
    assert set(list_menagerie_robots()) == set(MENAGERIE_CATALOG.keys())
    assert list_builtin_robots() == ["unitree_g1"]
    assert is_menagerie_cached("unitree_g1") is True

    # Ensure zero synthetic parametric models remain
    for removed in (
        "tall_humanoid",
        "quadruped_dog",
        "warehouse_amr",
        "home_rover",
        "quadrotor_uav",
        "tabletop_manipulator",
    ):
        assert removed not in ROBOT_PROFILES
        assert removed not in MENAGERIE_CATALOG

    g1 = load_robot_mesh("unitree_g1")
    assert g1.total_triangles == 393270


def test_menagerie_mjcf_parsing_assetdir_default_scale_and_category_physics(tmp_path: Path) -> None:
    # Exercise assetdir + <default><mesh scale="0.01 ..."/> + category-native mic/ego/altitude physics
    go2_xml = _make_mock_menagerie_dir(tmp_path, "unitree_go2", "go2.xml", (0.65, 0.32, 0.44))
    x2_xml = _make_mock_menagerie_dir(
        tmp_path, "skydio_x2", "x2.xml", (0.55, 0.64, 0.22), use_assetdir=True, cm_default_scale=True
    )
    panda_xml = _make_mock_menagerie_dir(tmp_path, "franka_emika_panda", "panda.xml", (0.40, 0.30, 0.80))
    grob_xml = _make_mock_menagerie_dir(
        tmp_path, "google_robot", "robot.xml", (0.75, 0.58, 1.35), use_assetdir=True
    )

    # Verify default cm->m scale inheritance on Skydio X2
    x2_asset = load_robot_mesh(x2_xml)
    assert x2_asset.size_lwh[0] == pytest.approx(0.55, abs=1e-3)
    assert x2_asset.size_lwh[2] == pytest.approx(0.22, abs=1e-3)

    cases = [
        (go2_xml, "dorsal_ring", "ip67_membrane", {"ego_body_fan", "ego_hip_front", "ego_hip_rear"}, (0.0, 0.02)),
        (x2_xml, "bottom_ring", "foam_windscreen", {"ego_rotor_fl", "ego_rotor_fr", "ego_rotor_rl", "ego_rotor_rr"}, (1.0, 2.5)),
        (panda_xml, "base_ring", "flush_boundary", {"ego_base_fan", "ego_arm_servo"}, (0.70, 0.95)),
        (grob_xml, "mast_ring", "ip67_membrane", {"ego_drive_motor_l", "ego_drive_motor_r", "ego_compute_fan"}, (0.0, 0.02)),
    ]
    for xml_p, exp_layout, exp_filter, exp_egos, (z_lo, z_hi) in cases:
        sc = build_scene(
            "l_shaped_apartment",
            seed=42,
            robot=True,
            form_factor=xml_p,
            n_mics=4,
            layout="auto",
            directivity="auto",
            compute_rir=True,
            device="cpu",
            sim_config=SimConfig(n_rays=1200, receiver_radius=0.10),
        )
        ma = sc.spec.mic_array
        assert ma is not None
        assert ma.layout == exp_layout
        assert ma.housing_filter == exp_filter
        assert z_lo <= ma.chassis_z_clearance <= z_hi
        egos = {s.label for s in sc.spec.sources if s.role == "ego"}
        assert egos == exp_egos


def test_menagerie_profile_inference() -> None:
    assert infer_menagerie_archetype("menagerie:unitree_go2") == "unitree_go2"
    assert infer_menagerie_archetype("skydio_x2") == "skydio_x2"
    assert infer_menagerie_archetype("/opt/mujoco_menagerie/boston_dynamics_spot/spot.xml") == "boston_dynamics_spot"

    prof_uav = resolve_robot_profile("menagerie:skydio_x2")
    assert prof_uav is not None
    assert prof_uav.category == "uav"
    assert prof_uav.placement_mode == "hover"
    assert prof_uav.housing_filter == "foam_windscreen"


def test_mixed_fleet_usd_bank_and_tabletop_anchoring(tmp_path: Path) -> None:
    pytest.importorskip("pxr")
    from hlrir.infinirooms import generate_industrial_usd
    from hlrir.infinirooms.industrial import _USDStageBuilder
    from hlrir.usd import (
        USDBankConfig,
        compile_usd_scene,
        generate_usd_robot_bank,
        sample_robot_poses,
    )

    go2_xml = _make_mock_menagerie_dir(tmp_path, "unitree_go2", "go2.xml", (0.65, 0.32, 0.44))
    x2_xml = _make_mock_menagerie_dir(
        tmp_path, "skydio_x2", "x2.xml", (0.55, 0.64, 0.22), use_assetdir=True, cm_default_scale=True
    )
    panda_xml = _make_mock_menagerie_dir(tmp_path, "franka_emika_panda", "panda.xml", (0.40, 0.30, 0.78))

    # 1. Mixed-fleet bank (bundled unitree_g1 + quadruped + hovering UAV) in high-bay warehouse
    wh_usd = generate_industrial_usd("high_bay_warehouse", tmp_path / "wh.usdc", seed=42)
    bank_dir = tmp_path / "fleet_bank"
    cfg = USDBankConfig(
        out_dir=bank_dir,
        poses_per_scene=3,
        fs=32000,
        n_mics=4,
        layout="auto",
        directivity="auto",
        housing_filter="auto",
        form_factors=("unitree_g1", go2_xml, x2_xml),
        device="cpu",
        sim_config=SimConfig(n_rays=1500, receiver_radius=0.10),
        seed=42,
    )
    rows = generate_usd_robot_bank([wh_usd], cfg)
    assert len(rows) == 3
    by_ff = {r["form_factor"]: r for r in rows}
    assert set(by_ff.keys()) == {"unitree_g1", "unitree_go2", "skydio_x2"}
    assert by_ff["skydio_x2"]["robot_center"][2] >= 1.10
    assert by_ff["skydio_x2"]["housing_filter"] == "foam_windscreen"
    assert len(by_ff["skydio_x2"]["egos"]["labels"]) == 4
    assert by_ff["unitree_go2"]["array_layout"] == "dorsal_ring"
    assert by_ff["unitree_g1"]["array_layout"] == "head_and_chest"

    for r in rows:
        npz = np.load(bank_dir / r["npz"])
        assert str(npz["form_factor"]) == r["form_factor"]
        assert np.all(np.isfinite(npz["source_rirs"]))
        assert float(np.max(np.abs(npz["source_rirs"]))) > 0.0

    # 2. Verify franka_emika_panda anchors directly onto a USD desk top when present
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
    panda = load_robot_mesh(panda_xml)
    poses = sample_robot_poses(compiled_study, n_poses=1, robot_asset=panda, n_mics=4, layout="auto", directivity="auto")
    assert len(poses) == 1
    assert poses[0].center_xy[0] == pytest.approx(2.5, abs=0.05)
    assert poses[0].center_xy[1] == pytest.approx(3.2, abs=0.05)
    assert poses[0].z_offset == pytest.approx(0.755, abs=0.02)
    assert poses[0].layout == "base_ring"


def test_cli_list_robots_and_mixed_fleet_infinirooms(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cli_main(["list-robots", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == len(MENAGERIE_CATALOG)
    names = {item["name"] for item in payload}
    assert {"unitree_g1", "unitree_go2", "boston_dynamics_spot", "skydio_x2", "franka_emika_panda"}.issubset(names)

    pytest.importorskip("pxr")
    go2_xml = _make_mock_menagerie_dir(tmp_path, "unitree_go2", "go2.xml", (0.65, 0.32, 0.44))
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
            "2",
            "--form-factors",
            "unitree_g1",
            str(go2_xml),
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
    assert len(rows) == 2
    assert {r["form_factor"] for r in rows} == {"unitree_g1", "unitree_go2"}
