"""Verification suite for Infinirooms domestic + industrial USD generation pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pxr")

from hlrir.cli import main as cli_main
from hlrir.infinirooms import (
    DOMESTIC_RECIPES,
    INDUSTRIAL_ARCHETYPES,
    build_infinigen_commands,
    expand_scene_variants,
    generate_industrial_batch,
    generate_industrial_usd,
    generate_infinigen_batch,
)
from hlrir.sim.config import SimConfig
from hlrir.sim.geometry import FLAG_ANECHOIC_PORTAL, FLAG_TRANSMISSIVE_PORTAL
from hlrir.usd import (
    CompiledAcousticScene,
    PortalConfig,
    USDBankConfig,
    USDCompileConfig,
    compile_usd_scene,
    extract_scene_emitters,
    generate_usd_robot_bank,
)


def test_all_six_industrial_archetypes_compile_and_pass_qa(tmp_path: Path) -> None:
    expected_labels = {
        "high_bay_warehouse": {"forklift", "rollup_door", "hvac_industrial", "pa_speaker", "outdoor_ambient"},
        "cnc_factory_floor": {"cnc_machine", "conveyor", "compressor", "rollup_door", "pa_speaker", "alarm"},
        "loading_dock_bay": {"forklift", "rollup_door", "pa_speaker", "alarm", "outdoor_ambient"},
        "mechanical_plant_room": {"compressor", "hvac_industrial", "server_rack", "alarm", "door"},
        "industrial_corridor_lab": {"server_rack", "machinery", "pa_speaker", "alarm", "outdoor_ambient"},
        "parking_garage_deck": {"hvac_industrial", "pa_speaker", "outdoor_ambient"},
    }

    for arch in INDUSTRIAL_ARCHETYPES:
        usd_path = generate_industrial_usd(arch, tmp_path / f"{arch}.usdc", seed=42)
        assert usd_path.is_file()
        compiled = compile_usd_scene(
            usd_path,
            config=USDCompileConfig(
                portal=PortalConfig(semi_open_prob=0.5, open_aperture_frac=0.5, seed=42)
            ),
        )
        assert compiled.profile == "industrial"
        assert compiled.qa.passed, f"{arch} failed QA: {compiled.qa.errors}"
        assert compiled.qa.unintended_escape_frac <= 0.02
        assert compiled.wall_planes.n_walls >= 6
        assert compiled.primary_level is not None
        assert compiled.primary_level.walkable_area_m2 >= 50.0

        if arch == "high_bay_warehouse":
            assert compiled.qa.mean_ceiling_height_m >= 8.0
        if arch == "parking_garage_deck":
            # Open perimeter vent portals must register as intentional anechoic escape, zero leak
            assert compiled.qa.ray_escape_frac > 0.02
            assert compiled.qa.unintended_escape_frac == 0.0

        emitters = extract_scene_emitters(compiled)
        labels = {e.label for e in emitters}
        missing = expected_labels[arch] - labels
        assert not missing, f"{arch} missing expected emitters {missing}; got {sorted(labels)}"


def test_vertical_rollup_door_portal_splitting(tmp_path: Path) -> None:
    dock_usd = generate_industrial_usd("loading_dock_bay", tmp_path / "dock.usdc", seed=11)
    compiled = compile_usd_scene(
        dock_usd,
        config=USDCompileConfig(
            portal=PortalConfig(semi_open_prob=1.0, open_aperture_frac=0.5, seed=11)
        ),
    )
    assert compiled.qa.passed

    rollups = [o for o in compiled.objects if o.label == "rollup_door"]
    assert len(rollups) >= 2
    assert all(o.portal_state == "semi_open" for o in rollups)
    assert compiled.materials.transmission is not None
    assert any("closed_metal_shutter" in n for n in compiled.materials.names)

    verts = compiled.room_mesh.vertices
    tris = compiled.room_mesh.indices
    tri_flags = compiled.room_mesh.tri_flags
    tri_obj_ids = compiled.room_mesh.tri_obj_ids
    assert tri_obj_ids is not None

    for ro in rollups:
        mask_obj = tri_obj_ids == ro.obj_id
        mask_open = mask_obj & ((tri_flags & FLAG_ANECHOIC_PORTAL) != 0)
        mask_closed = mask_obj & ((tri_flags & FLAG_TRANSMISSIVE_PORTAL) != 0)
        assert np.any(mask_open), "Expected bottom anechoic open aperture on semi-open rollup door"
        assert np.any(mask_closed), "Expected top raised metal shutter on semi-open rollup door"
        z_open = float(np.mean(verts[tris[mask_open], 2]))
        z_closed = float(np.mean(verts[tris[mask_closed], 2]))
        # Roll-up door opens vertically from the bottom: open aperture below raised shutter
        assert z_open < z_closed - 0.5


def test_industrial_robot_rir_bank_high_bay_and_dock(tmp_path: Path) -> None:
    wh_usd = generate_industrial_usd("high_bay_warehouse", tmp_path / "wh.usdc", seed=42)
    dock_usd = generate_industrial_usd("loading_dock_bay", tmp_path / "dock.usdc", seed=42)

    bank_dir = tmp_path / "industrial_bank"
    cfg = USDBankConfig(
        out_dir=bank_dir,
        poses_per_scene=2,
        fs=32000,
        n_mics=4,
        layout="head_ring",
        device="cpu",
        sim_config=SimConfig(n_rays=2500, receiver_radius=0.10),
        compile_config=USDCompileConfig(
            portal=PortalConfig(semi_open_prob=0.6, open_aperture_frac=0.5, seed=42)
        ),
        seed=42,
    )
    rows = generate_usd_robot_bank([wh_usd, dock_usd], cfg)
    assert len(rows) == 4
    assert (bank_dir / "manifest.jsonl").is_file()

    for row in rows:
        assert row["profile"] == "industrial"
        assert row["qa"]["passed"] is True
        assert row["n_mics"] == 4
        assert row["n_sources"] >= 6
        npz = np.load(bank_dir / row["npz"])
        rirs = npz["source_rirs"]
        assert rirs.shape[0] == row["n_sources"]
        assert rirs.shape[1] == 4
        assert np.all(np.isfinite(rirs))
        assert float(np.max(np.abs(rirs))) > 0.0
        vis_vals = {s["visibility"] for s in row["sources"]}
        assert vis_vals.issubset(
            {"los", "furniture_occluded", "wall_occluded", "portal_coupled", "robot_occluded"}
        )

    all_vis = {s["visibility"] for r in rows for s in r["sources"]}
    assert "los" in all_vis
    assert "portal_coupled" in all_vis

    wh_rt60s = [r["rt60_s"] for r in rows if r["scene_id"] == "wh" and r["rt60_s"] is not None]
    assert wh_rt60s and max(wh_rt60s) > 0.35


def test_infinigen_homelab_driver_and_dry_run(tmp_path: Path) -> None:
    for recipe in DOMESTIC_RECIPES:
        cmd_plan = build_infinigen_commands(
            recipe, 123, tmp_path / "work", infinigen_python="/opt/infinigen/bin/python"
        )
        assert cmd_plan["generate_cmd"][0] == "/opt/infinigen/bin/python"
        assert "infinigen_examples.generate_indoors" in cmd_plan["generate_cmd"]
        assert "fast_solve.gin" in cmd_plan["generate_cmd"]
        assert "compose_indoors.terrain_enabled=False" in cmd_plan["generate_cmd"]
        assert "infinigen.tools.export" in cmd_plan["export_cmd"]
        assert "--omniverse" in cmd_plan["export_cmd"]
        assert "usdc" in cmd_plan["export_cmd"]

    dom_dir = tmp_path / "domestic_plan"
    recs = generate_infinigen_batch(
        dom_dir,
        recipes=["kitchen_single", "multiroom_apartment"],
        count_per_recipe=2,
        infinigen_dir=tmp_path,
        dry_run=True,
    )
    assert len(recs) == 4
    assert all(r["status"] == "planned" for r in recs)
    sh = (dom_dir / "run_infinigen_homelab.sh").read_text(encoding="utf-8")
    assert "infinigen_examples.generate_indoors" in sh
    assert "infinigen.tools.export" in sh
    plan_json = json.loads((dom_dir / "domestic_plan.json").read_text(encoding="utf-8"))
    assert len(plan_json) == 4


def test_variant_expansion_produces_distinct_acoustic_states(tmp_path: Path) -> None:
    dock_usd = generate_industrial_usd("loading_dock_bay", tmp_path / "dock.usdc", seed=7)
    var_dir = tmp_path / "variants"
    dirs = expand_scene_variants(dock_usd, var_dir, n_variants=3, seed=7)
    assert len(dirs) == 3

    # Resumable second call returns exact same cached dirs
    dirs2 = expand_scene_variants(dock_usd, var_dir, n_variants=3, seed=7, resume=True)
    assert dirs2 == dirs

    scenes = [CompiledAcousticScene.load(d) for d in dirs]
    assert all(s.qa.passed for s in scenes)
    states_v0 = [o.portal_state for o in scenes[0].objects if o.label == "rollup_door"]
    states_v1 = [o.portal_state for o in scenes[1].objects if o.label == "rollup_door"]
    assert all(st == "closed" for st in states_v0)
    assert any(st == "semi_open" for st in states_v1)
    assert not np.allclose(
        float(scenes[0].materials.absorption.mean()),
        float(scenes[1].materials.absorption.mean()),
    )


def test_cli_gen_infinirooms_industrial_and_domestic_dry_run(tmp_path: Path) -> None:
    # 1. End-to-end industrial generation + variant expansion + bank trace via CLI
    ind_out = tmp_path / "cli_ind"
    cli_main(
        [
            "gen-infinirooms",
            "--domain",
            "industrial",
            "--out-dir",
            str(ind_out),
            "--archetypes",
            "mechanical_plant_room",
            "--count",
            "1",
            "--variants",
            "2",
            "--build-bank",
            "--poses-per-scene",
            "1",
            "--n-mics",
            "4",
            "--layout",
            "head_ring",
            "--device",
            "cpu",
            "--n-rays",
            "1500",
        ]
    )
    assert (ind_out / "industrial_manifest.json").is_file()
    bank_manifest = ind_out / "bank" / "manifest.jsonl"
    assert bank_manifest.is_file()
    lines = [json.loads(l) for l in bank_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 2
    assert {l["scene_id"].split("_")[-1] for l in lines} == {"v00", "v01"}

    # 2. Domestic homelab dry-run via CLI
    dom_out = tmp_path / "cli_dom"
    cli_main(
        [
            "gen-infinirooms",
            "--domain",
            "domestic",
            "--out-dir",
            str(dom_out),
            "--recipes",
            "kitchen_single",
            "bathroom_single",
            "--count",
            "1",
            "--dry-run",
        ]
    )
    assert (dom_out / "run_infinigen_homelab.sh").is_file()
    assert (dom_out / "domestic_plan.json").is_file()

    # 3. Direct batch helper sanity
    recs = generate_industrial_batch(
        tmp_path / "batch_ind",
        archetypes=["parking_garage_deck"],
        count_per_archetype=1,
        verify_qa=True,
    )
    assert len(recs) == 1 and recs[0]["qa_passed"] is True
