"""Acoustic-fast Infinigen Indoors subprocess driver for Linux/GPU homelab generation.

Zero Blender or Infinigen Python dependencies inside `hl-rir`. Builds and optionally
executes curated acoustic-fast `infinigen_examples.generate_indoors` +
`infinigen.tools.export -f usdc --omniverse` commands, then validates exported `.usdc`
scenes through `hlrir.usd.compile_usd_scene()` Acoustic QA.
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any, Sequence

DOMESTIC_RECIPES: dict[str, dict[str, Any]] = {
    "kitchen_single": {
        "gin_configs": ["singleroom.gin"],
        "overrides": [
            "restrict_solving.restrict_parent_rooms=['Kitchen']",
            "restrict_solving.solve_max_rooms=1",
        ],
    },
    "bathroom_single": {
        "gin_configs": ["singleroom.gin"],
        "overrides": [
            "restrict_solving.restrict_parent_rooms=['Bathroom']",
            "restrict_solving.solve_max_rooms=1",
        ],
    },
    "bedroom_single": {
        "gin_configs": ["singleroom.gin"],
        "overrides": [
            "restrict_solving.restrict_parent_rooms=['Bedroom']",
            "restrict_solving.solve_max_rooms=1",
        ],
    },
    "living_dining_single": {
        "gin_configs": ["singleroom.gin"],
        "overrides": [
            "restrict_solving.restrict_parent_rooms=['LivingRoom','DiningRoom']",
            "restrict_solving.solve_max_rooms=2",
        ],
    },
    "coupled_bed_bath": {
        "gin_configs": ["singleroom.gin"],
        "overrides": [
            "restrict_solving.restrict_parent_rooms=['Bedroom','Bathroom']",
            "restrict_solving.solve_max_rooms=2",
        ],
    },
    "multiroom_apartment": {
        "gin_configs": [],
        "overrides": [],
    },
}

# Disables acoustically irrelevant visual clutter & Cycles lighting while keeping
# full architectural walls, doors, windows, furniture, appliances, and shader names.
ACOUSTIC_FAST_GIN_CONFIGS: tuple[str, ...] = ("fast_solve.gin",)
ACOUSTIC_FAST_OVERRIDES: tuple[str, ...] = (
    "compose_indoors.terrain_enabled=False",
    "compose_indoors.overhead_cam_enabled=False",
    "compose_indoors.floating_objs_enabled=False",
    "compose_indoors.wall_decor_enabled=False",
    "compose_indoors.small_clutter_enabled=False",
    "compose_indoors.lights_enabled=False",
)


def build_infinigen_commands(
    recipe: str,
    seed: int,
    work_dir: str | Path,
    *,
    infinigen_python: str = "python",
    export_resolution: int = 256,
    extra_overrides: Sequence[str] = (),
) -> dict[str, Any]:
    """Build deterministic Infinigen Indoors generate + USD Omniverse export commands."""
    if recipe not in DOMESTIC_RECIPES:
        raise ValueError(
            f"Unknown domestic recipe {recipe!r}. Choose from: {', '.join(DOMESTIC_RECIPES)}"
        )
    spec = DOMESTIC_RECIPES[recipe]
    root = Path(work_dir).resolve()
    scene_id = f"{recipe}_s{int(seed)}"
    scene_dir = root / "_work" / scene_id
    export_dir = root / "_work" / f"{scene_id}_usdc"
    out_usdc = root / f"{scene_id}.usdc"

    gin_configs = [*ACOUSTIC_FAST_GIN_CONFIGS, *spec["gin_configs"]]
    overrides = [*ACOUSTIC_FAST_OVERRIDES, *spec["overrides"], *list(extra_overrides)]

    gen_cmd = [
        str(infinigen_python),
        "-m",
        "infinigen_examples.generate_indoors",
        "--seed",
        str(int(seed)),
        "--task",
        "coarse",
        "--output_folder",
        str(scene_dir),
    ]
    if gin_configs:
        gen_cmd.extend(["-g", *gin_configs])
    if overrides:
        gen_cmd.extend(["-p", *overrides])

    exp_cmd = [
        str(infinigen_python),
        "-m",
        "infinigen.tools.export",
        "--input_folder",
        str(scene_dir),
        "--output_folder",
        str(export_dir),
        "-f",
        "usdc",
        "--omniverse",
        "-r",
        str(int(export_resolution)),
    ]

    return {
        "scene_id": scene_id,
        "recipe": recipe,
        "seed": int(seed),
        "scene_dir": str(scene_dir),
        "export_dir": str(export_dir),
        "usd_path": str(out_usdc),
        "generate_cmd": gen_cmd,
        "export_cmd": exp_cmd,
        "shell": f"{shlex.join(gen_cmd)} && {shlex.join(exp_cmd)}",
    }


def _find_exported_usd(export_dir: Path) -> Path | None:
    for ext in ("*.usdc", "*.usd", "*.usda"):
        hits = sorted(export_dir.rglob(ext), key=lambda p: p.stat().st_size, reverse=True)
        if hits:
            return hits[0]
    return None


def generate_infinigen_batch(
    out_dir: str | Path,
    *,
    recipes: Sequence[str] | None = None,
    count_per_recipe: int = 2,
    seed: int = 42,
    infinigen_python: str = "python",
    infinigen_dir: str | Path | None = None,
    export_resolution: int = 256,
    extra_overrides: Sequence[str] = (),
    verify_qa: bool = True,
    fs: int = 32000,
    dry_run: bool = False,
    resume: bool = True,
    timeout_s: int = 1800,
) -> list[dict[str, Any]]:
    """Run (or dry-run plan) a resumable, QA-filtered batch of Infinigen Indoors `.usdc` scenes."""
    selected = list(recipes) if recipes else list(DOMESTIC_RECIPES.keys())
    for r in selected:
        if r not in DOMESTIC_RECIPES:
            raise ValueError(f"Unknown domestic recipe: {r!r}")

    root = Path(out_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    cwd = str(Path(infinigen_dir).resolve()) if infinigen_dir else None

    compile_usd_scene = None
    USDCompileConfig = None
    if verify_qa and not dry_run:
        from hlrir.usd.compiler import USDCompileConfig as _UCC, compile_usd_scene as _compile

        compile_usd_scene = _compile
        USDCompileConfig = _UCC

    records: list[dict[str, Any]] = []
    script_lines = ["#!/usr/bin/env bash", "set -euo pipefail", ""]
    if cwd:
        script_lines.append(f"cd {shlex.quote(cwd)}")
        script_lines.append("")

    for r_idx, recipe in enumerate(selected):
        for k in range(int(count_per_recipe)):
            sc_seed = int((seed * 1009 + r_idx * 97 + k * 13 + 29) & 0x7FFFFFFF)
            plan = build_infinigen_commands(
                recipe,
                sc_seed,
                root,
                infinigen_python=infinigen_python,
                export_resolution=export_resolution,
                extra_overrides=extra_overrides,
            )
            out_usdc = Path(plan["usd_path"])
            rec: dict[str, Any] = {
                "scene_id": plan["scene_id"],
                "domain": "domestic",
                "recipe": recipe,
                "seed": sc_seed,
                "usd_path": str(out_usdc),
                "generate_cmd": plan["generate_cmd"],
                "export_cmd": plan["export_cmd"],
            }
            script_lines.append(f"# {plan['scene_id']}")
            script_lines.append(plan["shell"])
            script_lines.append("")

            if dry_run:
                rec["status"] = "planned"
                records.append(rec)
                continue

            if not (resume and out_usdc.is_file()):
                try:
                    subprocess.run(
                        plan["generate_cmd"], cwd=cwd, check=True, timeout=timeout_s
                    )
                    subprocess.run(
                        plan["export_cmd"], cwd=cwd, check=True, timeout=timeout_s
                    )
                    found = _find_exported_usd(Path(plan["export_dir"]))
                    if found is None:
                        rec["status"] = "export_missing"
                        rec["qa_passed"] = False
                        records.append(rec)
                        continue
                    shutil.copy2(found, out_usdc)
                except Exception as exc:
                    rec["status"] = "failed"
                    rec["error"] = str(exc)
                    rec["qa_passed"] = False
                    records.append(rec)
                    continue

            rec["status"] = "generated"
            if verify_qa and compile_usd_scene is not None and USDCompileConfig is not None:
                compiled = compile_usd_scene(
                    out_usdc, config=USDCompileConfig(fs=fs, seed=sc_seed), scene_id=plan["scene_id"]
                )
                rec["qa_passed"] = bool(compiled.qa.passed)
                rec["qa_errors"] = list(compiled.qa.errors)
                rec["volume_m3"] = round(float(compiled.qa.enclosed_volume_m3), 2)
                rec["walkable_area_m2"] = round(float(compiled.qa.walkable_area_m2), 2)
                rec["n_major_planes"] = int(compiled.qa.n_major_planes)
            records.append(rec)

    if dry_run:
        sh_path = root / "run_infinigen_homelab.sh"
        sh_path.write_text("\n".join(script_lines), encoding="utf-8")
        (root / "domestic_plan.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    else:
        (root / "domestic_manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records
