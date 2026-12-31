"""Acoustic variant multiplier: 1 USD scene -> K physically distinct compiled caches.

Varies door articulation policies, semi-open window & vertical roll-up dock shutter
apertures, and calibrated per-band material absorption jitter so each expensive 3D
scene yields multiple physically distinct acoustic realities at near-zero cost.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from hlrir.usd.compiler import USDCompileConfig, compile_usd_scene
from hlrir.usd.portals import DoorConfig, PortalConfig

# Diverse physical presets cycled across variant indices
_DEFAULT_VARIANT_PROFILES: tuple[dict[str, object], ...] = (
    # v0: doors open, portals closed, nominal calibrated materials
    {"door_policy": "open_interior_doors", "semi_open_prob": 0.0, "open_frac": 0.0, "force_closed": True, "jitter": 0.0},
    # v1: randomized door angles, moderate semi-open windows/dock shutters, light material variation
    {"door_policy": "randomize_open_angle", "semi_open_prob": 0.50, "open_frac": 0.45, "force_closed": False, "jitter": 0.12},
    # v2: doors as modeled (closed), wide-open windows/dock bays, moderate material variation
    {"door_policy": "keep_as_modeled", "semi_open_prob": 0.85, "open_frac": 0.70, "force_closed": False, "jitter": 0.15},
    # v3: randomized doors, all windows/dock bays semi-open (60%), heavier material variation
    {"door_policy": "randomize_open_angle", "semi_open_prob": 1.0, "open_frac": 0.60, "force_closed": False, "jitter": 0.18},
)


def expand_scene_variants(
    usd_path: str | Path,
    out_dir: str | Path,
    *,
    n_variants: int = 3,
    seed: int = 42,
    fs: int = 32000,
    material_jitter: float | None = None,
    qa_device: str = "cpu",
    skip_failed_qa: bool = True,
    resume: bool = True,
) -> list[Path]:
    """Compile one `.usd`/`.usdc`/`.usda` scene into `n_variants` distinct cached scenes."""
    src = Path(usd_path).resolve()
    root = Path(out_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    for v_idx in range(int(n_variants)):
        v_id = f"{src.stem}_v{v_idx:02d}"
        v_dir = root / v_id
        if resume and (v_dir / "scene.json").is_file() and (v_dir / "scene.npz").is_file():
            saved.append(v_dir)
            continue

        prof = _DEFAULT_VARIANT_PROFILES[v_idx % len(_DEFAULT_VARIANT_PROFILES)]
        v_seed = int((seed * 1009 + v_idx * 131 + 17) & 0x7FFFFFFF)
        jitter = float(prof["jitter"]) if material_jitter is None else (0.0 if v_idx == 0 else float(material_jitter))

        cfg = USDCompileConfig(
            fs=int(fs),
            seed=v_seed,
            material_jitter=jitter,
            door=DoorConfig(policy=str(prof["door_policy"]), seed=v_seed),
            portal=PortalConfig(
                semi_open_prob=float(prof["semi_open_prob"]),
                open_aperture_frac=float(prof["open_frac"]),
                force_all_closed=bool(prof["force_closed"]),
                seed=v_seed,
            ),
            qa_device=qa_device,
        )
        compiled = compile_usd_scene(src, config=cfg, scene_id=v_id)
        if skip_failed_qa and not compiled.qa.passed:
            continue
        compiled.save(v_dir)
        saved.append(v_dir)
    return saved


def expand_batch_variants(
    usd_paths: Sequence[str | Path],
    out_dir: str | Path,
    *,
    n_variants: int = 3,
    seed: int = 42,
    fs: int = 32000,
    material_jitter: float | None = None,
    qa_device: str = "cpu",
    skip_failed_qa: bool = True,
    resume: bool = True,
) -> list[Path]:
    """Expand a sequence of USD scenes into cached acoustic variants under `out_dir`."""
    all_dirs: list[Path] = []
    for idx, p in enumerate(usd_paths):
        sc_seed = int((seed * 7919 + idx * 53 + 11) & 0x7FFFFFFF)
        all_dirs.extend(
            expand_scene_variants(
                p,
                out_dir,
                n_variants=n_variants,
                seed=sc_seed,
                fs=fs,
                material_jitter=material_jitter,
                qa_device=qa_device,
                skip_failed_qa=skip_failed_qa,
                resume=resume,
            )
        )
    return all_dirs
