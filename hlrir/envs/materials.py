"""Acoustic surface materials, presets, and pyroomacoustics DB helpers.

Physics & accuracy safeguards:
  - H3: Pads 6-band and 7-band absorption/scattering profiles flat out to 16 kHz
    before `pra.Material.resample` and clips non-open surfaces to [0.01, 0.98]
    AFTER resampling, eliminating linear-extrapolation alpha=0.000 mirrors.
  - H6: Uses true anechoic alpha=1.0 for `anechoic_sky_open`, eliminating ghost
    sky reflections in both ISM and hybrid RT+ISM semi-outdoor simulations.
  - H1: Provides calibrated architectural surface presets for realistic
    occupied/equipped spaces so RT60s stay within real-world targets.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyroomacoustics as pra
from pyroomacoustics.acoustics import AntoniOctaveFilterBank
from pyroomacoustics.parameters import (
    materials_absorption_table,
    materials_scattering_table,
)

CENTER_FREQS: list[int] = [125, 250, 500, 1000, 2000, 4000, 8000]

# ---------------------------------------------------------------------------
# Handcrafted architectural acoustic surface presets
# Octave-band absorption coefficients on CENTER_FREQS [125..8000 Hz].
# ---------------------------------------------------------------------------
SURFACE_PRESETS: dict[str, list[float]] = {
    # Industrial & warehouse surfaces
    "poured_concrete": [0.01, 0.01, 0.02, 0.02, 0.03, 0.04, 0.05],
    "painted_cmu_block": [0.05, 0.06, 0.07, 0.09, 0.08, 0.08, 0.08],
    "corrugated_metal_roof": [0.12, 0.10, 0.08, 0.06, 0.05, 0.05, 0.05],
    "acoustic_decking_perforated": [0.18, 0.35, 0.55, 0.50, 0.40, 0.35, 0.30],
    "glass_clerestory": [0.18, 0.06, 0.04, 0.03, 0.02, 0.02, 0.02],
    # Office / commercial surfaces
    "acoustic_ceiling_tile": [0.45, 0.55, 0.70, 0.80, 0.85, 0.85, 0.80],
    "commercial_carpet": [0.05, 0.10, 0.25, 0.45, 0.60, 0.65, 0.65],
    "vinyl_tile": [0.02, 0.03, 0.03, 0.04, 0.05, 0.05, 0.05],
    "gypsum_drywall": [0.25, 0.12, 0.08, 0.06, 0.05, 0.05, 0.05],
    "glass_partition": [0.18, 0.06, 0.04, 0.03, 0.02, 0.02, 0.02],
    # Outdoor / semi-open surfaces (H6 fix: true anechoic 1.0 eliminates ghost sky echoes)
    "anechoic_sky_open": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    "asphalt_concrete": [0.02, 0.02, 0.03, 0.03, 0.04, 0.05, 0.06],
    "gravel_yard": [0.15, 0.25, 0.40, 0.55, 0.65, 0.70, 0.75],
    "brick_concrete_facade": [0.03, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08],
    "metal_warehouse_siding": [0.10, 0.08, 0.06, 0.05, 0.05, 0.05, 0.05],
    # Realistic architectural & obstacle presets
    "glazed_ceramic_tile": [0.02, 0.02, 0.02, 0.025, 0.03, 0.035, 0.04],
    "laminate_countertop": [0.04, 0.04, 0.05, 0.06, 0.07, 0.08, 0.08],
    "painted_steel_rack": [0.10, 0.14, 0.20, 0.25, 0.28, 0.30, 0.32],
    "retail_stocked_shelf": [0.14, 0.20, 0.28, 0.36, 0.42, 0.44, 0.46],
    "cubicle_fabric_panel": [0.14, 0.30, 0.55, 0.72, 0.80, 0.78, 0.72],
    "vehicle_body_metal": [0.05, 0.06, 0.07, 0.08, 0.10, 0.11, 0.12],
    "terrazzo_floor": [0.02, 0.02, 0.025, 0.03, 0.035, 0.04, 0.04],
    "glass_storefront": [0.18, 0.06, 0.04, 0.03, 0.03, 0.03, 0.03],
    "upholstered_furniture": [0.28, 0.42, 0.58, 0.68, 0.70, 0.68, 0.62],
    "wood_furniture": [0.14, 0.12, 0.10, 0.10, 0.11, 0.12, 0.13],
    "metal_canopy_awning": [0.10, 0.08, 0.07, 0.06, 0.06, 0.06, 0.06],
    "open_tunnel_portal": [0.95, 0.96, 0.97, 0.97, 0.98, 0.98, 0.98],
    "robot_chassis_metal": [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09],
    "robot_rubber_tire": [0.04, 0.05, 0.07, 0.09, 0.11, 0.13, 0.15],
    # H1 calibrated occupied/equipped equivalent-absorption room surfaces
    "industrial_concrete_floor": [0.06, 0.07, 0.09, 0.11, 0.13, 0.15, 0.17],
    "parking_concrete_slab": [0.05, 0.06, 0.07, 0.09, 0.11, 0.13, 0.14],
    "furnished_drywall": [0.24, 0.18, 0.16, 0.18, 0.20, 0.22, 0.22],
    "corridor_painted_block": [0.07, 0.09, 0.11, 0.13, 0.15, 0.16, 0.17],
    "civic_hall_pews_floor": [0.14, 0.18, 0.22, 0.26, 0.28, 0.30, 0.30],
    "gym_floor_equipped": [0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.18],
    "kitchen_painted_wall": [0.14, 0.12, 0.10, 0.11, 0.12, 0.13, 0.14],
    # Balanced commercial / transit ceiling presets (replaces inverted db:ceiling_metal_panel)
    "retail_acoustic_deck": [0.22, 0.30, 0.40, 0.46, 0.46, 0.44, 0.42],
    "transit_ceiling_baffle": [0.15, 0.22, 0.30, 0.32, 0.28, 0.25, 0.22],
    "open_doorway_coupling": [0.55, 0.65, 0.75, 0.80, 0.82, 0.82, 0.80],
    # Realistic composite room-object materials (calibrated 125..8000 Hz)
    "clothed_human": [0.16, 0.28, 0.46, 0.60, 0.68, 0.70, 0.68],
    "foliage_canopy": [0.08, 0.14, 0.24, 0.34, 0.45, 0.52, 0.56],
    "cardboard_boxes": [0.12, 0.18, 0.26, 0.34, 0.40, 0.42, 0.44],
    "appliance_enamel": [0.03, 0.04, 0.05, 0.05, 0.06, 0.07, 0.08],
}

# Bundled pyroomacoustics DB (preserving each entry's native center_freqs grid).
DB_ABSORPTION: dict[str, tuple[list[float], list[float]]] = {
    k: (list(v["coeffs"]), list(v.get("center_freqs", CENTER_FREQS)))
    for k, v in materials_absorption_table.items()
}
DB_SCATTERING: dict[str, tuple[list[float], list[float]]] = {
    k: (list(v["coeffs"]), list(v["center_freqs"]))
    for k, v in materials_scattering_table.items()
    if k != "no_scattering"
}
DB_SCATTER_KEYS: tuple[str, ...] = tuple("db:" + k for k in DB_SCATTERING)

DEFAULT_ROLE_POOLS: dict[str, dict[str, float]] = {
    "floor": {
        "poured_concrete": 0.15,
        "asphalt_concrete": 0.08,
        "gravel_yard": 0.04,
        "commercial_carpet": 0.10,
        "vinyl_tile": 0.08,
        "db:concrete_floor": 0.15,
        "db:unpainted_concrete": 0.06,
        "db:marble_floor": 0.05,
        "db:ceramic_tiles": 0.05,
        "db:linoleum_on_concrete": 0.05,
        "db:wood_16mm": 0.08,
        "db:audience_floor": 0.02,
        "db:stage_floor": 0.02,
        "db:carpet_tufted_9.5mm": 0.03,
        "db:carpet_soft_10mm": 0.02,
        "db:felt_5mm": 0.02,
    },
    "wall": {
        "gypsum_drywall": 0.12,
        "glass_partition": 0.05,
        "brick_concrete_facade": 0.05,
        "db:brickwork": 0.08,
        "db:rough_concrete": 0.08,
        "db:rough_lime_wash": 0.04,
        "db:smooth_brickwork_flush_pointing": 0.04,
        "db:smooth_brickwork_10mm_pointing": 0.04,
        "db:brick_wall_rough": 0.04,
        "db:limestone_wall": 0.05,
        "db:plasterboard": 0.08,
        "db:facing_brick": 0.05,
        "db:wooden_lining": 0.08,
        "db:glass_3mm": 0.02,
        "db:glass_window": 0.04,
        "db:double_glazing_30mm": 0.02,
        "db:ceramic_tiles": 0.03,
        "db:curtains_velvet": 0.02,
        "db:panel_fabric_covered_8pcf": 0.03,
        "db:rockwool_50mm_80kgm3": 0.02,
        "db:mineral_wool_50mm_40kgm3": 0.02,
        "db:perforated_veneered_chipboard": 0.02,
        "db:chairs_heavy_upholstered": 0.02,
    },
    "ceiling": {
        "acoustic_ceiling_tile": 0.18,
        "corrugated_metal_roof": 0.10,
        "acoustic_decking_perforated": 0.08,
        "db:ceiling_plasterboard": 0.12,
        "db:ceiling_fibre_absorber": 0.08,
        "db:ceiling_fissured_tile": 0.06,
        "retail_acoustic_deck": 0.08,
        "db:ceiling_perforated_gypsum_board": 0.05,
        "db:ceiling_melamine_foam": 0.03,
        "db:plasterboard": 0.06,
        "db:wooden_lining": 0.08,
        "db:rockwool_50mm_80kgm3": 0.03,
        "db:mineral_wool_50mm_70kgm3": 0.03,
        "db:hanging_absorber_panels_1": 0.02,
    },
}


def _pad_flat_to_16khz(
    coeffs: list[float] | np.ndarray, freqs: list[float] | np.ndarray
) -> tuple[list[float], list[float]]:
    """H3 fix: flat-extend band coefficients up to 16 kHz (and down to 125 Hz).

    Prevents `pra.Material.resample` linear extrapolation from driving 6-band
    DB materials (`125..4000 Hz`) down to alpha=0.000 or up to 1.000 at 8/16 kHz.
    """
    c = [float(x) for x in coeffs]
    f = [float(x) for x in freqs]
    if f[0] > 125.0:
        f = [125.0] + f
        c = [c[0]] + c
    for target_f in (8000.0, 16000.0):
        if f[-1] < target_f - 1.0:
            f.append(target_f)
            c.append(c[-1])
    return c, f


def make_octave_bands(fs: int) -> AntoniOctaveFilterBank:
    """Create the exact `AntoniOctaveFilterBank` used internally by `pra.Room`."""
    return AntoniOctaveFilterBank(
        fs=fs,
        n_fft=pra.constants.get("octave_bands_n_fft"),
        base_frequency=pra.constants.get("octave_bands_base_freq"),
    )


def safe_resample_material(
    mat: pra.Material,
    octave_bands: AntoniOctaveFilterBank,
    *,
    is_open: bool = False,
) -> pra.Material:
    """Resample `mat` to `octave_bands` and clip post-resample coeffs (H3 fix)."""
    mat.resample(octave_bands)
    if is_open:
        mat.energy_absorption["coeffs"] = np.ones_like(
            mat.energy_absorption["coeffs"], dtype=float
        )
        mat.scattering["coeffs"] = np.zeros_like(
            mat.scattering["coeffs"], dtype=float
        )
    else:
        mat.energy_absorption["coeffs"] = np.clip(
            np.asarray(mat.energy_absorption["coeffs"], dtype=float), 0.01, 0.98
        )
        mat.scattering["coeffs"] = np.clip(
            np.asarray(mat.scattering["coeffs"], dtype=float), 0.0, 1.0
        )
    return mat


def lookup_absorption(name: str) -> tuple[list[float], list[float]]:
    """Resolve a preset name or `'db:<keyword>'` to `(coeffs, center_freqs)`."""
    if name.startswith("db:"):
        key = name[3:]
        if key not in DB_ABSORPTION:
            raise KeyError(f"unknown DB absorption keyword: {key}")
        return DB_ABSORPTION[key]
    if name not in SURFACE_PRESETS:
        raise KeyError(f"unknown surface preset: {name}")
    return SURFACE_PRESETS[name], list(CENTER_FREQS)


def make_material(
    name: str,
    rng: np.random.Generator,
    scattering: tuple[float, float] | float | str | None = (0.15, 0.45),
    jitter: float = 0.20,
    scatter_jitter: float = 0.20,
) -> pra.Material:
    """Build a `pra.Material` from a preset name or `'db:<keyword>'`.

    Applies H3 flat-extension to 16 kHz and H6 true anechoic 1.0 for open sky.
    """
    if name == "anechoic_sky_open":
        c_pad, f_pad = _pad_flat_to_16khz(SURFACE_PRESETS[name], CENTER_FREQS)
        return pra.Material(
            energy_absorption={"coeffs": c_pad, "center_freqs": f_pad},
            scattering=0.0,
        )
    if name == "open_tunnel_portal":
        c_pad, f_pad = _pad_flat_to_16khz(SURFACE_PRESETS[name], CENTER_FREQS)
        return pra.Material(
            energy_absorption={"coeffs": c_pad, "center_freqs": f_pad},
            scattering=0.05,
        )

    base, freqs = lookup_absorption(name)
    base_arr = np.asarray(base, dtype=float)
    if jitter > 0.0:
        coeffs = np.clip(
            base_arr * rng.uniform(1.0 - jitter, 1.0 + jitter, size=base_arr.shape),
            0.01,
            0.95,
        )
    else:
        coeffs = np.clip(base_arr, 0.01, 0.98)
    c_pad, f_pad = _pad_flat_to_16khz(coeffs, freqs)

    if isinstance(scattering, str):
        if not scattering.startswith("db:"):
            raise ValueError(f"bad scattering spec: {scattering}")
        sc_base, sc_freqs = DB_SCATTERING[scattering[3:]]
        sc_arr = np.asarray(sc_base, dtype=float)
        if scatter_jitter > 0.0:
            sc_arr = np.clip(
                sc_arr
                * rng.uniform(
                    1.0 - scatter_jitter, 1.0 + scatter_jitter, size=sc_arr.shape
                ),
                0.0,
                1.0,
            )
        sc_pad, scf_pad = _pad_flat_to_16khz(sc_arr, sc_freqs)
        scat: Any = {"coeffs": sc_pad, "center_freqs": scf_pad}
    elif isinstance(scattering, tuple):
        scat = float(rng.uniform(*scattering))
    elif scattering is None:
        scat = 0.0
    else:
        scat = float(scattering)

    return pra.Material(
        energy_absorption={"coeffs": c_pad, "center_freqs": f_pad},
        scattering=scat,
    )


def material_mean_absorption(mat: pra.Material) -> float:
    """Broadband mean energy absorption in [0, 1] for visualization & tags."""
    coeffs = np.asarray(mat.absorption_coeffs, dtype=float)
    return float(np.mean(coeffs)) if coeffs.size else 0.0


def material_mean_scattering(mat: pra.Material) -> float:
    """Broadband mean scattering in [0, 1] for visualization & tags."""
    coeffs = np.asarray(mat.scattering_coeffs, dtype=float)
    return float(np.mean(coeffs)) if coeffs.size else 0.0


def pick(rng: np.random.Generator, pool: dict[str, float]) -> str:
    """Weighted choice from a `{surface_name: weight}` pool -> plain Python str."""
    names = list(pool.keys())
    w = np.array([pool[n] for n in names], dtype=float)
    w = w / w.sum()
    return str(rng.choice(names, p=w))


class RoleMaterials:
    """Per-room helper that samples materials and accurately logs every role."""

    def __init__(
        self,
        rng: np.random.Generator,
        defaults: dict[str, dict[str, float]] | None = None,
    ) -> None:
        self.rng = rng
        self.pools = {
            k: dict(v) for k, v in (defaults or DEFAULT_ROLE_POOLS).items()
        }
        self.used: dict[str, str] = {}

    def pick_name(self, role: str, pool: dict[str, float] | None = None) -> str:
        name = pick(self.rng, pool if pool is not None else self.pools[role])
        self.used[str(role)] = str(name)
        return str(name)

    def record(self, role: str, name: str) -> str:
        val = str(name)
        self.used[str(role)] = val
        return val

    def material(
        self,
        role: str,
        pool: dict[str, float] | None = None,
        **kw: Any,
    ) -> tuple[str, pra.Material]:
        """Pick, record, and construct a `(name, pra.Material)` pair."""
        name = self.pick_name(role, pool)
        return name, make_material(name, self.rng, **kw)
