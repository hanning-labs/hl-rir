"""4-tier visual/semantic USD material -> 8-band acoustic & portal transmission resolver.

Reuses calibrated octave-band presets and H3/H6 safeguards from `hlrir.envs.materials`,
adding physically grounded low-pass transmission profiles (`T_b`) for closed/semi-open
windows and doors and relief-aware scattering for high-poly 3D meshes.
"""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pyroomacoustics as pra

from hlrir.envs.materials import (
    CENTER_FREQS,
    DB_ABSORPTION,
    SURFACE_PRESETS,
    _pad_flat_to_16khz,
    make_material,
    make_octave_bands,
    safe_resample_material,
)
from hlrir.sim.geometry import (
    FLAG_ANECHOIC_PORTAL,
    FLAG_TRANSMISSIVE_PORTAL,
    MaterialTable,
)

# Energy transmission coefficients T_b on CENTER_FREQS [125..8000 Hz] (low-pass realistic TL)
PORTAL_TRANSMISSION_PRESETS: dict[str, list[float]] = {
    "closed_glass_window": [0.18, 0.12, 0.06, 0.03, 0.015, 0.008, 0.004],
    "closed_wood_door": [0.12, 0.07, 0.035, 0.015, 0.008, 0.004, 0.002],
    "closed_glass_door": [0.20, 0.14, 0.07, 0.035, 0.018, 0.010, 0.005],
    "closed_metal_shutter": [0.10, 0.06, 0.03, 0.015, 0.008, 0.004, 0.002],
}

# Ordered keyword -> hlrir.envs.materials preset (longest / most specific first)
_MATERIAL_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("carpet", "commercial_carpet"),
    ("rug", "commercial_carpet"),
    ("curtain", "db:curtains_velvet"),
    ("drape", "db:curtains_velvet"),
    ("velvet", "db:curtains_velvet"),
    ("fabric", "upholstered_furniture"),
    ("cloth", "upholstered_furniture"),
    ("linen", "upholstered_furniture"),
    ("leather", "upholstered_furniture"),
    ("upholster", "upholstered_furniture"),
    ("foam", "cubicle_fabric_panel"),
    ("acoustic_deck", "acoustic_decking_perforated"),
    ("decking", "acoustic_decking_perforated"),
    ("corrugated", "corrugated_metal_roof"),
    ("baffle", "transit_ceiling_baffle"),
    ("acoustic", "acoustic_ceiling_tile"),
    ("parquet", "db:wood_16mm"),
    ("hardwood", "db:wood_16mm"),
    ("oak", "wood_furniture"),
    ("walnut", "wood_furniture"),
    ("cherry", "wood_furniture"),
    ("pine", "wood_furniture"),
    ("timber", "wood_furniture"),
    ("laminate", "laminate_countertop"),
    ("wood", "wood_furniture"),
    ("plaster", "gypsum_drywall"),
    ("drywall", "gypsum_drywall"),
    ("gypsum", "gypsum_drywall"),
    ("stucco", "gypsum_drywall"),
    ("paint", "gypsum_drywall"),
    ("wallpaper", "furnished_drywall"),
    ("cmu", "painted_cmu_block"),
    ("brick", "brick_concrete_facade"),
    ("asphalt", "asphalt_concrete"),
    ("parking_concrete", "parking_concrete_slab"),
    ("industrial_concrete", "industrial_concrete_floor"),
    ("concrete", "poured_concrete"),
    ("cement", "poured_concrete"),
    ("granite", "terrazzo_floor"),
    ("marble", "db:marble_floor"),
    ("stone", "terrazzo_floor"),
    ("terrazzo", "terrazzo_floor"),
    ("ceramic", "glazed_ceramic_tile"),
    ("porcelain", "glazed_ceramic_tile"),
    ("tile", "glazed_ceramic_tile"),
    ("vinyl", "vinyl_tile"),
    ("linoleum", "vinyl_tile"),
    ("glass", "glass_partition"),
    ("mirror", "glass_partition"),
    ("enamel", "appliance_enamel"),
    ("metal_siding", "metal_warehouse_siding"),
    ("rollup", "metal_warehouse_siding"),
    ("server_rack", "painted_steel_rack"),
    ("pallet", "cardboard_boxes"),
    ("conveyor", "painted_steel_rack"),
    ("rack", "painted_steel_rack"),
    ("forklift", "vehicle_body_metal"),
    ("vehicle", "vehicle_body_metal"),
    ("cnc", "vehicle_body_metal"),
    ("compressor", "vehicle_body_metal"),
    ("chiller", "vehicle_body_metal"),
    ("steel", "painted_steel_rack"),
    ("aluminum", "vehicle_body_metal"),
    ("metal", "vehicle_body_metal"),
    ("chrome", "vehicle_body_metal"),
    ("brass", "vehicle_body_metal"),
    ("iron", "vehicle_body_metal"),
    ("plastic", "laminate_countertop"),
    ("rubber", "robot_rubber_tire"),
    ("cardboard", "cardboard_boxes"),
    ("foliage", "foliage_canopy"),
    ("plant", "foliage_canopy"),
    ("leaf", "foliage_canopy"),
)

_LABEL_TO_PRESET: dict[str, str] = {
    "sofa": "upholstered_furniture",
    "bed": "upholstered_furniture",
    "mattress": "upholstered_furniture",
    "pillow": "upholstered_furniture",
    "curtain": "db:curtains_velvet",
    "rug": "commercial_carpet",
    "carpet": "commercial_carpet",
    "chair": "upholstered_furniture",
    "table": "wood_furniture",
    "desk": "wood_furniture",
    "cabinet": "wood_furniture",
    "shelf": "wood_furniture",
    "bookshelf": "wood_furniture",
    "counter": "laminate_countertop",
    "door": "wood_furniture",
    "window": "glass_partition",
    "mirror": "glass_partition",
    "fridge": "appliance_enamel",
    "dishwasher": "appliance_enamel",
    "washer": "appliance_enamel",
    "oven": "appliance_enamel",
    "stove": "appliance_enamel",
    "microwave": "appliance_enamel",
    "range_hood": "appliance_enamel",
    "tv": "glass_partition",
    "sink": "glazed_ceramic_tile",
    "faucet": "vehicle_body_metal",
    "toilet": "glazed_ceramic_tile",
    "bathtub": "glazed_ceramic_tile",
    "plant": "foliage_canopy",
    "wall": "gypsum_drywall",
    "floor": "db:wood_16mm",
    "ceiling": "gypsum_drywall",
    "rollup_door": "metal_warehouse_siding",
    "cnc_machine": "vehicle_body_metal",
    "conveyor": "painted_steel_rack",
    "forklift": "vehicle_body_metal",
    "compressor": "vehicle_body_metal",
    "hvac_industrial": "vehicle_body_metal",
    "server_rack": "painted_steel_rack",
    "machinery": "vehicle_body_metal",
    "rack": "painted_steel_rack",
    "pallet": "cardboard_boxes",
    "vehicle": "vehicle_body_metal",
    "cart": "painted_steel_rack",
    "baffle": "transit_ceiling_baffle",
    "pa_speaker": "laminate_countertop",
    "alarm": "laminate_countertop",
}

_ROLE_FALLBACK: dict[str, str] = {
    "floor": "db:wood_16mm",
    "ceiling": "gypsum_drywall",
    "wall": "gypsum_drywall",
    "shell": "gypsum_drywall",
    "portal_window": "glass_partition",
    "portal_door": "wood_furniture",
    "appliance": "appliance_enamel",
    "fixture": "glazed_ceramic_tile",
    "furniture": "wood_furniture",
    "clutter": "wood_furniture",
}

# Opaque shader/material names carrying zero semantic info (hashes, generic Blender slots)
_OPAQUE_MAT_RE = re.compile(
    r"^(mi_[0-9a-f]{8,}|mat(erial)?[_-]?\d*|worldgridmaterial|default.*|preview.*|pbr[_-]?\d*)$",
    re.IGNORECASE,
)


def _is_valid_preset(name: str) -> bool:
    if name in SURFACE_PRESETS:
        return True
    return name.startswith("db:") and name[3:] in DB_ABSORPTION


def _match_keywords(text: str) -> str | None:
    tl = text.lower()
    for kw, preset in _MATERIAL_KEYWORDS:
        if kw in tl:
            return preset
    return None


def resolve_material_preset(
    *,
    explicit_preset: str | None = None,
    material_hints: Iterable[str] = (),
    semantic_data: str | None = None,
    label: str = "clutter",
    role: str = "furniture",
) -> str:
    """Resolve visual/semantic USD cues to a calibrated `hlrir.envs.materials` preset."""
    # Tier 1: explicit acoustic preset attribute
    if explicit_preset and _is_valid_preset(explicit_preset):
        return explicit_preset

    # Tier 2: bound UsdShade material names + referenced texture/MDL filenames
    for hint in material_hints:
        tok = str(hint or "").strip()
        if not tok or _OPAQUE_MAT_RE.match(tok):
            continue
        hit = _match_keywords(tok)
        if hit is not None:
            return hit

    # Tier 3: SemanticsAPI & geometry-guarded canonical label
    if label in _LABEL_TO_PRESET:
        return _LABEL_TO_PRESET[label]
    if semantic_data:
        hit = _match_keywords(semantic_data)
        if hit is not None:
            return hit

    # Tier 4: structural role fallback
    return _ROLE_FALLBACK.get(role, "wood_furniture")


def _default_scattering(role: str, preset: str) -> float:
    """Relief-aware scattering: calibrated for flat walls, modest on detailed 3D geometry."""
    if role == "portal_window" or "glass" in preset:
        return 0.05
    if role in ("wall", "floor", "ceiling", "shell"):
        if any(k in preset for k in ("carpet", "brick", "curtain", "acoustic")):
            return 0.25
        return 0.15
    # Detailed 3D furniture/appliances already scatter rays geometrically
    return 0.12


class AcousticMaterialBuilder:
    """Deduplicating builder for multi-band `MaterialTable` with optional portal transmission."""

    def __init__(self, *, fs: int = 32000, seed: int = 42, jitter: float = 0.0) -> None:
        self.fs = int(fs)
        self.rng = np.random.default_rng(int(seed))
        self.jitter = float(jitter)
        self.octave_bands = make_octave_bands(self.fs)
        self.n_bands = int(len(self.octave_bands.centers))

        self._abs: list[np.ndarray] = []
        self._scat: list[np.ndarray] = []
        self._trans: list[np.ndarray] = []
        self._flags: list[int] = []
        self._names: list[str] = []
        self._cache: dict[tuple[str, int, str], int] = {}

    def _resample_transmission(self, trans_preset: str) -> np.ndarray:
        if not trans_preset:
            return np.zeros((self.n_bands,), dtype=np.float32)
        coeffs = PORTAL_TRANSMISSION_PRESETS[trans_preset]
        c_pad, f_pad = _pad_flat_to_16khz(coeffs, CENTER_FREQS)
        tmp = pra.Material(energy_absorption={"coeffs": c_pad, "center_freqs": f_pad}, scattering=0.0)
        tmp.resample(self.octave_bands)
        return np.clip(np.asarray(tmp.absorption_coeffs, dtype=np.float32), 0.0, 0.95)

    def intern(
        self,
        preset: str,
        *,
        role: str = "shell",
        flag: int = 0,
        trans_preset: str = "",
    ) -> int:
        """Intern `(preset, flag, trans_preset)` into a deduplicated material row index."""
        key = (preset, int(flag), trans_preset)
        if key in self._cache:
            return self._cache[key]

        if flag & FLAG_ANECHOIC_PORTAL:
            abs_c = np.ones((self.n_bands,), dtype=np.float32)
            scat_c = np.zeros((self.n_bands,), dtype=np.float32)
            trans_c = np.zeros((self.n_bands,), dtype=np.float32)
            name = "anechoic_portal"
        else:
            scat_val = _default_scattering(role, preset)
            mat = make_material(preset, self.rng, scattering=scat_val, jitter=self.jitter)
            safe_resample_material(mat, self.octave_bands, is_open=False)
            abs_c = np.asarray(mat.absorption_coeffs, dtype=np.float32)
            scat_c = np.asarray(mat.scattering_coeffs, dtype=np.float32)
            if trans_preset and (flag & FLAG_TRANSMISSIVE_PORTAL):
                trans_c = np.minimum(
                    self._resample_transmission(trans_preset),
                    np.maximum(0.0, 1.0 - abs_c),
                ).astype(np.float32)
            else:
                trans_c = np.zeros((self.n_bands,), dtype=np.float32)
            name = f"{preset}:{trans_preset}" if trans_preset else preset

        mid = len(self._abs)
        self._abs.append(abs_c)
        self._scat.append(scat_c)
        self._trans.append(trans_c)
        self._flags.append(int(flag))
        self._names.append(name)
        self._cache[key] = mid
        return mid

    def build(self) -> MaterialTable:
        if not self._abs:
            return MaterialTable(
                absorption=np.zeros((0, self.n_bands), dtype=np.float32),
                scattering=np.zeros((0, self.n_bands), dtype=np.float32),
                flags=np.zeros((0,), dtype=np.uint32),
                names=[],
            )
        trans_arr = np.ascontiguousarray(np.vstack(self._trans), dtype=np.float32)
        return MaterialTable(
            absorption=np.ascontiguousarray(np.vstack(self._abs), dtype=np.float32),
            scattering=np.ascontiguousarray(np.vstack(self._scat), dtype=np.float32),
            flags=np.asarray(self._flags, dtype=np.uint32),
            names=list(self._names),
            transmission=trans_arr if np.any(trans_arr > 0.0) else None,
        )
