"""Procedural multi-part 3D room object library and collision-free placement API.

Provides 20 acoustically calibrated, watertight multi-part object templates
built strictly from inward-normal `OrientedBox` and 8-sided `OrientedPrism`
sub-parts with >= 4 mm inter-part clearances (eliminating coplanar face
artifacts and guaranteeing exact `libroom` air-volume conservation).

Objects can be placed inside environment builders via `append_object_to_room(...)`
or added dynamically to any live `EnvironmentScene` via `add_object(...)` /
`populate_objects(...)` (or `scene.add_object(...)` / `scene.populate_objects(...)`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pyroomacoustics as pra

from hlrir.envs.geometry import (
    OrientedBox,
    OrientedPrism,
    append_obstacle_to_room,
    append_prism_to_room,
    rect_inside_polygon_2d,
    sample_free_box_pose,
)
from hlrir.envs.materials import make_material
from hlrir.envs.schema import EnvironmentScene, ObjectSpec, ObstacleSpec, WallTag

# Minimum inter-part and floor clearance in meters (prevents coplanar faces in libroom)
PART_GAP_M: float = 0.004
FLOOR_GAP_M: float = 0.003


@dataclass(frozen=True)
class PartTemplate:
    """Single solid primitive (box or 8-sided prism) in local object coordinates.

    Local frame:
      - Origin `(0, 0, 0)` is the horizontal center of the object resting on `z = z_base`.
      - `center_local` is `(lx, ly, lz)` in meters.
      - For `shape="box"`, `size` is `(L, W, H)` along local `(X, Y, Z)`.
      - For `shape="prism"`, `size` is `(2*radius, 2*radius, H)` (with `n_sides=8`).
    """

    suffix: str
    shape: str  # "box" | "prism"
    center_local: tuple[float, float, float]
    size: tuple[float, float, float]
    material_name: str
    scattering: tuple[float, float] = (0.20, 0.42)
    kind_override: str | None = None
    yaw_offset_rad: float = 0.0
    n_sides: int = 8


@dataclass(frozen=True)
class ObjectTemplate:
    """Reusable multi-part 3D room object archetype."""

    object_type: str
    kind: str  # furniture, occupant, plant, appliance, rack, vehicle, equipment
    description: str
    footprint_lwh: tuple[float, float, float]  # nominal bounding (L, W, H)
    parts: tuple[PartTemplate, ...]


def _box(
    suffix: str,
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    sx: float,
    sy: float,
    material: str,
    scattering: tuple[float, float] = (0.20, 0.42),
    kind_override: str | None = None,
    yaw_offset_rad: float = 0.0,
) -> PartTemplate:
    return PartTemplate(
        suffix=suffix,
        shape="box",
        center_local=(float(cx), float(cy), 0.5 * (float(z0) + float(z1))),
        size=(float(sx), float(sy), float(z1) - float(z0)),
        material_name=material,
        scattering=scattering,
        kind_override=kind_override,
        yaw_offset_rad=float(yaw_offset_rad),
    )


def _prism(
    suffix: str,
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    radius: float,
    material: str,
    scattering: tuple[float, float] = (0.22, 0.45),
    kind_override: str | None = None,
    yaw_offset_rad: float = 0.0,
    n_sides: int = 8,
) -> PartTemplate:
    d = 2.0 * float(radius)
    return PartTemplate(
        suffix=suffix,
        shape="prism",
        center_local=(float(cx), float(cy), 0.5 * (float(z0) + float(z1))),
        size=(d, d, float(z1) - float(z0)),
        material_name=material,
        scattering=scattering,
        kind_override=kind_override,
        yaw_offset_rad=float(yaw_offset_rad),
        n_sides=int(n_sides),
    )


# ---------------------------------------------------------------------------
# Catalog of 20 multi-part realistic room objects
# ---------------------------------------------------------------------------

OBJECT_TEMPLATES: dict[str, ObjectTemplate] = {
    "sofa": ObjectTemplate(
        object_type="sofa",
        kind="furniture",
        description="Upholstered 3-seat sofa with arms, backrest, seat cushion, and recessed plinth.",
        footprint_lwh=(2.10, 0.88, 0.84),
        parts=(
            _box("plinth", 0.0, 0.0, 0.003, 0.116, 1.86, 0.70, "wood_furniture", (0.18, 0.35)),
            _box("backrest", 0.0, -0.34, 0.12, 0.84, 2.10, 0.20, "upholstered_furniture", (0.30, 0.55)),
            _box("arm_l", -0.96, 0.102, 0.12, 0.64, 0.18, 0.676, "upholstered_furniture", (0.30, 0.55)),
            _box("arm_r", 0.96, 0.102, 0.12, 0.64, 0.18, 0.676, "upholstered_furniture", (0.30, 0.55)),
            _box("seat", 0.0, 0.102, 0.12, 0.44, 1.732, 0.676, "upholstered_furniture", (0.30, 0.55)),
        ),
    ),
    "armchair": ObjectTemplate(
        object_type="armchair",
        kind="furniture",
        description="Upholstered lounge armchair with open floor clearance.",
        footprint_lwh=(0.86, 0.84, 0.86),
        parts=(
            _box("backrest", 0.0, -0.32, 0.14, 0.86, 0.86, 0.20, "upholstered_furniture", (0.30, 0.55)),
            _box("arm_l", -0.35, 0.102, 0.14, 0.64, 0.16, 0.636, "upholstered_furniture", (0.30, 0.55)),
            _box("arm_r", 0.35, 0.102, 0.14, 0.64, 0.16, 0.636, "upholstered_furniture", (0.30, 0.55)),
            _box("seat", 0.0, 0.102, 0.14, 0.44, 0.532, 0.636, "upholstered_furniture", (0.30, 0.55)),
        ),
    ),
    "chair": ObjectTemplate(
        object_type="chair",
        kind="furniture",
        description="Dining or office chair with pedestal base, seat pan, and backrest.",
        footprint_lwh=(0.48, 0.48, 0.84),
        parts=(
            _box("base", 0.0, 0.0, 0.003, 0.416, 0.28, 0.28, "painted_steel_rack", (0.18, 0.35)),
            _box("seat", 0.0, 0.02, 0.42, 0.47, 0.48, 0.44, "upholstered_furniture", (0.28, 0.50)),
            _box("backrest", 0.0, -0.20, 0.474, 0.84, 0.46, 0.06, "upholstered_furniture", (0.28, 0.50)),
        ),
    ),
    "dining_table": ObjectTemplate(
        object_type="dining_table",
        kind="furniture",
        description="Open-bottom wood dining or conference table on dual trestle legs.",
        footprint_lwh=(1.40, 0.82, 0.75),
        parts=(
            _box("leg_l", -0.54, 0.0, 0.003, 0.696, 0.08, 0.62, "wood_furniture", (0.18, 0.35)),
            _box("leg_r", 0.54, 0.0, 0.003, 0.696, 0.08, 0.62, "wood_furniture", (0.18, 0.35)),
            _box("top", 0.0, 0.0, 0.70, 0.75, 1.40, 0.82, "wood_furniture", (0.18, 0.38)),
        ),
    ),
    "coffee_table": ObjectTemplate(
        object_type="coffee_table",
        kind="furniture",
        description="Low open-bottom living room coffee table on dual end legs.",
        footprint_lwh=(1.10, 0.60, 0.44),
        parts=(
            _box("leg_l", -0.42, 0.0, 0.003, 0.386, 0.07, 0.46, "wood_furniture", (0.18, 0.35)),
            _box("leg_r", 0.42, 0.0, 0.003, 0.386, 0.07, 0.46, "wood_furniture", (0.18, 0.35)),
            _box("top", 0.0, 0.0, 0.39, 0.44, 1.10, 0.60, "wood_furniture", (0.18, 0.38)),
        ),
    ),
    "dining_set": ObjectTemplate(
        object_type="dining_set",
        kind="furniture",
        description="Rectangular wood dining table paired with two opposing upholstered chairs.",
        footprint_lwh=(1.40, 1.64, 0.84),
        parts=(
            _box("leg_l", -0.52, 0.0, 0.003, 0.696, 0.08, 0.58, "wood_furniture", (0.18, 0.35)),
            _box("leg_r", 0.52, 0.0, 0.003, 0.696, 0.08, 0.58, "wood_furniture", (0.18, 0.35)),
            _box("top", 0.0, 0.0, 0.70, 0.75, 1.36, 0.80, "wood_furniture", (0.20, 0.40)),
            _box("chair_s_seat", 0.0, -0.58, 0.42, 0.47, 0.48, 0.44, "upholstered_furniture", (0.28, 0.50)),
            _box("chair_s_back", 0.0, -0.77, 0.474, 0.84, 0.46, 0.06, "upholstered_furniture", (0.28, 0.50)),
            _box("chair_n_seat", 0.0, 0.58, 0.42, 0.47, 0.48, 0.44, "upholstered_furniture", (0.28, 0.50)),
            _box("chair_n_back", 0.0, 0.77, 0.474, 0.84, 0.46, 0.06, "upholstered_furniture", (0.28, 0.50)),
        ),
    ),
    "cafe_bistro_set": ObjectTemplate(
        object_type="cafe_bistro_set",
        kind="furniture",
        description="Round cafe pedestal bistro table with two opposing dining chairs.",
        footprint_lwh=(1.56, 0.88, 0.84),
        parts=(
            _box("pedestal", 0.0, 0.0, 0.003, 0.706, 0.14, 0.14, "painted_steel_rack", (0.18, 0.35)),
            _prism("top", 0.0, 0.0, 0.71, 0.76, 0.42, "wood_furniture", (0.20, 0.40)),
            _box("chair_w_seat", -0.56, 0.0, 0.42, 0.47, 0.42, 0.46, "upholstered_furniture", (0.28, 0.50)),
            _box("chair_w_back", -0.74, 0.0, 0.474, 0.84, 0.06, 0.44, "upholstered_furniture", (0.28, 0.50)),
            _box("chair_e_seat", 0.56, 0.0, 0.42, 0.47, 0.42, 0.46, "upholstered_furniture", (0.28, 0.50)),
            _box("chair_e_back", 0.74, 0.0, 0.474, 0.84, 0.06, 0.44, "upholstered_furniture", (0.28, 0.50)),
        ),
    ),
    "bed": ObjectTemplate(
        object_type="bed",
        kind="furniture",
        description="Queen bed with tall headboard, open-underneath mattress, and two pillows.",
        footprint_lwh=(2.06, 1.60, 1.05),
        parts=(
            _box("headboard", -0.98, 0.0, 0.003, 1.05, 0.10, 1.60, "wood_furniture", (0.18, 0.38)),
            _box("mattress", 0.052, 0.0, 0.18, 0.56, 1.956, 1.56, "upholstered_furniture", (0.30, 0.55)),
            _box("pillow_l", -0.66, -0.38, 0.564, 0.70, 0.44, 0.66, "upholstered_furniture", (0.35, 0.58)),
            _box("pillow_r", -0.66, 0.38, 0.564, 0.70, 0.44, 0.66, "upholstered_furniture", (0.35, 0.58)),
        ),
    ),
    "desk_workstation": ObjectTemplate(
        object_type="desk_workstation",
        kind="furniture",
        description="Office desk with side drawer pedestal, flat-panel monitor, and task chair.",
        footprint_lwh=(1.45, 1.24, 1.18),
        parts=(
            _box("pedestal", 0.48, -0.26, 0.003, 0.696, 0.42, 0.64, "wood_furniture", (0.18, 0.35)),
            _box("desktop", 0.0, -0.26, 0.70, 0.75, 1.45, 0.72, "wood_furniture", (0.18, 0.38)),
            _box("monitor", -0.05, -0.46, 0.754, 1.18, 0.62, 0.07, "laminate_countertop", (0.10, 0.22), kind_override="equipment"),
            _box("chair_seat", -0.12, 0.32, 0.43, 0.48, 0.48, 0.46, "upholstered_furniture", (0.28, 0.50)),
            _box("chair_back", -0.12, 0.55, 0.484, 0.94, 0.46, 0.07, "upholstered_furniture", (0.28, 0.50)),
        ),
    ),
    "bookshelf": ObjectTemplate(
        object_type="bookshelf",
        kind="rack",
        description="Multi-tier timber bookcase stocked with absorptive book blocks.",
        footprint_lwh=(1.20, 0.38, 1.86),
        parts=(
            _box("back", 0.0, -0.16, 0.003, 1.86, 1.20, 0.06, "wood_furniture", (0.20, 0.38)),
            _box("tier_low", 0.0, 0.03, 0.06, 0.88, 1.12, 0.30, "retail_stocked_shelf", (0.30, 0.55)),
            _box("tier_high", 0.0, 0.03, 0.96, 1.76, 1.12, 0.30, "retail_stocked_shelf", (0.30, 0.55)),
            _box("cap", 0.0, 0.032, 1.78, 1.86, 1.20, 0.316, "wood_furniture", (0.18, 0.35)),
        ),
    ),
    "pallet_rack": ObjectTemplate(
        object_type="pallet_rack",
        kind="rack",
        description="Two-tier industrial steel pallet rack loaded with corrugated cartons.",
        footprint_lwh=(2.40, 1.05, 2.60),
        parts=(
            _box("frame_l", -1.15, 0.0, 0.003, 2.60, 0.10, 1.05, "painted_steel_rack", (0.22, 0.42)),
            _box("frame_r", 1.15, 0.0, 0.003, 2.60, 0.10, 1.05, "painted_steel_rack", (0.22, 0.42)),
            _box("cargo_low", 0.0, 0.0, 0.12, 1.18, 2.12, 0.96, "cardboard_boxes", (0.30, 0.55)),
            _box("cargo_high", 0.0, 0.0, 1.38, 2.40, 2.12, 0.96, "cardboard_boxes", (0.30, 0.55)),
        ),
    ),
    "pallet_stack": ObjectTemplate(
        object_type="pallet_stack",
        kind="rack",
        description="Wood shipping pallet topped with stacked cardboard boxes.",
        footprint_lwh=(1.22, 1.02, 1.16),
        parts=(
            _box("pallet", 0.0, 0.0, 0.003, 0.14, 1.22, 1.02, "wood_furniture", (0.22, 0.42)),
            _box("cartons", 0.0, 0.0, 0.144, 1.16, 1.14, 0.94, "cardboard_boxes", (0.30, 0.55)),
        ),
    ),
    "human_standing": ObjectTemplate(
        object_type="human_standing",
        kind="occupant",
        description="Standing clothed adult occupant (legs, torso/shoulders, and head prism).",
        footprint_lwh=(0.34, 0.48, 1.72),
        parts=(
            _box("legs", 0.0, 0.0, 0.003, 0.86, 0.24, 0.34, "clothed_human", (0.32, 0.58)),
            _box("torso", 0.0, 0.0, 0.864, 1.46, 0.28, 0.48, "clothed_human", (0.35, 0.60)),
            _prism("head", 0.01, 0.0, 1.464, 1.72, 0.105, "clothed_human", (0.28, 0.50)),
        ),
    ),
    "human_seated": ObjectTemplate(
        object_type="human_seated",
        kind="occupant",
        description="Seated clothed adult occupant (lap/legs, upright torso, and head prism).",
        footprint_lwh=(0.58, 0.46, 1.28),
        parts=(
            _box("legs", 0.12, 0.0, 0.003, 0.52, 0.46, 0.36, "clothed_human", (0.32, 0.58)),
            _box("torso", -0.10, 0.0, 0.524, 1.04, 0.26, 0.46, "clothed_human", (0.35, 0.60)),
            _prism("head", -0.08, 0.0, 1.044, 1.28, 0.105, "clothed_human", (0.28, 0.50)),
        ),
    ),
    "potted_plant": ObjectTemplate(
        object_type="potted_plant",
        kind="plant",
        description="Indoor architectural planter pot with porous leafy foliage crown.",
        footprint_lwh=(0.58, 0.58, 1.35),
        parts=(
            _prism("pot", 0.0, 0.0, 0.003, 0.44, 0.18, "painted_cmu_block", (0.20, 0.40)),
            _prism("foliage", 0.0, 0.0, 0.444, 1.35, 0.29, "foliage_canopy", (0.45, 0.72)),
        ),
    ),
    "courtyard_tree": ObjectTemplate(
        object_type="courtyard_tree",
        kind="plant",
        description="Outdoor shade tree with timber trunk and wide elevated foliage canopy.",
        footprint_lwh=(2.20, 2.20, 4.60),
        parts=(
            _prism("trunk", 0.0, 0.0, 0.003, 2.10, 0.22, "wood_furniture", (0.25, 0.48), kind_override="pillar"),
            _prism("canopy", 0.0, 0.0, 2.104, 4.60, 1.10, "foliage_canopy", (0.50, 0.78), kind_override="plant"),
        ),
    ),
    "parked_car": ObjectTemplate(
        object_type="parked_car",
        kind="vehicle",
        description="Two-tier passenger vehicle with ground-clearance chassis and glazed cabin.",
        footprint_lwh=(4.40, 1.84, 1.48),
        parts=(
            _box("chassis", 0.0, 0.0, 0.20, 0.92, 4.40, 1.84, "vehicle_body_metal", (0.14, 0.30)),
            _box("cabin", -0.22, 0.0, 0.924, 1.48, 2.25, 1.54, "glass_storefront", (0.10, 0.22)),
        ),
    ),
    "kitchen_appliance": ObjectTemplate(
        object_type="kitchen_appliance",
        kind="appliance",
        description="Upright enameled refrigerator or steel utility cabinet.",
        footprint_lwh=(0.78, 0.76, 1.80),
        parts=(
            _box("lower", 0.0, 0.0, 0.003, 1.24, 0.78, 0.76, "appliance_enamel", (0.10, 0.22)),
            _box("upper", 0.0, 0.0, 1.244, 1.80, 0.78, 0.76, "appliance_enamel", (0.10, 0.22)),
        ),
    ),
    "hospital_bed": ObjectTemplate(
        object_type="hospital_bed",
        kind="furniture",
        description="Clinical wheeled hospital bed with mattress, headboard, and footboard.",
        footprint_lwh=(2.10, 0.96, 1.12),
        parts=(
            _box("base", 0.0, 0.0, 0.003, 0.276, 1.42, 0.68, "painted_steel_rack", (0.18, 0.35)),
            _box("headboard", -1.01, 0.0, 0.28, 1.12, 0.08, 0.96, "laminate_countertop", (0.14, 0.28)),
            _box("footboard", 1.01, 0.0, 0.28, 0.92, 0.08, 0.96, "laminate_countertop", (0.14, 0.28)),
            _box("mattress", 0.0, 0.0, 0.28, 0.64, 1.932, 0.92, "upholstered_furniture", (0.30, 0.55)),
        ),
    ),
    "park_bench": ObjectTemplate(
        object_type="park_bench",
        kind="furniture",
        description="Outdoor slatted timber park bench with steel end legs and backrest.",
        footprint_lwh=(1.85, 0.62, 0.84),
        parts=(
            _box("leg_l", -0.76, 0.0, 0.003, 0.416, 0.08, 0.52, "painted_steel_rack", (0.20, 0.38)),
            _box("leg_r", 0.76, 0.0, 0.003, 0.416, 0.08, 0.52, "painted_steel_rack", (0.20, 0.38)),
            _box("seat", 0.0, 0.05, 0.42, 0.48, 1.85, 0.48, "wood_furniture", (0.22, 0.42)),
            _box("backrest", 0.0, -0.25, 0.484, 0.84, 1.85, 0.08, "wood_furniture", (0.22, 0.42)),
        ),
    ),
}

ALL_OBJECT_TYPES: tuple[str, ...] = tuple(OBJECT_TEMPLATES.keys())

# Room-appropriate clutter pools used by `populate_objects(scene)` when no explicit list is given
ROOM_DEFAULT_OBJECTS: dict[str, tuple[str, ...]] = {
    "l_shaped_apartment": ("armchair", "bookshelf", "potted_plant", "human_standing", "chair"),
    "domestic_kitchen": ("kitchen_appliance", "chair", "dining_set", "human_standing", "potted_plant"),
    "hospital_corridor": ("human_standing", "chair", "potted_plant"),
    "warehouse_aisles": ("pallet_stack", "human_standing", "pallet_rack"),
    "open_plan_office": ("desk_workstation", "chair", "bookshelf", "potted_plant", "human_standing", "human_seated"),
    "retail_supermarket": ("pallet_stack", "human_standing", "potted_plant"),
    "parking_deck_pillars": ("parked_car", "human_standing"),
    "transit_concourse": ("park_bench", "human_standing", "potted_plant"),
    "stairwell_atrium": ("potted_plant", "human_standing"),
    "urban_street_canyon": ("parked_car", "park_bench", "human_standing", "courtyard_tree"),
    "suburban_campus_courtyard": ("park_bench", "courtyard_tree", "human_standing", "potted_plant"),
    "loading_bay_threshold": ("pallet_stack", "pallet_rack", "parked_car", "human_standing"),
    "bedroom_ensuite_coupled": ("chair", "bookshelf", "potted_plant", "human_standing"),
    "cafe_restaurant_dining": ("cafe_bistro_set", "dining_set", "potted_plant", "human_standing", "human_seated"),
    "cnc_manufacturing_floor": ("pallet_stack", "pallet_rack", "human_standing", "kitchen_appliance"),
    "vehicle_cabin_interior": ("human_seated",),
    "vaulted_gym_hangar": ("park_bench", "pallet_stack", "human_standing", "potted_plant"),
}


def list_objects(kind: str | None = None) -> list[str]:
    """Return available composite object type names, optionally filtered by `kind`."""
    if kind is None:
        return list(ALL_OBJECT_TYPES)
    k = kind.lower()
    return [t for t, tmpl in OBJECT_TEMPLATES.items() if tmpl.kind == k]


def get_object_template(object_type: str) -> ObjectTemplate:
    """Look up an `ObjectTemplate` by name."""
    if object_type not in OBJECT_TEMPLATES:
        valid = ", ".join(ALL_OBJECT_TYPES)
        raise KeyError(f"Unknown object_type {object_type!r}. Available: {valid}")
    return OBJECT_TEMPLATES[object_type]


def _local_to_world_xy(
    center_xy: tuple[float, float], yaw_rad: float, lx: float, ly: float
) -> tuple[float, float]:
    c = float(np.cos(yaw_rad))
    s = float(np.sin(yaw_rad))
    return (
        float(center_xy[0]) + lx * c - ly * s,
        float(center_xy[1]) + lx * s + ly * c,
    )


def build_object_primitives(
    object_type: str,
    *,
    name: str,
    center_xy: tuple[float, float],
    yaw_rad: float = 0.0,
    z_base: float = 0.0,
    scale: float = 1.0,
) -> tuple[ObjectTemplate, list[tuple[OrientedBox | OrientedPrism, PartTemplate]], OrientedBox]:
    """Instantiate world-space solid primitives and bounding box for a composite object."""
    tmpl = get_object_template(object_type)
    sc = max(0.5, float(scale))
    cxy = (float(center_xy[0]), float(center_xy[1]))
    yaw = float(yaw_rad)
    zb = float(z_base)

    primitives: list[tuple[OrientedBox | OrientedPrism, PartTemplate]] = []
    for part in tmpl.parts:
        lx = part.center_local[0] * sc
        ly = part.center_local[1] * sc
        lz = part.center_local[2] * sc
        wx, wy = _local_to_world_xy(cxy, yaw, lx, ly)
        wz = zb + lz
        sx = part.size[0] * sc
        sy = part.size[1] * sc
        sz = part.size[2] * sc
        p_kind = part.kind_override or tmpl.kind
        p_name = f"{name}__{part.suffix}"
        p_yaw = yaw + part.yaw_offset_rad

        if part.shape == "prism":
            prim: OrientedBox | OrientedPrism = OrientedPrism(
                name=p_name,
                kind=p_kind,
                center=(wx, wy, wz),
                radius=0.5 * sx,
                height=sz,
                n_sides=part.n_sides,
                yaw_rad=p_yaw,
                material_name=part.material_name,
            )
        else:
            prim = OrientedBox(
                name=p_name,
                kind=p_kind,
                center=(wx, wy, wz),
                size=(sx, sy, sz),
                yaw_rad=p_yaw,
                material_name=part.material_name,
            )
        primitives.append((prim, part))

    L, W, H = (d * sc for d in tmpl.footprint_lwh)
    bbox = OrientedBox(
        name=name,
        kind=tmpl.kind,
        center=(cxy[0], cxy[1], zb + 0.5 * H),
        size=(L, W, H),
        yaw_rad=yaw,
        material_name=tmpl.parts[0].material_name,
    )
    return tmpl, primitives, bbox


def _check_object_fits(
    bbox: OrientedBox,
    footprint_xy: np.ndarray,
    height: float,
    obstacles: Sequence[ObstacleSpec | OrientedBox],
    *,
    wall_margin: float = 0.08,
    obstacle_margin: float = 0.08,
    point_obstacles: Sequence[np.ndarray] | None = None,
    point_margin: float = 0.22,
) -> bool:
    """Return True if `bbox` fits strictly inside the room and clear of obstacles & points."""
    if bbox.z_min < 0.0 or bbox.z_max > height - 0.04:
        return False
    if not rect_inside_polygon_2d(bbox.footprint_xy, footprint_xy, margin=wall_margin):
        return False
    for obs in obstacles:
        if isinstance(obs, OrientedBox):
            other = obs
        else:
            other = OrientedBox(
                name=obs.name,
                kind=obs.kind,
                center=obs.center,
                size=obs.size,
                yaw_rad=obs.yaw_rad,
                material_name=obs.material_name,
            )
        if bbox.overlaps_3d(other, pad_xy=obstacle_margin, pad_z=0.02):
            return False
    if point_obstacles:
        for pt in point_obstacles:
            if bbox.distance_to_point_3d(pt) < point_margin:
                return False
    return True


def append_object_to_room(
    room: pra.Room,
    object_type: str,
    rng: np.random.Generator,
    wall_tags: list[WallTag],
    obstacles: list[ObstacleSpec],
    objects: list[ObjectSpec],
    *,
    name: str,
    center_xy: tuple[float, float],
    yaw_rad: float = 0.0,
    z_base: float = 0.0,
    scale: float = 1.0,
    material_cache: dict[str, pra.Material] | None = None,
) -> ObjectSpec:
    """Append all sub-parts of a composite object to `room.walls` and record metadata."""
    tmpl, primitives, bbox = build_object_primitives(
        object_type,
        name=name,
        center_xy=center_xy,
        yaw_rad=yaw_rad,
        z_base=z_base,
        scale=scale,
    )
    mat_cache = material_cache if material_cache is not None else {}
    part_names: list[str] = []
    wall_indices: list[int] = []
    z_lo = float("inf")
    z_hi = float("-inf")

    for prim, part in primitives:
        m_key = part.material_name
        mat = mat_cache.get(m_key)
        if mat is None:
            mat = make_material(m_key, rng, part.scattering)
            mat_cache[m_key] = mat
        if isinstance(prim, OrientedPrism):
            spec = append_prism_to_room(
                room,
                prim,
                mat,
                wall_tags,
                obstacles,
                material_name=m_key,
                object_id=name,
            )
        else:
            spec = append_obstacle_to_room(
                room,
                prim,
                mat,
                wall_tags,
                obstacles,
                material_name=m_key,
                object_id=name,
            )
        part_names.append(spec.name)
        wall_indices.extend(spec.wall_indices)
        z_lo = min(z_lo, float(spec.z_range[0]))
        z_hi = max(z_hi, float(spec.z_range[1]))

    obj_spec = ObjectSpec(
        name=name,
        object_type=tmpl.object_type,
        kind=tmpl.kind,
        center_xy=(float(center_xy[0]), float(center_xy[1])),
        yaw_rad=float(yaw_rad),
        z_base=float(z_base),
        footprint_lwh=bbox.size,
        part_names=part_names,
        wall_indices=wall_indices,
        footprint_xy=bbox.footprint_xy,
        z_range=(z_lo, z_hi),
    )
    objects.append(obj_spec)
    return obj_spec


def try_place_object_in_builder(
    room: pra.Room,
    footprint_xy: np.ndarray,
    height: float,
    object_type: str,
    rng: np.random.Generator,
    wall_tags: list[WallTag],
    obstacles: list[ObstacleSpec],
    objects: list[ObjectSpec],
    *,
    name: str,
    center_xy: tuple[float, float] | None = None,
    yaw_rad: float | None = None,
    z_base: float = 0.0,
    scale: float = 1.0,
    wall_margin: float = 0.12,
    obstacle_margin: float = 0.14,
    material_cache: dict[str, pra.Material] | None = None,
) -> ObjectSpec | None:
    """Place a composite object inside a room builder if collision-free; else return None."""
    tmpl = get_object_template(object_type)
    sc = max(0.5, float(scale))
    lwh = tuple(d * sc for d in tmpl.footprint_lwh)
    if z_base + lwh[2] > height - 0.05:
        return None

    if center_xy is None:
        try:
            cxy, yaw = sample_free_box_pose(
                rng,
                footprint_xy,
                height,
                lwh,
                z_base,
                obstacles,
                wall_margin=wall_margin,
                obstacle_margin=obstacle_margin,
                yaw_rad=yaw_rad,
                max_tries=160,
            )
        except RuntimeError:
            return None
    else:
        cxy = (float(center_xy[0]), float(center_xy[1]))
        yaw = float(yaw_rad) if yaw_rad is not None else 0.0
        _, _, bbox = build_object_primitives(
            object_type, name=name, center_xy=cxy, yaw_rad=yaw, z_base=z_base, scale=sc
        )
        if not _check_object_fits(
            bbox,
            footprint_xy,
            height,
            obstacles,
            wall_margin=wall_margin,
            obstacle_margin=obstacle_margin,
        ):
            return None

    return append_object_to_room(
        room,
        object_type,
        rng,
        wall_tags,
        obstacles,
        objects,
        name=name,
        center_xy=cxy,
        yaw_rad=yaw,
        z_base=z_base,
        scale=sc,
        material_cache=material_cache,
    )


def _scene_reserved_points(scene: EnvironmentScene) -> list[np.ndarray]:
    pts: list[np.ndarray] = []
    for s in scene.spec.sources:
        pts.append(np.asarray(s.position, dtype=float))
    if scene.spec.mic_array is not None:
        for row in scene.spec.mic_array.positions:
            pts.append(np.asarray(row, dtype=float))
    return pts


def _next_object_name(scene: EnvironmentScene, object_type: str) -> str:
    existing = {o.name for o in scene.spec.objects} | {o.name for o in scene.spec.obstacles}
    idx = 0
    while f"{object_type}_{idx}" in existing:
        idx += 1
    return f"{object_type}_{idx}"


def add_object(
    scene: EnvironmentScene,
    object_type: str,
    *,
    center_xy: tuple[float, float] | None = None,
    yaw_rad: float | None = None,
    z_base: float = 0.0,
    scale: float = 1.0,
    name: str | None = None,
    rng: np.random.Generator | None = None,
    wall_margin: float = 0.12,
    obstacle_margin: float = 0.14,
    source_margin: float = 0.25,
    rebuild: bool = True,
    allow_overlap: bool = False,
) -> ObjectSpec:
    """Add a realistic multi-part 3D object into a live `EnvironmentScene`.

    If `center_xy` is None, automatically samples a collision-free pose inside
    the room respecting existing walls, obstacles, sources, and microphones.
    By default rebuilds `scene.room.room_engine` and updates geometry acoustics.
    """
    gen = rng if rng is not None else np.random.default_rng(scene.spec.seed + 9001 + len(scene.spec.objects))
    tmpl = get_object_template(object_type)
    sc = max(0.5, float(scale))
    lwh = tuple(d * sc for d in tmpl.footprint_lwh)
    obj_name = name or _next_object_name(scene, object_type)
    reserved_pts = _scene_reserved_points(scene)

    if z_base + lwh[2] > scene.spec.height - 0.04:
        raise ValueError(
            f"Object {object_type!r} height ({lwh[2]:.2f} m at z_base={z_base:.2f} m) "
            f"exceeds room height ({scene.spec.height:.2f} m)."
        )

    if center_xy is None:
        placed_pose: tuple[tuple[float, float], float] | None = None
        for _ in range(12):
            try:
                cand_xy, cand_yaw = sample_free_box_pose(
                    gen,
                    scene.spec.footprint_xy,
                    scene.spec.height,
                    lwh,
                    z_base,
                    scene.spec.obstacles,
                    wall_margin=wall_margin,
                    obstacle_margin=obstacle_margin,
                    yaw_rad=yaw_rad,
                    max_tries=160,
                )
            except RuntimeError:
                break
            _, _, cand_box = build_object_primitives(
                object_type, name=obj_name, center_xy=cand_xy, yaw_rad=cand_yaw, z_base=z_base, scale=sc
            )
            if allow_overlap or all(cand_box.distance_to_point_3d(pt) >= source_margin for pt in reserved_pts):
                placed_pose = (cand_xy, cand_yaw)
                break
        if placed_pose is None:
            raise RuntimeError(
                f"Could not place {object_type!r} ({lwh}) collision-free in {scene.spec.env_name!r}."
            )
        cxy, yaw = placed_pose
    else:
        cxy = (float(center_xy[0]), float(center_xy[1]))
        yaw = float(yaw_rad) if yaw_rad is not None else 0.0
        _, _, cand_box = build_object_primitives(
            object_type, name=obj_name, center_xy=cxy, yaw_rad=yaw, z_base=z_base, scale=sc
        )
        if not allow_overlap and not _check_object_fits(
            cand_box,
            scene.spec.footprint_xy,
            scene.spec.height,
            scene.spec.obstacles,
            wall_margin=wall_margin,
            obstacle_margin=obstacle_margin,
            point_obstacles=reserved_pts,
            point_margin=source_margin,
        ):
            raise ValueError(
                f"Requested pose ({cxy}, yaw={yaw:.2f}) for {object_type!r} collides with "
                "room walls, existing obstacles, or sources/mics."
            )

    obj_spec = append_object_to_room(
        scene.room,
        object_type,
        gen,
        scene.spec.wall_tags,
        scene.spec.obstacles,
        scene.spec.objects,
        name=obj_name,
        center_xy=cxy,
        yaw_rad=yaw,
        z_base=z_base,
        scale=sc,
    )
    if rebuild:
        scene.room._wall_mapping()
        scene.room.simulator_state["ism_done"] = False
        scene.room.simulator_state["rt_done"] = False
        scene.room.simulator_state["rir_done"] = False
        scene.populate_geometry_acoustics()
    return obj_spec


def populate_objects(
    scene: EnvironmentScene,
    object_types: Sequence[str] | None = None,
    *,
    n_objects: int | None = None,
    rng: np.random.Generator | None = None,
    wall_margin: float = 0.15,
    obstacle_margin: float = 0.20,
    source_margin: float = 0.30,
    rebuild: bool = True,
) -> list[ObjectSpec]:
    """Auto-place multiple collision-free realistic objects into a live `EnvironmentScene`.

    If `object_types` is None, picks room-appropriate objects from
    `ROOM_DEFAULT_OBJECTS[scene.spec.env_name]`. Skips any object that cannot
    fit collision-free and rebuilds `room.room_engine` once at the end.
    """
    gen = rng if rng is not None else np.random.default_rng(scene.spec.seed + 7777 + len(scene.spec.objects))
    if object_types is None:
        pool = ROOM_DEFAULT_OBJECTS.get(scene.spec.env_name, ("chair", "potted_plant", "human_standing"))
        count = int(n_objects) if n_objects is not None else min(4, max(2, len(pool)))
        chosen = [str(pool[int(gen.integers(0, len(pool)))]) for _ in range(count)]
    else:
        chosen = list(object_types)
        if n_objects is not None:
            chosen = chosen[: int(n_objects)]

    added: list[ObjectSpec] = []
    for obj_type in chosen:
        try:
            spec = add_object(
                scene,
                obj_type,
                rng=gen,
                wall_margin=wall_margin,
                obstacle_margin=obstacle_margin,
                source_margin=source_margin,
                rebuild=False,
            )
            added.append(spec)
        except (RuntimeError, ValueError):
            continue

    if added and rebuild:
        scene.room._wall_mapping()
        scene.room.simulator_state["ism_done"] = False
        scene.room.simulator_state["rt_done"] = False
        scene.room.simulator_state["rir_done"] = False
        scene.populate_geometry_acoustics()
    return added
