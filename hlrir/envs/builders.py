"""Realistic architectural RIR environment builders (10 distinct environments).

Covers four major architectural and acoustic regimes:
  Non-convex / coupled multi-zone:
    1. l_shaped_apartment    — L-shaped home with partition wall, open doorway & furnishings
    2. hospital_corridor     — T-junction clinic corridor with recessed nurse alcove & carts
  Cluttered industrial & commercial:
    3. warehouse_aisles      — Fulfillment warehouse with parallel rows of tall storage racks
    4. open_plan_office      — Open office with glass conference corner & fabric cubicles
    5. retail_supermarket    — Grocery floor with shelving gondolas, storefront & checkouts
    6. parking_deck_pillars  — Concrete parking deck with column grid & parked vehicles
  Distinct acoustic regimes:
    7. domestic_kitchen      — Compact hard-reflective tiled kitchen with counters & island
    8. transit_concourse     — Long metro platform with colonnade, kiosk & open tunnel portal
    9. stairwell_atrium      — Vertical multi-level stairwell shaft with staggered landings
  Semi-outdoor (ray-traced, robot-compatible):
   10. urban_street_canyon   — Urban street / loading dock with facades, canopy & parked truck

All internal 3D obstacles use closed 6-face `OrientedBox` solids with inward
(= air-outward) normals per `libroom` physics, dynamic volume/RT60-calibrated
ray tracing (`configure_room_ray_tracing`), flat 16 kHz high-frequency material
clamping, and true anechoic sky (`alpha=1.0`).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pyroomacoustics as pra

from hlrir.envs.geometry import (
    OrientedBox,
    append_obstacle_to_room,
    build_extruded_room,
    configure_room_ray_tracing,
    ensure_ccw,
    polygon_is_convex,
    rebuild_room_engine,
    rect_inside_polygon_2d,
)
from hlrir.envs.materials import RoleMaterials, make_material
from hlrir.envs.objects import append_object_to_room, try_place_object_in_builder
from hlrir.envs.schema import (
    EnvInfo,
    EnvironmentScene,
    ObjectSpec,
    ObstacleSpec,
    PlacementHints,
    SceneSpec,
)


ENV_INFOS: dict[str, EnvInfo] = {
    "l_shaped_apartment": EnvInfo(
        name="l_shaped_apartment",
        title="L-Shaped Apartment (Coupled Rooms)",
        description=(
            "Non-convex L-shaped living/dining + study wing with an interior "
            "partition wall, open doorway + lintel, and upholstered/wood furnishings."
        ),
        category="non_convex",
        default_count=200,
    ),
    "domestic_kitchen": EnvInfo(
        name="domestic_kitchen",
        title="Domestic Kitchen",
        description=(
            "Compact hard-reflective tiled domestic kitchen with L-shaped counter "
            "cabinetry, tall refrigerator/pantry block, and central island — dense "
            "early reflections critical for home SED."
        ),
        category="acoustic_regime",
        default_count=200,
    ),
    "hospital_corridor": EnvInfo(
        name="hospital_corridor",
        title="Hospital T-Corridor with Alcove",
        description=(
            "Non-convex T-junction clinical hallway with a recessed nurse-station "
            "alcove, reception counter, and medical carts — around-the-corner NLOS echoes."
        ),
        category="non_convex",
        default_count=150,
    ),
    "warehouse_aisles": EnvInfo(
        name="warehouse_aisles",
        title="Warehouse Fulfillment Aisles",
        description=(
            "High-bay industrial warehouse populated with parallel rows of tall "
            "stocked steel pallet racks split by a cross-aisle — aisle flutter & occlusion."
        ),
        category="cluttered",
        default_count=200,
    ),
    "open_plan_office": EnvInfo(
        name="open_plan_office",
        title="Open-Plan Office & Conference Zone",
        description=(
            "Modern open office with a glass-walled corner conference room (open "
            "doorway + table) and clusters of mid-height fabric cubicle partitions."
        ),
        category="cluttered",
        default_count=200,
    ),
    "retail_supermarket": EnvInfo(
        name="retail_supermarket",
        title="Retail / Supermarket Floor",
        description=(
            "Commercial grocery hall with parallel rows of stocked shelving gondolas, "
            "front checkout counters, terrazzo floor, and glass storefront."
        ),
        category="cluttered",
        default_count=150,
    ),
    "parking_deck_pillars": EnvInfo(
        name="parking_deck_pillars",
        title="Underground Parking Deck (Pillars & Vehicles)",
        description=(
            "Concrete parking deck with a structural grid of floor-to-ceiling "
            "columns and parked vehicles — realistic urban garage scattering & occlusion."
        ),
        category="cluttered",
        default_count=150,
    ),
    "transit_concourse": EnvInfo(
        name="transit_concourse",
        title="Subway / Transit Concourse",
        description=(
            "Long hard subterranean platform hall with a central colonnade of columns, "
            "ticket kiosk, glazed tile/concrete walls, and an open track tunnel portal."
        ),
        category="acoustic_regime",
        default_count=150,
    ),
    "stairwell_atrium": EnvInfo(
        name="stairwell_atrium",
        title="Vertical Stairwell / Atrium Shaft",
        description=(
            "Tall multi-story concrete/masonry shaft with staggered horizontal landing "
            "slabs creating an open vertical acoustic chimney and vertical flutter."
        ),
        category="acoustic_regime",
        default_count=150,
    ),
    "urban_street_canyon": EnvInfo(
        name="urban_street_canyon",
        title="Urban Street Canyon / Loading Dock",
        description=(
            "Semi-outdoor ray-traced street canyon bounded by reflective facades, true "
            "anechoic sky (alpha=1.0), overhead loading-dock canopy, and parked truck."
        ),
        category="semi_outdoor",
        is_semi_outdoor=True,
        supports_robot=True,
        default_count=200,
    ),
    "suburban_campus_courtyard": EnvInfo(
        name="suburban_campus_courtyard",
        title="Suburban Campus Courtyard",
        description=(
            "Open semi-outdoor plaza with 2-3 anechoic open sides, low brick/glass "
            "facades, planters, open-bottom benches, and tree trunks — ultra-dry positive-DRR outdoor."
        ),
        category="semi_outdoor",
        is_semi_outdoor=True,
        supports_robot=True,
        default_count=150,
    ),
    "loading_bay_threshold": EnvInfo(
        name="loading_bay_threshold",
        title="Loading Bay Indoor-Outdoor Threshold",
        description=(
            "Semi-outdoor loading bay linking a covered CMU interior bay (low roof slab + "
            "bay-door jambs) directly to an open-sky asphalt apron."
        ),
        category="semi_outdoor",
        is_semi_outdoor=True,
        supports_robot=True,
        default_count=150,
    ),
    "bedroom_ensuite_coupled": EnvInfo(
        name="bedroom_ensuite_coupled",
        title="Bedroom & Ensuite Coupled Suite",
        description=(
            "Soft damped residential bedroom coupled via doorway to a compact tiled "
            "ensuite wing, with elevated open-underneath bed for floor vacuum pucks."
        ),
        category="non_convex",
        default_count=150,
    ),
    "cafe_restaurant_dining": EnvInfo(
        name="cafe_restaurant_dining",
        title="Café / Restaurant Dining Room",
        description=(
            "Hospitality dining room with glass storefront, open-bottom dining tables, "
            "barista counter, and suspended ceiling acoustic clouds."
        ),
        category="cluttered",
        default_count=150,
    ),
    "cnc_manufacturing_floor": EnvInfo(
        name="cnc_manufacturing_floor",
        title="CNC Manufacturing / Assembly Floor",
        description=(
            "Industrial shop floor with steel CNC machine enclosures, open-bottom "
            "dockable cobot workbenches, and an overhead gantry beam."
        ),
        category="cluttered",
        default_count=150,
    ),
    "vehicle_cabin_interior": EnvInfo(
        name="vehicle_cabin_interior",
        title="Vehicle Cabin Interior",
        description=(
            "Micro-volume (4-8 m³) ultra-dry automotive/van cabin with carpeted floor, "
            "upholstered headliner, glass windows, and seat blocks (mono/wearable)."
        ),
        category="acoustic_regime",
        supports_robot=False,
        default_count=150,
    ),
    "vaulted_gym_hangar": EnvInfo(
        name="vaulted_gym_hangar",
        title="High-Bay Gym / Exhibition Hangar",
        description=(
            "Large open-span high-ceiling (10-15 m) reverberant hall with bleachers, "
            "equipment blocks, and optional hanging baffles — ideal for 3D UAV flight."
        ),
        category="acoustic_regime",
        default_count=150,
    ),
}


def _rect_poly(L: float, W: float) -> np.ndarray:
    return np.array([[0.0, 0.0], [L, 0.0], [L, W], [0.0, W]], dtype=float)


def _finalize_scene(
    env_info: EnvInfo,
    seed: int,
    fs: int,
    footprint_xy: np.ndarray,
    height: float,
    room: pra.Room,
    wall_tags: list,
    obstacles: list[ObstacleSpec],
    materials_used: dict[str, str],
    extra: dict | None = None,
    objects: list[ObjectSpec] | None = None,
) -> EnvironmentScene:
    poly = ensure_ccw(footprint_xy)
    spans = poly.max(axis=0) - poly.min(axis=0)
    # Configure dynamic ray tracing AFTER all obstacles are added (exact air volume & RT60!)
    configure_room_ray_tracing(
        room,
        is_semi_outdoor=env_info.is_semi_outdoor,
        is_robot=False,
        min_room_span=float(min(spans[0], spans[1], height)),
        energy_thres=1e-6,
    )
    if obstacles:
        rebuild_room_engine(room)
    xmin, ymin = poly.min(axis=0)
    xmax, ymax = poly.max(axis=0)
    spec = SceneSpec(
        env_name=env_info.name,
        title=env_info.title,
        description=env_info.description,
        category=env_info.category,
        seed=seed,
        fs=fs,
        footprint_xy=poly,
        height=float(height),
        bounds_min=(float(xmin), float(ymin), 0.0),
        bounds_max=(float(xmax), float(ymax), float(height)),
        is_semi_outdoor=env_info.is_semi_outdoor,
        is_convex=polygon_is_convex(poly),
        materials_used=dict(materials_used),
        wall_tags=wall_tags,
        obstacles=obstacles,
        objects=list(objects or []),
        sources=[],
        mic_array=None,
        extra=dict(extra or {}),
    )
    scene = EnvironmentScene(room=room, spec=spec)
    scene.populate_geometry_acoustics()
    return scene


# ---------------------------------------------------------------------------
# 1. L-shaped apartment (non-convex + coupled rooms with doorway + furniture)
# ---------------------------------------------------------------------------

def build_l_shaped_apartment(
    rng: np.random.Generator, fs: int, seed: int, **_kw
) -> tuple[EnvironmentScene, PlacementHints]:
    L_main = float(rng.uniform(7.0, 10.5))
    W_main = float(rng.uniform(3.8, 5.2))
    L_wing = float(rng.uniform(3.4, min(4.8, L_main - 2.4)))
    W_wing = float(rng.uniform(2.8, 4.2))
    W_tot = W_main + W_wing
    H = float(rng.uniform(2.5, 2.95))

    poly = np.array(
        [
            [0.0, 0.0],
            [L_main, 0.0],
            [L_main, W_main],
            [L_wing, W_main],
            [L_wing, W_tot],
            [0.0, W_tot],
        ],
        dtype=float,
    )

    rm = RoleMaterials(rng)
    floor_name, floor_mat = rm.material(
        "floor",
        {
            "commercial_carpet": 0.35,
            "db:carpet_tufted_9.5mm": 0.25,
            "db:wood_16mm": 0.30,
            "db:carpet_soft_10mm": 0.10,
        },
        scattering=(0.15, 0.35),
    )
    ceil_name, ceil_mat = rm.material(
        "ceiling",
        {"db:ceiling_plasterboard": 0.65, "db:plasterboard": 0.35},
        scattering=(0.14, 0.30),
    )
    wall_name = rm.pick_name(
        "wall",
        {"furnished_drywall": 0.60, "gypsum_drywall": 0.25, "db:wooden_lining": 0.15},
    )
    win_name = rm.pick_name("window", {"db:curtains_fabric": 0.55, "db:glass_window": 0.45})
    part_name = rm.pick_name("partition", {"furnished_drywall": 0.50, "gypsum_drywall": 0.50})

    wall_names = ["south", "east_main", "north_main", "east_wing", "north_wing", "west"]
    wall_mats = [
        ("wall", wall_name, make_material(wall_name, rng, (0.12, 0.32))),
        ("glass" if "glass" in win_name else "wall", win_name, make_material(win_name, rng, (0.12, 0.30))),
        ("wall", wall_name, make_material(wall_name, rng, (0.12, 0.32))),
        ("wall", wall_name, make_material(wall_name, rng, (0.12, 0.32))),
        ("glass" if "glass" in win_name else "wall", win_name, make_material(win_name, rng, (0.12, 0.30))),
        ("wall", wall_name, make_material(wall_name, rng, (0.12, 0.32))),
    ]

    room, wall_tags = build_extruded_room(
        poly,
        H,
        wall_mats,
        floor_spec=(floor_name, floor_mat),
        ceiling_spec=(ceil_name, ceil_mat),
        fs=fs,
        max_order=2,
        ray_tracing=False,
        wall_names=wall_names,
    )

    obstacles: list[ObstacleSpec] = []
    p_thick = 0.14
    door_w = float(rng.uniform(0.80, 1.05))
    door_h = min(2.10, H - 0.25)
    door_x0 = float(rng.uniform(0.65, max(0.70, L_wing - door_w - 0.65)))
    door_x1 = door_x0 + door_w
    py = W_main - 0.5 * p_thick - 0.01

    part_mat = make_material(part_name, rng, (0.15, 0.30))
    if door_x0 > 0.15:
        seg_l = OrientedBox(
            name="partition_wing_left",
            kind="partition",
            center=(0.02 + 0.5 * (door_x0 - 0.02), py, 0.5 * H),
            size=(door_x0 - 0.02, p_thick, H - 0.004),
            material_name=part_name,
        )
        append_obstacle_to_room(room, seg_l, part_mat, wall_tags, obstacles)
    if L_wing - door_x1 > 0.15:
        seg_r = OrientedBox(
            name="partition_wing_right",
            kind="partition",
            center=(door_x1 + 0.5 * (L_wing - 0.02 - door_x1), py, 0.5 * H),
            size=(L_wing - 0.02 - door_x1, p_thick, H - 0.004),
            material_name=part_name,
        )
        append_obstacle_to_room(room, seg_r, part_mat, wall_tags, obstacles)
    lintel_h = H - door_h - 0.004
    if lintel_h > 0.12:
        lintel = OrientedBox(
            name="doorway_lintel",
            kind="partition",
            center=(0.5 * (door_x0 + door_x1), py, door_h + 0.5 * lintel_h),
            size=(door_w - 0.004, p_thick, lintel_h),
            material_name=part_name,
        )
        append_obstacle_to_room(room, lintel, part_mat, wall_tags, obstacles)

    objects: list[ObjectSpec] = []
    mat_cache: dict[str, pra.Material] = {}

    sofa_x = float(rng.uniform(L_wing + 1.15, max(L_wing + 1.20, L_main - 1.25)))
    if try_place_object_in_builder(
        room, poly, H, "sofa", rng, wall_tags, obstacles, objects,
        name="sofa_living", center_xy=(sofa_x, 0.56), yaw_rad=0.0,
        wall_margin=0.06, obstacle_margin=0.08, material_cache=mat_cache,
    ) is not None:
        rm.record("furniture_sofa", "upholstered_furniture")
        if try_place_object_in_builder(
            room, poly, H, "coffee_table", rng, wall_tags, obstacles, objects,
            name="coffee_table", center_xy=(sofa_x, 1.66), yaw_rad=0.0,
            wall_margin=0.10, obstacle_margin=0.12, material_cache=mat_cache,
        ) is not None:
            rm.record("furniture_table", "wood_furniture")

    # Multi-part desk workstation (desk + drawers + monitor + office chair) in the study wing
    if try_place_object_in_builder(
        room, poly, H, "desk_workstation", rng, wall_tags, obstacles, objects,
        name="study_workstation", center_xy=(0.95, W_tot - 0.78), yaw_rad=np.pi,
        wall_margin=0.08, obstacle_margin=0.12, material_cache=mat_cache,
    ) is not None:
        rm.record("furniture_desk", "wood_furniture")

    # Optional realistic accents (bookshelf, potted plant, standing occupant) where free space permits
    if try_place_object_in_builder(
        room, poly, H, "bookshelf", rng, wall_tags, obstacles, objects,
        name="living_bookshelf", center_xy=(L_main - 0.30, W_main - 0.85), yaw_rad=-np.pi / 2.0,
        wall_margin=0.06, obstacle_margin=0.15, material_cache=mat_cache,
    ) is not None:
        rm.record("bookshelf", "retail_stocked_shelf")
    if try_place_object_in_builder(
        room, poly, H, "potted_plant", rng, wall_tags, obstacles, objects,
        name="living_plant", center_xy=(L_main - 0.45, 0.48), yaw_rad=0.0,
        wall_margin=0.08, obstacle_margin=0.14, material_cache=mat_cache,
    ) is not None:
        rm.record("plants", "foliage_canopy")
    if try_place_object_in_builder(
        room, poly, H, "human_standing", rng, wall_tags, obstacles, objects,
        name="occupant_0", wall_margin=0.35, obstacle_margin=0.35, material_cache=mat_cache,
    ) is not None:
        rm.record("occupants", "clothed_human")

    scene = _finalize_scene(
        ENV_INFOS["l_shaped_apartment"],
        seed,
        fs,
        poly,
        H,
        room,
        wall_tags,
        obstacles,
        rm.used,
        extra={"doorway_width_m": round(door_w, 2), "doorway_height_m": round(door_h, 2), "n_objects": len(objects)},
        objects=objects,
    )
    return scene, PlacementHints(0.40, (0.7, min(2.0, H - 0.5)), (0.6, min(2.1, H - 0.4)), 0.55)


# ---------------------------------------------------------------------------
# 2. Domestic kitchen (small/medium hard reflective tiled space + counters/island)
# ---------------------------------------------------------------------------

def build_domestic_kitchen(
    rng: np.random.Generator, fs: int, seed: int, **_kw
) -> tuple[EnvironmentScene, PlacementHints]:
    L = float(rng.uniform(2.8, 5.4))
    W = float(rng.uniform(2.4, 4.4))
    H = float(rng.uniform(2.4, 2.9))
    poly = _rect_poly(L, W)

    rm = RoleMaterials(rng)
    floor_name, floor_mat = rm.material(
        "floor",
        {"db:ceramic_tiles": 0.45, "glazed_ceramic_tile": 0.30, "vinyl_tile": 0.15, "db:wood_16mm": 0.10},
        scattering=(0.15, 0.35),
    )
    ceil_name, ceil_mat = rm.material(
        "ceiling",
        {"kitchen_painted_wall": 0.55, "db:plasterboard": 0.45},
        scattering=(0.20, 0.40),
    )
    wall_name = rm.pick_name("wall", {"kitchen_painted_wall": 0.70, "gypsum_drywall": 0.30})
    east_name = rm.record("east", str(rng.choice(["db:glass_window", wall_name], p=[0.40, 0.60])))
    rm.record("south", wall_name)
    rm.record("north", wall_name)
    rm.record("west", wall_name)

    wall_mats = [
        ("wall", wall_name, make_material(wall_name, rng, (0.20, 0.40))),
        ("glass" if "glass" in east_name else "wall", east_name, make_material(east_name, rng, (0.12, 0.28))),
        ("wall", wall_name, make_material(wall_name, rng, (0.22, 0.42))),
        ("wall", wall_name, make_material(wall_name, rng, (0.22, 0.42))),
    ]
    room, wall_tags = build_extruded_room(
        poly,
        H,
        wall_mats,
        floor_spec=(floor_name, floor_mat),
        ceiling_spec=(ceil_name, ceil_mat),
        fs=fs,
        max_order=2,
        ray_tracing=False,
        wall_names=["south", "east", "north", "west"],
    )

    obstacles: list[ObstacleSpec] = []
    # Acoustic pass-through / open doorway coupling to adjoining living/dining space
    pass_w = float(rng.uniform(0.85, min(1.35, max(0.90, L - 0.8))))
    pass_h = min(2.10, H - 0.15)
    pass_cx = float(rng.uniform(0.35 + 0.5 * pass_w, max(0.36 + 0.5 * pass_w, L - 0.35 - 0.5 * pass_w)))
    pass_box = OrientedBox(
        name="open_doorway_coupling",
        kind="partition",
        center=(pass_cx, 0.022, 0.002 + 0.5 * pass_h),
        size=(pass_w, 0.04, pass_h),
        material_name="open_doorway_coupling",
    )
    rm.record("doorway_coupling", "open_doorway_coupling")
    append_obstacle_to_room(
        room, pass_box, make_material("open_doorway_coupling", rng, (0.10, 0.20)), wall_tags, obstacles
    )

    counter_mat = make_material("laminate_countertop", rng, (0.15, 0.32))
    cabinet_mat = make_material("wood_furniture", rng, (0.22, 0.45))
    rm.record("counters", "laminate_countertop")
    rm.record("upper_cabinets", "wood_furniture")
    c_depth = 0.62
    c_h = 0.90
    cab_z0 = 1.40
    cab_h = max(0.45, min(2.25, H - 0.10) - cab_z0)
    cab_d = 0.35

    fr_w, fr_d, fr_h = 0.82, 0.74, min(2.00, H - 0.22)
    fridge = OrientedBox(
        name="refrigerator_block",
        kind="counter",
        center=(L - 0.02 - 0.5 * fr_w, W - 0.02 - 0.5 * fr_d, 0.002 + 0.5 * fr_h),
        size=(fr_w, fr_d, fr_h),
        material_name="vehicle_body_metal",
    )
    rm.record("refrigerator", "vehicle_body_metal")
    append_obstacle_to_room(
        room, fridge, make_material("vehicle_body_metal", rng, (0.10, 0.25)), wall_tags, obstacles
    )

    nc_len = L - fr_w - 0.08
    if nc_len > 0.6:
        north_counter = OrientedBox(
            name="counter_north",
            kind="counter",
            center=(0.02 + 0.5 * nc_len, W - 0.02 - 0.5 * c_depth, 0.002 + 0.5 * c_h),
            size=(nc_len, c_depth, c_h),
            material_name="laminate_countertop",
        )
        append_obstacle_to_room(room, north_counter, counter_mat, wall_tags, obstacles)
        north_cab = OrientedBox(
            name="upper_cabinet_north",
            kind="shelf",
            center=(0.02 + 0.5 * nc_len, W - 0.02 - 0.5 * cab_d, cab_z0 + 0.5 * cab_h),
            size=(nc_len, cab_d, cab_h),
            material_name="wood_furniture",
        )
        append_obstacle_to_room(room, north_cab, cabinet_mat, wall_tags, obstacles)

    wc_len = W - c_depth - 0.70
    if wc_len > 0.6:
        west_counter = OrientedBox(
            name="counter_west",
            kind="counter",
            center=(0.02 + 0.5 * c_depth, 0.66 + 0.5 * wc_len, 0.002 + 0.5 * c_h),
            size=(c_depth, wc_len, c_h),
            material_name="laminate_countertop",
        )
        append_obstacle_to_room(room, west_counter, counter_mat, wall_tags, obstacles)
        west_cab = OrientedBox(
            name="upper_cabinet_west",
            kind="shelf",
            center=(0.02 + 0.5 * cab_d, 0.66 + 0.5 * wc_len, cab_z0 + 0.5 * cab_h),
            size=(cab_d, wc_len, cab_h),
            material_name="wood_furniture",
        )
        append_obstacle_to_room(room, west_cab, cabinet_mat, wall_tags, obstacles)

    if L >= 4.2 and W >= 3.6:
        isl_l = float(rng.uniform(1.15, min(1.75, L - c_depth - 2.1)))
        isl_w = float(rng.uniform(0.70, 0.85))
        isl_cx = c_depth + 0.5 * (L - c_depth)
        isl_cy = 0.5 * (W - c_depth)
        island = OrientedBox(
            name="kitchen_island",
            kind="counter",
            center=(isl_cx, isl_cy, 0.002 + 0.5 * c_h),
            size=(isl_l, isl_w, c_h),
            material_name="laminate_countertop",
        )
        append_obstacle_to_room(room, island, counter_mat, wall_tags, obstacles)

    scene = _finalize_scene(
        ENV_INFOS["domestic_kitchen"], seed, fs, poly, H, room, wall_tags, obstacles, rm.used
    )
    return scene, PlacementHints(0.32, (0.8, min(1.9, H - 0.4)), (0.85, min(2.0, H - 0.35)), 0.45)


# ---------------------------------------------------------------------------
# 3. Hospital / clinic T-corridor with recessed alcove & carts
# ---------------------------------------------------------------------------

def build_hospital_corridor(
    rng: np.random.Generator, fs: int, seed: int, **_kw
) -> tuple[EnvironmentScene, PlacementHints]:
    L_main = float(rng.uniform(16.0, 28.0))
    W_corr = float(rng.uniform(2.5, 3.2))
    W_wing = float(rng.uniform(2.4, 3.1))
    L_wing = float(rng.uniform(6.0, 11.0))
    x_wing = float(rng.uniform(0.55 * L_main, min(0.75 * L_main, L_main - W_wing - 2.0)))

    W_alc = float(rng.uniform(2.8, 4.0))
    D_alc = float(rng.uniform(1.5, 2.2))
    x_alc = float(rng.uniform(2.2, max(2.4, x_wing - W_alc - 2.0)))
    H = float(rng.uniform(2.65, 3.2))

    poly = np.array(
        [
            [0.0, 0.0],
            [L_main, 0.0],
            [L_main, W_corr],
            [x_wing + W_wing, W_corr],
            [x_wing + W_wing, W_corr + L_wing],
            [x_wing, W_corr + L_wing],
            [x_wing, W_corr],
            [x_alc + W_alc, W_corr],
            [x_alc + W_alc, W_corr + D_alc],
            [x_alc, W_corr + D_alc],
            [x_alc, W_corr],
            [0.0, W_corr],
        ],
        dtype=float,
    )

    rm = RoleMaterials(rng)
    floor_name, floor_mat = rm.material(
        "floor",
        {"db:linoleum_on_concrete": 0.45, "vinyl_tile": 0.35, "terrazzo_floor": 0.20},
        scattering=(0.12, 0.30),
    )
    ceil_name, ceil_mat = rm.material(
        "ceiling",
        {"acoustic_ceiling_tile": 0.60, "db:ceiling_fissured_tile": 0.25, "retail_acoustic_deck": 0.15},
        scattering=(0.15, 0.35),
    )
    wall_name = rm.pick_name(
        "wall",
        {"gypsum_drywall": 0.45, "corridor_painted_block": 0.35, "db:plasterboard": 0.20},
    )

    wall_mats = [
        ("wall", wall_name, make_material(wall_name, rng, (0.15, 0.35)))
        for _ in range(len(poly))
    ]
    room, wall_tags = build_extruded_room(
        poly,
        H,
        wall_mats,
        floor_spec=(floor_name, floor_mat),
        ceiling_spec=(ceil_name, ceil_mat),
        fs=fs,
        max_order=2,
        ray_tracing=False,
    )

    obstacles: list[ObstacleSpec] = []
    cnt_w = W_alc - 0.85
    cnt_d = 0.68
    cnt_h = 1.05
    nurse_counter = OrientedBox(
        name="nurse_station_counter",
        kind="counter",
        center=(x_alc + 0.5 * W_alc, W_corr + 0.36, 0.002 + 0.5 * cnt_h),
        size=(cnt_w, cnt_d, cnt_h),
        material_name="laminate_countertop",
    )
    rm.record("counter", "laminate_countertop")
    append_obstacle_to_room(
        room, nurse_counter, make_material("laminate_countertop", rng, (0.15, 0.30)), wall_tags, obstacles
    )

    cart_mat = make_material("robot_chassis_metal", rng, (0.20, 0.40))
    rm.record("medical_carts", "robot_chassis_metal")
    cart_positions = [
        (L_main - 2.2, 0.36),
        (x_wing + W_wing - 0.36, W_corr + 0.55 * L_wing),
    ]
    if L_main >= 16.0:
        cart_positions.append((max(2.2, x_alc - 2.0), 0.36))
    for idx, (cx, cy) in enumerate(cart_positions):
        yaw_c = np.pi / 2.0 if idx == 1 else 0.0
        # Raise medical cart bottom to z_clear=0.14 m (caster clearance)
        cart_h = 0.90
        cart = OrientedBox(
            name=f"medical_cart_{idx}",
            kind="furniture",
            center=(cx, cy, 0.14 + 0.5 * cart_h),
            size=(0.90, 0.54, cart_h),
            yaw_rad=yaw_c,
            material_name="robot_chassis_metal",
        )
        if rect_inside_polygon_2d(cart.footprint_xy, poly, margin=0.05):
            append_obstacle_to_room(room, cart, cart_mat, wall_tags, obstacles)

    scene = _finalize_scene(
        ENV_INFOS["hospital_corridor"], seed, fs, poly, H, room, wall_tags, obstacles, rm.used
    )
    return scene, PlacementHints(0.35, (0.9, H - 0.5), (0.8, H - 0.5), 0.55)


# ---------------------------------------------------------------------------
# 4. Warehouse fulfillment aisles (parallel tall pallet storage racks)
# ---------------------------------------------------------------------------

def build_warehouse_aisles(
    rng: np.random.Generator, fs: int, seed: int, **_kw
) -> tuple[EnvironmentScene, PlacementHints]:
    L = float(rng.uniform(24.0, 42.0))
    W = float(rng.uniform(16.0, 26.0))
    H = float(rng.uniform(7.0, 11.5))
    poly = _rect_poly(L, W)

    rm = RoleMaterials(rng)
    floor_name, floor_mat = rm.material(
        "floor",
        {"industrial_concrete_floor": 0.70, "db:concrete_floor": 0.20, "poured_concrete": 0.10},
        scattering=(0.25, 0.50),
    )
    ceil_name, ceil_mat = rm.material(
        "ceiling",
        {"corrugated_metal_roof": 0.55, "acoustic_decking_perforated": 0.45},
        scattering=(0.25, 0.55),
    )
    wall_name = rm.pick_name(
        "wall",
        {"painted_cmu_block": 0.60, "corridor_painted_block": 0.25, "db:rough_concrete": 0.15},
    )
    for side in ("south", "east", "north", "west"):
        rm.record(side, wall_name)
    wall_mats = [
        ("wall", wall_name, make_material(wall_name, rng, (0.25, 0.55)))
        for _ in range(4)
    ]
    room, wall_tags = build_extruded_room(
        poly,
        H,
        wall_mats,
        floor_spec=(floor_name, floor_mat),
        ceiling_spec=(ceil_name, ceil_mat),
        fs=fs,
        max_order=2,
        ray_tracing=False,
        wall_names=["south", "east", "north", "west"],
    )

    obstacles: list[ObstacleSpec] = []
    rack_mat = make_material("painted_steel_rack", rng, (0.40, 0.65))
    rm.record("racks", "painted_steel_rack")

    n_rows = 3 if W < 20.5 else 4
    rack_d = float(rng.uniform(1.25, 1.55))
    rack_h = float(rng.uniform(4.2, min(6.8, H - 1.6)))
    end_margin = float(rng.uniform(3.0, 4.2))
    cross_aisle = float(rng.uniform(3.2, 4.4))
    seg_len = 0.5 * (L - 2.0 * end_margin - cross_aisle)

    ys = np.linspace(3.0, W - 3.0, n_rows)
    x_centers = [end_margin + 0.5 * seg_len, L - end_margin - 0.5 * seg_len]
    rack_idx = 0
    for cy in ys:
        for cx in x_centers:
            rack = OrientedBox(
                name=f"storage_rack_{rack_idx}",
                kind="rack",
                center=(float(cx), float(cy), 0.002 + 0.5 * rack_h),
                size=(seg_len, rack_d, rack_h),
                material_name="painted_steel_rack",
            )
            append_obstacle_to_room(room, rack, rack_mat, wall_tags, obstacles)
            rack_idx += 1

    # Low floor staging pallets in the end-margin aisles
    pallet_mat = make_material("retail_stocked_shelf", rng, (0.30, 0.55))
    rm.record("staging_pallets", "retail_stocked_shelf")
    for p_i, px in enumerate((0.5 * end_margin, L - 0.5 * end_margin)):
        py = float(rng.uniform(2.5, W - 2.5))
        pallet = OrientedBox(
            name=f"staging_pallet_{p_i}",
            kind="rack",
            center=(float(px), py, 0.002 + 0.575),
            size=(1.2, 1.1, 1.15),
            material_name="retail_stocked_shelf",
        )
        append_obstacle_to_room(room, pallet, pallet_mat, wall_tags, obstacles)

    scene = _finalize_scene(
        ENV_INFOS["warehouse_aisles"],
        seed,
        fs,
        poly,
        H,
        room,
        wall_tags,
        obstacles,
        rm.used,
        extra={"n_rack_rows": n_rows, "rack_height_m": round(rack_h, 2)},
    )
    return scene, PlacementHints(0.80, (1.2, min(4.0, H - 1.2)), (0.6, min(3.5, H - 1.2)), 0.80)


# ---------------------------------------------------------------------------
# 5. Open-plan office with glass conference corner & fabric cubicles
# ---------------------------------------------------------------------------

def build_open_plan_office(
    rng: np.random.Generator, fs: int, seed: int, **_kw
) -> tuple[EnvironmentScene, PlacementHints]:
    L = float(rng.uniform(14.0, 24.0))
    W = float(rng.uniform(10.5, 17.5))
    H = float(rng.uniform(2.8, 3.6))
    poly = _rect_poly(L, W)

    rm = RoleMaterials(rng)
    floor_name, floor_mat = rm.material(
        "floor",
        {"commercial_carpet": 0.65, "db:carpet_tufted_9.5mm": 0.25, "vinyl_tile": 0.10},
        scattering=(0.20, 0.45),
    )
    ceil_name, ceil_mat = rm.material(
        "ceiling",
        {"acoustic_ceiling_tile": 0.70, "db:ceiling_fibre_absorber": 0.20, "db:ceiling_fissured_tile": 0.10},
        scattering=(0.20, 0.35),
    )
    wall_name = rm.pick_name(
        "wall",
        {"furnished_drywall": 0.45, "gypsum_drywall": 0.30, "db:plasterboard": 0.15, "db:wooden_lining": 0.10},
    )
    rm.record("window_wall", "glass_storefront")
    rm.record("south", "glass_storefront")
    for side in ("east", "north", "west"):
        rm.record(side, wall_name)

    wall_mats = [
        ("glass", "glass_storefront", make_material("glass_storefront", rng, (0.15, 0.32))),
        ("wall", wall_name, make_material(wall_name, rng, (0.30, 0.55))),
        ("wall", wall_name, make_material(wall_name, rng, (0.30, 0.55))),
        ("wall", wall_name, make_material(wall_name, rng, (0.30, 0.55))),
    ]
    room, wall_tags = build_extruded_room(
        poly,
        H,
        wall_mats,
        floor_spec=(floor_name, floor_mat),
        ceiling_spec=(ceil_name, ceil_mat),
        fs=fs,
        max_order=2,
        ray_tracing=False,
        wall_names=["south", "east", "north", "west"],
    )

    obstacles: list[ObstacleSpec] = []
    conf_l = float(rng.uniform(4.4, min(5.8, 0.35 * L)))
    conf_w = float(rng.uniform(3.8, min(4.8, 0.42 * W)))
    cx0 = L - conf_l
    cy0 = W - conf_w
    g_thick = 0.10
    glass_mat = make_material("glass_partition", rng, (0.10, 0.25))
    rm.record("conference_glass", "glass_partition")

    conf_west = OrientedBox(
        name="conference_glass_west",
        kind="partition",
        center=(cx0, cy0 + 0.5 * (conf_w - 0.02), 0.5 * H),
        size=(g_thick, conf_w - 0.02, H - 0.004),
        material_name="glass_partition",
    )
    append_obstacle_to_room(room, conf_west, glass_mat, wall_tags, obstacles)

    door_w = 1.15
    south_glass_len = conf_l - door_w - 0.20
    if south_glass_len > 0.6:
        conf_south = OrientedBox(
            name="conference_glass_south",
            kind="partition",
            center=(cx0 + door_w + 0.15 + 0.5 * south_glass_len, cy0, 0.5 * H),
            size=(south_glass_len, g_thick, H - 0.004),
            material_name="glass_partition",
        )
        append_obstacle_to_room(room, conf_south, glass_mat, wall_tags, obstacles)

    # Multi-part conference table + flanking chairs inside glass conference zone
    objects: list[ObjectSpec] = []
    mat_cache: dict[str, pra.Material] = {}
    desk_mat = make_material("wood_furniture", rng, (0.15, 0.35))
    mat_cache["wood_furniture"] = desk_mat
    conf_cx = cx0 + 0.52 * conf_l
    conf_cy = cy0 + 0.52 * conf_w
    if try_place_object_in_builder(
        room, poly, H, "dining_set", rng, wall_tags, obstacles, objects,
        name="conference_table_set", center_xy=(conf_cx, conf_cy), yaw_rad=0.0,
        scale=min(1.25, max(0.85, (conf_l - 1.6) / 1.45)),
        wall_margin=0.10, obstacle_margin=0.14, material_cache=mat_cache,
    ) is not None:
        rm.record("conference_table", "wood_furniture")
    else:
        ct_box = OrientedBox(
            name="conference_table",
            kind="furniture",
            center=(conf_cx, conf_cy, 0.73),
            size=(min(2.6, conf_l - 1.8), min(1.15, conf_w - 1.8), 0.06),
            material_name="wood_furniture",
        )
        rm.record("conference_table", "wood_furniture")
        append_obstacle_to_room(room, ct_box, desk_mat, wall_tags, obstacles)

    cub_h = float(rng.uniform(1.38, 1.65))
    cub_mat = make_material("cubicle_fabric_panel", rng, (0.28, 0.50))
    rm.record("cubicles", "cubicle_fabric_panel")
    rm.record("desks", "wood_furniture")

    open_x_max = cx0 - 1.6
    n_cols = 2 if open_x_max < 11.5 else 3
    n_rows = 2 if W < 13.5 else 3
    col_xs = np.linspace(2.4, max(3.0, open_x_max - 1.6), n_cols)
    row_ys = np.linspace(2.4, W - 2.4, n_rows)
    cub_len = min(2.8, max(1.6, (open_x_max - 2.0) / max(n_cols, 1) - 1.5))

    c_idx = 0
    for ry in row_ys:
        for rx in col_xs:
            # X spine divider
            panel = OrientedBox(
                name=f"cubicle_panel_{c_idx}",
                kind="cubicle",
                center=(float(rx), float(ry), 0.002 + 0.5 * cub_h),
                size=(cub_len, 0.10, cub_h),
                material_name="cubicle_fabric_panel",
            )
            append_obstacle_to_room(room, panel, cub_mat, wall_tags, obstacles)
            # Perpendicular Y wing divider (3 mm gap prevents coplanar faces)
            wing_len = min(1.35, 0.55 * cub_len)
            wing = OrientedBox(
                name=f"cubicle_wing_{c_idx}",
                kind="cubicle",
                center=(float(rx), float(ry) + 0.053 + 0.5 * wing_len, 0.002 + 0.5 * cub_h),
                size=(0.10, wing_len, cub_h),
                material_name="cubicle_fabric_panel",
            )
            append_obstacle_to_room(room, wing, cub_mat, wall_tags, obstacles)
            # Elevated open-bottom desk slab beside the spine (3 mm gap)
            desk_w = min(0.72, 0.45 * wing_len)
            desk = OrientedBox(
                name=f"cubicle_desk_{c_idx}",
                kind="furniture",
                center=(float(rx) + 0.053 + 0.48 * (0.5 * cub_len), float(ry) + 0.053 + 0.5 * desk_w, 0.725),
                size=(0.46 * cub_len, desk_w, 0.05),
                material_name="wood_furniture",
            )
            append_obstacle_to_room(room, desk, desk_mat, wall_tags, obstacles)
            c_idx += 1

    # Add realistic office greenery and standing occupants collision-free
    for p_i in range(2):
        if try_place_object_in_builder(
            room, poly, H, "potted_plant", rng, wall_tags, obstacles, objects,
            name=f"office_plant_{p_i}", wall_margin=0.25, obstacle_margin=0.35, material_cache=mat_cache,
        ) is not None:
            rm.record("plants", "foliage_canopy")
    for h_i in range(2):
        if try_place_object_in_builder(
            room, poly, H, "human_standing", rng, wall_tags, obstacles, objects,
            name=f"office_occupant_{h_i}", wall_margin=0.45, obstacle_margin=0.40, material_cache=mat_cache,
        ) is not None:
            rm.record("occupants", "clothed_human")

    scene = _finalize_scene(
        ENV_INFOS["open_plan_office"], seed, fs, poly, H, room, wall_tags, obstacles, rm.used,
        extra={"n_objects": len(objects)}, objects=objects,
    )
    return scene, PlacementHints(0.50, (0.9, min(1.85, H - 0.5)), (0.85, min(1.80, H - 0.5)), 0.60)


# ---------------------------------------------------------------------------
# 6. Retail / supermarket with shelving gondolas & checkouts
# ---------------------------------------------------------------------------

def build_retail_supermarket(
    rng: np.random.Generator, fs: int, seed: int, **_kw
) -> tuple[EnvironmentScene, PlacementHints]:
    L = float(rng.uniform(19.0, 34.0))
    W = float(rng.uniform(13.5, 22.0))
    H = float(rng.uniform(3.8, 5.6))
    poly = _rect_poly(L, W)

    rm = RoleMaterials(rng)
    floor_name, floor_mat = rm.material(
        "floor",
        {"terrazzo_floor": 0.45, "vinyl_tile": 0.35, "db:ceramic_tiles": 0.20},
        scattering=(0.15, 0.35),
    )
    ceil_name, ceil_mat = rm.material(
        "ceiling",
        {"retail_acoustic_deck": 0.40, "acoustic_ceiling_tile": 0.35, "corrugated_metal_roof": 0.25},
        scattering=(0.20, 0.45),
    )
    wall_name = rm.pick_name("wall", {"gypsum_drywall": 0.45, "painted_cmu_block": 0.35, "db:plasterboard": 0.20})
    rm.record("storefront", "glass_storefront")
    for side in ("south", "east", "north"):
        rm.record(side, wall_name)
    rm.record("west", "glass_storefront")

    wall_mats = [
        ("wall", wall_name, make_material(wall_name, rng, (0.20, 0.40))),
        ("wall", wall_name, make_material(wall_name, rng, (0.20, 0.40))),
        ("wall", wall_name, make_material(wall_name, rng, (0.20, 0.40))),
        ("glass", "glass_storefront", make_material("glass_storefront", rng, (0.10, 0.25))),
    ]
    room, wall_tags = build_extruded_room(
        poly,
        H,
        wall_mats,
        floor_spec=(floor_name, floor_mat),
        ceiling_spec=(ceil_name, ceil_mat),
        fs=fs,
        max_order=2,
        ray_tracing=False,
        wall_names=["south", "east", "north", "west"],
    )

    obstacles: list[ObstacleSpec] = []
    shelf_mat = make_material("retail_stocked_shelf", rng, (0.35, 0.60))
    rm.record("shelves", "retail_stocked_shelf")

    n_rows = max(4, int((W - 3.6) // 3.4))
    shelf_h = float(rng.uniform(2.0, 2.38))
    shelf_w = float(rng.uniform(1.05, 1.25))
    front_zone = 5.8
    rear_margin = 2.4
    shelf_len = max(6.0, L - front_zone - rear_margin)
    ys = np.linspace(2.2, W - 2.2, n_rows)

    # Split gondolas with a realistic mid-store cross-aisle when long enough
    if shelf_len >= 12.0:
        cross_w = 2.6
        seg_len = 0.5 * (shelf_len - cross_w)
        cx_a = front_zone + 0.5 * seg_len
        cx_b = front_zone + seg_len + cross_w + 0.5 * seg_len
        seg_specs = [("a", cx_a, seg_len), ("b", cx_b, seg_len)]
    else:
        seg_specs = [("a", front_zone + 0.5 * shelf_len, shelf_len)]

    for i, cy in enumerate(ys):
        for tag, scx, slen in seg_specs:
            gondola = OrientedBox(
                name=f"shelf_gondola_{i}_{tag}",
                kind="shelf",
                center=(scx, float(cy), 0.002 + 0.5 * shelf_h),
                size=(slen, shelf_w, shelf_h),
                material_name="retail_stocked_shelf",
            )
            append_obstacle_to_room(room, gondola, shelf_mat, wall_tags, obstacles)

    chk_mat = make_material("laminate_countertop", rng, (0.15, 0.35))
    rm.record("checkouts", "laminate_countertop")
    n_chk = max(3, int(W // 3.8))
    chk_ys = np.linspace(2.4, W - 2.4, n_chk)
    for i, cy in enumerate(chk_ys):
        chk = OrientedBox(
            name=f"checkout_counter_{i}",
            kind="counter",
            center=(2.6, float(cy), 0.002 + 0.47),
            size=(2.1, 0.78, 0.94),
            material_name="laminate_countertop",
        )
        append_obstacle_to_room(room, chk, chk_mat, wall_tags, obstacles)

    scene = _finalize_scene(
        ENV_INFOS["retail_supermarket"], seed, fs, poly, H, room, wall_tags, obstacles, rm.used
    )
    return scene, PlacementHints(0.60, (0.9, min(1.95, H - 0.6)), (0.7, min(2.1, H - 0.6)), 0.70)


# ---------------------------------------------------------------------------
# 7. Underground parking deck with concrete pillar grid & parked vehicles
# ---------------------------------------------------------------------------

def build_parking_deck_pillars(
    rng: np.random.Generator, fs: int, seed: int, **_kw
) -> tuple[EnvironmentScene, PlacementHints]:
    L = float(rng.uniform(26.0, 44.0))
    W = float(rng.uniform(17.0, 26.0))
    H = float(rng.uniform(2.6, 3.5))
    poly = _rect_poly(L, W)

    rm = RoleMaterials(rng)
    floor_name, floor_mat = rm.material(
        "floor",
        {"parking_concrete_slab": 0.75, "db:concrete_floor": 0.25},
        scattering=(0.20, 0.45),
    )
    ceil_name, ceil_mat = rm.material(
        "ceiling",
        {"parking_concrete_slab": 0.75, "corrugated_metal_roof": 0.25},
        scattering=(0.20, 0.45),
    )
    wall_name = rm.pick_name(
        "wall",
        {"parking_concrete_slab": 0.60, "painted_cmu_block": 0.25, "db:rough_concrete": 0.15},
    )
    for side in ("south", "east", "north", "west"):
        rm.record(side, wall_name)
    wall_mats = [
        ("wall", wall_name, make_material(wall_name, rng, (0.22, 0.48)))
        for _ in range(4)
    ]
    room, wall_tags = build_extruded_room(
        poly,
        H,
        wall_mats,
        floor_spec=(floor_name, floor_mat),
        ceiling_spec=(ceil_name, ceil_mat),
        fs=fs,
        max_order=2,
        ray_tracing=False,
        wall_names=["south", "east", "north", "west"],
    )

    obstacles: list[ObstacleSpec] = []
    pillar_mat = make_material("parking_concrete_slab", rng, (0.25, 0.45))
    rm.record("pillars", "parking_concrete_slab")

    n_px = 3 if L < 35.0 else 4
    p_w = float(rng.uniform(0.55, 0.72))
    pxs = np.linspace(5.5, L - 5.5, n_px)
    pys = [5.6, W - 5.6]
    p_idx = 0
    for py in pys:
        for px in pxs:
            pil = OrientedBox(
                name=f"concrete_pillar_{p_idx}",
                kind="pillar",
                center=(float(px), float(py), 0.5 * H),
                size=(p_w, p_w, H - 0.004),
                material_name="parking_concrete_slab",
            )
            append_obstacle_to_room(room, pil, pillar_mat, wall_tags, obstacles)
            p_idx += 1

    # Shallow ceiling drop beams along pillar lines to break 18 ms floor-ceiling flutter
    for b_i, px in enumerate(pxs):
        beam = OrientedBox(
            name=f"ceiling_drop_beam_{b_i}",
            kind="baffle",
            center=(float(px), 0.5 * W, H - 0.004 - 0.16),
            size=(0.40, W - 0.08, 0.32),
            material_name="parking_concrete_slab",
        )
        append_obstacle_to_room(room, beam, pillar_mat, wall_tags, obstacles)

    objects: list[ObjectSpec] = []
    mat_cache: dict[str, pra.Material] = {
        "vehicle_body_metal": make_material("vehicle_body_metal", rng, (0.20, 0.40)),
    }
    rm.record("vehicles", "vehicle_body_metal")
    bay_xs = np.linspace(3.0, L - 3.0, max(5, int(L // 4.5)))
    car_candidates = [(float(bx), 2.7, np.pi / 2.0) for bx in bay_xs] + [
        (float(bx), W - 2.7, -np.pi / 2.0) for bx in bay_xs
    ]
    if W >= 22.0:
        car_candidates += [(float(bx), 0.5 * W, np.pi / 2.0) for bx in bay_xs[::2]]
    rng.shuffle(car_candidates)
    n_cars_target = int(rng.integers(7, 11))
    v_idx = 0
    for bx, by, base_yaw in car_candidates:
        if v_idx >= n_cars_target:
            break
        yaw = base_yaw + float(rng.uniform(-0.08, 0.08))
        car_scale = float(rng.uniform(0.94, min(1.08, (H - 0.65) / 1.48)))
        if try_place_object_in_builder(
            room, poly, H, "parked_car", rng, wall_tags, obstacles, objects,
            name=f"parked_vehicle_{v_idx}", center_xy=(bx, by), yaw_rad=yaw,
            scale=car_scale, wall_margin=0.25, obstacle_margin=0.55,
            material_cache=mat_cache,
        ) is not None:
            v_idx += 1

    scene = _finalize_scene(
        ENV_INFOS["parking_deck_pillars"],
        seed,
        fs,
        poly,
        H,
        room,
        wall_tags,
        obstacles,
        rm.used,
        extra={"n_pillars": p_idx, "n_vehicles": v_idx, "n_objects": len(objects)},
        objects=objects,
    )
    return scene, PlacementHints(0.80, (1.0, min(2.0, H - 0.45)), (0.6, min(2.1, H - 0.45)), 0.85)


# ---------------------------------------------------------------------------
# 8. Subway / transit concourse (long hard hall + colonnade + kiosk + portal)
# ---------------------------------------------------------------------------

def build_transit_concourse(
    rng: np.random.Generator, fs: int, seed: int, **_kw
) -> tuple[EnvironmentScene, PlacementHints]:
    L = float(rng.uniform(32.0, 52.0))
    W = float(rng.uniform(10.5, 17.0))
    H = float(rng.uniform(4.2, 6.8))
    poly = _rect_poly(L, W)

    rm = RoleMaterials(rng)
    floor_name, floor_mat = rm.material(
        "floor",
        {"terrazzo_floor": 0.55, "parking_concrete_slab": 0.30, "db:concrete_floor": 0.15},
        scattering=(0.15, 0.35),
    )
    ceil_name, ceil_mat = rm.material(
        "ceiling",
        {"parking_concrete_slab": 0.45, "transit_ceiling_baffle": 0.35, "corrugated_metal_roof": 0.20},
        scattering=(0.20, 0.45),
    )
    side_wall = rm.pick_name(
        "wall",
        {"corridor_painted_block": 0.50, "glazed_ceramic_tile": 0.30, "painted_cmu_block": 0.20},
    )
    both_open = bool(rng.random() < 0.45)
    east_name = rm.record("east", "open_tunnel_portal")
    west_name = rm.record("west", "open_tunnel_portal" if both_open else side_wall)
    rm.record("north", side_wall)
    rm.record("south", side_wall)

    wall_mats = [
        ("wall", side_wall, make_material(side_wall, rng, (0.18, 0.40))),
        ("open_portal", east_name, make_material(east_name, rng)),
        ("wall", side_wall, make_material(side_wall, rng, (0.18, 0.40))),
        ("open_portal" if both_open else "wall", west_name, make_material(west_name, rng, (0.18, 0.40))),
    ]
    room, wall_tags = build_extruded_room(
        poly,
        H,
        wall_mats,
        floor_spec=(floor_name, floor_mat),
        ceiling_spec=(ceil_name, ceil_mat),
        fs=fs,
        max_order=2,
        ray_tracing=False,
        wall_names=["south", "east", "north", "west"],
    )

    obstacles: list[ObstacleSpec] = []
    col_name = rm.pick_name("columns", {"glazed_ceramic_tile": 0.55, "corridor_painted_block": 0.45})
    col_mat = make_material(col_name, rng, (0.20, 0.40))

    n_cols = 4 if L < 42.0 else 6
    col_w = float(rng.uniform(0.75, 1.05))
    cxs = np.linspace(6.5, L - 6.5, n_cols)
    for i, cx in enumerate(cxs):
        col = OrientedBox(
            name=f"station_column_{i}",
            kind="pillar",
            center=(float(cx), 0.5 * W, 0.5 * H),
            size=(col_w, col_w, H - 0.004),
            material_name=col_name,
        )
        append_obstacle_to_room(room, col, col_mat, wall_tags, obstacles)

    # Relocate kiosk flush against north wall away from the open west train tunnel portal
    k_l, k_w, k_h = 3.4, 2.0, min(2.7, H - 1.0)
    kiosk = OrientedBox(
        name="ticket_kiosk",
        kind="kiosk",
        center=(0.32 * L, W - 0.02 - 0.5 * k_w, 0.002 + 0.5 * k_h),
        size=(k_l, k_w, k_h),
        material_name="glass_partition",
    )
    rm.record("kiosk", "glass_partition")
    append_obstacle_to_room(
        room, kiosk, make_material("glass_partition", rng, (0.15, 0.30)), wall_tags, obstacles
    )

    scene = _finalize_scene(
        ENV_INFOS["transit_concourse"], seed, fs, poly, H, room, wall_tags, obstacles, rm.used
    )
    return scene, PlacementHints(0.75, (1.2, min(3.2, H - 0.8)), (0.8, min(3.0, H - 0.8)), 0.80)


# ---------------------------------------------------------------------------
# 9. Vertical stairwell / multi-level atrium shaft (staggered landings)
# ---------------------------------------------------------------------------

def build_stairwell_atrium(
    rng: np.random.Generator, fs: int, seed: int, **_kw
) -> tuple[EnvironmentScene, PlacementHints]:
    L = float(rng.uniform(5.2, 8.8))
    W = float(rng.uniform(4.0, 6.8))
    n_levels = int(rng.choice([3, 4]))
    floor_to_floor = float(rng.uniform(2.9, 3.6))
    H = (n_levels + 1) * floor_to_floor
    poly = _rect_poly(L, W)

    rm = RoleMaterials(rng)
    # Mix bare concrete/CMU (~40%) with painted block/slab so stairwell covers 1.8–3.5 s
    floor_name, floor_mat = rm.material(
        "floor",
        {"poured_concrete": 0.40, "parking_concrete_slab": 0.35, "terrazzo_floor": 0.25},
        scattering=(0.18, 0.38),
    )
    ceil_name, ceil_mat = rm.material(
        "ceiling",
        {"poured_concrete": 0.35, "parking_concrete_slab": 0.40, "corridor_painted_block": 0.25},
        scattering=(0.18, 0.38),
    )
    wall_name = rm.pick_name(
        "wall",
        {"corridor_painted_block": 0.45, "painted_cmu_block": 0.55},
    )
    for side in ("south", "east", "north", "west"):
        rm.record(side, wall_name)
    wall_mats = [
        ("wall", wall_name, make_material(wall_name, rng, (0.20, 0.42)))
        for _ in range(4)
    ]
    room, wall_tags = build_extruded_room(
        poly,
        H,
        wall_mats,
        floor_spec=(floor_name, floor_mat),
        ceiling_spec=(ceil_name, ceil_mat),
        fs=fs,
        max_order=2,
        ray_tracing=False,
        wall_names=["south", "east", "north", "west"],
    )

    obstacles: list[ObstacleSpec] = []
    slab_mat = make_material("parking_concrete_slab", rng, (0.22, 0.45))
    rm.record("landings", "parking_concrete_slab")
    slab_t = 0.22
    # Narrower landings (0.36-0.44 * L) open a realistic central shaft/well
    slab_l = float(rng.uniform(0.36, 0.44)) * L
    slab_w = W - 0.85

    # Ground floor is always walkable level 0; each landing top is a walkable upper level.
    support_surfaces: list[tuple[np.ndarray, float, float]] = [
        (poly.copy(), 0.75, min(2.05, floor_to_floor - 0.55)),
    ]

    for lvl in range(n_levels):
        z_lvl = (lvl + 1) * floor_to_floor
        if lvl % 2 == 0:
            cx = 0.02 + 0.5 * slab_l
        else:
            cx = L - 0.02 - 0.5 * slab_l
        slab = OrientedBox(
            name=f"landing_slab_{lvl + 1}",
            kind="baffle",
            center=(cx, 0.02 + 0.5 * slab_w, z_lvl),
            size=(slab_l, slab_w, slab_t),
            material_name="parking_concrete_slab",
        )
        slab_spec = append_obstacle_to_room(room, slab, slab_mat, wall_tags, obstacles)
        if slab_spec.footprint_xy is not None:
            z_top = float(slab_spec.z_range[1])
            support_surfaces.append(
                (slab_spec.footprint_xy.copy(), z_top + 0.70, min(z_top + 1.95, H - 0.60))
            )

        # Intermediate mid-flight step/diffuser block across the open shaft to break 18 ms slap flutter
        z_mid = (lvl + 0.5) * floor_to_floor
        flight_l = max(0.85, (L - 2.0 * slab_l) + 0.35)
        flight_w = min(1.35, 0.36 * W)
        flight_y = (0.04 + 0.5 * flight_w) if lvl % 2 == 0 else (slab_w - 0.5 * flight_w - 0.04)
        flight_box = OrientedBox(
            name=f"stair_flight_block_{lvl + 1}",
            kind="baffle",
            center=(0.5 * L, flight_y, z_mid),
            size=(flight_l, flight_w, 0.24),
            material_name="parking_concrete_slab",
        )
        append_obstacle_to_room(room, flight_box, slab_mat, wall_tags, obstacles)

    scene = _finalize_scene(
        ENV_INFOS["stairwell_atrium"],
        seed,
        fs,
        poly,
        H,
        room,
        wall_tags,
        obstacles,
        rm.used,
        extra={"n_landings": n_levels, "floor_to_floor_m": round(floor_to_floor, 2)},
    )
    return scene, PlacementHints(
        0.50,
        (0.9, floor_to_floor - 0.5),
        (0.75, H - 1.2),
        0.65,
        support_surfaces=support_surfaces,
    )


# ---------------------------------------------------------------------------
# 10. Urban street canyon / loading dock (semi-outdoor, ray-traced, robot-safe!)
# ---------------------------------------------------------------------------

def build_urban_street_canyon(
    rng: np.random.Generator, fs: int, seed: int, **_kw
) -> tuple[EnvironmentScene, PlacementHints]:
    L = float(rng.uniform(26.0, 48.0))
    W = float(rng.uniform(12.0, 20.0))
    H = float(rng.uniform(14.0, 24.0))
    poly = _rect_poly(L, W)

    rm = RoleMaterials(rng)
    floor_name, floor_mat = rm.material(
        "floor",
        {"asphalt_concrete": 0.65, "db:concrete_floor": 0.35},
        scattering=(0.15, 0.35),
        jitter=0.15,
    )
    facade_n = rm.pick_name(
        "north",
        {
            "brick_concrete_facade": 0.45,
            "db:brickwork": 0.25,
            "metal_warehouse_siding": 0.15,
            "db:rough_concrete": 0.15,
        },
    )
    facade_s = rm.pick_name(
        "south",
        {
            "brick_concrete_facade": 0.40,
            "glass_storefront": 0.25,
            "db:brickwork": 0.20,
            "db:rough_concrete": 0.15,
        },
    )
    has_back_wall = bool(rng.random() < 0.55)
    west_name = rm.record("west", facade_n if has_back_wall else "anechoic_sky_open")
    east_name = rm.record("east", "anechoic_sky_open")
    rm.record("ceiling", "anechoic_sky_open")

    wall_mats = [
        ("facade", facade_s, make_material(facade_s, rng, (0.20, 0.45), jitter=0.15)),
        ("open_sky", east_name, make_material(east_name, rng)),
        ("facade", facade_n, make_material(facade_n, rng, (0.20, 0.45), jitter=0.15)),
        (
            "facade" if has_back_wall else "open_sky",
            west_name,
            make_material(west_name, rng, (0.20, 0.45), jitter=0.15)
            if has_back_wall
            else make_material(west_name, rng),
        ),
    ]
    room, wall_tags = build_extruded_room(
        poly,
        H,
        wall_mats,
        floor_spec=(floor_name, floor_mat),
        ceiling_spec=("anechoic_sky_open", make_material("anechoic_sky_open", rng)),
        fs=fs,
        max_order=2,
        ray_tracing=False,
        is_semi_outdoor=True,
        wall_names=["south", "east", "north", "west"],
    )

    obstacles: list[ObstacleSpec] = []
    can_l = float(rng.uniform(8.0, min(14.0, 0.42 * L)))
    can_d = float(rng.uniform(3.2, 4.4))
    can_z = float(rng.uniform(3.7, 4.4))
    can_cx = float(rng.uniform(0.5 * can_l + 1.5, L - 0.5 * can_l - 1.5))
    canopy = OrientedBox(
        name="loading_dock_canopy",
        kind="canopy",
        center=(can_cx, W - 0.02 - 0.5 * can_d, can_z),
        size=(can_l, can_d, 0.24),
        material_name="metal_canopy_awning",
    )
    rm.record("canopy", "metal_canopy_awning")
    append_obstacle_to_room(
        room, canopy, make_material("metal_canopy_awning", rng, (0.15, 0.35)), wall_tags, obstacles
    )

    trk_l = float(rng.uniform(6.0, 8.4))
    trk_w = float(rng.uniform(2.3, 2.5))
    trk_h = float(rng.uniform(2.6, 3.1))
    trk_z0 = 0.35
    trk_cx = float(rng.uniform(0.5 * trk_l + 2.5, L - 0.5 * trk_l - 2.5))
    trk_cy = float(rng.uniform(2.6, min(4.2, 0.35 * W)))
    trk_yaw = float(rng.uniform(-0.10, 0.10))
    truck = OrientedBox(
        name="delivery_truck",
        kind="vehicle",
        center=(trk_cx, trk_cy, trk_z0 + 0.5 * trk_h),
        size=(trk_l, trk_w, trk_h),
        yaw_rad=trk_yaw,
        material_name="vehicle_body_metal",
    )
    rm.record("truck", "vehicle_body_metal")
    truck_mat = make_material("vehicle_body_metal", rng, (0.15, 0.35))
    append_obstacle_to_room(room, truck, truck_mat, wall_tags, obstacles)

    # Curb-parked multi-part vehicles & sidewalk pedestrians for realistic street scattering
    objects: list[ObjectSpec] = []
    mat_cache: dict[str, pra.Material] = {"vehicle_body_metal": truck_mat}
    for c_i, c_frac in enumerate((0.28, 0.72)):
        car_cx = c_frac * L
        car_cy = W - 2.1
        try_place_object_in_builder(
            room, poly, H, "parked_car", rng, wall_tags, obstacles, objects,
            name=f"street_car_{c_i}", center_xy=(car_cx, car_cy),
            yaw_rad=float(rng.uniform(-0.05, 0.05)),
            wall_margin=0.30, obstacle_margin=0.85, material_cache=mat_cache,
        )
    for h_i in range(2):
        if try_place_object_in_builder(
            room, poly, H, "human_standing", rng, wall_tags, obstacles, objects,
            name=f"street_pedestrian_{h_i}", wall_margin=0.60, obstacle_margin=0.55,
            material_cache=mat_cache,
        ) is not None:
            rm.record("occupants", "clothed_human")

    scene = _finalize_scene(
        ENV_INFOS["urban_street_canyon"],
        seed,
        fs,
        poly,
        H,
        room,
        wall_tags,
        obstacles,
        rm.used,
        extra={"has_back_facade": has_back_wall, "n_objects": len(objects)},
        objects=objects,
    )
    return scene, PlacementHints(1.2, (1.1, 2.2), (0.6, 2.4), 1.0)


def build_suburban_campus_courtyard(
    rng: np.random.Generator, fs: int, seed: int, **_kw
) -> tuple[EnvironmentScene, PlacementHints]:
    L = float(rng.uniform(18.0, 32.0))
    W = float(rng.uniform(14.0, 24.0))
    H = float(rng.uniform(10.0, 14.0))
    poly = _rect_poly(L, W)

    rm = RoleMaterials(rng)
    floor_name, floor_mat = rm.material(
        "floor",
        {"gravel_yard": 0.45, "asphalt_concrete": 0.35, "db:concrete_floor": 0.20},
        scattering=(0.20, 0.45),
    )
    facade_name = rm.pick_name(
        "facade", {"brick_concrete_facade": 0.55, "db:brickwork": 0.25, "glass_storefront": 0.20}
    )
    two_facades = bool(rng.random() < 0.45)
    rm.record("north", facade_name)
    rm.record("west", facade_name if two_facades else "anechoic_sky_open")
    rm.record("south", "anechoic_sky_open")
    rm.record("east", "anechoic_sky_open")
    rm.record("ceiling", "anechoic_sky_open")

    wall_mats = [
        ("open_sky", "anechoic_sky_open", make_material("anechoic_sky_open", rng)),
        ("open_sky", "anechoic_sky_open", make_material("anechoic_sky_open", rng)),
        ("facade", facade_name, make_material(facade_name, rng, (0.20, 0.45))),
        ("facade" if two_facades else "open_sky",
         facade_name if two_facades else "anechoic_sky_open",
         make_material(facade_name if two_facades else "anechoic_sky_open", rng, (0.20, 0.45))),
    ]
    room, wall_tags = build_extruded_room(
        poly, H, wall_mats,
        floor_spec=(floor_name, floor_mat),
        ceiling_spec=("anechoic_sky_open", make_material("anechoic_sky_open", rng)),
        fs=fs, max_order=2, ray_tracing=False, is_semi_outdoor=True,
        wall_names=["south", "east", "north", "west"],
    )

    obstacles: list[ObstacleSpec] = []
    objects: list[ObjectSpec] = []
    planter_mat = make_material("painted_cmu_block", rng, (0.25, 0.50))
    bench_mat = make_material("wood_furniture", rng, (0.20, 0.40))
    mat_cache: dict[str, pra.Material] = {
        "painted_cmu_block": planter_mat,
        "wood_furniture": bench_mat,
    }
    rm.record("planters", "painted_cmu_block")
    rm.record("benches", "wood_furniture")
    rm.record("trees", "foliage_canopy")

    for i, frac in enumerate((0.30, 0.68)):
        px = frac * L
        py = W - 2.6 if i == 0 else 4.2
        planter = OrientedBox(
            name=f"courtyard_planter_{i}", kind="furniture",
            center=(px, py, 0.002 + 0.30), size=(2.6, 1.4, 0.60),
            material_name="painted_cmu_block",
        )
        append_obstacle_to_room(room, planter, planter_mat, wall_tags, obstacles)
        try_place_object_in_builder(
            room, poly, H, "park_bench", rng, wall_tags, obstacles, objects,
            name=f"courtyard_bench_{i}",
            center_xy=(px, py + (1.65 if i == 1 else -1.65)),
            yaw_rad=(0.0 if i == 1 else np.pi),
            wall_margin=0.40, obstacle_margin=0.18, material_cache=mat_cache,
        )

    # Multi-part shade tree (octagonal timber trunk + wide overhead octagonal foliage canopy)
    try_place_object_in_builder(
        room, poly, H, "courtyard_tree", rng, wall_tags, obstacles, objects,
        name="courtyard_tree_0", center_xy=(0.50 * L, 0.50 * W), yaw_rad=0.0,
        wall_margin=1.2, obstacle_margin=0.35, material_cache=mat_cache,
    )
    for h_i in range(2):
        if try_place_object_in_builder(
            room, poly, H, "human_standing", rng, wall_tags, obstacles, objects,
            name=f"courtyard_person_{h_i}", wall_margin=1.0, obstacle_margin=0.55,
            material_cache=mat_cache,
        ) is not None:
            rm.record("occupants", "clothed_human")

    scene = _finalize_scene(
        ENV_INFOS["suburban_campus_courtyard"], seed, fs, poly, H, room, wall_tags, obstacles, rm.used,
        extra={"n_facades": 2 if two_facades else 1, "n_objects": len(objects)},
        objects=objects,
    )
    return scene, PlacementHints(2.0, (1.1, 2.2), (0.6, 2.2), 1.0)


def build_loading_bay_threshold(
    rng: np.random.Generator, fs: int, seed: int, **_kw
) -> tuple[EnvironmentScene, PlacementHints]:
    L_bay = float(rng.uniform(8.0, 12.0))
    L_apron = float(rng.uniform(10.0, 14.0))
    L = L_bay + L_apron
    W = float(rng.uniform(8.5, 12.0))
    H_bay = float(rng.uniform(4.2, 5.2))
    H = float(rng.uniform(9.0, 11.0))
    poly = _rect_poly(L, W)

    rm = RoleMaterials(rng)
    floor_name, floor_mat = rm.material(
        "floor", {"asphalt_concrete": 0.55, "industrial_concrete_floor": 0.45},
        scattering=(0.20, 0.45),
    )
    bay_wall = rm.pick_name("bay_wall", {"painted_cmu_block": 0.65, "db:rough_concrete": 0.35})
    rm.record("west", bay_wall)
    rm.record("south", bay_wall)
    rm.record("north", bay_wall)
    rm.record("east", "anechoic_sky_open")
    rm.record("ceiling", "anechoic_sky_open")

    wall_mats = [
        ("facade", bay_wall, make_material(bay_wall, rng, (0.25, 0.50))),
        ("open_sky", "anechoic_sky_open", make_material("anechoic_sky_open", rng)),
        ("facade", bay_wall, make_material(bay_wall, rng, (0.25, 0.50))),
        ("facade", bay_wall, make_material(bay_wall, rng, (0.25, 0.50))),
    ]
    room, wall_tags = build_extruded_room(
        poly, H, wall_mats,
        floor_spec=(floor_name, floor_mat),
        ceiling_spec=("anechoic_sky_open", make_material("anechoic_sky_open", rng)),
        fs=fs, max_order=2, ray_tracing=False, is_semi_outdoor=True,
        wall_names=["south", "east", "north", "west"],
    )

    obstacles: list[ObstacleSpec] = []
    cmu_mat = make_material(bay_wall, rng, (0.25, 0.50))
    roof_mat = make_material("corrugated_metal_roof", rng, (0.25, 0.50))
    rm.record("bay_roof", "corrugated_metal_roof")

    # Indoor bay roof slab (z = H_bay .. H_bay + 0.25)
    roof_slab = OrientedBox(
        name="loading_bay_roof", kind="canopy",
        center=(0.5 * L_bay, 0.5 * W, H_bay + 0.125),
        size=(L_bay - 0.04, W - 0.04, 0.25),
        material_name="corrugated_metal_roof",
    )
    append_obstacle_to_room(room, roof_slab, roof_mat, wall_tags, obstacles)

    # Bay door jambs + lintel at x = L_bay (opening width 3.6 - 4.4 m)
    door_w = float(rng.uniform(3.6, min(4.4, W - 2.4)))
    jamb_w = 0.5 * (W - door_w) - 0.04
    door_h = min(3.4, H_bay - 0.45)
    if jamb_w > 0.35:
        for j_i, jy in enumerate((0.02 + 0.5 * jamb_w, W - 0.02 - 0.5 * jamb_w)):
            jamb = OrientedBox(
                name=f"bay_jamb_{j_i}", kind="partition",
                center=(L_bay - 0.14, jy, 0.002 + 0.5 * (H_bay - 0.01)),
                size=(0.24, jamb_w, H_bay - 0.01),
                material_name=bay_wall,
            )
            append_obstacle_to_room(room, jamb, cmu_mat, wall_tags, obstacles)
    lintel_h = H_bay - door_h - 0.02
    if lintel_h > 0.2:
        lintel = OrientedBox(
            name="bay_lintel", kind="partition",
            center=(L_bay - 0.14, 0.5 * W, door_h + 0.5 * lintel_h),
            size=(0.24, door_w, lintel_h),
            material_name=bay_wall,
        )
        append_obstacle_to_room(room, lintel, cmu_mat, wall_tags, obstacles)

    # Multi-part staging pallets, pallet rack, apron vehicle, and dock worker
    objects: list[ObjectSpec] = []
    mat_cache: dict[str, pra.Material] = {}
    if try_place_object_in_builder(
        room, poly, H, "pallet_stack", rng, wall_tags, obstacles, objects,
        name="bay_pallet_0", center_xy=(2.4, 2.0), yaw_rad=0.0,
        wall_margin=0.35, obstacle_margin=0.25, material_cache=mat_cache,
    ) is not None:
        rm.record("pallets", "cardboard_boxes")
    if try_place_object_in_builder(
        room, poly, H, "pallet_rack", rng, wall_tags, obstacles, objects,
        name="bay_rack_0", center_xy=(2.6, W - 1.3), yaw_rad=0.0,
        wall_margin=0.35, obstacle_margin=0.30, material_cache=mat_cache,
    ) is not None:
        rm.record("pallet_rack", "painted_steel_rack")
    if try_place_object_in_builder(
        room, poly, H, "parked_car", rng, wall_tags, obstacles, objects,
        name="apron_vehicle_0", center_xy=(L_bay + 0.55 * L_apron, W - 2.3), yaw_rad=0.0,
        wall_margin=0.45, obstacle_margin=0.50, material_cache=mat_cache,
    ) is not None:
        rm.record("apron_vehicle", "vehicle_body_metal")
    if try_place_object_in_builder(
        room, poly, H, "human_standing", rng, wall_tags, obstacles, objects,
        name="dock_worker_0", center_xy=(L_bay - 2.0, 0.5 * W - 1.2), yaw_rad=0.0,
        wall_margin=0.40, obstacle_margin=0.35, material_cache=mat_cache,
    ) is not None:
        rm.record("occupants", "clothed_human")

    scene = _finalize_scene(
        ENV_INFOS["loading_bay_threshold"], seed, fs, poly, H, room, wall_tags, obstacles, rm.used,
        extra={"bay_depth_m": round(L_bay, 2), "apron_depth_m": round(L_apron, 2), "n_objects": len(objects)},
        objects=objects,
    )
    return scene, PlacementHints(1.2, (1.0, min(2.4, H_bay - 0.8)), (0.6, min(2.4, H_bay - 0.8)), 0.9)


def build_bedroom_ensuite_coupled(
    rng: np.random.Generator, fs: int, seed: int, **_kw
) -> tuple[EnvironmentScene, PlacementHints]:
    L_bed = float(rng.uniform(4.2, 5.6))
    L_bath = float(rng.uniform(2.1, 2.9))
    L = L_bed + L_bath
    W = float(rng.uniform(3.8, 5.0))
    H = float(rng.uniform(2.4, 2.75))
    poly = _rect_poly(L, W)

    rm = RoleMaterials(rng)
    floor_name, floor_mat = rm.material(
        "floor",
        {"db:carpet_soft_10mm": 0.45, "commercial_carpet": 0.40, "db:carpet_tufted_9.5mm": 0.15},
        scattering=(0.15, 0.35),
    )
    ceil_name, ceil_mat = rm.material(
        "ceiling", {"db:ceiling_plasterboard": 0.65, "db:plasterboard": 0.35},
        scattering=(0.14, 0.30),
    )
    wall_name = rm.pick_name("wall", {"furnished_drywall": 0.65, "gypsum_drywall": 0.35})
    win_name = rm.pick_name("window", {"db:curtains_fabric": 0.70, "db:glass_window": 0.30})
    rm.record("south", wall_name)
    rm.record("east", "glazed_ceramic_tile")
    rm.record("north", wall_name)
    rm.record("west", win_name)

    wall_mats = [
        ("wall", wall_name, make_material(wall_name, rng, (0.18, 0.38))),
        ("wall", "glazed_ceramic_tile", make_material("glazed_ceramic_tile", rng, (0.12, 0.25))),
        ("wall", wall_name, make_material(wall_name, rng, (0.18, 0.38))),
        ("glass" if "glass" in win_name else "wall", win_name, make_material(win_name, rng, (0.15, 0.32))),
    ]
    room, wall_tags = build_extruded_room(
        poly, H, wall_mats,
        floor_spec=(floor_name, floor_mat),
        ceiling_spec=(ceil_name, ceil_mat),
        fs=fs, max_order=2, ray_tracing=False,
        wall_names=["south", "east", "north", "west"],
    )

    obstacles: list[ObstacleSpec] = []
    # Partition dividing soft bedroom from hard tiled ensuite with 0.85 m doorway
    p_mat = make_material("furnished_drywall", rng, (0.18, 0.35))
    door_w = 0.85
    door_h = min(2.08, H - 0.22)
    door_y0 = float(rng.uniform(0.6, max(0.7, W - door_w - 0.6)))
    door_y1 = door_y0 + door_w
    px = L_bed
    if door_y0 > 0.12:
        append_obstacle_to_room(
            room,
            OrientedBox(
                name="ensuite_partition_s", kind="partition",
                center=(px, 0.02 + 0.5 * (door_y0 - 0.02), 0.5 * H),
                size=(0.14, door_y0 - 0.02, H - 0.004), material_name="furnished_drywall",
            ),
            p_mat, wall_tags, obstacles,
        )
    if W - door_y1 > 0.12:
        append_obstacle_to_room(
            room,
            OrientedBox(
                name="ensuite_partition_n", kind="partition",
                center=(px, door_y1 + 0.5 * (W - 0.02 - door_y1), 0.5 * H),
                size=(0.14, W - 0.02 - door_y1, H - 0.004), material_name="furnished_drywall",
            ),
            p_mat, wall_tags, obstacles,
        )
    lintel_h = H - door_h - 0.004
    if lintel_h > 0.12:
        append_obstacle_to_room(
            room,
            OrientedBox(
                name="ensuite_door_lintel", kind="partition",
                center=(px, 0.5 * (door_y0 + door_y1), door_h + 0.5 * lintel_h),
                size=(0.14, door_w - 0.004, lintel_h), material_name="furnished_drywall",
            ),
            p_mat, wall_tags, obstacles,
        )

    # Multi-part queen bed (headboard + open-underneath mattress + 2 pillows — vacuum pucks travel cleanly underneath)
    objects: list[ObjectSpec] = []
    mat_cache: dict[str, pra.Material] = {}
    bed_cx = 1.15
    bed_cy = W - 1.05
    if try_place_object_in_builder(
        room, poly, H, "bed", rng, wall_tags, obstacles, objects,
        name="bed_queen", center_xy=(bed_cx, bed_cy), yaw_rad=0.0,
        wall_margin=0.06, obstacle_margin=0.10, material_cache=mat_cache,
    ) is not None:
        rm.record("bed", "upholstered_furniture")
    else:
        bed_l, bed_w = 2.0, 1.55
        bed = OrientedBox(
            name="bed_platform", kind="furniture",
            center=(0.12 + 0.5 * bed_l, W - 0.25 - 0.5 * bed_w, 0.18 + 0.20),
            size=(bed_l, bed_w, 0.40), material_name="upholstered_furniture",
        )
        rm.record("bed", "upholstered_furniture")
        append_obstacle_to_room(
            room, bed, make_material("upholstered_furniture", rng, (0.30, 0.55)), wall_tags, obstacles
        )

    # Bedroom reading chair & potted plant in free corner
    if try_place_object_in_builder(
        room, poly, H, "chair", rng, wall_tags, obstacles, objects,
        name="bedroom_chair_0", center_xy=(0.55, 0.55), yaw_rad=np.pi / 4.0,
        wall_margin=0.12, obstacle_margin=0.18, material_cache=mat_cache,
    ) is not None:
        rm.record("chair", "upholstered_furniture")
    if try_place_object_in_builder(
        room, poly, H, "potted_plant", rng, wall_tags, obstacles, objects,
        name="bedroom_plant_0", center_xy=(L_bed - 0.55, 0.48), yaw_rad=0.0,
        wall_margin=0.10, obstacle_margin=0.16, material_cache=mat_cache,
    ) is not None:
        rm.record("plants", "foliage_canopy")

    # Ensuite vanity counter (hard surface)
    vanity = OrientedBox(
        name="ensuite_vanity", kind="counter",
        center=(L - 0.35, W - 0.65, 0.002 + 0.44),
        size=(0.56, 1.10, 0.88), material_name="laminate_countertop",
    )
    rm.record("vanity", "laminate_countertop")
    append_obstacle_to_room(
        room, vanity, make_material("laminate_countertop", rng, (0.12, 0.28)), wall_tags, obstacles
    )

    scene = _finalize_scene(
        ENV_INFOS["bedroom_ensuite_coupled"], seed, fs, poly, H, room, wall_tags, obstacles, rm.used,
        extra={"n_objects": len(objects)}, objects=objects,
    )
    return scene, PlacementHints(0.35, (0.7, min(1.8, H - 0.4)), (0.6, min(1.9, H - 0.4)), 0.50)


def build_cafe_restaurant_dining(
    rng: np.random.Generator, fs: int, seed: int, **_kw
) -> tuple[EnvironmentScene, PlacementHints]:
    L = float(rng.uniform(10.0, 17.0))
    W = float(rng.uniform(7.5, 12.5))
    H = float(rng.uniform(3.0, 4.2))
    poly = _rect_poly(L, W)

    rm = RoleMaterials(rng)
    floor_name, floor_mat = rm.material(
        "floor", {"db:wood_16mm": 0.45, "terrazzo_floor": 0.35, "vinyl_tile": 0.20},
        scattering=(0.18, 0.38),
    )
    ceil_name, ceil_mat = rm.material(
        "ceiling", {"retail_acoustic_deck": 0.50, "acoustic_ceiling_tile": 0.30, "db:wooden_lining": 0.20},
        scattering=(0.22, 0.42),
    )
    wall_name = rm.pick_name("wall", {"db:brickwork": 0.35, "furnished_drywall": 0.40, "db:wooden_lining": 0.25})
    rm.record("south", "glass_storefront")
    for side in ("east", "north", "west"):
        rm.record(side, wall_name)

    wall_mats = [
        ("glass", "glass_storefront", make_material("glass_storefront", rng, (0.12, 0.28))),
        ("wall", wall_name, make_material(wall_name, rng, (0.25, 0.50))),
        ("wall", wall_name, make_material(wall_name, rng, (0.25, 0.50))),
        ("wall", wall_name, make_material(wall_name, rng, (0.25, 0.50))),
    ]
    room, wall_tags = build_extruded_room(
        poly, H, wall_mats,
        floor_spec=(floor_name, floor_mat),
        ceiling_spec=(ceil_name, ceil_mat),
        fs=fs, max_order=2, ray_tracing=False,
        wall_names=["south", "east", "north", "west"],
    )

    obstacles: list[ObstacleSpec] = []
    # Barista / service counter along north wall
    cnt_l = min(4.2, 0.42 * L)
    barista = OrientedBox(
        name="barista_counter", kind="counter",
        center=(0.5 * L, W - 1.3, 0.002 + 0.475),
        size=(cnt_l, 0.72, 0.95), material_name="laminate_countertop",
    )
    rm.record("barista_counter", "laminate_countertop")
    append_obstacle_to_room(
        room, barista, make_material("laminate_countertop", rng, (0.18, 0.35)), wall_tags, obstacles
    )

    # Multi-part cafe bistro sets (round tabletop + pedestal + 2 chairs) & rectangular dining sets
    objects: list[ObjectSpec] = []
    mat_cache: dict[str, pra.Material] = {
        "wood_furniture": make_material("wood_furniture", rng, (0.20, 0.40)),
        "upholstered_furniture": make_material("upholstered_furniture", rng, (0.30, 0.52)),
    }
    rm.record("dining_tables", "wood_furniture")
    rm.record("dining_chairs", "upholstered_furniture")
    n_tx = 2 if L < 13.5 else 3
    n_ty = 2
    txs = np.linspace(2.3, L - 2.3, n_tx)
    tys = np.linspace(2.0, W - 3.3, n_ty)
    t_idx = 0
    for r_i, ty in enumerate(tys):
        for c_i, tx in enumerate(txs):
            obj_type = "cafe_bistro_set" if (r_i + c_i) % 2 == 0 else "dining_set"
            yaw = 0.0 if obj_type == "cafe_bistro_set" else (0.0 if c_i % 2 == 0 else np.pi / 2.0)
            if try_place_object_in_builder(
                room, poly, H, obj_type, rng, wall_tags, obstacles, objects,
                name=f"cafe_table_set_{t_idx}", center_xy=(float(tx), float(ty)),
                yaw_rad=yaw, wall_margin=0.25, obstacle_margin=0.25,
                material_cache=mat_cache,
            ) is not None:
                t_idx += 1

    # Storefront greenery and standing cafe patrons
    for p_i, px in enumerate((0.85, L - 0.85)):
        if try_place_object_in_builder(
            room, poly, H, "potted_plant", rng, wall_tags, obstacles, objects,
            name=f"cafe_plant_{p_i}", center_xy=(px, 0.65), yaw_rad=0.0,
            wall_margin=0.15, obstacle_margin=0.25, material_cache=mat_cache,
        ) is not None:
            rm.record("plants", "foliage_canopy")
    for h_i in range(2):
        if try_place_object_in_builder(
            room, poly, H, "human_standing", rng, wall_tags, obstacles, objects,
            name=f"cafe_patron_{h_i}", wall_margin=0.45, obstacle_margin=0.35,
            material_cache=mat_cache,
        ) is not None:
            rm.record("occupants", "clothed_human")

    # Suspended ceiling acoustic clouds (hanging_absorber_panels_1)
    cloud_mat = make_material("db:hanging_absorber_panels_1", rng, (0.25, 0.50))
    rm.record("ceiling_clouds", "db:hanging_absorber_panels_1")
    for c_i, cx in enumerate(np.linspace(0.28 * L, 0.72 * L, 2)):
        cloud = OrientedBox(
            name=f"acoustic_cloud_{c_i}", kind="baffle",
            center=(float(cx), 0.48 * W, H - 0.38),
            size=(2.4, 1.4, 0.08), material_name="db:hanging_absorber_panels_1",
        )
        append_obstacle_to_room(room, cloud, cloud_mat, wall_tags, obstacles)

    scene = _finalize_scene(
        ENV_INFOS["cafe_restaurant_dining"], seed, fs, poly, H, room, wall_tags, obstacles, rm.used,
        extra={"n_tables": t_idx, "n_objects": len(objects)},
        objects=objects,
    )
    return scene, PlacementHints(0.50, (0.85, min(1.85, H - 0.5)), (0.75, min(1.90, H - 0.5)), 0.55)


def build_cnc_manufacturing_floor(
    rng: np.random.Generator, fs: int, seed: int, **_kw
) -> tuple[EnvironmentScene, PlacementHints]:
    L = float(rng.uniform(20.0, 32.0))
    W = float(rng.uniform(14.0, 22.0))
    H = float(rng.uniform(6.0, 9.0))
    poly = _rect_poly(L, W)

    rm = RoleMaterials(rng)
    floor_name, floor_mat = rm.material(
        "floor", {"industrial_concrete_floor": 0.70, "poured_concrete": 0.30},
        scattering=(0.25, 0.50),
    )
    ceil_name, ceil_mat = rm.material(
        "ceiling", {"acoustic_decking_perforated": 0.55, "corrugated_metal_roof": 0.45},
        scattering=(0.25, 0.50),
    )
    wall_name = rm.pick_name("wall", {"painted_cmu_block": 0.65, "corridor_painted_block": 0.35})
    for side in ("south", "east", "north", "west"):
        rm.record(side, wall_name)
    wall_mats = [("wall", wall_name, make_material(wall_name, rng, (0.25, 0.50))) for _ in range(4)]
    room, wall_tags = build_extruded_room(
        poly, H, wall_mats,
        floor_spec=(floor_name, floor_mat),
        ceiling_spec=(ceil_name, ceil_mat),
        fs=fs, max_order=2, ray_tracing=False,
        wall_names=["south", "east", "north", "west"],
    )

    obstacles: list[ObstacleSpec] = []
    mach_mat = make_material("painted_steel_rack", rng, (0.25, 0.45))
    bench_mat = make_material("wood_furniture", rng, (0.20, 0.40))
    rm.record("cnc_machines", "painted_steel_rack")
    rm.record("workbenches", "wood_furniture")

    for i, frac in enumerate((0.24, 0.54, 0.80)):
        cnc = OrientedBox(
            name=f"cnc_enclosure_{i}", kind="rack",
            center=(frac * L, W - 2.4, 0.002 + 1.25), size=(3.0, 2.2, 2.5),
            material_name="painted_steel_rack",
        )
        append_obstacle_to_room(room, cnc, mach_mat, wall_tags, obstacles)

    for i, frac in enumerate((0.32, 0.68)):
        wb = OrientedBox(
            name=f"cobot_workbench_{i}", kind="furniture",
            center=(frac * L, 3.0, 0.85), size=(2.2, 1.0, 0.08),
            material_name="wood_furniture",
        )
        append_obstacle_to_room(room, wb, bench_mat, wall_tags, obstacles)

    gantry = OrientedBox(
        name="overhead_gantry_beam", kind="baffle",
        center=(0.5 * L, 0.5 * W, H - 1.15), size=(L - 0.8, 0.45, 0.45),
        material_name="painted_steel_rack",
    )
    append_obstacle_to_room(room, gantry, mach_mat, wall_tags, obstacles)

    scene = _finalize_scene(
        ENV_INFOS["cnc_manufacturing_floor"], seed, fs, poly, H, room, wall_tags, obstacles, rm.used
    )
    return scene, PlacementHints(0.75, (1.0, 2.2), (0.6, 2.4), 0.75)


def build_vehicle_cabin_interior(
    rng: np.random.Generator, fs: int, seed: int, **_kw
) -> tuple[EnvironmentScene, PlacementHints]:
    L = float(rng.uniform(2.2, 3.2))
    W = float(rng.uniform(1.5, 1.8))
    H = float(rng.uniform(1.2, 1.45))
    poly = _rect_poly(L, W)

    rm = RoleMaterials(rng)
    floor_name, floor_mat = rm.material("floor", {"commercial_carpet": 1.0}, scattering=(0.20, 0.40))
    ceil_name, ceil_mat = rm.material("ceiling", {"upholstered_furniture": 1.0}, scattering=(0.25, 0.45))
    rm.record("south", "db:glass_window")
    rm.record("north", "db:glass_window")
    rm.record("east", "db:glass_window")
    rm.record("west", "upholstered_furniture")

    wall_mats = [
        ("glass", "db:glass_window", make_material("db:glass_window", rng, (0.10, 0.25))),
        ("glass", "db:glass_window", make_material("db:glass_window", rng, (0.10, 0.25))),
        ("glass", "db:glass_window", make_material("db:glass_window", rng, (0.10, 0.25))),
        ("wall", "upholstered_furniture", make_material("upholstered_furniture", rng, (0.25, 0.45))),
    ]
    room, wall_tags = build_extruded_room(
        poly, H, wall_mats,
        floor_spec=(floor_name, floor_mat),
        ceiling_spec=(ceil_name, ceil_mat),
        fs=fs, max_order=2, ray_tracing=False,
        wall_names=["south", "east", "north", "west"],
    )

    obstacles: list[ObstacleSpec] = []
    seat_mat = make_material("db:chairs_heavy_upholstered", rng, (0.30, 0.55))
    rm.record("seats", "db:chairs_heavy_upholstered")
    for s_i, sy in enumerate((0.28 * W, 0.72 * W)):
        seat = OrientedBox(
            name=f"cabin_seat_{s_i}", kind="furniture",
            center=(0.62 * L, sy, 0.002 + 0.28), size=(0.55, 0.50, 0.56),
            material_name="db:chairs_heavy_upholstered",
        )
        append_obstacle_to_room(room, seat, seat_mat, wall_tags, obstacles)

    scene = _finalize_scene(
        ENV_INFOS["vehicle_cabin_interior"], seed, fs, poly, H, room, wall_tags, obstacles, rm.used
    )
    return scene, PlacementHints(0.18, (0.75, H - 0.18), (0.65, H - 0.18), 0.30)


def build_vaulted_gym_hangar(
    rng: np.random.Generator, fs: int, seed: int, **_kw
) -> tuple[EnvironmentScene, PlacementHints]:
    L = float(rng.uniform(24.0, 40.0))
    W = float(rng.uniform(16.0, 24.0))
    H = float(rng.uniform(10.0, 15.0))
    poly = _rect_poly(L, W)

    rm = RoleMaterials(rng)
    floor_name, floor_mat = rm.material(
        "floor", {"gym_floor_equipped": 0.65, "industrial_concrete_floor": 0.35},
        scattering=(0.20, 0.40),
    )
    ceil_name, ceil_mat = rm.material(
        "ceiling", {"corrugated_metal_roof": 0.60, "acoustic_decking_perforated": 0.40},
        scattering=(0.25, 0.50),
    )
    wall_name = rm.pick_name("wall", {"painted_cmu_block": 0.60, "corridor_painted_block": 0.40})
    for side in ("south", "east", "north", "west"):
        rm.record(side, wall_name)
    wall_mats = [("wall", wall_name, make_material(wall_name, rng, (0.25, 0.50))) for _ in range(4)]
    room, wall_tags = build_extruded_room(
        poly, H, wall_mats,
        floor_spec=(floor_name, floor_mat),
        ceiling_spec=(ceil_name, ceil_mat),
        fs=fs, max_order=2, ray_tracing=False,
        wall_names=["south", "east", "north", "west"],
    )

    obstacles: list[ObstacleSpec] = []
    bleacher_mat = make_material("wood_furniture", rng, (0.25, 0.45))
    rm.record("bleachers", "wood_furniture")
    bleacher = OrientedBox(
        name="bleacher_block_0", kind="furniture",
        center=(0.5 * L, W - 1.6, 0.002 + 1.1), size=(0.55 * L, 2.4, 2.2),
        material_name="wood_furniture",
    )
    append_obstacle_to_room(room, bleacher, bleacher_mat, wall_tags, obstacles)

    if rng.random() < 0.55:
        baffle_mat = make_material("db:hanging_absorber_panels_1", rng, (0.25, 0.50))
        rm.record("hanging_baffles", "db:hanging_absorber_panels_1")
        for b_i, bx in enumerate(np.linspace(0.25 * L, 0.75 * L, 3)):
            baffle = OrientedBox(
                name=f"hangar_baffle_{b_i}", kind="baffle",
                center=(float(bx), 0.48 * W, H - 0.85), size=(0.35, 0.55 * W, 0.90),
                material_name="db:hanging_absorber_panels_1",
            )
            append_obstacle_to_room(room, baffle, baffle_mat, wall_tags, obstacles)

    scene = _finalize_scene(
        ENV_INFOS["vaulted_gym_hangar"], seed, fs, poly, H, room, wall_tags, obstacles, rm.used
    )
    return scene, PlacementHints(1.0, (1.2, 4.0), (0.8, 3.8), 1.0)


ENV_BUILDERS: dict[str, Callable[..., tuple[EnvironmentScene, PlacementHints]]] = {
    "l_shaped_apartment": build_l_shaped_apartment,
    "domestic_kitchen": build_domestic_kitchen,
    "hospital_corridor": build_hospital_corridor,
    "warehouse_aisles": build_warehouse_aisles,
    "open_plan_office": build_open_plan_office,
    "retail_supermarket": build_retail_supermarket,
    "parking_deck_pillars": build_parking_deck_pillars,
    "transit_concourse": build_transit_concourse,
    "stairwell_atrium": build_stairwell_atrium,
    "urban_street_canyon": build_urban_street_canyon,
    "suburban_campus_courtyard": build_suburban_campus_courtyard,
    "loading_bay_threshold": build_loading_bay_threshold,
    "bedroom_ensuite_coupled": build_bedroom_ensuite_coupled,
    "cafe_restaurant_dining": build_cafe_restaurant_dining,
    "cnc_manufacturing_floor": build_cnc_manufacturing_floor,
    "vehicle_cabin_interior": build_vehicle_cabin_interior,
    "vaulted_gym_hangar": build_vaulted_gym_hangar,
}
