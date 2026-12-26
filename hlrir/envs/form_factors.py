"""Multi-form-factor robot body builders, mic topologies, and ego-noise layouts.

Each builder appends closed, inward-normal (= air-outward) `OrientedBox` or
`OrientedPrism` obstacles with >= 2 mm inter-part gaps to avoid coplanar
faces in `libroom`, and returns `(mic_coords, ego_sources, meta)` for
`attach_robot_array` to finalize ray tracing, engine rebuild, and sources.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pyroomacoustics as pra

from hlrir.envs.geometry import (
    OrientedBox,
    OrientedPrism,
    append_obstacle_to_room,
    append_prism_to_room,
    rot2d,
)
from hlrir.envs.materials import make_material
from hlrir.envs.schema import EnvironmentScene

# Return type: (mic_coords (N,3), ego_sources [(label, [x,y,z]), ...], meta dict)
FormFactorResult = tuple[np.ndarray, list[tuple[str, list[float]]], dict]


def _ring_xy(n_mics: int, radius: float, offset_angle: float = 0.0) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, n_mics, endpoint=False) + offset_angle
    return np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)


def _to_world(local_xy: np.ndarray, yaw_rad: float, center_xy: np.ndarray) -> np.ndarray:
    return local_xy @ rot2d(yaw_rad).T + center_xy


def _build_floor_vacuum_puck(
    scene: EnvironmentScene,
    rng: np.random.Generator,
    cx: float,
    cy: float,
    yaw: float,
    n_mics: int,
    layout: str,
    chassis_mat: pra.Material,
    offset: float,
) -> FormFactorResult:
    diam = float(rng.uniform(0.30, 0.38))
    radius = 0.5 * diam
    body_h = float(rng.uniform(0.07, 0.09))
    z_clear = float(rng.uniform(0.015, 0.025))
    z_top = z_clear + body_h
    center_xy = np.array([cx, cy], dtype=float)
    gap = 0.004
    floor_gap = 0.003

    # Rotate octagonal prisms by pi/8 so a flat face aligns cleanly with +X forward
    prism_yaw = yaw + float(np.pi / 8.0)
    cos_oct = float(np.cos(np.pi / 8.0))

    # Two-tier chamfered octagonal drum (rubber bumper base + slightly inset top deck)
    lower_h = 0.68 * body_h
    z_lower_top = z_clear + lower_h
    deck_z0 = z_lower_top + gap
    deck_h = max(0.016, z_top - deck_z0)
    deck_r = 0.90 * radius

    rubber_mat = make_material(
        "robot_rubber_tire", rng, scattering=(0.25, 0.45), jitter=0.10
    )
    visor_mat = make_material(
        "laminate_countertop", rng, scattering=(0.10, 0.22), jitter=0.08
    )

    lower_drum = OrientedPrism(
        name="robot_chassis",
        kind="robot_chassis",
        center=(cx, cy, z_clear + 0.5 * lower_h),
        radius=radius,
        height=lower_h,
        n_sides=8,
        yaw_rad=prism_yaw,
        material_name="robot_rubber_tire",
    )
    append_prism_to_room(
        scene.room, lower_drum, rubber_mat, scene.spec.wall_tags, scene.spec.obstacles,
        role="robot_chassis", material_name="robot_rubber_tire", inward=True,
    )

    top_deck = OrientedPrism(
        name="robot_top_deck",
        kind="robot_chassis",
        center=(cx, cy, deck_z0 + 0.5 * deck_h),
        radius=deck_r,
        height=deck_h,
        n_sides=8,
        yaw_rad=prism_yaw,
        material_name="robot_chassis_metal",
    )
    append_prism_to_room(
        scene.room, top_deck, chassis_mat, scene.spec.wall_tags, scene.spec.obstacles,
        role="robot_chassis", material_name="robot_chassis_metal", inward=True,
    )

    # Front obstacle-avoidance camera housing seated on the +X step ledge
    x_deck_front = deck_r * cos_oct
    x_lower_front = radius * cos_oct
    cam_d = min(0.016, max(0.010, (x_lower_front - x_deck_front) - gap))
    cam_w = 0.42 * radius
    cam_h = deck_h
    cam_cx_loc = x_deck_front + gap + 0.5 * cam_d
    cam_xy = _to_world(np.array([[cam_cx_loc, 0.0]], dtype=float), yaw, center_xy)[0]
    front_cam = OrientedBox(
        name="robot_front_camera",
        kind="robot_turret",
        center=(float(cam_xy[0]), float(cam_xy[1]), deck_z0 + 0.5 * cam_h),
        size=(cam_d, cam_w, cam_h),
        yaw_rad=yaw,
        material_name="laminate_countertop",
    )
    append_obstacle_to_room(
        scene.room, front_cam, visor_mat, scene.spec.wall_tags, scene.spec.obstacles,
        role="robot_turret", material_name="laminate_countertop", inward=True,
    )

    # Underbody L/R drive wheels + front swivel caster (strictly clear of ego sources)
    wheel_h = max(0.008, z_clear - floor_gap - 0.003)
    wheel_cz = floor_gap + 0.5 * wheel_h
    wheel_l = 0.34 * radius
    wheel_w = 0.14 * radius
    wheel_x = -0.06 * radius
    wheel_y = 0.66 * radius
    caster_s = 0.14 * radius
    caster_x = 0.80 * radius

    wheel_defs = (
        ("robot_wheel_l", (wheel_x, wheel_y), (wheel_l, wheel_w, wheel_h)),
        ("robot_wheel_r", (wheel_x, -wheel_y), (wheel_l, wheel_w, wheel_h)),
        ("robot_caster", (caster_x, 0.0), (caster_s, caster_s, wheel_h)),
    )
    for w_name, (wx_loc, wy_loc), w_size in wheel_defs:
        w_xy = _to_world(np.array([[wx_loc, wy_loc]], dtype=float), yaw, center_xy)[0]
        w_box = OrientedBox(
            name=w_name,
            kind="robot_chassis",
            center=(float(w_xy[0]), float(w_xy[1]), wheel_cz),
            size=w_size,
            yaw_rad=yaw,
            material_name="robot_rubber_tire",
        )
        append_obstacle_to_room(
            scene.room, w_box, rubber_mat, scene.spec.wall_tags, scene.spec.obstacles,
            role="robot_chassis", material_name="robot_rubber_tire", inward=True,
        )

    body_parts = [
        "robot_chassis",
        "robot_top_deck",
        "robot_front_camera",
        "robot_wheel_l",
        "robot_wheel_r",
        "robot_caster",
    ]

    ring_r = float(rng.uniform(0.06, max(0.075, deck_r * 0.76)))
    if layout == "top_ring_and_bumper" and n_mics >= 2:
        n_top = max(1, n_mics // 2)
        n_bump = n_mics - n_top
        top_xy = _ring_xy(n_top, ring_r)
        bump_xy = _ring_xy(n_bump, radius + offset, offset_angle=np.pi / max(n_bump, 1))
        local_xy = np.vstack([top_xy, bump_xy])
        world_xy = _to_world(local_xy, yaw, center_xy)
        zs = np.concatenate([
            np.full(n_top, z_top + offset),
            np.full(n_bump, z_clear + 0.35 * lower_h),
        ])
        mic_coords = np.column_stack([world_xy, zs])
    else:
        local_xy = _ring_xy(n_mics, ring_r)
        world_xy = _to_world(local_xy, yaw, center_xy)
        mic_coords = np.column_stack([world_xy, np.full(n_mics, z_top + offset)])

    # Dual underbody ego sources: center suction motor + front brush roller
    ego_z = max(0.008, 0.5 * z_clear)
    ego_local = np.array([[0.0, 0.0], [0.55 * radius, 0.0]], dtype=float)
    ego_world = _to_world(ego_local, yaw, center_xy)
    ego_sources = [
        ("ego_suction", [float(ego_world[0, 0]), float(ego_world[0, 1]), ego_z]),
        ("ego_brush", [float(ego_world[1, 0]), float(ego_world[1, 1]), ego_z]),
    ]

    return mic_coords, ego_sources, {
        "layout": layout,
        "chassis_lwh": (round(diam, 4), round(diam, 4), round(z_top, 4)),
        "chassis_z_clearance": round(z_clear, 4),
        "min_chassis_dim": diam,
        "fp_lwh": (diam + 2.0 * offset, diam + 2.0 * offset, z_top + offset - floor_gap),
        "z_bottom": floor_gap,
        "ring_radius": round(ring_r, 4),
        "body_parts": body_parts,
    }


def _build_humanoid(
    scene: EnvironmentScene,
    rng: np.random.Generator,
    cx: float,
    cy: float,
    yaw: float,
    n_mics: int,
    layout: str,
    chassis_mat: pra.Material,
    offset: float,
) -> FormFactorResult:
    center_xy = np.array([cx, cy], dtype=float)
    leg_h = 0.76
    torso_l, torso_w, torso_h = 0.26, 0.42, 0.58
    head_l, head_w, head_h = 0.20, 0.18, 0.22
    gap = 0.002

    torso_z0 = leg_h + gap
    torso_z1 = torso_z0 + torso_h
    head_z0 = torso_z1 + gap
    head_z1 = head_z0 + head_h

    # Left and right leg boxes
    leg_local = np.array([[0.0, -0.11], [0.0, 0.11]], dtype=float)
    leg_world = _to_world(leg_local, yaw, center_xy)
    for idx, label in enumerate(("robot_leg_r", "robot_leg_l")):
        leg = OrientedBox(
            name=label, kind="robot_chassis",
            center=(float(leg_world[idx, 0]), float(leg_world[idx, 1]), 0.002 + 0.5 * (leg_h - 0.002)),
            size=(0.14, 0.14, leg_h - 0.002), yaw_rad=yaw, material_name="robot_chassis_metal",
        )
        append_obstacle_to_room(
            scene.room, leg, chassis_mat, scene.spec.wall_tags, scene.spec.obstacles,
            role="robot_chassis", material_name="robot_chassis_metal", inward=True,
        )

    torso = OrientedBox(
        name="robot_chassis", kind="robot_chassis",
        center=(cx, cy, torso_z0 + 0.5 * torso_h),
        size=(torso_l, torso_w, torso_h), yaw_rad=yaw, material_name="robot_chassis_metal",
    )
    append_obstacle_to_room(
        scene.room, torso, chassis_mat, scene.spec.wall_tags, scene.spec.obstacles,
        role="robot_chassis", material_name="robot_chassis_metal", inward=True,
    )

    head = OrientedBox(
        name="robot_head", kind="robot_turret",
        center=(cx, cy, head_z0 + 0.5 * head_h),
        size=(head_l, head_w, head_h), yaw_rad=yaw, material_name="robot_chassis_metal",
    )
    append_obstacle_to_room(
        scene.room, head, chassis_mat, scene.spec.wall_tags, scene.spec.obstacles,
        role="robot_turret", material_name="robot_chassis_metal", inward=True,
    )

    if layout == "forehead_linear":
        span = min(0.16, max(0.035 * (n_mics - 1), 0.08))
        ys = np.array([0.0]) if n_mics == 1 else np.linspace(-0.5 * span, 0.5 * span, n_mics)
        lxy = np.column_stack([np.full(n_mics, 0.5 * head_l + offset), ys])
        zs = np.full(n_mics, head_z0 + 0.72 * head_h)
    elif layout == "head_and_chest" and n_mics >= 2:
        n_head = max(1, n_mics // 2)
        n_chest = n_mics - n_head
        head_xy = _ring_xy(n_head, 0.5 * max(head_l, head_w) + offset + 0.01)
        chest_ys = np.array([0.0]) if n_chest == 1 else np.linspace(-0.14, 0.14, n_chest)
        chest_xy = np.column_stack([np.full(n_chest, 0.5 * torso_l + offset), chest_ys])
        lxy = np.vstack([head_xy, chest_xy])
        zs = np.concatenate([
            np.full(n_head, head_z0 + 0.55 * head_h),
            np.full(n_chest, torso_z0 + 0.65 * torso_h),
        ])
    else:  # head_binaural_ring
        ring_r = 0.5 * max(head_l, head_w) + offset + 0.015
        lxy = _ring_xy(n_mics, ring_r)
        zs = np.full(n_mics, head_z0 + 0.50 * head_h)

    world_xy = _to_world(lxy, yaw, center_xy)
    mic_coords = np.column_stack([world_xy, zs])

    # Rear torso cooling fan (well separated from front mics) + pelvis actuator
    ego_local = np.array([[-(0.5 * torso_l + 0.025), 0.0], [-0.08, 0.0]], dtype=float)
    ego_world = _to_world(ego_local, yaw, center_xy)
    ego_sources = [
        ("ego_torso_fan", [float(ego_world[0, 0]), float(ego_world[0, 1]), torso_z0 + 0.62 * torso_h]),
        ("ego_pelvis_actuator", [float(ego_world[1, 0]), float(ego_world[1, 1]), leg_h - 0.02]),
    ]

    return mic_coords, ego_sources, {
        "layout": layout,
        "chassis_lwh": (torso_l, torso_w, round(head_z1, 4)),
        "chassis_z_clearance": round(leg_h, 4),
        "min_chassis_dim": torso_l,
        "body_parts": ["robot_leg_r", "robot_leg_l", "robot_chassis", "robot_head"],
    }


def _build_quadruped(
    scene: EnvironmentScene,
    rng: np.random.Generator,
    cx: float,
    cy: float,
    yaw: float,
    n_mics: int,
    layout: str,
    chassis_mat: pra.Material,
    offset: float,
) -> FormFactorResult:
    L = float(rng.uniform(0.65, 1.05))
    W = float(rng.uniform(0.24, 0.36))
    body_h = float(rng.uniform(0.16, 0.24))
    z_clear = float(rng.uniform(0.32, 0.55))
    z_top = z_clear + body_h
    center_xy = np.array([cx, cy], dtype=float)

    body = OrientedBox(
        name="robot_chassis", kind="robot_chassis",
        center=(cx, cy, z_clear + 0.5 * body_h),
        size=(L, W, body_h), yaw_rad=yaw, material_name="robot_chassis_metal",
    )
    append_obstacle_to_room(
        scene.room, body, chassis_mat, scene.spec.wall_tags, scene.spec.obstacles,
        role="robot_chassis", material_name="robot_chassis_metal", inward=True,
    )

    if layout == "spine_linear":
        xs = np.array([0.0]) if n_mics == 1 else np.linspace(-0.42 * L, 0.42 * L, n_mics)
        lxy = np.column_stack([xs, np.zeros(n_mics)])
        zs = np.full(n_mics, z_top + offset)
    elif layout == "nose_cluster":
        span = min(W * 0.80, max(0.04 * (n_mics - 1), 0.10))
        ys = np.array([0.0]) if n_mics == 1 else np.linspace(-0.5 * span, 0.5 * span, n_mics)
        lxy = np.column_stack([np.full(n_mics, 0.5 * L + offset), ys])
        zs = np.full(n_mics, z_clear + 0.65 * body_h)
    elif layout == "dorsal_and_belly" and n_mics >= 2:
        n_top = max(1, n_mics // 2)
        n_low = n_mics - n_top
        ang_top = np.linspace(0.0, 2.0 * np.pi, n_top, endpoint=False)
        ang_low = np.linspace(0.0, 2.0 * np.pi, n_low, endpoint=False) + np.pi / max(n_low, 1)
        top_xy = np.stack([(0.44 * L) * np.cos(ang_top), (0.44 * W) * np.sin(ang_top)], axis=1)
        low_xy = np.stack([(0.5 * L + offset) * np.cos(ang_low), (0.5 * W + offset) * np.sin(ang_low)], axis=1)
        lxy = np.vstack([top_xy, low_xy])
        zs = np.concatenate([
            np.full(n_top, z_top + offset),
            np.full(n_low, z_clear + 0.20 * body_h),
        ])
    else:  # dorsal_perimeter
        angles = np.linspace(0.0, 2.0 * np.pi, n_mics, endpoint=False)
        lxy = np.stack([(0.44 * L) * np.cos(angles), (0.44 * W) * np.sin(angles)], axis=1)
        zs = np.full(n_mics, z_top + offset)

    world_xy = _to_world(lxy, yaw, center_xy)
    mic_coords = np.column_stack([world_xy, zs])

    # 4 corner hip-actuator ego sources
    ego_local = np.array([
        [0.38 * L, 0.5 * W + 0.025],
        [0.38 * L, -(0.5 * W + 0.025)],
        [-0.38 * L, 0.5 * W + 0.025],
        [-0.38 * L, -(0.5 * W + 0.025)],
    ], dtype=float)
    ego_world = _to_world(ego_local, yaw, center_xy)
    ego_z = z_clear + 0.05
    ego_labels = ("ego_hip_fl", "ego_hip_fr", "ego_hip_rl", "ego_hip_rr")
    ego_sources = [
        (lbl, [float(ego_world[i, 0]), float(ego_world[i, 1]), ego_z])
        for i, lbl in enumerate(ego_labels)
    ]

    return mic_coords, ego_sources, {
        "layout": layout,
        "chassis_lwh": (round(L, 4), round(W, 4), round(z_top, 4)),
        "chassis_z_clearance": round(z_clear, 4),
        "min_chassis_dim": min(L, W),
        "body_parts": ["robot_chassis"],
    }


def _build_tall_service_column(
    scene: EnvironmentScene,
    rng: np.random.Generator,
    cx: float,
    cy: float,
    yaw: float,
    n_mics: int,
    layout: str,
    chassis_mat: pra.Material,
    offset: float,
) -> FormFactorResult:
    diam = float(rng.uniform(0.42, 0.58))
    radius = 0.5 * diam
    body_h = float(rng.uniform(0.95, 1.38))
    z_clear = float(rng.uniform(0.03, 0.06))
    z_top = z_clear + body_h
    center_xy = np.array([cx, cy], dtype=float)

    prism = OrientedPrism(
        name="robot_chassis",
        kind="robot_chassis",
        center=(cx, cy, z_clear + 0.5 * body_h),
        radius=radius,
        height=body_h,
        n_sides=8,
        yaw_rad=yaw,
        material_name="robot_chassis_metal",
    )
    append_prism_to_room(
        scene.room, prism, chassis_mat, scene.spec.wall_tags, scene.spec.obstacles,
        role="robot_chassis", material_name="robot_chassis_metal", inward=True,
    )

    if layout == "screen_front_bar":
        span = min(diam * 0.65, max(0.04 * (n_mics - 1), 0.12))
        ys = np.array([0.0]) if n_mics == 1 else np.linspace(-0.5 * span, 0.5 * span, n_mics)
        lxy = np.column_stack([np.full(n_mics, radius + offset), ys])
        zs = np.full(n_mics, z_top - 0.10)
    elif layout == "dual_tier_column" and n_mics >= 2:
        n_top = max(1, n_mics // 2)
        n_mid = n_mics - n_top
        lxy = np.vstack([
            _ring_xy(n_top, radius * 0.72),
            _ring_xy(n_mid, radius + offset, offset_angle=np.pi / max(n_mid, 1)),
        ])
        zs = np.concatenate([
            np.full(n_top, z_top + offset),
            np.full(n_mid, z_clear + 0.65 * body_h),
        ])
    else:  # top_crown_ring
        lxy = _ring_xy(n_mics, radius * 0.72)
        zs = np.full(n_mics, z_top + offset)

    world_xy = _to_world(lxy, yaw, center_xy)
    mic_coords = np.column_stack([world_xy, zs])

    # Shadowed base wheel drive + upper rear compute fan
    ego_local = np.array([[0.0, 0.0], [-(radius + 0.025), 0.0]], dtype=float)
    ego_world = _to_world(ego_local, yaw, center_xy)
    ego_sources = [
        ("ego_base_drive", [float(ego_world[0, 0]), float(ego_world[0, 1]), max(0.015, 0.5 * z_clear)]),
        ("ego_compute_fan", [float(ego_world[1, 0]), float(ego_world[1, 1]), z_top - 0.14]),
    ]

    return mic_coords, ego_sources, {
        "layout": layout,
        "chassis_lwh": (round(diam, 4), round(diam, 4), round(z_top, 4)),
        "chassis_z_clearance": round(z_clear, 4),
        "min_chassis_dim": diam,
        "body_parts": ["robot_chassis"],
    }


def _build_quadrotor_uav(
    scene: EnvironmentScene,
    rng: np.random.Generator,
    cx: float,
    cy: float,
    yaw: float,
    n_mics: int,
    layout: str,
    chassis_mat: pra.Material,
    offset: float,
) -> FormFactorResult:
    fus_l = float(rng.uniform(0.18, 0.34))
    fus_w = fus_l
    fus_h = float(rng.uniform(0.08, 0.14))
    z_max_safe = max(0.35, scene.spec.height - 0.5 * fus_h - 0.25)
    z_lo = min(1.4, max(0.30, 0.45 * scene.spec.height))
    z_hi = max(z_lo + 0.05, min(9.0, z_max_safe))
    if z_hi > z_max_safe:
        z_c = z_max_safe
    else:
        z_c = float(rng.uniform(z_lo, z_hi))
    center_xy = np.array([cx, cy], dtype=float)

    fuselage = OrientedBox(
        name="robot_chassis", kind="robot_chassis",
        center=(cx, cy, z_c), size=(fus_l, fus_w, fus_h),
        yaw_rad=yaw, material_name="robot_chassis_metal",
    )
    append_obstacle_to_room(
        scene.room, fuselage, chassis_mat, scene.spec.wall_tags, scene.spec.obstacles,
        role="robot_chassis", material_name="robot_chassis_metal", inward=True,
    )

    if layout == "3d_tetra" and n_mics >= 2:
        r_b = 0.5 * fus_l + offset + 0.04
        ring = _ring_xy(n_mics - 1, r_b)
        lxy = np.vstack([ring, np.array([[0.0, 0.0]])])
        zs = np.concatenate([
            np.full(n_mics - 1, z_c - 0.5 * fus_h - offset),
            np.array([z_c + 0.5 * fus_h + 0.14]),
        ])
    elif layout == "top_mast":
        lxy = _ring_xy(n_mics, max(0.06, 0.45 * fus_l))
        zs = np.full(n_mics, z_c + 0.5 * fus_h + 0.12)
    else:  # belly_ring
        r_b = 0.5 * fus_l + offset + 0.02
        lxy = _ring_xy(n_mics, r_b)
        zs = np.full(n_mics, z_c - 0.5 * fus_h - offset)

    world_xy = _to_world(lxy, yaw, center_xy)
    mic_coords = np.column_stack([world_xy, zs])

    # 4 arm-tip rotor ego sources
    r_arm = float(rng.uniform(0.24, 0.40))
    rotor_angles = np.array([0.25, 0.75, 1.25, 1.75]) * np.pi
    ego_local = np.stack([r_arm * np.cos(rotor_angles), r_arm * np.sin(rotor_angles)], axis=1)
    ego_world = _to_world(ego_local, yaw, center_xy)
    rotor_z = z_c + 0.5 * fus_h + 0.03
    ego_sources = [
        (f"ego_rotor_{i}", [float(ego_world[i, 0]), float(ego_world[i, 1]), rotor_z])
        for i in range(4)
    ]

    return mic_coords, ego_sources, {
        "layout": layout,
        "chassis_lwh": (round(fus_l, 4), round(fus_w, 4), round(fus_h, 4)),
        "chassis_z_clearance": round(z_c - 0.5 * fus_h, 4),
        "min_chassis_dim": fus_l,
        "body_parts": ["robot_chassis"],
    }


def _build_heavy_forklift_amr(
    scene: EnvironmentScene,
    rng: np.random.Generator,
    cx: float,
    cy: float,
    yaw: float,
    n_mics: int,
    layout: str,
    chassis_mat: pra.Material,
    offset: float,
) -> FormFactorResult:
    L = float(rng.uniform(1.40, 2.00))
    W = float(rng.uniform(0.90, 1.20))
    body_h = float(rng.uniform(0.95, 1.25))
    z_clear = float(rng.uniform(0.08, 0.12))
    room_x, room_y, room_z = scene.spec.room_dim
    scale = min(1.0, (0.55 * min(room_x, room_y)) / max(L, W), max(0.35, (room_z - 0.35) / (z_clear + body_h + 0.55)))
    if scale < 1.0:
        L *= scale
        W *= scale
        body_h *= scale
        z_clear = max(0.04, z_clear * scale)
    z_top = z_clear + body_h
    mast_h = min(1.0 * scale, max(0.20, scene.spec.height - z_top - 0.25))
    center_xy = np.array([cx, cy], dtype=float)

    body = OrientedBox(
        name="robot_chassis", kind="robot_chassis",
        center=(cx, cy, z_clear + 0.5 * body_h),
        size=(L, W, body_h), yaw_rad=yaw, material_name="robot_chassis_metal",
    )
    append_obstacle_to_room(
        scene.room, body, chassis_mat, scene.spec.wall_tags, scene.spec.obstacles,
        role="robot_chassis", material_name="robot_chassis_metal", inward=True,
    )

    mast_local = np.array([[0.5 * L - 0.15, 0.0]], dtype=float)
    mast_xy = _to_world(mast_local, yaw, center_xy)[0]
    mast = OrientedBox(
        name="robot_mast", kind="robot_turret",
        center=(float(mast_xy[0]), float(mast_xy[1]), z_top + 0.002 + 0.5 * mast_h),
        size=(0.24, min(0.88, 0.80 * W), mast_h), yaw_rad=yaw, material_name="robot_chassis_metal",
    )
    append_obstacle_to_room(
        scene.room, mast, chassis_mat, scene.spec.wall_tags, scene.spec.obstacles,
        role="robot_turret", material_name="robot_chassis_metal", inward=True,
    )

    if layout == "mast_plus_rear" and n_mics >= 2:
        n_m = n_mics // 2
        n_r = n_mics - n_m
        ys_m = np.array([0.0]) if n_m == 1 else np.linspace(-0.35 * W, 0.35 * W, n_m)
        ys_r = np.array([0.0]) if n_r == 1 else np.linspace(-0.35 * W, 0.35 * W, n_r)
        lxy = np.vstack([
            np.column_stack([np.full(n_m, 0.5 * L + offset), ys_m]),
            np.column_stack([np.full(n_r, -(0.5 * L + offset)), ys_r]),
        ])
        zs = np.concatenate([np.full(n_m, z_top + 0.70 * mast_h), np.full(n_r, z_top + 0.05)])
    elif layout == "perimeter_heavy":
        angles = np.linspace(0.0, 2.0 * np.pi, n_mics, endpoint=False)
        lxy = np.stack([(0.5 * L + offset) * np.cos(angles), (0.5 * W + offset) * np.sin(angles)], axis=1)
        zs = np.full(n_mics, z_clear + 0.75 * body_h)
    else:  # overhead_guard_quad
        angles = np.linspace(0.25 * np.pi, 2.25 * np.pi, n_mics, endpoint=False)
        lxy = np.stack([(0.46 * L) * np.cos(angles), (0.46 * W) * np.sin(angles)], axis=1)
        zs = np.full(n_mics, z_top + mast_h * 0.65)

    world_xy = _to_world(lxy, yaw, center_xy)
    mic_coords = np.column_stack([world_xy, zs])

    ego_local = np.array([[0.0, 0.0], [0.5 * L - 0.30, 0.0]], dtype=float)
    ego_world = _to_world(ego_local, yaw, center_xy)
    ego_sources = [
        ("ego_traction", [float(ego_world[0, 0]), float(ego_world[0, 1]), max(0.03, 0.5 * z_clear)]),
        ("ego_hydraulic_pump", [float(ego_world[1, 0]), float(ego_world[1, 1]), z_top + 0.18]),
    ]

    return mic_coords, ego_sources, {
        "layout": layout,
        "chassis_lwh": (round(L, 4), round(W, 4), round(z_top + mast_h, 4)),
        "chassis_z_clearance": round(z_clear, 4),
        "min_chassis_dim": min(L, W),
        "body_parts": ["robot_chassis", "robot_mast"],
    }


def _build_tabletop_cobot(
    scene: EnvironmentScene,
    rng: np.random.Generator,
    cx: float,
    cy: float,
    yaw: float,
    n_mics: int,
    layout: str,
    chassis_mat: pra.Material,
    offset: float,
) -> FormFactorResult:
    # Spawn a self-contained workcell bench so cobot never collides with room furniture
    tbl_l, tbl_w, tbl_h = 1.20, 0.80, 0.82
    center_xy = np.array([cx, cy], dtype=float)
    bench = OrientedBox(
        name="robot_workcell_bench", kind="furniture",
        center=(cx, cy, 0.002 + 0.5 * tbl_h),
        size=(tbl_l, tbl_w, tbl_h), yaw_rad=yaw, material_name="wood_furniture",
    )
    append_obstacle_to_room(
        scene.room, bench, chassis_mat, scene.spec.wall_tags, scene.spec.obstacles,
        role="robot_chassis", material_name="wood_furniture", inward=True,
    )
    z_table = 0.002 + tbl_h
    arm_h = min(0.58, max(0.32, scene.spec.height - z_table - 0.55))
    arm = OrientedBox(
        name="robot_chassis", kind="robot_turret",
        center=(cx, cy, z_table + 0.002 + 0.5 * arm_h),
        size=(0.22, 0.22, arm_h), yaw_rad=yaw, material_name="robot_chassis_metal",
    )
    append_obstacle_to_room(
        scene.room, arm, chassis_mat, scene.spec.wall_tags, scene.spec.obstacles,
        role="robot_turret", material_name="robot_chassis_metal", inward=True,
    )

    if layout == "gantry_and_table" and n_mics >= 2:
        n_top = max(1, n_mics // 2)
        n_tbl = n_mics - n_top
        lxy = np.vstack([
            _ring_xy(n_top, 0.28),
            _ring_xy(n_tbl, 0.32, offset_angle=np.pi / max(n_tbl, 1)),
        ])
        zs = np.concatenate([
            np.full(n_top, min(scene.spec.height - 0.25, z_table + arm_h + 0.35)),
            np.full(n_tbl, z_table + offset),
        ])
    elif layout == "overhead_gantry":
        lxy = _ring_xy(n_mics, 0.28)
        zs = np.full(n_mics, min(scene.spec.height - 0.25, z_table + arm_h + 0.35))
    elif layout == "pedestal_collar":
        lxy = _ring_xy(n_mics, 0.16 + offset)
        zs = np.full(n_mics, z_table + 0.22)
    else:  # workcell_table_ring
        lxy = _ring_xy(n_mics, 0.32)
        zs = np.full(n_mics, z_table + offset)

    world_xy = _to_world(lxy, yaw, center_xy)
    mic_coords = np.column_stack([world_xy, zs])

    ego_local = np.array([[0.14, 0.0], [0.0, 0.14]], dtype=float)
    ego_world = _to_world(ego_local, yaw, center_xy)
    ego_sources = [
        ("ego_shoulder_servo", [float(ego_world[0, 0]), float(ego_world[0, 1]), z_table + 0.25]),
        ("ego_wrist_gripper", [float(ego_world[1, 0]), float(ego_world[1, 1]), z_table + min(arm_h, 0.52)]),
    ]

    return mic_coords, ego_sources, {
        "layout": layout,
        "chassis_lwh": (tbl_l, tbl_w, round(z_table + arm_h, 4)),
        "chassis_z_clearance": round(z_table, 4),
        "min_chassis_dim": 0.22,
        "body_parts": ["robot_workcell_bench", "robot_chassis"],
    }


def _build_outdoor_delivery_rover(
    scene: EnvironmentScene,
    rng: np.random.Generator,
    cx: float,
    cy: float,
    yaw: float,
    n_mics: int,
    layout: str,
    chassis_mat: pra.Material,
    offset: float,
) -> FormFactorResult:
    L = float(rng.uniform(0.60, 0.85))
    W = float(rng.uniform(0.48, 0.65))
    body_h = float(rng.uniform(0.50, 0.68))
    z_clear = float(rng.uniform(0.08, 0.14))
    z_top = z_clear + body_h
    mast_h = min(0.75, max(0.40, scene.spec.height - z_top - 0.35))
    center_xy = np.array([cx, cy], dtype=float)

    body = OrientedBox(
        name="robot_chassis", kind="robot_chassis",
        center=(cx, cy, z_clear + 0.5 * body_h),
        size=(L, W, body_h), yaw_rad=yaw, material_name="robot_chassis_metal",
    )
    append_obstacle_to_room(
        scene.room, body, chassis_mat, scene.spec.wall_tags, scene.spec.obstacles,
        role="robot_chassis", material_name="robot_chassis_metal", inward=True,
    )
    mast = OrientedBox(
        name="robot_mast", kind="robot_turret",
        center=(cx, cy, z_top + 0.002 + 0.5 * mast_h),
        size=(0.10, 0.10, mast_h), yaw_rad=yaw, material_name="robot_chassis_metal",
    )
    append_obstacle_to_room(
        scene.room, mast, chassis_mat, scene.spec.wall_tags, scene.spec.obstacles,
        role="robot_turret", material_name="robot_chassis_metal", inward=True,
    )

    if layout == "mast_plus_bumper" and n_mics >= 2:
        n_m = max(1, n_mics // 2)
        n_b = n_mics - n_m
        ys_b = np.array([0.0]) if n_b == 1 else np.linspace(-0.35 * W, 0.35 * W, n_b)
        lxy = np.vstack([
            _ring_xy(n_m, 0.09),
            np.column_stack([np.full(n_b, 0.5 * L + offset), ys_b]),
        ])
        zs = np.concatenate([
            np.full(n_m, z_top + mast_h + offset),
            np.full(n_b, z_clear + 0.65 * body_h),
        ])
    else:  # mast_crown
        lxy = _ring_xy(n_mics, 0.09)
        zs = np.full(n_mics, z_top + mast_h + offset)

    world_xy = _to_world(lxy, yaw, center_xy)
    mic_coords = np.column_stack([world_xy, zs])

    # Street-level L/R wheel-hub motors (decoupled >1 m from mast crown mics)
    ego_local = np.array([[0.0, 0.5 * W + 0.02], [0.0, -(0.5 * W + 0.02)]], dtype=float)
    ego_world = _to_world(ego_local, yaw, center_xy)
    ego_sources = [
        ("ego_wheel_l", [float(ego_world[0, 0]), float(ego_world[0, 1]), 0.08]),
        ("ego_wheel_r", [float(ego_world[1, 0]), float(ego_world[1, 1]), 0.08]),
    ]

    return mic_coords, ego_sources, {
        "layout": layout,
        "chassis_lwh": (round(L, 4), round(W, 4), round(z_top + mast_h, 4)),
        "chassis_z_clearance": round(z_clear, 4),
        "min_chassis_dim": min(L, W),
        "body_parts": ["robot_chassis", "robot_mast"],
    }


FORM_FACTOR_BUILDERS: dict[str, Callable[..., FormFactorResult]] = {
    "floor_vacuum_puck": _build_floor_vacuum_puck,
    "humanoid": _build_humanoid,
    "quadruped": _build_quadruped,
    "tall_service_column": _build_tall_service_column,
    "quadrotor_uav": _build_quadrotor_uav,
    "heavy_forklift_amr": _build_heavy_forklift_amr,
    "tabletop_cobot": _build_tabletop_cobot,
    "outdoor_delivery_rover": _build_outdoor_delivery_rover,
}
