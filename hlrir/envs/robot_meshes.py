"""Parametric 3D CAD `RobotMeshAsset` builders for built-in robot form factors.

Provides lightweight, watertight, multi-part 3D meshes (with realistic `metal` and
`rubber` acoustic part hints) for 6 additional built-in form factors alongside the
bundled Unitree G1 CAD STLs — zero MB git bloat and instant BVH construction:
  - `tall_humanoid`        (1.75 m full-size humanoid class, e.g. H1 / Optimus / Figure)
  - `quadruped_dog`        (0.72 x 0.34 x 0.44 m quadruped class, e.g. Go2 / Spot)
  - `warehouse_amr`        (0.84 x 0.60 x 0.92 m industrial AMR with rear sensor mast)
  - `home_rover`           (0.36 x 0.36 x 0.16 m compact domestic wheeled robot)
  - `quadrotor_uav`        (0.48 x 0.48 x 0.16 m X-frame shrouded quadrotor UAV)
  - `tabletop_manipulator` (0.32 x 0.32 x 0.64 m desk/counter arm + smart base)
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from hlrir.envs.stl_robot import MeshPart, RobotMeshAsset


def _box(
    cx: float,
    cy: float,
    z0: float,
    sx: float,
    sy: float,
    sz: float,
    *,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
) -> np.ndarray:
    """Watertight outward-wound 12-triangle box spanning `[z0, z0 + sz]` before tilt."""
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    v = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float64,
    )
    if abs(pitch_deg) > 1e-4:
        p = math.radians(pitch_deg)
        cp, sp = math.cos(p), math.sin(p)
        Rp = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
        v = v @ Rp.T
    if abs(yaw_deg) > 1e-4:
        y = math.radians(yaw_deg)
        cy_, sy_ = math.cos(y), math.sin(y)
        Ry = np.array([[cy_, -sy_, 0.0], [sy_, cy_, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        v = v @ Ry.T
    v += np.array([cx, cy, z0 + hz], dtype=np.float64)
    idx = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -Z
            [4, 5, 6], [4, 6, 7],  # +Z
            [0, 1, 5], [0, 5, 4],  # -Y
            [1, 2, 6], [1, 6, 5],  # +X
            [2, 3, 7], [2, 7, 6],  # +Y
            [3, 0, 4], [3, 4, 7],  # -X
        ],
        dtype=np.int32,
    )
    return v[idx]


def _cyl(
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    r_bot: float,
    r_top: float | None = None,
    *,
    n_seg: int = 18,
) -> np.ndarray:
    """Watertight outward-wound vertical cylinder / frustum."""
    rt = r_bot if r_top is None else r_top
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    cb, sb = np.cos(ang), np.sin(ang)
    bot = np.column_stack([cx + r_bot * cb, cy + r_bot * sb, np.full(n_seg, z0)])
    top = np.column_stack([cx + rt * cb, cy + rt * sb, np.full(n_seg, z1)])
    c_bot = np.array([cx, cy, z0], dtype=np.float64)
    c_top = np.array([cx, cy, z1], dtype=np.float64)

    tris: list[np.ndarray] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        tris.append(np.stack([bot[i], bot[j], top[j]], axis=0))
        tris.append(np.stack([bot[i], top[j], top[i]], axis=0))
        tris.append(np.stack([c_bot, bot[j], bot[i]], axis=0))
        tris.append(np.stack([c_top, top[i], top[j]], axis=0))
    return np.asarray(tris, dtype=np.float64)


def _ring_duct(
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    r_out: float,
    r_in: float,
    *,
    n_seg: int = 18,
) -> np.ndarray:
    """Watertight hollow cylindrical shroud (e.g. UAV rotor duct guard)."""
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    c, s = np.cos(ang), np.sin(ang)
    ob = np.column_stack([cx + r_out * c, cy + r_out * s, np.full(n_seg, z0)])
    ot = np.column_stack([cx + r_out * c, cy + r_out * s, np.full(n_seg, z1)])
    ib = np.column_stack([cx + r_in * c, cy + r_in * s, np.full(n_seg, z0)])
    it = np.column_stack([cx + r_in * c, cy + r_in * s, np.full(n_seg, z1)])

    tris: list[np.ndarray] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        # Outer wall
        tris.append(np.stack([ob[i], ob[j], ot[j]], axis=0))
        tris.append(np.stack([ob[i], ot[j], ot[i]], axis=0))
        # Inner wall (inward facing toward hole)
        tris.append(np.stack([ib[j], ib[i], it[i]], axis=0))
        tris.append(np.stack([ib[j], it[i], it[j]], axis=0))
        # Top cap
        tris.append(np.stack([ot[i], ot[j], it[j]], axis=0))
        tris.append(np.stack([ot[i], it[j], it[i]], axis=0))
        # Bottom cap
        tris.append(np.stack([ob[j], ob[i], ib[i]], axis=0))
        tris.append(np.stack([ob[j], ib[i], ib[j]], axis=0))
    return np.asarray(tris, dtype=np.float64)


def _assemble_asset(
    name: str, raw_parts: list[tuple[str, list[np.ndarray], str]], *, scale: float = 1.0
) -> RobotMeshAsset:
    """Stack parts, apply optional uniform scale, and normalize to ground `z_min == 0`, XY centered."""
    stacked = [(pname, np.vstack(chunks) * float(scale), hint) for pname, chunks, hint in raw_parts]
    all_v = np.vstack([t.reshape(-1, 3) for _, t, _ in stacked])
    lo = np.min(all_v, axis=0)
    hi = np.max(all_v, axis=0)
    shift = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]], dtype=np.float64)
    parts = tuple(
        MeshPart(name=pname, triangles=t - shift[None, None, :], material_hint=hint)
        for pname, t, hint in stacked
    )
    bmin = tuple(float(v) for v in (lo - shift))
    bmax = tuple(float(v) for v in (hi - shift))
    return RobotMeshAsset(
        name=name,
        source_path=f"parametric://{name}",
        parts=parts,
        bounds_min=bmin,
        bounds_max=bmax,
        keyframe="stand",
    )


def _build_tall_humanoid(scale: float = 1.0) -> RobotMeshAsset:
    """1.75 m full-size humanoid (H1 / Optimus / Figure class)."""
    parts = [
        ("feet_rubber", [_box(0.03, -0.13, 0.0, 0.25, 0.11, 0.06), _box(0.03, 0.13, 0.0, 0.25, 0.11, 0.06)], "rubber"),
        ("legs_lower", [_cyl(0.0, -0.13, 0.06, 0.48, 0.055, 0.062), _cyl(0.0, 0.13, 0.06, 0.48, 0.055, 0.062)], "metal"),
        ("legs_upper", [_cyl(0.0, -0.13, 0.48, 0.90, 0.068, 0.078), _cyl(0.0, 0.13, 0.48, 0.90, 0.068, 0.078)], "metal"),
        ("pelvis", [_box(0.0, 0.0, 0.88, 0.24, 0.34, 0.16)], "rubber"),
        ("torso_chest", [_box(0.0, 0.0, 1.04, 0.28, 0.42, 0.42)], "metal"),
        ("backpack_compute", [_box(-0.17, 0.0, 1.08, 0.10, 0.28, 0.32)], "rubber"),
        ("arms", [
            _cyl(0.02, -0.26, 0.84, 1.42, 0.045, 0.052),
            _cyl(0.02, 0.26, 0.84, 1.42, 0.045, 0.052),
        ], "metal"),
        ("head_sensor", [
            _cyl(0.02, 0.0, 1.46, 1.52, 0.055, 0.055),
            _cyl(0.02, 0.0, 1.52, 1.75, 0.105, 0.095),
        ], "metal"),
    ]
    return _assemble_asset("tall_humanoid", parts, scale=scale)


def _build_quadruped_dog(scale: float = 1.0) -> RobotMeshAsset:
    """0.72 x 0.34 x 0.44 m quadruped (Unitree Go2 / Boston Dynamics Spot class)."""
    leg_xy = [(0.24, 0.13), (0.24, -0.13), (-0.24, 0.13), (-0.24, -0.13)]
    feet = [_cyl(lx, ly, 0.0, 0.045, 0.028, 0.026, n_seg=12) for lx, ly in leg_xy]
    calves = [_cyl(lx, ly, 0.045, 0.20, 0.022, 0.028, n_seg=12) for lx, ly in leg_xy]
    thighs = [_box(lx, ly, 0.18, 0.075, 0.055, 0.14) for lx, ly in leg_xy]
    parts = [
        ("feet_rubber", feet, "rubber"),
        ("legs_lower", calves, "metal"),
        ("legs_upper", thighs, "metal"),
        ("body_chassis", [_box(0.0, 0.0, 0.26, 0.60, 0.24, 0.14)], "metal"),
        ("front_lidar_snout", [_box(0.32, 0.0, 0.28, 0.08, 0.16, 0.10)], "rubber"),
        ("dorsal_payload_deck", [_box(-0.02, 0.0, 0.40, 0.42, 0.20, 0.04)], "rubber"),
    ]
    return _assemble_asset("quadruped_dog", parts, scale=scale)


def _build_warehouse_amr(scale: float = 1.0) -> RobotMeshAsset:
    """0.84 x 0.60 x 0.92 m industrial AMR/AGV with heavy deck + rear sensor mast."""
    parts = [
        ("bumper_rubber", [_box(0.0, 0.0, 0.03, 0.84, 0.60, 0.08)], "rubber"),
        ("drive_wheels_rubber", [
            _cyl(0.0, -0.27, 0.0, 0.14, 0.07, 0.07, n_seg=14),
            _cyl(0.0, 0.27, 0.0, 0.14, 0.07, 0.07, n_seg=14),
        ], "rubber"),
        ("chassis_deck", [_box(0.0, 0.0, 0.07, 0.80, 0.56, 0.29)], "metal"),
        ("rear_mast_pillar", [_box(-0.24, 0.0, 0.36, 0.14, 0.18, 0.44)], "metal"),
        ("turret_lidar", [_cyl(-0.24, 0.0, 0.80, 0.92, 0.095, 0.090)], "rubber"),
    ]
    return _assemble_asset("warehouse_amr", parts, scale=scale)


def _build_home_rover(scale: float = 1.0) -> RobotMeshAsset:
    """0.36 x 0.36 x 0.16 m compact domestic wheeled companion / floor robot."""
    parts = [
        ("bumper_rubber", [_cyl(0.0, 0.0, 0.008, 0.088, 0.18, 0.18, n_seg=24)], "rubber"),
        ("chassis_disc", [_cyl(0.0, 0.0, 0.0, 0.115, 0.172, 0.168, n_seg=24)], "metal"),
        ("turret_lidar_puck", [_cyl(0.02, 0.0, 0.115, 0.16, 0.056, 0.052, n_seg=18)], "rubber"),
    ]
    return _assemble_asset("home_rover", parts, scale=scale)


def _build_quadrotor_uav(scale: float = 1.0) -> RobotMeshAsset:
    """0.48 x 0.48 x 0.16 m X-frame shrouded quadrotor UAV."""
    rotor_xy = [(0.16, 0.16), (0.16, -0.16), (-0.16, 0.16), (-0.16, -0.16)]
    ducts = [_ring_duct(rx, ry, 0.095, 0.16, 0.080, 0.066, n_seg=16) for rx, ry in rotor_xy]
    hubs = [_cyl(rx, ry, 0.075, 0.145, 0.020, 0.018, n_seg=10) for rx, ry in rotor_xy]
    arms = [
        _box(0.0, 0.0, 0.082, 0.44, 0.026, 0.020, yaw_deg=45.0),
        _box(0.0, 0.0, 0.082, 0.44, 0.026, 0.020, yaw_deg=-45.0),
    ]
    parts = [
        ("gimbal_camera", [_box(0.09, 0.0, 0.0, 0.06, 0.06, 0.05)], "rubber"),
        ("avionics_body", [_box(0.0, 0.0, 0.045, 0.22, 0.12, 0.075)], "metal"),
        ("airframe_arms", arms, "metal"),
        ("rotor_hubs", hubs, "metal"),
        ("rotor_shrouds_rubber", ducts, "rubber"),
    ]
    return _assemble_asset("quadrotor_uav", parts, scale=scale)


def _build_tabletop_manipulator(scale: float = 1.0) -> RobotMeshAsset:
    """0.32 x 0.32 x 0.64 m desk/counter robotic arm + boundary smart hub base."""
    parts = [
        ("base_pad_rubber", [_cyl(0.0, 0.0, 0.0, 0.018, 0.16, 0.16, n_seg=24)], "rubber"),
        ("smart_base", [_cyl(0.0, 0.0, 0.018, 0.10, 0.158, 0.148, n_seg=24)], "metal"),
        ("shoulder_turret", [_cyl(0.0, 0.0, 0.10, 0.23, 0.072, 0.065, n_seg=18)], "metal"),
        ("upper_arm", [_box(0.04, 0.0, 0.21, 0.075, 0.075, 0.24, pitch_deg=18.0)], "metal"),
        ("forearm_link", [_box(0.09, 0.0, 0.41, 0.060, 0.060, 0.18, pitch_deg=-12.0)], "metal"),
        ("wrist_gripper_rubber", [_box(0.11, 0.0, 0.56, 0.075, 0.090, 0.08)], "rubber"),
    ]
    return _assemble_asset("tabletop_manipulator", parts, scale=scale)


PARAMETRIC_ROBOT_BUILDERS: dict[str, Callable[[float], RobotMeshAsset]] = {
    "tall_humanoid": _build_tall_humanoid,
    "quadruped_dog": _build_quadruped_dog,
    "warehouse_amr": _build_warehouse_amr,
    "home_rover": _build_home_rover,
    "quadrotor_uav": _build_quadrotor_uav,
    "tabletop_manipulator": _build_tabletop_manipulator,
}
