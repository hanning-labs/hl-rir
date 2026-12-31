"""Universal scene normalization for hlrir.viz.

Converts ANY acoustic environment representation into a clean, uniform `VizScene`:
  - Any raw `pyroomacoustics.Room` / `pra.ShoeBox` (2D/3D, convex/non-convex,
    with or without internal obstacles, with or without computed RIRs)
  - `EnvironmentScene` / `SceneSpec` from `hlrir.envs`
  - Saved manifest row `dict` (e.g. from `data/rir_robot_v1_manifest.jsonl`)
  - Saved `.npz` file path (e.g. from `data/rir_robot_v1_dev/npz/*.npz`)
  - `(manifest_row, npz_path)` tuple
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .geometry import (
    box_mesh_faces,
    ensure_ccw_2d,
    point_in_polygon_2d,
    polygon_area_2d,
    polygon_area_3d,
    polygon_normal_newell,
    rect_corners_2d,
    segment_on_polygon_boundary,
    triangulate_polygon_3d,
)
from .palette import source_color

DEFAULT_OCTAVE_FREQS = np.array([125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0])

# Nominal approximate mean absorption for manifest-only rooms where raw PRA
# wall absorption arrays are not stored in the JSON row.
_MATERIAL_ALPHA_HINTS: tuple[tuple[str, float], ...] = (
    ("anechoic", 0.99),
    ("open", 0.99),
    ("sky", 0.99),
    ("mineral_wool", 0.80),
    ("fiberglass", 0.78),
    ("acoustic", 0.65),
    ("fissured", 0.62),
    ("curtain", 0.52),
    ("drape", 0.50),
    ("carpet", 0.36),
    ("fabric", 0.42),
    ("crowd", 0.45),
    ("occupant", 0.45),
    ("wood", 0.16),
    ("parquet", 0.14),
    ("plaster", 0.14),
    ("gypsum", 0.15),
    ("drywall", 0.15),
    ("brick", 0.06),
    ("cmu", 0.08),
    ("glass", 0.08),
    ("window", 0.08),
    ("metal", 0.06),
    ("steel", 0.05),
    ("vinyl", 0.06),
    ("linoleum", 0.05),
    ("tile", 0.05),
    ("ceramic", 0.04),
    ("marble", 0.03),
    ("stone", 0.04),
    ("concrete", 0.04),
)

_OBSTACLE_ROLE_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("turret", "robot_turret"),
    ("robot", "robot_chassis"),
    ("chassis", "robot_chassis"),
    ("rack", "rack"),
    ("shelf", "rack"),
    ("gondola", "rack"),
    ("pillar", "pillar"),
    ("column", "pillar"),
    ("partition", "partition"),
    ("cubicle", "partition"),
    ("baffle", "baffle"),
    ("divider", "partition"),
    ("vehicle", "vehicle"),
    ("truck", "vehicle"),
    ("car", "vehicle"),
    ("human", "occupant"),
    ("occupant", "occupant"),
    ("person", "occupant"),
    ("plant", "plant"),
    ("foliage", "plant"),
    ("tree", "plant"),
    ("fridge", "appliance"),
    ("appliance", "appliance"),
    ("monitor", "equipment"),
    ("sofa", "furniture"),
    ("chair", "furniture"),
    ("bed", "furniture"),
    ("bench", "furniture"),
    ("table", "furniture"),
    ("desk", "furniture"),
    ("counter", "furniture"),
    ("island", "furniture"),
    ("furniture", "furniture"),
    ("cabinet", "furniture"),
    ("obstacle", "obstacle"),
    ("box", "obstacle"),
)


def _guess_material_alpha(tag: str, default: float = 0.20) -> float:
    tl = (tag or "").lower()
    for kw, val in _MATERIAL_ALPHA_HINTS:
        if kw in tl:
            return val
    return default


def _classify_name_role(name: str) -> str | None:
    nl = (name or "").lower()
    if "floor" in nl or "ground" in nl:
        return "floor"
    if "ceil" in nl or "roof" in nl:
        return "ceiling"
    if "open" in nl or "sky" in nl or "anechoic" in nl:
        return "open_boundary"
    for kw, role in _OBSTACLE_ROLE_KEYWORDS:
        if kw in nl:
            return role
    return None


@dataclass
class WallMesh:
    """Single planar polygon wall or obstacle face in 3D world coordinates."""

    name: str
    vertices: np.ndarray  # (M, 3) float64
    normal: np.ndarray  # (3,) unit vector (outward for room shell)
    absorption: np.ndarray  # (B,) float64 in [0, 1]
    scattering: np.ndarray  # (B,) float64 in [0, 1]
    role: str = "room_wall"
    material_tag: str = ""
    group_id: str = ""
    triangles: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.int32))
    area: float = 0.0

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=float)
        if self.vertices.ndim == 2 and self.vertices.shape[1] == 2:
            self.vertices = np.column_stack([self.vertices, np.zeros(len(self.vertices))])
        n = np.asarray(self.normal, dtype=float)
        n_len = float(np.linalg.norm(n))
        self.normal = n / n_len if n_len > 1e-12 else polygon_normal_newell(self.vertices)
        self.absorption = np.atleast_1d(np.asarray(self.absorption, dtype=float))
        self.scattering = np.atleast_1d(np.asarray(self.scattering, dtype=float))
        if len(self.triangles) == 0 and len(self.vertices) >= 3:
            self.triangles = triangulate_polygon_3d(self.vertices, self.normal)
        if self.area <= 0.0 and len(self.triangles) > 0:
            self.area = polygon_area_3d(self.vertices, self.triangles)

    @property
    def mean_absorption(self) -> float:
        return float(np.clip(np.mean(self.absorption), 0.0, 1.0)) if len(self.absorption) else 0.2

    @property
    def mean_scattering(self) -> float:
        return float(np.clip(np.mean(self.scattering), 0.0, 1.0)) if len(self.scattering) else 0.1

    @property
    def centroid(self) -> np.ndarray:
        return np.mean(self.vertices, axis=0)

    @property
    def is_shell(self) -> bool:
        return self.role in ("room_wall", "floor", "ceiling", "open_boundary")

    @property
    def is_obstacle(self) -> bool:
        return not self.is_shell


@dataclass
class ObstacleSpec:
    """Grouped 3D obstacle / partition / furniture / robot element."""

    name: str
    kind: str
    material_tag: str
    bbox: np.ndarray  # (2, 3) [[xmin, ymin, zmin], [xmax, ymax, zmax]]
    footprint_xy: np.ndarray  # (K, 2) 2D footprint polygon/convex hull or segment
    mean_absorption: float
    wall_indices: list[int] = field(default_factory=list)
    object_id: str | None = None


@dataclass
class SourceSpec:
    """Sound source in 3D world coordinates."""

    name: str
    role: str  # "event" | "noise" | "ego" | "source"
    position: np.ndarray  # (3,)
    color: str = ""

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=float).reshape(3)
        if not self.color:
            self.color = source_color(self.role)


@dataclass
class MicSpec:
    """Microphone array in 3D world coordinates."""

    positions: np.ndarray  # (N, 3)
    labels: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        arr = np.asarray(self.positions, dtype=float)
        if arr.size == 0:
            self.positions = np.zeros((0, 3), dtype=float)
        else:
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.shape[1] == 2:
                arr = np.column_stack([arr, np.zeros(len(arr))])
            self.positions = arr[:, :3]
        if not self.labels:
            self.labels = [f"M{i + 1}" for i in range(len(self.positions))]

    @property
    def count(self) -> int:
        return int(len(self.positions))

    @property
    def centroid(self) -> np.ndarray:
        if len(self.positions) == 0:
            return np.zeros(3, dtype=float)
        return np.mean(self.positions, axis=0)

    @property
    def aperture_m(self) -> float:
        if len(self.positions) < 2:
            return 0.0
        diffs = self.positions[:, None, :] - self.positions[None, :, :]
        return float(np.max(np.linalg.norm(diffs, axis=-1)))


@dataclass
class RobotSpec:
    """Optional robot chassis & mic-array overlay metadata."""

    center_xy: np.ndarray  # (2,)
    chassis_lwh: tuple[float, float, float]
    yaw_deg: float = 0.0
    layout: str = ""
    turret_w: float = 0.0
    turret_h: float = 0.0
    z_base: float = 0.0
    ring_radius: float = 0.0


@dataclass
class RirBundle:
    """Computed or loaded multi-channel RIRs keyed by source name/role."""

    fs: int
    rirs: dict[str, np.ndarray]  # key -> (N_mics, L) float32
    primary_key: str
    rt60_reported: float | None = None

    @property
    def primary(self) -> np.ndarray:
        return self.rirs[self.primary_key]


@dataclass
class VizScene:
    """Normalized acoustic environment ready for rendering, animation, or export."""

    title: str
    subtitle: str
    env_type: str
    walls: list[WallMesh]
    obstacles: list[ObstacleSpec]
    sources: list[SourceSpec]
    mics: MicSpec
    robot: RobotSpec | None
    rirs: RirBundle | None
    bbox: np.ndarray  # (2, 3)
    volume_m3: float
    floor_polygon_xy: np.ndarray | None
    sound_speed: float = 343.0
    octave_freqs: np.ndarray = field(default_factory=lambda: DEFAULT_OCTAVE_FREQS.copy())
    is_2d_extruded: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def dims(self) -> np.ndarray:
        return self.bbox[1] - self.bbox[0]

    @property
    def center(self) -> np.ndarray:
        return 0.5 * (self.bbox[0] + self.bbox[1])

    def primary_source(self, source_idx: int = 0) -> SourceSpec | None:
        if not self.sources:
            return None
        if 0 <= source_idx < len(self.sources):
            return self.sources[source_idx]
        return self.sources[0]

    def rir_for_source(self, source_idx: int = 0) -> np.ndarray | None:
        if self.rirs is None or not self.rirs.rirs:
            return None
        src = self.primary_source(source_idx)
        if src is not None:
            for key in (src.name, src.role, f"source_{source_idx}"):
                if key in self.rirs.rirs:
                    return self.rirs.rirs[key]
        return self.rirs.primary


# ---------------------------------------------------------------------------
# Convex hull 2D (Andrew's monotone chain) for obstacle footprints
# ---------------------------------------------------------------------------

def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
    pts = np.unique(np.round(np.asarray(points, dtype=float), 6), axis=0)
    if len(pts) <= 2:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[np.ndarray] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[np.ndarray] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], dtype=float)


def _group_obstacle_walls(walls: list[WallMesh]) -> list[ObstacleSpec]:
    """Group non-shell walls into semantic 3D obstacles using group_id or proximity."""
    obs_indices = [i for i, w in enumerate(walls) if w.is_obstacle]
    if not obs_indices:
        return []

    # First partition by explicit group_id if present
    grouped: dict[str, list[int]] = {}
    ungrouped: list[int] = []
    for idx in obs_indices:
        w = walls[idx]
        if w.group_id:
            grouped.setdefault(w.group_id, []).append(idx)
        else:
            ungrouped.append(idx)

    # Cluster ungrouped obstacle walls by shared vertices / small bbox gap & same role
    if ungrouped:
        parent = {i: i for i in ungrouped}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        bboxes = {
            i: (walls[i].vertices.min(axis=0), walls[i].vertices.max(axis=0))
            for i in ungrouped
        }
        tol = 0.04
        for a_pos, i in enumerate(ungrouped):
            lo_i, hi_i = bboxes[i]
            for j in ungrouped[a_pos + 1 :]:
                if walls[i].role != walls[j].role:
                    continue
                lo_j, hi_j = bboxes[j]
                if np.all(hi_i + tol >= lo_j) and np.all(hi_j + tol >= lo_i):
                    # Verify close vertex pair
                    d = np.min(
                        np.linalg.norm(
                            walls[i].vertices[:, None, :] - walls[j].vertices[None, :, :],
                            axis=-1,
                        )
                    )
                    if d <= tol:
                        union(i, j)

        clusters: dict[int, list[int]] = {}
        for i in ungrouped:
            clusters.setdefault(find(i), []).append(i)
        for c_idx, (_, idxs) in enumerate(clusters.items()):
            w0 = walls[idxs[0]]
            base_name = w0.name if w0.name and not w0.name.isdigit() else f"{w0.role}_{c_idx + 1}"
            key = f"auto_{c_idx}_{base_name}"
            grouped[key] = idxs
            for ii in idxs:
                walls[ii].group_id = key

    specs: list[ObstacleSpec] = []
    role_counts: dict[str, int] = {}
    for g_key, idxs in grouped.items():
        all_v = np.vstack([walls[i].vertices for i in idxs])
        bbox = np.vstack([all_v.min(axis=0), all_v.max(axis=0)])
        role = walls[idxs[0]].role
        role_counts[role] = role_counts.get(role, 0) + 1
        raw_name = walls[idxs[0]].name
        if raw_name and not raw_name.isdigit() and raw_name != role:
            label = raw_name
        elif g_key and not g_key.startswith("auto_"):
            label = g_key
        else:
            label = role if role_counts[role] == 1 else f"{role}_{role_counts[role]}"

        mat_tag = next((walls[i].material_tag for i in idxs if walls[i].material_tag), "")
        mean_abs = float(np.mean([walls[i].mean_absorption for i in idxs]))
        fp = _convex_hull_2d(all_v[:, :2])
        specs.append(
            ObstacleSpec(
                name=label,
                kind=role,
                material_tag=mat_tag,
                bbox=bbox,
                footprint_xy=fp,
                mean_absorption=mean_abs,
                wall_indices=idxs,
            )
        )
    return specs


# ---------------------------------------------------------------------------
# Adapter 1: Arbitrary raw pyroomacoustics.Room
# ---------------------------------------------------------------------------

def _from_pra_room(
    room: Any,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    env_type: str = "custom_room",
    source_names: Sequence[str] | None = None,
    source_roles: Sequence[str] | None = None,
    wall_tags: Mapping[int | str, str] | None = None,
    wall_roles: Mapping[int | str, str] | None = None,
    wall_groups: Mapping[int | str, str] | None = None,
    wall_names_override: Mapping[int, str] | None = None,
    robot: RobotSpec | None = None,
    rirs_override: RirBundle | None = None,
    floor_polygon_override: np.ndarray | None = None,
    explicit_obstacles: list[ObstacleSpec] | None = None,
    metadata: dict[str, Any] | None = None,
) -> VizScene:
    dim = int(getattr(room, "dim", 3))
    raw_walls = list(getattr(room, "walls", []))
    is_2d_extruded = dim == 2
    nominal_h = 2.8

    # Extract 3D polygons from PRA walls
    parsed_raw: list[dict[str, Any]] = []
    for idx, w in enumerate(raw_walls):
        corners = np.asarray(w.corners, dtype=float)
        if corners.ndim == 2:
            if corners.shape[0] in (2, 3) and corners.shape[1] >= 2:
                verts = corners.T.copy()
            else:
                verts = corners.copy()
        else:
            continue

        if is_2d_extruded or verts.shape[1] == 2:
            # Extrude 2D wall segment into a vertical 3D quad
            p0, p1 = verts[0, :2], verts[-1, :2]
            verts3 = np.array(
                [
                    [p0[0], p0[1], 0.0],
                    [p1[0], p1[1], 0.0],
                    [p1[0], p1[1], nominal_h],
                    [p0[0], p0[1], nominal_h],
                ],
                dtype=float,
            )
            n2 = np.asarray(w.normal, dtype=float).ravel()
            normal3 = np.array([n2[0], n2[1], 0.0], dtype=float) if len(n2) >= 2 else polygon_normal_newell(verts3)
        else:
            verts3 = verts[:, :3]
            normal3 = np.asarray(w.normal, dtype=float).ravel()[:3]

        wname = str(getattr(w, "name", "") or f"wall_{idx}")
        abs_arr = np.atleast_1d(np.asarray(getattr(w, "absorption", [0.2]), dtype=float))
        scat_arr = np.atleast_1d(np.asarray(getattr(w, "scatter", [0.1]), dtype=float))
        parsed_raw.append(
            dict(
                idx=idx,
                name=wname,
                vertices=verts3,
                normal=normal3,
                absorption=abs_arr,
                scattering=scat_arr,
            )
        )

    # Bounding box across all geometry (walls + mics + sources)
    all_pts = [pw["vertices"] for pw in parsed_raw if len(pw["vertices"]) > 0]
    if getattr(room, "mic_array", None) is not None and room.mic_array.R.size > 0:
        mr = np.asarray(room.mic_array.R, dtype=float).T
        if mr.shape[1] == 2:
            mr = np.column_stack([mr, np.full(len(mr), 1.2)])
        all_pts.append(mr[:, :3])
    for s in getattr(room, "sources", []):
        sp = np.asarray(s.position, dtype=float).ravel()
        if len(sp) == 2:
            sp = np.array([sp[0], sp[1], 1.2])
        all_pts.append(sp[:3][None, :])

    if all_pts:
        cat = np.vstack(all_pts)
        bbox = np.vstack([cat.min(axis=0), cat.max(axis=0)])
    else:
        bbox = np.array([[0.0, 0.0, 0.0], [5.0, 4.0, 3.0]], dtype=float)

    z_min, z_max = float(bbox[0, 2]), float(bbox[1, 2])
    z_span = max(z_max - z_min, 0.1)
    xy_span = max(float(np.max(bbox[1, :2] - bbox[0, :2])), 0.1)

    # Identify floor polygon (largest horizontal polygon near z_min)
    floor_poly_xy: np.ndarray | None = None
    best_floor_area = -1.0
    floor_idx: int | None = None

    if is_2d_extruded and parsed_raw:
        # Build floor & ceiling from 2D wall start points
        pts2 = np.array([pw["vertices"][0, :2] for pw in parsed_raw], dtype=float)
        if len(pts2) >= 3:
            floor_poly_xy = ensure_ccw_2d(pts2)
            z0, z1 = 0.0, nominal_h
            mean_a = float(np.mean([np.mean(pw["absorption"]) for pw in parsed_raw]))
            parsed_raw.append(
                dict(
                    idx=len(parsed_raw),
                    name="floor",
                    vertices=np.column_stack([floor_poly_xy, np.full(len(floor_poly_xy), z0)]),
                    normal=np.array([0.0, 0.0, -1.0]),
                    absorption=np.array([mean_a]),
                    scattering=np.array([0.1]),
                )
            )
            parsed_raw.append(
                dict(
                    idx=len(parsed_raw),
                    name="ceiling",
                    vertices=np.column_stack([floor_poly_xy[::-1], np.full(len(floor_poly_xy), z1)]),
                    normal=np.array([0.0, 0.0, 1.0]),
                    absorption=np.array([mean_a]),
                    scattering=np.array([0.1]),
                )
            )
            floor_idx = len(parsed_raw) - 2
    else:
        for i, pw in enumerate(parsed_raw):
            verts = pw["vertices"]
            if len(verts) < 3:
                continue
            n = pw["normal"]
            n_unit = n / max(float(np.linalg.norm(n)), 1e-12)
            z_mean = float(np.mean(verts[:, 2]))
            z_spread = float(np.ptp(verts[:, 2]))
            if abs(n_unit[2]) > 0.85 and z_spread < 0.08 * z_span and abs(z_mean - z_min) < 0.08 * z_span:
                area = abs(polygon_area_2d(verts[:, :2]))
                if area > best_floor_area:
                    best_floor_area = area
                    floor_poly_xy = ensure_ccw_2d(verts[:, :2])
                    floor_idx = i

    if floor_polygon_override is not None and len(floor_polygon_override) >= 3:
        floor_poly_xy = ensure_ccw_2d(np.asarray(floor_polygon_override, dtype=float)[:, :2])
    elif floor_poly_xy is None:
        # Fallback to bounding rectangle in XY
        x0, y0 = bbox[0, :2]
        x1, y1 = bbox[1, :2]
        floor_poly_xy = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)

    floor_area = abs(polygon_area_2d(floor_poly_xy))

    # Classify walls and ensure outward shell normals
    walls: list[WallMesh] = []
    wall_tags = wall_tags or {}
    wall_roles = wall_roles or {}
    wall_groups = wall_groups or {}
    wall_names_override = wall_names_override or {}

    for i, pw in enumerate(parsed_raw):
        verts = pw["vertices"]
        if len(verts) < 3:
            continue
        raw_idx = pw["idx"]
        wname = wall_names_override.get(raw_idx, pw["name"])
        normal = pw["normal"].copy()
        n_len = float(np.linalg.norm(normal))
        normal = normal / n_len if n_len > 1e-12 else polygon_normal_newell(verts)
        mean_abs = float(np.mean(pw["absorption"]))

        # Determine semantic role (prefer index-level explicit tag, then name-level)
        explicit_role = wall_roles.get(raw_idx) or wall_roles.get(wname)
        name_role = _classify_name_role(wname)
        z_mean = float(np.mean(verts[:, 2]))
        z_spread = float(np.ptp(verts[:, 2]))
        is_horizontal = abs(normal[2]) > 0.85 and z_spread < 0.08 * z_span

        role = explicit_role or ""
        if not role:
            if i == floor_idx or (name_role == "floor" and is_horizontal):
                role = "floor"
            elif is_horizontal and abs(z_mean - z_max) < 0.08 * z_span:
                poly_a = abs(polygon_area_2d(verts[:, :2]))
                if poly_a > 0.45 * max(floor_area, 1e-6):
                    role = "open_boundary" if mean_abs >= 0.95 else "ceiling"
                else:
                    role = name_role or "obstacle"
            elif name_role in (
                "robot_chassis",
                "robot_turret",
                "rack",
                "shelf",
                "pillar",
                "partition",
                "cubicle",
                "baffle",
                "canopy",
                "kiosk",
                "counter",
                "vehicle",
                "furniture",
                "obstacle",
            ):
                role = name_role
            elif is_horizontal:
                # Mid-height horizontal slab (top/bottom of box, table, canopy, landing)
                role = name_role or "obstacle"
            else:
                # Vertical or slanted face: check if it lies on the outer floor polygon boundary
                xy_pts = verts[:, :2]
                xy_span_w = np.ptp(xy_pts, axis=0)
                if np.hypot(xy_span_w[0], xy_span_w[1]) < 1e-6:
                    role = "obstacle"
                else:
                    dmat = np.linalg.norm(xy_pts[:, None, :] - xy_pts[None, :, :], axis=-1)
                    p_i, p_j = np.unravel_index(int(np.argmax(dmat)), dmat.shape)
                    on_bnd, out_n_xy = segment_on_polygon_boundary(
                        xy_pts[p_i], xy_pts[p_j], floor_poly_xy, tol=max(0.08, 0.01 * xy_span)
                    )
                    if on_bnd:
                        role = "open_boundary" if mean_abs >= 0.95 else "room_wall"
                        if out_n_xy is not None:
                            normal = np.array([out_n_xy[0], out_n_xy[1], 0.0], dtype=float)
                    else:
                        on_bbox = (
                            abs(float(np.mean(verts[:, 0])) - bbox[0, 0]) < 0.05
                            or abs(float(np.mean(verts[:, 0])) - bbox[1, 0]) < 0.05
                            or abs(float(np.mean(verts[:, 1])) - bbox[0, 1]) < 0.05
                            or abs(float(np.mean(verts[:, 1])) - bbox[1, 1]) < 0.05
                        )
                        if on_bbox and float(np.ptp(verts[:, 2])) > 0.65 * z_span and name_role is None:
                            role = "open_boundary" if mean_abs >= 0.95 else "room_wall"
                            cent = np.mean(verts, axis=0) - 0.5 * (bbox[0] + bbox[1])
                            if float(np.dot(normal[:2], cent[:2])) < 0:
                                normal = -normal
                        else:
                            role = name_role or "obstacle"

        # Guarantee consistent outward normal for room shell faces (enables exact cutaway)
        if role == "floor":
            normal = np.array([0.0, 0.0, -1.0], dtype=float)
        elif role == "ceiling" or (role == "open_boundary" and is_horizontal and abs(z_mean - z_max) < 0.1 * z_span):
            normal = np.array([0.0, 0.0, 1.0], dtype=float)
        elif role in ("room_wall", "open_boundary") and not is_horizontal:
            # Verify outward direction against CCW floor polygon boundary if available
            xy_pts = verts[:, :2]
            if len(xy_pts) >= 2:
                dmat = np.linalg.norm(xy_pts[:, None, :] - xy_pts[None, :, :], axis=-1)
                p_i, p_j = np.unravel_index(int(np.argmax(dmat)), dmat.shape)
                on_bnd, out_n_xy = segment_on_polygon_boundary(
                    xy_pts[p_i], xy_pts[p_j], floor_poly_xy, tol=max(0.12, 0.015 * xy_span)
                )
                if on_bnd and out_n_xy is not None:
                    normal = np.array([out_n_xy[0], out_n_xy[1], 0.0], dtype=float)

        mat_tag = wall_tags.get(raw_idx) or wall_tags.get(wname, "")
        grp_id = wall_groups.get(raw_idx) or wall_groups.get(wname, "")
        walls.append(
            WallMesh(
                name=wname,
                vertices=verts,
                normal=normal,
                absorption=pw["absorption"],
                scattering=pw["scattering"],
                role=role,
                material_tag=mat_tag,
                group_id=grp_id,
            )
        )

    obstacles = explicit_obstacles if explicit_obstacles is not None else _group_obstacle_walls(walls)

    # Extract sources
    sources: list[SourceSpec] = []
    pra_sources = list(getattr(room, "sources", []))
    for i, s in enumerate(pra_sources):
        pos = np.asarray(s.position, dtype=float).ravel()
        if len(pos) == 2:
            pos = np.array([pos[0], pos[1], 1.2], dtype=float)
        else:
            pos = pos[:3]
        if source_roles and i < len(source_roles):
            srole = source_roles[i]
        elif len(pra_sources) == 1:
            srole = "event"
        else:
            srole = ["event", "noise", "ego"][i] if i < 3 else f"source_{i}"
        if source_names and i < len(source_names):
            sname = source_names[i]
        else:
            sname = srole if srole in ("event", "noise", "ego") else f"src_{i + 1}"
        sources.append(SourceSpec(name=sname, role=srole, position=pos, color=source_color(srole, i)))

    # Extract microphones
    mic_array = getattr(room, "mic_array", None)
    if mic_array is not None and getattr(mic_array, "R", None) is not None and mic_array.R.size > 0:
        mpos = np.asarray(mic_array.R, dtype=float).T
        if mpos.shape[1] == 2:
            mpos = np.column_stack([mpos, np.full(len(mpos), 1.2)])
        mics = MicSpec(positions=mpos[:, :3])
    else:
        mics = MicSpec(positions=np.zeros((0, 3)))

    # Extract RIRs if computed
    rir_bundle = rirs_override
    if rir_bundle is None:
        pra_rir = getattr(room, "rir", None)
        fs = int(getattr(room, "fs", 16000))
        if pra_rir and len(pra_rir) > 0 and len(pra_rir[0]) > 0:
            n_m = len(pra_rir)
            n_s = len(pra_rir[0])
            rirs_dict: dict[str, np.ndarray] = {}
            primary_key = ""
            for si in range(n_s):
                chs = [np.asarray(pra_rir[mi][si], dtype=np.float32).ravel() for mi in range(n_m)]
                max_len = max((len(c) for c in chs), default=0)
                if max_len == 0:
                    continue
                mat = np.zeros((n_m, max_len), dtype=np.float32)
                for mi, c in enumerate(chs):
                    mat[mi, : len(c)] = c
                key = sources[si].name if si < len(sources) else f"source_{si}"
                rirs_dict[key] = mat
                if not primary_key:
                    primary_key = key
            if rirs_dict:
                rt60_rep: float | None = None
                try:
                    rt_mat = room.measure_rt60()
                    vals = np.asarray(rt_mat, dtype=float).ravel()
                    vals = vals[np.isfinite(vals) & (vals > 0)]
                    if len(vals) > 0:
                        rt60_rep = float(np.median(vals))
                except Exception:
                    rt60_rep = None
                rir_bundle = RirBundle(
                    fs=fs,
                    rirs=rirs_dict,
                    primary_key=primary_key,
                    rt60_reported=rt60_rep,
                )

    # Room volume
    try:
        vol = float(room.get_volume())
        if not np.isfinite(vol) or vol <= 0:
            vol = floor_area * z_span
    except Exception:
        vol = floor_area * z_span

    # Octave frequencies
    ob = getattr(room, "octave_bands", None)
    if ob is not None and hasattr(ob, "centers"):
        oct_freqs = np.asarray(ob.centers, dtype=float)
    else:
        oct_freqs = DEFAULT_OCTAVE_FREQS.copy()

    c_sound = float(getattr(room, "c", 343.0))
    room_cls = type(room).__name__
    auto_title = title or (f"{env_type.replace('_', ' ').title()}" if env_type != "custom_room" else f"Acoustic Environment ({room_cls})")
    dims = bbox[1] - bbox[0]
    auto_sub = subtitle or (
        f"{dims[0]:.1f} × {dims[1]:.1f} × {dims[2]:.1f} m · {vol:.0f} m³ · "
        f"{len(walls)} surfaces · {mics.count} mic{'s' if mics.count != 1 else ''}"
        + (" (2D room extruded for 3D view)" if is_2d_extruded else "")
    )

    return VizScene(
        title=auto_title,
        subtitle=auto_sub,
        env_type=env_type,
        walls=walls,
        obstacles=obstacles,
        sources=sources,
        mics=mics,
        robot=robot,
        rirs=rir_bundle,
        bbox=bbox,
        volume_m3=vol,
        floor_polygon_xy=floor_poly_xy,
        sound_speed=c_sound,
        octave_freqs=oct_freqs,
        is_2d_extruded=is_2d_extruded,
        metadata=dict(metadata or {}),
    )


# ---------------------------------------------------------------------------
# Adapter 2: EnvironmentScene / SceneSpec from hlrir.envs (duck-typed + exact)
# ---------------------------------------------------------------------------

def _first_not_none(*vals: Any) -> Any:
    for v in vals:
        if v is not None:
            return v
    return None


def _build_robot_display_walls(robot_mesh: Any, max_tris: int = 900) -> list[WallMesh]:
    """Build lightweight display-decimated `WallMesh` triangles from full CAD `robot_mesh`.

    Decouples `hlrir.viz` (3D cutaway, HTML viewer, orbit animation) from legacy
    `room.walls` proxy meshes while preserving crisp Unitree G1 CAD rendering.
    """
    if robot_mesh is None or getattr(robot_mesh, "asset", None) is None:
        return []
    tris, part_ids, part_hints = robot_mesh.world_triangles_with_parts(dtype=np.float64)
    n_total = len(tris)
    if n_total == 0:
        return []

    part_names = list(getattr(robot_mesh, "part_names", []) or [])
    part_mats = getattr(robot_mesh, "part_materials", {}) or {}
    metal_abs = np.asarray(
        (part_mats.get("metal") or {}).get("absorption", [0.06] * len(DEFAULT_OCTAVE_FREQS)),
        dtype=float,
    )
    dark_abs = np.asarray(
        (part_mats.get("dark") or {}).get("absorption", [0.12] * len(DEFAULT_OCTAVE_FREQS)),
        dtype=float,
    )
    metal_scat = np.asarray(
        (part_mats.get("metal") or {}).get("scattering", [0.25] * len(DEFAULT_OCTAVE_FREQS)),
        dtype=float,
    )
    dark_scat = np.asarray(
        (part_mats.get("dark") or {}).get("scattering", [0.30] * len(DEFAULT_OCTAVE_FREQS)),
        dtype=float,
    )

    step = max(1, n_total // max(1, int(max_tris)))
    sub_tris = tris[::step]
    sub_pids = part_ids[::step]

    e1 = sub_tris[:, 1] - sub_tris[:, 0]
    e2 = sub_tris[:, 2] - sub_tris[:, 0]
    normals = np.cross(e1, e2)
    norms = np.linalg.norm(normals, axis=1)

    walls_out: list[WallMesh] = []
    for k in range(len(sub_tris)):
        nl = float(norms[k])
        if nl < 1e-10:
            continue
        pid = int(sub_pids[k])
        hint = str(part_hints[pid]).lower() if 0 <= pid < len(part_hints) else "metal"
        pname = str(part_names[pid]) if 0 <= pid < len(part_names) else f"part_{pid}"
        is_dark = hint in ("black", "rubber", "dark")
        is_head = "head" in pname.lower() or "turret" in pname.lower()
        role = "robot_turret" if is_head else "robot_chassis"
        mtag = "robot_rubber_tire" if is_dark else "robot_chassis_metal"
        walls_out.append(
            WallMesh(
                name=f"robot_cad_{k}",
                vertices=sub_tris[k],
                normal=normals[k] / nl,
                absorption=dark_abs if is_dark else metal_abs,
                scattering=dark_scat if is_dark else metal_scat,
                role=role,
                material_tag=mtag,
                group_id=f"robot_{pname}",
                triangles=np.array([[0, 1, 2]], dtype=int),
            )
        )
    return walls_out


def _from_env_scene(obj: Any) -> VizScene:
    """Normalize an EnvironmentScene / SceneSpec object from `hlrir.envs`."""
    room = getattr(obj, "room", None)
    spec = getattr(obj, "spec", obj)

    env_type = str(
        getattr(spec, "env_name", None)
        or getattr(spec, "env_type", None)
        or getattr(spec, "env", None)
        or getattr(obj, "env_name", None)
        or getattr(obj, "name", "environment")
    )
    title = str(
        getattr(spec, "title", None)
        or getattr(spec, "display_name", None)
        or env_type.replace("_", " ").title()
    )
    subtitle = getattr(spec, "description", None) or getattr(spec, "subtitle", None)

    wall_tags: dict[int | str, str] = {}
    wall_roles: dict[int | str, str] = {}
    wall_groups: dict[int | str, str] = {}
    wall_names_override: dict[int, str] = {}

    # 1. Parse `spec.obstacles` (ObstacleSpec list from hlrir.envs)
    raw_obs = getattr(spec, "obstacles", None) or getattr(obj, "obstacles", None) or []
    obs_kind_by_name: dict[str, str] = {}
    explicit_obstacles: list[ObstacleSpec] | None = None
    if raw_obs:
        explicit_obstacles = []
        for o_idx, obs in enumerate(raw_obs):
            if isinstance(obs, Mapping):
                o_name = str(obs.get("name", f"obstacle_{o_idx + 1}"))
                o_kind = str(obs.get("kind", "obstacle"))
                o_mat = str(obs.get("material_name") or obs.get("material_tag") or obs.get("material") or "")
                w_idxs = list(obs.get("wall_indices") or [])
                fp = obs.get("footprint_xy")
                z_range = obs.get("z_range")
                mean_abs = float(obs.get("mean_absorption", 0.15))
                center = obs.get("center")
                size = obs.get("size")
                obj_id = obs.get("object_id")
            else:
                o_name = str(getattr(obs, "name", f"obstacle_{o_idx + 1}"))
                o_kind = str(getattr(obs, "kind", None) or getattr(obs, "category", "obstacle"))
                o_mat = str(
                    getattr(obs, "material_name", None)
                    or getattr(obs, "material_tag", None)
                    or getattr(obs, "material", "")
                    or ""
                )
                w_idxs = list(getattr(obs, "wall_indices", None) or [])
                fp = getattr(obs, "footprint_xy", None)
                z_range = getattr(obs, "z_range", None)
                mean_abs = float(getattr(obs, "mean_absorption", 0.15))
                center = getattr(obs, "center", None)
                size = getattr(obs, "size", None)
                obj_id = getattr(obs, "object_id", None)

            obs_kind_by_name[o_name] = o_kind
            for wi in w_idxs:
                wall_roles[int(wi)] = o_kind
                wall_groups[int(wi)] = str(obj_id or o_name)
                if o_mat:
                    wall_tags[int(wi)] = o_mat

            # For n-sided prisms (len(w_idxs) >= 8), extract the true octagonal/polygonal
            # horizontal footprint from `room.walls` so round tables, plants, tree canopies,
            # and human heads render as crisp polygons rather than bounding squares!
            prism_fp: np.ndarray | None = None
            if room is not None and len(w_idxs) >= 8:
                best_z = -float("inf")
                for wi in w_idxs:
                    if 0 <= int(wi) < len(room.walls):
                        rw = room.walls[int(wi)]
                        nrm = np.asarray(rw.normal, dtype=float)
                        if abs(float(nrm[2])) > 0.9 and rw.corners.shape[1] >= 5:
                            z_mean = float(np.mean(rw.corners[2, :]))
                            if z_mean > best_z:
                                best_z = z_mean
                                prism_fp = ensure_ccw_2d(rw.corners[:2, :].T)

            if prism_fp is not None:
                fp_arr = prism_fp
            elif fp is not None:
                fp_arr = np.asarray(fp, dtype=float)[:, :2]
            elif center is not None and size is not None:
                fp_arr = rect_corners_2d(center[:2], float(size[0]), float(size[1]), 0.0)
            else:
                fp_arr = np.zeros((0, 2), dtype=float)

            if len(fp_arr) > 0 and z_range is not None:
                bbox_o = np.array(
                    [
                        [float(fp_arr[:, 0].min()), float(fp_arr[:, 1].min()), float(z_range[0])],
                        [float(fp_arr[:, 0].max()), float(fp_arr[:, 1].max()), float(z_range[1])],
                    ],
                    dtype=float,
                )
            elif center is not None and size is not None:
                c = np.asarray(center, dtype=float)
                sz = np.asarray(size, dtype=float)
                bbox_o = np.vstack([c - 0.5 * sz, c + 0.5 * sz])
            else:
                bbox_o = np.zeros((2, 3), dtype=float)

            explicit_obstacles.append(
                ObstacleSpec(
                    name=o_name,
                    kind=o_kind,
                    material_tag=o_mat,
                    bbox=bbox_o,
                    footprint_xy=fp_arr,
                    mean_absorption=mean_abs,
                    wall_indices=[int(wi) for wi in w_idxs],
                    object_id=str(obj_id) if obj_id else None,
                )
            )

    # 2. Parse `spec.wall_tags` (1-to-1 list[WallTag] or legacy dict)
    raw_wall_tags = getattr(spec, "wall_tags", None) or getattr(obj, "wall_tags", None)
    if isinstance(raw_wall_tags, (list, tuple)):
        for pos, wt in enumerate(raw_wall_tags):
            wi = int(getattr(wt, "wall_index", pos))
            wname = str(getattr(wt, "wall_name", "") or f"wall_{wi}")
            role_raw = str(getattr(wt, "role", "wall")).lower()
            is_open = bool(getattr(wt, "is_open", False))
            mat_name = str(getattr(wt, "material_name", "") or "")
            obs_name = getattr(wt, "obstacle_name", None)
            wall_names_override[wi] = wname

            if is_open or role_raw in ("open_sky", "open_portal", "open_boundary"):
                mapped_role = "open_boundary"
            elif role_raw == "floor":
                mapped_role = "floor"
            elif role_raw == "ceiling":
                mapped_role = "ceiling"
            elif role_raw in ("wall", "facade", "glass", "room_wall"):
                mapped_role = "room_wall"
                if role_raw == "glass" and "glass" not in mat_name.lower():
                    mat_name = f"glass ({mat_name})" if mat_name else "glass"
            elif role_raw in ("robot_chassis", "robot_turret"):
                mapped_role = role_raw
            elif obs_name and obs_name in obs_kind_by_name:
                mapped_role = obs_kind_by_name[obs_name]
            else:
                mapped_role = role_raw or "obstacle"

            wall_roles[wi] = mapped_role
            if mat_name:
                wall_tags[wi] = mat_name
            if obs_name and wi not in wall_groups:
                wall_groups[wi] = str(obs_name)
    elif isinstance(raw_wall_tags, Mapping):
        for k, v in raw_wall_tags.items():
            wall_tags[str(k)] = str(v)

    # 3. Extract robot spec from `spec.mic_array` (or `.robot`)
    robot_spec: RobotSpec | None = None
    ma = _first_not_none(getattr(spec, "mic_array", None), getattr(obj, "mic_array", None))
    rob = _first_not_none(getattr(spec, "robot", None), getattr(obj, "robot", None))
    rob_src = ma if (ma is not None and getattr(ma, "robot_center_xy", None) is not None) else rob
    if rob_src is not None:
        if isinstance(rob_src, Mapping):
            cxy = _first_not_none(rob_src.get("robot_center_xy"), rob_src.get("center_xy"), rob_src.get("robot_center"))
            lwh = _first_not_none(rob_src.get("chassis_lwh"), rob_src.get("lwh"))
            yaw_deg = float(rob_src.get("yaw_deg", math.degrees(float(rob_src.get("yaw_rad", 0.0)))))
            lay = str(rob_src.get("layout") or rob_src.get("array_layout") or "")
            tw = float(rob_src.get("turret_w") or 0.0)
            th = float(rob_src.get("turret_h") or 0.0)
            z_cl = float(rob_src.get("chassis_z_clearance") or 0.0)
            rr = float(rob_src.get("ring_radius") or 0.0)
        else:
            cxy = _first_not_none(getattr(rob_src, "robot_center_xy", None), getattr(rob_src, "center_xy", None))
            lwh = _first_not_none(getattr(rob_src, "chassis_lwh", None), getattr(rob_src, "lwh", None))
            yaw_d = getattr(rob_src, "yaw_deg", None)
            yaw_deg = float(yaw_d) if yaw_d is not None else math.degrees(float(getattr(rob_src, "yaw_rad", 0.0) or 0.0))
            lay = str(getattr(rob_src, "layout", None) or getattr(rob_src, "array_layout", "") or "")
            tw = float(getattr(rob_src, "turret_w", 0.0) or 0.0)
            th = float(getattr(rob_src, "turret_h", 0.0) or 0.0)
            z_cl = float(getattr(rob_src, "chassis_z_clearance", 0.0) or 0.0)
            rr = float(getattr(rob_src, "ring_radius", 0.0) or 0.0)
        if cxy is not None and lwh is not None:
            robot_spec = RobotSpec(
                center_xy=np.asarray(cxy, dtype=float)[:2],
                chassis_lwh=(float(lwh[0]), float(lwh[1]), float(lwh[2])),
                yaw_deg=yaw_deg,
                layout=lay,
                turret_w=tw,
                turret_h=th,
                z_base=z_cl,
                ring_radius=rr,
            )

    # 4. Source metadata (`spec.sources`)
    src_meta = _first_not_none(getattr(spec, "sources", None), getattr(obj, "sources", None))
    src_names: list[str] | None = None
    src_roles: list[str] | None = None
    if isinstance(src_meta, (list, tuple)) and len(src_meta) > 0:
        src_names, src_roles = [], []
        for si, sm in enumerate(src_meta):
            if isinstance(sm, Mapping):
                role = str(sm.get("role", "source"))
                label = str(sm.get("label") or sm.get("name") or role)
            else:
                role = str(getattr(sm, "role", "source"))
                label = str(getattr(sm, "label", None) or getattr(sm, "name", None) or role)
            src_names.append(label)
            src_roles.append(role)

    # 5. Footprint polygon & acoustic stats metadata
    fp_poly = _first_not_none(getattr(spec, "footprint_xy", None), getattr(obj, "footprint_xy", None))
    fp_override = None
    if fp_poly is not None:
        arr = np.asarray(fp_poly, dtype=float)
        if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] >= 3:
            arr = arr.T
        if arr.ndim == 2 and len(arr) >= 3:
            fp_override = ensure_ccw_2d(arr[:, :2])

    meta_dict: dict[str, Any] = {}
    for attr in ("category", "seed", "is_semi_outdoor", "is_convex", "materials_used"):
        val = getattr(spec, attr, None)
        if val is not None:
            meta_dict[attr] = val

    ac = getattr(spec, "acoustics", None) or getattr(obj, "acoustics", None)
    if ac is not None:
        for attr in ("rt60_s", "rt60_sabine_s", "rt60_eyring_s", "event_drr_db", "noise_drr_db", "volume_m3", "surface_area_m2"):
            val = getattr(ac, attr, None)
            if val is not None:
                meta_dict[attr] = val

    if room is not None:
        scene = _from_pra_room(
            room,
            title=title,
            subtitle=str(subtitle) if subtitle else None,
            env_type=env_type,
            source_names=src_names,
            source_roles=src_roles,
            wall_tags=wall_tags,
            wall_roles=wall_roles,
            wall_groups=wall_groups,
            wall_names_override=wall_names_override,
            robot=robot_spec,
            floor_polygon_override=fp_override,
            explicit_obstacles=explicit_obstacles,
            metadata=meta_dict,
        )
        # Prefer SceneSpec's reported volume & rt60 when available
        if ac is not None:
            if getattr(ac, "volume_m3", None) and ac.volume_m3 > 0:
                scene.volume_m3 = float(ac.volume_m3)
            if scene.rirs is not None and scene.rirs.rt60_reported is None and getattr(ac, "rt60_s", None):
                scene.rirs.rt60_reported = float(ac.rt60_s)

        # Decouple 3D robot rendering from room.walls proxy meshes: source directly from `robot_mesh`
        rob_mesh = getattr(spec, "robot_mesh", None) or getattr(obj, "robot_mesh", None)
        has_robot_walls = any(w.role in ("robot_chassis", "robot_turret") for w in scene.walls)
        if rob_mesh is not None and not has_robot_walls:
            scene.walls.extend(_build_robot_display_walls(rob_mesh, max_tris=900))
        return scene

    raise TypeError(f"Unsupported EnvironmentScene object without .room: {type(obj)}")


# ---------------------------------------------------------------------------
# Adapter 3: Manifest row dict and/or .npz file
# ---------------------------------------------------------------------------

def _from_manifest_or_npz(
    row: Mapping[str, Any] | None,
    npz_path: str | Path | None = None,
    base_dir: str | Path | None = None,
) -> VizScene:
    npz_data: dict[str, np.ndarray] = {}
    resolved_npz: Path | None = None
    if npz_path is not None:
        p = Path(npz_path)
        if p.exists():
            resolved_npz = p
    elif row and row.get("npz"):
        candidates = [Path(row["npz"])]
        if base_dir is not None:
            candidates.insert(0, Path(base_dir) / row["npz"])
        for cand in candidates:
            if cand.exists():
                resolved_npz = cand
                break

    if resolved_npz is not None:
        with np.load(resolved_npz, allow_pickle=True) as d:
            npz_data = {k: np.asarray(d[k]) for k in d.files}

        # Try pairing with sibling manifest.jsonl if row wasn't supplied
        if row is None:
            stem = resolved_npz.stem
            for cand_m in (
                resolved_npz.parent.parent / "manifest.jsonl",
                resolved_npz.parent / "manifest.jsonl",
            ):
                if cand_m.exists():
                    with open(cand_m) as f:
                        for line in f:
                            if f'"{stem}"' in line:
                                parsed = json.loads(line)
                                if parsed.get("id") == stem:
                                    row = parsed
                                    break
                    if row is not None:
                        break

    row = dict(row or {})
    room_dim = np.asarray(
        row.get("room_dim", npz_data.get("room_dim", [8.0, 6.0, 3.0])), dtype=float
    ).ravel()[:3]
    L_r, W_r, H_r = float(room_dim[0]), float(room_dim[1]), float(room_dim[2])
    mats = row.get("materials") or {}
    a_floor = _guess_material_alpha(str(mats.get("floor", "vinyl")), 0.08)
    a_ceil = _guess_material_alpha(str(mats.get("ceiling", "plasterboard")), 0.28)
    a_wall = _guess_material_alpha(str(mats.get("wall", mats.get("walls", "concrete"))), 0.14)

    # Build 6 shoebox shell walls
    walls: list[WallMesh] = []
    box_faces = [
        ("floor", [[0, 0, 0], [L_r, 0, 0], [L_r, W_r, 0], [0, W_r, 0]], [0, 0, -1], a_floor, "floor", str(mats.get("floor", ""))),
        ("ceiling", [[0, 0, H_r], [0, W_r, H_r], [L_r, W_r, H_r], [L_r, 0, H_r]], [0, 0, 1], a_ceil, "ceiling", str(mats.get("ceiling", ""))),
        ("south", [[0, 0, 0], [L_r, 0, 0], [L_r, 0, H_r], [0, 0, H_r]], [0, -1, 0], a_wall, "room_wall", str(mats.get("wall", ""))),
        ("north", [[L_r, W_r, 0], [0, W_r, 0], [0, W_r, H_r], [L_r, W_r, H_r]], [0, 1, 0], a_wall, "room_wall", str(mats.get("wall", ""))),
        ("west", [[0, W_r, 0], [0, 0, 0], [0, 0, H_r], [0, W_r, H_r]], [-1, 0, 0], a_wall, "room_wall", str(mats.get("wall", ""))),
        ("east", [[L_r, 0, 0], [L_r, W_r, 0], [L_r, W_r, H_r], [L_r, 0, H_r]], [1, 0, 0], a_wall, "room_wall", str(mats.get("wall", ""))),
    ]
    for name, verts, norm, alpha_val, role, mtag in box_faces:
        walls.append(
            WallMesh(
                name=name,
                vertices=np.array(verts, dtype=float),
                normal=np.array(norm, dtype=float),
                absorption=np.full(len(DEFAULT_OCTAVE_FREQS), alpha_val),
                scattering=np.full(len(DEFAULT_OCTAVE_FREQS), 0.15),
                role=role,
                material_tag=mtag,
            )
        )

    # Robot chassis & turret if present
    robot_spec: RobotSpec | None = None
    robot_center = row.get("robot_center", npz_data.get("robot_center"))
    if robot_center is not None:
        rc = np.asarray(robot_center, dtype=float).ravel()[:2]
        c_lwh = row.get("chassis_lwh", [0.60, 0.50, 0.45])
        yaw_deg = float(row.get("yaw_deg", 0.0))
        layout = str(row.get("array_layout", ""))
        tw = 0.13 if layout == "top_ring_turret" else 0.0
        th = 0.12 if layout == "top_ring_turret" else 0.0
        robot_spec = RobotSpec(
            center_xy=rc,
            chassis_lwh=(float(c_lwh[0]), float(c_lwh[1]), float(c_lwh[2])),
            yaw_deg=yaw_deg,
            layout=layout,
            turret_w=tw,
            turret_h=th,
        )
        for fi, (qv, qn) in enumerate(box_mesh_faces(rc, c_lwh[0], c_lwh[1], 0.0, c_lwh[2], yaw_deg)):
            walls.append(
                WallMesh(
                    name=f"robot_chassis_{fi}",
                    vertices=qv,
                    normal=qn,
                    absorption=np.full(len(DEFAULT_OCTAVE_FREQS), 0.06),
                    scattering=np.full(len(DEFAULT_OCTAVE_FREQS), 0.25),
                    role="robot_chassis",
                    material_tag="robot_chassis",
                    group_id="robot_chassis",
                )
            )
        if tw > 0 and th > 0:
            for fi, (qv, qn) in enumerate(box_mesh_faces(rc, tw, tw, c_lwh[2], c_lwh[2] + th, yaw_deg)):
                walls.append(
                    WallMesh(
                        name=f"robot_turret_{fi}",
                        vertices=qv,
                        normal=qn,
                        absorption=np.full(len(DEFAULT_OCTAVE_FREQS), 0.06),
                        scattering=np.full(len(DEFAULT_OCTAVE_FREQS), 0.20),
                        role="robot_turret",
                        material_tag="sensor_turret",
                        group_id="robot_turret",
                    )
                )

    obstacles = _group_obstacle_walls(walls)

    # Sources
    sources: list[SourceSpec] = []
    for role in ("event", "noise", "ego"):
        pos = row.get(f"{role}_src", npz_data.get(f"{role}_src"))
        if pos is not None:
            sources.append(SourceSpec(name=role, role=role, position=np.asarray(pos, dtype=float)[:3]))

    # Mics
    mic_coords = row.get("mic_coords", npz_data.get("mic_coords"))
    mics = MicSpec(positions=np.asarray(mic_coords, dtype=float) if mic_coords is not None else np.zeros((0, 3)))

    # RIRs from npz
    rir_bundle: RirBundle | None = None
    rirs_dict: dict[str, np.ndarray] = {}
    for role in ("event", "noise", "ego"):
        k = f"{role}_rir"
        if k in npz_data:
            arr = np.asarray(npz_data[k], dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            rirs_dict[role] = arr
    if rirs_dict:
        fs = int(row.get("fs", 32000))
        pk = "event" if "event" in rirs_dict else next(iter(rirs_dict))
        rt_rep = row.get("rt60_s")
        rir_bundle = RirBundle(
            fs=fs,
            rirs=rirs_dict,
            primary_key=pk,
            rt60_reported=float(rt_rep) if rt_rep is not None else None,
        )

    env_type = str(row.get("env", "robot_bank"))
    rid = str(row.get("id", resolved_npz.stem if resolved_npz else "scene"))
    title = f"{env_type.replace('_', ' ').title()} · {rid}"
    vol = L_r * W_r * H_r
    lay_str = f" · {robot_spec.layout}" if (robot_spec and robot_spec.layout) else ""
    subtitle = f"{L_r:.1f} × {W_r:.1f} × {H_r:.1f} m · {vol:.0f} m³ · {mics.count} mics{lay_str}"
    floor_poly = np.array([[0, 0], [L_r, 0], [L_r, W_r], [0, W_r]], dtype=float)
    bbox = np.array([[0.0, 0.0, 0.0], [L_r, W_r, H_r]], dtype=float)

    return VizScene(
        title=title,
        subtitle=subtitle,
        env_type=env_type,
        walls=walls,
        obstacles=obstacles,
        sources=sources,
        mics=mics,
        robot=robot_spec,
        rirs=rir_bundle,
        bbox=bbox,
        volume_m3=vol,
        floor_polygon_xy=floor_poly,
        sound_speed=343.0,
        metadata={k: v for k, v in row.items() if k not in ("mic_coords",)},
    )


# ---------------------------------------------------------------------------
# Adapter 4: CompiledAcousticScene (`hlrir.usd`)
# ---------------------------------------------------------------------------

def _from_compiled_usd_scene(compiled: Any) -> VizScene:
    """Convert a `CompiledAcousticScene` into a snappy `VizScene` for 3D HTML/sheet inspection."""
    rm = compiled.room_mesh
    mats = compiled.materials
    wp = compiled.wall_planes
    obj_by_id = {int(o.obj_id): o for o in compiled.objects}

    bmin = np.asarray(compiled.qa.bounds_min, dtype=float)
    bmax = np.asarray(compiled.qa.bounds_max, dtype=float)
    bbox = np.vstack([bmin, bmax])
    dims = bmax - bmin

    walls: list[WallMesh] = []
    # 1. Extracted major ISM planar patches (compact, exact structural/portal geometry)
    seen_patches: set[int] = set()
    for p_row in range(wp.n_walls):
        pid = int(wp.wall_ids[p_row])
        if pid in seen_patches:
            continue
        seen_patches.add(pid)
        t_idx = np.where(rm.tri_wall_ids == pid)[0]
        if t_idx.size == 0:
            continue
        # Cap per-patch triangles for snappy browser rendering on high-poly scans
        if t_idx.size > 600:
            t_idx = t_idx[np.linspace(0, t_idx.size - 1, 600, dtype=int)]
        sub_f = rm.indices[t_idx]
        uniq_v, inv = np.unique(sub_f.reshape(-1), return_inverse=True)
        verts_p = rm.vertices[uniq_v].astype(float)
        tris_p = inv.reshape(-1, 3).astype(np.int32)
        mid = int(rm.tri_mat_ids[t_idx[0]])
        oid = int(rm.tri_obj_ids[t_idx[0]]) if rm.tri_obj_ids is not None else -1
        obj = obj_by_id.get(oid)
        label = obj.label if obj is not None else "wall"
        role = (
            "floor" if label == "floor"
            else ("ceiling" if label == "ceiling"
                  else ("open_boundary" if obj is not None and obj.portal_state == "semi_open" else "room_wall"))
        )
        walls.append(
            WallMesh(
                name=f"plane_{pid}_{label}",
                vertices=verts_p,
                normal=wp.normals[p_row].astype(float),
                absorption=mats.absorption[mid].astype(float),
                scattering=mats.scattering[mid].astype(float),
                role=role,
                material_tag=mats.names[mid] if mid < len(mats.names) else label,
                group_id=obj.name if obj is not None else f"plane_{pid}",
                triangles=tris_p,
            )
        )

    # 2. Key semantic objects (portals, appliances, fixtures, major furniture) as crisp 3D boxes
    obstacles: list[ObstacleSpec] = []
    for o in compiled.objects:
        if o.role in ("shell", "clutter"):
            continue
        o_min = np.asarray(o.bbox_min, dtype=float)
        o_max = np.asarray(o.bbox_max, dtype=float)
        o_sz = o_max - o_min
        if float(np.max(o_sz)) < 0.15:
            continue
        # Look up representative material absorption
        alpha_v = np.array([_guess_material_alpha(o.material_preset, 0.25)], dtype=float)
        scat_v = np.array([0.12], dtype=float)
        if rm.tri_obj_ids is not None:
            ot = np.where(rm.tri_obj_ids == o.obj_id)[0]
            if ot.size > 0:
                mid_o = int(rm.tri_mat_ids[ot[0]])
                alpha_v = mats.absorption[mid_o].astype(float)
                scat_v = mats.scattering[mid_o].astype(float)

        box_role = "open_boundary" if o.portal_state in ("open", "semi_open") else o.role
        w_start = len(walls)
        for face_v, face_n in box_mesh_faces(
            0.5 * (o_min[0] + o_max[0]),
            0.5 * (o_min[1] + o_max[1]),
            o_sz[0],
            o_sz[1],
            o_min[2],
            o_max[2],
            yaw_rad=0.0,
        ):
            walls.append(
                WallMesh(
                    name=f"{o.label}:{o.name}",
                    vertices=face_v,
                    normal=face_n,
                    absorption=alpha_v,
                    scattering=scat_v,
                    role=box_role,
                    material_tag=o.material_preset,
                    group_id=o.name,
                )
            )
        fp = np.array(
            [[o_min[0], o_min[1]], [o_max[0], o_min[1]], [o_max[0], o_max[1]], [o_min[0], o_max[1]]],
            dtype=float,
        )
        obstacles.append(
            ObstacleSpec(
                name=f"{o.label} ({o.name})",
                kind=o.role,
                material_tag=o.material_preset,
                bbox=np.vstack([o_min, o_max]),
                footprint_xy=fp,
                mean_absorption=float(np.mean(alpha_v)),
                wall_indices=list(range(w_start, len(walls))),
                object_id=str(o.obj_id),
            )
        )

    floor_poly = np.array(
        [[bmin[0], bmin[1]], [bmax[0], bmin[1]], [bmax[0], bmax[1]], [bmin[0], bmax[1]]],
        dtype=float,
    )
    lv = compiled.primary_level
    if lv is not None and np.any(lv.walkable_mask):
        rr, cc = np.where(lv.walkable_mask)
        pts_w = np.column_stack(
            [
                lv.grid_origin_xy[0] + (cc + 0.5) * lv.cell_size_m,
                lv.grid_origin_xy[1] + (rr + 0.5) * lv.cell_size_m,
            ]
        )
        hull = _convex_hull_2d(pts_w)
        if len(hull) >= 3:
            floor_poly = hull

    title = f"USD · {compiled.scene_id} ({compiled.profile})"
    subtitle = (
        f"{dims[0]:.1f} × {dims[1]:.1f} × {dims[2]:.1f} m · "
        f"{compiled.volume_m3:.0f} m³ · {wp.n_walls} ISM planes · "
        f"{compiled.qa.walkable_area_m2:.1f} m² walkable"
    )
    return VizScene(
        title=title,
        subtitle=subtitle,
        env_type=f"usd_{compiled.profile}",
        walls=walls,
        obstacles=obstacles,
        sources=[],
        mics=MicSpec(positions=np.zeros((0, 3))),
        robot=None,
        rirs=None,
        bbox=bbox,
        volume_m3=compiled.volume_m3,
        floor_polygon_xy=floor_poly,
        sound_speed=float(compiled.c),
        metadata={"qa": compiled.qa.to_dict(), **dict(compiled.metadata)},
    )


# ---------------------------------------------------------------------------
# Public normalizer & manifest convenience loader
# ---------------------------------------------------------------------------

def normalize_scene(
    env: Any,
    *,
    npz_path: str | Path | None = None,
    base_dir: str | Path | None = None,
    title: str | None = None,
    subtitle: str | None = None,
) -> VizScene:
    """Convert any supported acoustic environment into a `VizScene`.

    Supported inputs:
      - `VizScene` (returned directly)
      - `pyroomacoustics.Room` / `pra.ShoeBox`
      - `EnvironmentScene` / `SceneSpec` wrapper exposing `.room`
      - Manifest row `dict` (optionally with `npz_path` or `base_dir`)
      - Path (`str` or `Path`) to a `.npz` RIR file
      - `(manifest_row_dict, npz_path)` 2-tuple
    """
    if isinstance(env, VizScene):
        return env

    if isinstance(env, (str, Path)):
        p = Path(env)
        if p.suffix.lower() == ".npz":
            scene = _from_manifest_or_npz(None, npz_path=p, base_dir=base_dir)
        elif p.suffix.lower() in (".jsonl", ".json"):
            scene = load_manifest_scene(p, 0, npz_dir=base_dir)
        else:
            raise ValueError(f"Unsupported file path for normalize_scene: {p}")
    elif isinstance(env, tuple) and len(env) == 2 and isinstance(env[0], Mapping):
        scene = _from_manifest_or_npz(env[0], npz_path=env[1], base_dir=base_dir)
    elif isinstance(env, Mapping):
        scene = _from_manifest_or_npz(env, npz_path=npz_path, base_dir=base_dir)
    elif hasattr(env, "room_mesh") and hasattr(env, "wall_planes") and hasattr(env, "objects"):
        scene = _from_compiled_usd_scene(env)
    elif hasattr(env, "room") and hasattr(getattr(env, "room"), "walls"):
        scene = _from_env_scene(env)
    elif hasattr(env, "walls") and hasattr(env, "sources"):
        scene = _from_pra_room(env, title=title, subtitle=subtitle)
    else:
        raise TypeError(
            f"Unsupported environment input of type {type(env).__name__}. "
            "Expected pyroomacoustics.Room, EnvironmentScene, manifest dict, or .npz path."
        )

    if title:
        scene.title = title
    if subtitle:
        scene.subtitle = subtitle
    return scene


def load_manifest_scene(
    manifest_path: str | Path,
    selector: int | str = 0,
    npz_dir: str | Path | None = None,
) -> VizScene:
    """Load one scene from a JSONL manifest by integer index or room `id`/`env`."""
    mpath = Path(manifest_path)
    rows: list[dict[str, Any]] = []
    with open(mpath) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"Empty manifest: {mpath}")

    chosen: dict[str, Any] | None = None
    if isinstance(selector, int):
        chosen = rows[selector]
    else:
        for r in rows:
            if r.get("id") == selector:
                chosen = r
                break
        if chosen is None:
            env_rows = [r for r in rows if r.get("env") == selector]
            if env_rows:
                env_rows.sort(key=lambda r: (r.get("rt60_s", 0.0), r.get("id", "")))
                chosen = env_rows[len(env_rows) // 2]
    if chosen is None:
        raise KeyError(f"Selector {selector!r} not found in {mpath}")

    base = Path(npz_dir) if npz_dir is not None else mpath.parent
    return _from_manifest_or_npz(chosen, base_dir=base)
