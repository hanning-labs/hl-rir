"""General-purpose CAD STL / OBJ / MuJoCo Menagerie MJCF robot mesh loader.

Loads any standalone `.stl` / `.obj` mesh or any MuJoCo Menagerie `.xml` robot
directory (starting with the bundled Unitree G1 full CAD STLs) using pure NumPy,
preserving the complete CAD triangle mesh (393,270 triangles for Unitree G1) for
native NVIDIA Warp BVH acoustic ray tracing and visualization.
"""

from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ASSETS_ROBOTS_DIR: Path = Path(__file__).resolve().parent.parent / "assets" / "robots"

# Built-in bundled robot assets (name -> relative MJCF/STL entry path inside ASSETS_ROBOTS_DIR)
BUILTIN_ROBOT_ASSETS: dict[str, str] = {
    "unitree_g1": "unitree_g1/g1.xml",
}


@dataclass(frozen=True)
class MeshPart:
    """Single named link/sub-mesh of a robot in local meters (`z_min >= 0`)."""

    name: str
    triangles: np.ndarray  # (T, 3, 3) float64
    material_hint: str = "metal"  # "metal" | "black" | "rubber" | ...

    @property
    def n_triangles(self) -> int:
        return int(self.triangles.shape[0])

    @property
    def bounds_min(self) -> np.ndarray:
        return np.min(self.triangles.reshape(-1, 3), axis=0)

    @property
    def bounds_max(self) -> np.ndarray:
        return np.max(self.triangles.reshape(-1, 3), axis=0)


@dataclass(frozen=True)
class RobotMeshAsset:
    """Loaded full CAD robot mesh asset normalized to ground (`z_min == 0`) & centered XY."""

    name: str
    source_path: str
    parts: tuple[MeshPart, ...]
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    keyframe: str = "stand"

    @property
    def size_lwh(self) -> tuple[float, float, float]:
        return (
            float(self.bounds_max[0] - self.bounds_min[0]),
            float(self.bounds_max[1] - self.bounds_min[1]),
            float(self.bounds_max[2] - self.bounds_min[2]),
        )

    @property
    def total_triangles(self) -> int:
        return sum(p.n_triangles for p in self.parts)

    @property
    def height(self) -> float:
        return float(self.bounds_max[2] - self.bounds_min[2])

    def full_triangles_local(self) -> np.ndarray:
        """All full CAD triangles stacked as `(T_total, 3, 3)` float64 in local meters."""
        if not self.parts:
            return np.zeros((0, 3, 3), dtype=np.float64)
        return np.vstack([p.triangles for p in self.parts])

    def full_triangles_with_parts(
        self, *, dtype: Any = np.float32
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Return `(local_triangles (T, 3, 3), part_ids (T,) int32, part_material_hints)`.

        Preserves per-link material hints (`metal`, `black`, `rubber`, etc.) for
        GPU BVH ray-tracing backends without duplicating vertex copies per room.
        """
        if not self.parts:
            return (
                np.zeros((0, 3, 3), dtype=dtype),
                np.zeros((0,), dtype=np.int32),
                [],
            )
        tris = np.vstack([p.triangles for p in self.parts]).astype(dtype, copy=False)
        part_ids = np.concatenate(
            [np.full(p.n_triangles, idx, dtype=np.int32) for idx, p in enumerate(self.parts)]
        )
        hints = [str(p.material_hint) for p in self.parts]
        return np.ascontiguousarray(tris), part_ids, hints

    def world_triangles(
        self,
        center_xy: tuple[float, float],
        yaw_rad: float,
        z_offset: float = 0.003,
    ) -> np.ndarray:
        """Transform full CAD STL triangles into world coordinates `(T_total, 3, 3)`."""
        return transform_triangles(self.full_triangles_local(), center_xy, yaw_rad, z_offset)

    def world_triangles_with_parts(
        self,
        center_xy: tuple[float, float],
        yaw_rad: float,
        z_offset: float = 0.003,
        *,
        dtype: Any = np.float32,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Transform full CAD triangles into world coords while preserving per-part material hints."""
        local_tris, part_ids, hints = self.full_triangles_with_parts(dtype=np.float64)
        world_tris = transform_triangles(local_tris, center_xy, yaw_rad, z_offset).astype(
            dtype, copy=False
        )
        return np.ascontiguousarray(world_tris), part_ids, hints

    def all_vertices_local(self) -> np.ndarray:
        """All local CAD vertices as `(V, 3)` float64."""
        if not self.parts:
            return np.zeros((0, 3), dtype=np.float64)
        return np.vstack([p.triangles.reshape(-1, 3) for p in self.parts])

    def slice_bounds(
        self, z_lo_frac: float, z_hi_frac: float
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        """Inspect actual CAD vertices within fractional height band `[z_lo_frac, z_hi_frac]`.

        Returns `(xy_min (2,), xy_max (2,), max_radius_from_slice_center, slice_center_xy (2,))`.
        """
        verts = self.all_vertices_local()
        z0 = self.bounds_min[2] + float(z_lo_frac) * self.height
        z1 = self.bounds_min[2] + float(z_hi_frac) * self.height
        mask = (verts[:, 2] >= z0) & (verts[:, 2] <= z1)
        sub = verts[mask] if np.any(mask) else verts
        xy_min = np.min(sub[:, :2], axis=0)
        xy_max = np.max(sub[:, :2], axis=0)
        ctr_xy = 0.5 * (xy_min + xy_max)
        max_r = float(np.max(np.linalg.norm(sub[:, :2] - ctr_xy[None, :], axis=1)))
        return xy_min, xy_max, max_r, ctr_xy


# ---------------------------------------------------------------------------
# Pure-NumPy STL & OBJ mesh loaders
# ---------------------------------------------------------------------------

def load_stl(path: str | Path) -> np.ndarray:
    """Load a binary or ASCII `.stl` file into `(T, 3, 3)` float64 triangles."""
    p = Path(path)
    data = p.read_bytes()
    if len(data) >= 84:
        n_tris = struct.unpack("<I", data[80:84])[0]
        expected_len = 84 + n_tris * 50
        if n_tris > 0 and expected_len == len(data):
            dt = np.dtype([("n", "<3f4"), ("v", "<9f4"), ("attr", "<u2")])
            arr = np.frombuffer(data[84:expected_len], dtype=dt)
            return arr["v"].reshape(-1, 3, 3).astype(np.float64)

    # ASCII STL fallback
    verts: list[list[float]] = []
    for line in data.decode("utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            parts = s.split()
            if len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if len(verts) < 3:
        raise ValueError(f"Failed to parse any triangles from STL file: {p}")
    n_t = len(verts) // 3
    return np.asarray(verts[: n_t * 3], dtype=np.float64).reshape(n_t, 3, 3)


def load_obj(path: str | Path) -> np.ndarray:
    """Load a Wavefront `.obj` file into `(T, 3, 3)` float64 triangles."""
    p = Path(path)
    verts: list[list[float]] = []
    tris: list[tuple[int, int, int]] = []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("v "):
            toks = s.split()
            if len(toks) >= 4:
                verts.append([float(toks[1]), float(toks[2]), float(toks[3])])
        elif s.startswith("f "):
            toks = s.split()[1:]
            idx: list[int] = []
            nv = len(verts)
            for tok in toks:
                raw_i = int(tok.split("/")[0])
                idx.append(raw_i - 1 if raw_i > 0 else nv + raw_i)
            for k in range(1, len(idx) - 1):
                tris.append((idx[0], idx[k], idx[k + 1]))
    if not verts or not tris:
        raise ValueError(f"Failed to parse any triangles from OBJ file: {p}")
    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(tris, dtype=np.int64)
    return v_arr[f_arr]


def load_mesh_file(path: str | Path) -> np.ndarray:
    """Load either `.stl` or `.obj` triangles `(T, 3, 3)` float64."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".stl":
        return load_stl(p)
    if ext == ".obj":
        return load_obj(p)
    raise ValueError(f"Unsupported mesh extension {ext!r} for {p}; expected .stl or .obj")


# ---------------------------------------------------------------------------
# Rotation, transform & acoustic geometry helpers
# ---------------------------------------------------------------------------

def _quat_to_mat(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    norm = float(np.sqrt(w * w + x * x + y * y + z * z))
    if norm > 1e-12:
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _axis_angle_to_mat(axis: Sequence[float], angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(ax))
    if n < 1e-12 or abs(angle_rad) < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z = ax / n
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float64,
    )


def _euler_xyz_to_mat(angles: Sequence[float]) -> np.ndarray:
    rx = _axis_angle_to_mat((1.0, 0.0, 0.0), float(angles[0]))
    ry = _axis_angle_to_mat((0.0, 1.0, 0.0), float(angles[1]))
    rz = _axis_angle_to_mat((0.0, 0.0, 1.0), float(angles[2]))
    return rx @ ry @ rz


def _parse_elem_rot(attrib: dict[str, str], *, angle_scale: float = 1.0) -> np.ndarray:
    if "quat" in attrib:
        return _quat_to_mat([float(v) for v in attrib["quat"].split()])
    if "euler" in attrib:
        return _euler_xyz_to_mat([float(v) * angle_scale for v in attrib["euler"].split()])
    if "axisangle" in attrib:
        vals = [float(v) for v in attrib["axisangle"].split()]
        return _axis_angle_to_mat(vals[:3], vals[3] * angle_scale)
    if "xyaxes" in attrib:
        vals = [float(v) for v in attrib["xyaxes"].split()]
        x = np.asarray(vals[:3], dtype=np.float64)
        x /= max(float(np.linalg.norm(x)), 1e-12)
        y = np.asarray(vals[3:6], dtype=np.float64)
        y = y - np.dot(y, x) * x
        y /= max(float(np.linalg.norm(y)), 1e-12)
        z = np.cross(x, y)
        return np.column_stack([x, y, z])
    return np.eye(3, dtype=np.float64)


def transform_triangles(
    triangles: np.ndarray,
    center_xy: tuple[float, float],
    yaw_rad: float,
    z_offset: float = 0.0,
) -> np.ndarray:
    """Rotate `(T, 3, 3)` triangles around +Z by `yaw_rad` and translate to `(cx, cy, z_offset)`."""
    if len(triangles) == 0:
        return triangles.copy()
    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    out = np.einsum("ij,tkj->tki", R, triangles)
    out[:, :, 0] += float(center_xy[0])
    out[:, :, 1] += float(center_xy[1])
    out[:, :, 2] += float(z_offset)
    return out


def signed_mesh_volume(triangles: np.ndarray) -> float:
    """Unsigned enclosed volume (m³) of a closed triangle mesh `(T, 3, 3)`."""
    if len(triangles) == 0:
        return 0.0
    v0 = triangles[:, 0]
    v1 = triangles[:, 1]
    v2 = triangles[:, 2]
    vol6 = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))))
    return abs(vol6) / 6.0


# ---------------------------------------------------------------------------
# General-purpose MuJoCo MJCF & standalone STL/OBJ robot loader
# ---------------------------------------------------------------------------

def load_mjcf_robot(
    xml_path: str | Path,
    *,
    keyframe: str = "stand",
    name: str | None = None,
    scale: float = 1.0,
) -> RobotMeshAsset:
    """Parse any MuJoCo Menagerie MJCF `.xml` and load its posed full CAD meshes."""
    xp = Path(xml_path).expanduser().resolve()
    tree = ET.parse(xp)
    root = tree.getroot()

    compiler = root.find("compiler")
    meshdir_rel = (
        compiler.attrib.get("meshdir") or compiler.attrib.get("assetdir") or "."
        if compiler is not None
        else "."
    )
    angle_unit = compiler.attrib.get("angle", "radian") if compiler is not None else "radian"
    angle_scale = float(np.pi / 180.0) if angle_unit == "degree" else 1.0
    meshdir = (xp.parent / meshdir_rel).resolve()

    # Collect default `<mesh scale="..."/>` inherited via `<default class="...">`
    default_mesh_scales: dict[str, np.ndarray] = {}

    def _walk_defaults(el: ET.Element, inherited_scale: np.ndarray) -> None:
        cur_scale = inherited_scale
        m_def = el.find("mesh")
        if m_def is not None and "scale" in m_def.attrib:
            cur_scale = np.asarray([float(v) for v in m_def.attrib["scale"].split()], dtype=np.float64)
        cls_name = el.attrib.get("class")
        if cls_name:
            default_mesh_scales[cls_name] = cur_scale
        for child in el.findall("default"):
            _walk_defaults(child, cur_scale)

    for top_def in root.findall("default"):
        _walk_defaults(top_def, np.ones(3, dtype=np.float64))

    mesh_specs: dict[str, tuple[Path, np.ndarray]] = {}
    for m in root.findall(".//asset/mesh"):
        if "file" not in m.attrib:
            continue
        f_rel = m.attrib["file"]
        m_name = m.attrib.get("name", Path(f_rel).stem)
        if "scale" in m.attrib:
            m_scale = np.asarray([float(v) for v in m.attrib["scale"].split()], dtype=np.float64)
        elif "class" in m.attrib and m.attrib["class"] in default_mesh_scales:
            m_scale = default_mesh_scales[m.attrib["class"]]
        else:
            m_scale = np.ones(3, dtype=np.float64)
        mesh_specs[m_name] = (meshdir / f_rel, m_scale)

    # Parse keyframe qpos (maps sequentially across freejoint / hinge / slide joints)
    qpos_vals: list[float] | None = None
    kf_used = "zero"
    if keyframe:
        for k_el in root.findall(".//keyframe/key"):
            if k_el.attrib.get("name") == keyframe and "qpos" in k_el.attrib:
                qpos_vals = [float(v) for v in k_el.attrib["qpos"].split()]
                kf_used = keyframe
                break
        if qpos_vals is None:
            # Fallback to first keyframe (e.g. "home") if requested name not found
            first_k = root.find(".//keyframe/key")
            if first_k is not None and "qpos" in first_k.attrib:
                qpos_vals = [float(v) for v in first_k.attrib["qpos"].split()]
                kf_used = first_k.attrib.get("name", "key0")

    # Collect joint angles in exact MuJoCo tree traversal order
    q_cursor = [0]

    def _consume_q(n_dof: int) -> list[float]:
        if qpos_vals is None:
            return [0.0] * n_dof
        start = q_cursor[0]
        q_cursor[0] += n_dof
        if start + n_dof <= len(qpos_vals):
            return qpos_vals[start : start + n_dof]
        return [0.0] * n_dof

    # Check if any geom explicitly uses class="visual" so we don't duplicate collision meshes
    has_visual_class = any(
        g.attrib.get("class") == "visual" and "mesh" in g.attrib
        for g in root.findall(".//worldbody//geom")
    )

    raw_parts: list[tuple[str, np.ndarray, str]] = []
    mesh_cache: dict[str, np.ndarray] = {}

    def _walk(body: ET.Element, p_pos: np.ndarray, p_rot: np.ndarray) -> None:
        b_pos = (
            np.asarray([float(v) for v in body.attrib["pos"].split()], dtype=np.float64)
            if "pos" in body.attrib
            else np.zeros(3, dtype=np.float64)
        )
        b_rot = _parse_elem_rot(body.attrib, angle_scale=angle_scale)
        w_pos = p_pos + p_rot @ b_pos
        w_rot = p_rot @ b_rot

        # Freejoint (7 qpos values: pos3 + quat4) — keep body centered locally, consume 7
        for _ in body.findall("freejoint"):
            _consume_q(7)

        for j in body.findall("joint"):
            j_type = j.attrib.get("type", "hinge")
            if j_type == "free":
                _consume_q(7)
            elif j_type == "ball":
                q_ball = _consume_q(4)
                if any(abs(v) > 0.0 for v in q_ball):
                    w_rot = w_rot @ _quat_to_mat(q_ball)
            elif j_type == "slide":
                q_s = _consume_q(1)[0]
                ax = np.asarray(
                    [float(v) for v in j.attrib.get("axis", "0 0 1").split()], dtype=np.float64
                )
                w_pos = w_pos + w_rot @ (ax * q_s)
            else:  # hinge
                q_h = _consume_q(1)[0]
                ax = np.asarray(
                    [float(v) for v in j.attrib.get("axis", "0 0 1").split()], dtype=np.float64
                )
                if abs(q_h) > 1e-12:
                    w_rot = w_rot @ _axis_angle_to_mat(ax, q_h)

        for g in body.findall("geom"):
            if "mesh" not in g.attrib:
                continue
            g_cls = g.attrib.get("class", "")
            if has_visual_class and g_cls != "visual":
                continue
            m_name = g.attrib["mesh"]
            if m_name not in mesh_specs:
                continue
            if m_name not in mesh_cache:
                m_path, m_scale = mesh_specs[m_name]
                tris = load_mesh_file(m_path)
                if not np.allclose(m_scale, 1.0):
                    tris = tris * m_scale[None, None, :]
                mesh_cache[m_name] = tris
            g_pos = (
                np.asarray([float(v) for v in g.attrib["pos"].split()], dtype=np.float64)
                if "pos" in g.attrib
                else np.zeros(3, dtype=np.float64)
            )
            g_rot = _parse_elem_rot(g.attrib, angle_scale=angle_scale)
            gp = w_pos + w_rot @ g_pos
            gr = w_rot @ g_rot
            w_tris = np.einsum("ij,tkj->tki", gr, mesh_cache[m_name]) + gp[None, None, :]
            if scale != 1.0:
                w_tris = w_tris * float(scale)
            mat_hint = g.attrib.get("material", "metal")
            raw_parts.append((m_name, w_tris, mat_hint))

        for child in body.findall("body"):
            _walk(child, w_pos, w_rot)

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"MJCF file {xp} has no <worldbody>")
    for top_body in worldbody.findall("body"):
        _walk(top_body, np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64))

    if not raw_parts:
        raise ValueError(f"No mesh geoms loaded from MJCF file {xp}")

    # Normalize so z_min == 0.0 and XY bounding-box center == (0.0, 0.0)
    all_v = np.vstack([t.reshape(-1, 3) for _, t, _ in raw_parts])
    lo = np.min(all_v, axis=0)
    hi = np.max(all_v, axis=0)
    shift = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]], dtype=np.float64)

    norm_parts: list[MeshPart] = []
    for idx, (m_name, tris, mat_hint) in enumerate(raw_parts):
        t_norm = tris - shift[None, None, :]
        # Disambiguate duplicate mesh names cleanly
        part_name = m_name if sum(1 for n, _, _ in raw_parts if n == m_name) == 1 else f"{m_name}_{idx}"
        norm_parts.append(MeshPart(name=part_name, triangles=t_norm, material_hint=mat_hint))

    b_min = tuple(float(v) for v in (lo - shift))
    b_max = tuple(float(v) for v in (hi - shift))
    robot_name = name or xp.parent.name
    return RobotMeshAsset(
        name=robot_name,
        source_path=str(xp),
        parts=tuple(norm_parts),
        bounds_min=b_min,
        bounds_max=b_max,
        keyframe=kf_used,
    )


def _resolve_robot_source(source: str | Path) -> tuple[str, Path]:
    """Resolve a MuJoCo Menagerie robot name, `menagerie:<name>`, `.stl`/`.obj`, `.xml`, or dir."""
    from hlrir.envs.menagerie import (
        MENAGERIE_CATALOG,
        fetch_menagerie_robot,
        infer_menagerie_archetype,
    )

    s = str(source).strip()
    if s in BUILTIN_ROBOT_ASSETS:
        p = ASSETS_ROBOTS_DIR / BUILTIN_ROBOT_ASSETS[s]
        if not p.exists():
            raise FileNotFoundError(f"Bundled robot asset {s!r} missing at {p}")
        return s, p

    if s.startswith("menagerie:"):
        model_key = s.split(":", 1)[1].strip()
        return model_key, fetch_menagerie_robot(model_key)

    if s in MENAGERIE_CATALOG:
        return s, fetch_menagerie_robot(s)

    p = Path(s).expanduser().resolve()
    if p.is_dir():
        # Prefer `<dir_name>.xml` or primary non-scene MJCF XML inside a mujoco_menagerie folder
        xmls = sorted(p.glob("*.xml"))
        preferred = [
            x for x in xmls
            if not x.name.startswith("scene") and "mjx" not in x.name and "mjlab" not in x.name and "with_hands" not in x.name
        ]
        if preferred:
            return infer_menagerie_archetype(p) or p.name, preferred[0]
        if xmls:
            return infer_menagerie_archetype(p) or p.name, xmls[0]
        stls = sorted(list(p.glob("*.stl")) + list(p.glob("*.STL")) + list(p.glob("*.obj")))
        if len(stls) == 1:
            return p.name, stls[0]
        raise FileNotFoundError(f"No MJCF .xml or single .stl/.obj found in directory: {p}")

    if p.is_file():
        return infer_menagerie_archetype(p) or p.stem, p

    raise FileNotFoundError(
        f"Unknown robot model or missing path {source!r}. "
        f"MuJoCo Menagerie models: {sorted(MENAGERIE_CATALOG.keys())}; "
        "or pass any local .stl, .obj, MuJoCo .xml, or mujoco_menagerie directory path."
    )


@lru_cache(maxsize=16)
def _load_robot_mesh_cached(
    resolved_name: str, resolved_path: str, keyframe: str, scale: float
) -> RobotMeshAsset:
    p = Path(resolved_path)
    if p.suffix.lower() == ".xml":
        return load_mjcf_robot(p, keyframe=keyframe, name=resolved_name, scale=scale)
    tris = load_mesh_file(p)
    if scale != 1.0:
        tris = tris * float(scale)
    verts = tris.reshape(-1, 3)
    lo = np.min(verts, axis=0)
    hi = np.max(verts, axis=0)
    shift = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]], dtype=np.float64)
    tris_norm = tris - shift[None, None, :]
    b_min = tuple(float(v) for v in (lo - shift))
    b_max = tuple(float(v) for v in (hi - shift))
    return RobotMeshAsset(
        name=resolved_name,
        source_path=str(p),
        parts=(MeshPart(name=resolved_name, triangles=tris_norm, material_hint="metal"),),
        bounds_min=b_min,
        bounds_max=b_max,
        keyframe="static",
    )


def load_robot_mesh(
    source: str | Path = "unitree_g1",
    *,
    keyframe: str = "stand",
    scale: float = 1.0,
) -> RobotMeshAsset:
    """Load any MuJoCo Menagerie robot model or local `.stl`/`.obj`/`.xml` CAD asset."""
    r_name, r_path = _resolve_robot_source(source)
    return _load_robot_mesh_cached(r_name, str(r_path), str(keyframe), float(scale))


def list_builtin_robots() -> list[str]:
    """Return sorted names of locally bundled MuJoCo Menagerie robot models."""
    return sorted(BUILTIN_ROBOT_ASSETS.keys())
