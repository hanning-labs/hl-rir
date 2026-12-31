"""OpenUSD Scene Compiler: `.usd`/`.usdc`/`.usda` -> `CompiledAcousticScene`.

Handles USD composition/instancing (`TraverseInstanceProxies`), `upAxis`/`metersPerUnit`
normalization into canonical right-handed Z-up meters, `active`/`visibility`/`purpose`
filtering, negative-scale & `leftHanded` winding correction, micro-clutter pruning,
door articulation, semi-open portal splitting, 4-tier 8-band material resolution,
major-plane extraction for Hybrid ISM, walkable floor extraction, and Acoustic QA.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from hlrir.sim.geometry import (
    FLAG_ANECHOIC_PORTAL,
    FLAG_DOUBLE_SIDED,
    FLAG_NO_ISM,
    FLAG_OBSTACLE,
    FLAG_ROOM_WALL,
    FLAG_TRANSMISSIVE_PORTAL,
    RoomMeshPacket,
)
from hlrir.sim.planes import PlaneExtractionConfig, extract_major_planes
from hlrir.usd.materials import AcousticMaterialBuilder, resolve_material_preset
from hlrir.usd.portals import (
    DoorConfig,
    PortalConfig,
    articulate_door_vertices,
    split_semi_open_portal,
)
from hlrir.usd.profiles import (
    classify_object,
    detect_profile,
    extract_room_name,
    load_sidecar_metadata,
)
from hlrir.usd.schema import CompiledAcousticScene, CompiledObject
from hlrir.usd.spatial import WalkableConfig, extract_walkable_levels_and_qa


def _require_pxr():
    try:
        from pxr import Gf, Usd, UsdGeom, UsdShade  # type: ignore

        return Gf, Usd, UsdGeom, UsdShade
    except ImportError as exc:
        raise ImportError(
            "OpenUSD (`pxr`) is required for `hlrir.usd`. "
            'Install with: uv pip install "hl-rir[usd]"'
        ) from exc


@dataclass(frozen=True)
class USDCompileConfig:
    """Configuration for `compile_usd_scene()`."""

    profile: str = "auto"  # auto | infinigen | internscenes | generic
    fs: int = 32000
    c: float = 343.0
    min_clutter_extent_m: float = 0.08  # skip tiny decorative clutter (< 8 cm)
    material_jitter: float = 0.0
    seed: int = 42
    door: DoorConfig = field(default_factory=DoorConfig)
    portal: PortalConfig = field(default_factory=PortalConfig)
    planes: PlaneExtractionConfig = field(default_factory=PlaneExtractionConfig)
    walkable: WalkableConfig = field(default_factory=WalkableConfig)
    qa_device: str = "cpu"


def _fan_triangulate(counts: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Fast fan triangulation of USD polygon faces (`counts`, `indices`) -> `(T, 3) int32`."""
    if counts.size == 0 or indices.size == 0:
        return np.zeros((0, 3), dtype=np.int32)
    if np.all(counts == 3):
        return np.ascontiguousarray(indices.reshape(-1, 3), dtype=np.int32)
    tris: list[tuple[int, int, int]] = []
    pos = 0
    for c_i in counts:
        k = int(c_i)
        if k == 3:
            tris.append((int(indices[pos]), int(indices[pos + 1]), int(indices[pos + 2])))
        elif k > 3:
            v0 = int(indices[pos])
            for j in range(1, k - 1):
                tris.append((v0, int(indices[pos + j]), int(indices[pos + j + 1])))
        pos += k
    return np.asarray(tris, dtype=np.int32).reshape(-1, 3) if tris else np.zeros((0, 3), dtype=np.int32)


def _extract_material_hints(prim: Any, UsdShade: Any) -> tuple[str | None, list[str]]:
    """Return `(explicit_acoustic_preset, material_and_texture_hints)` via `ComputeBoundMaterial`."""
    explicit: str | None = None
    for attr_name in ("hlrir:material", "acoustic:material", "custom:acoustic_material"):
        if prim.HasAttribute(attr_name):
            val = prim.GetAttribute(attr_name).Get()
            if val:
                explicit = str(val)
                break

    hints: list[str] = []
    try:
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if mat and mat.GetPrim().IsValid():
            mp = mat.GetPrim()
            hints.append(mp.GetName())
            for child in mp.GetAllChildren():
                hints.append(child.GetName())
                for attr in child.GetAttributes():
                    an = attr.GetName()
                    if "file" in an or "sourceAsset" in an or "texture" in an:
                        v = attr.Get()
                        if v is not None:
                            s = getattr(v, "path", None) or str(v)
                            if s:
                                hints.append(Path(s.strip("@")).stem)
    except Exception:
        pass
    return explicit, hints


def _extract_semantics(prim: Any) -> str | None:
    """Walk prim and ancestors for `SemanticsAPI` `semanticData`."""
    cur = prim
    for _ in range(4):
        if not cur or not cur.IsValid():
            break
        for attr in cur.GetAttributes():
            if attr.GetName().endswith(":semanticData"):
                val = attr.Get()
                if val:
                    return str(val)
        cur = cur.GetParent()
    return None


def _logical_object_key(prim: Any) -> tuple[str, str]:
    """Group sub-mesh primitives (e.g. `fridge_0000/mesh_0001/SM_...`) under their semantic object."""
    path = str(prim.GetPath())
    parts = [p for p in path.split("/") if p]
    if len(parts) <= 1:
        return path, prim.GetName()
    # Walk up past generic leaf mesh containers (`mesh_0000`, `SM_*`, `object_0000`, `group_0000`)
    cur = prim
    best = prim
    for _ in range(3):
        name_l = cur.GetName().lower()
        if any(name_l.startswith(pre) for pre in ("sm_", "mesh_", "group_", "object_", "geo", "visual")):
            parent = cur.GetParent()
            if parent and parent.IsValid() and str(parent.GetPath()) != "/":
                p_l = parent.GetName().lower()
                if p_l not in ("root", "world", "meshes", "geometry", "scene_static"):
                    best = parent
                    cur = parent
                    continue
        break
    return str(best.GetPath()), best.GetName()


def _match_hinge_from_sidecar(
    prim_path: str, name: str, moving_parts: list[dict[str, Any]] | None
) -> tuple[tuple[float, float, float], tuple[float, float, float], float] | None:
    """Look up `(anchor, axis, sign)` for a door leaf in optional `moving_parts.json`."""
    if not moving_parts:
        return None
    pl = prim_path.lower()
    nl = name.lower()
    ax_map = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}
    for mp in moving_parts:
        if mp.get("type") != "hinge":
            continue
        mp_name = str(mp.get("name", "")).lower()
        mp_body = str(mp.get("body", "")).lower()
        if (mp_name and (mp_name in pl or mp_name == nl)) or (mp_body and mp_body in pl):
            anc = mp.get("anchor")
            if anc and len(anc) == 3:
                axis = ax_map.get(str(mp.get("axis", "Z")).upper(), (0.0, 0.0, 1.0))
                sign = float(mp.get("sign", 1.0))
                return (float(anc[0]), float(anc[1]), float(anc[2])), axis, sign
    return None


def compile_usd_scene(
    usd_path: str | Path,
    *,
    config: USDCompileConfig | None = None,
    scene_id: str | None = None,
) -> CompiledAcousticScene:
    """Compile an OpenUSD (`.usd`/`.usdc`/`.usda`) indoor scene into a `CompiledAcousticScene`."""
    t0 = time.perf_counter()
    _, Usd, UsdGeom, UsdShade = _require_pxr()
    cfg = config or USDCompileConfig()
    src_path = Path(usd_path).resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"USD file not found: {src_path}")

    stage = Usd.Stage.Open(str(src_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD stage: {src_path}")

    up_axis = str(UsdGeom.GetStageUpAxis(stage) or "Z").upper()
    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    # Canonical transform into right-handed Z-up meters: Y-up -> (x, -z, y)
    if up_axis == "Y":
        norm_rot = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    else:
        norm_rot = np.eye(3, dtype=np.float64)

    xform_cache = UsdGeom.XformCache()
    sidecar = load_sidecar_metadata(src_path)

    # 1. Traverse stage (including instance proxies), filtering inactive/invisible/guide/proxy prims
    grouped_raw: dict[str, dict[str, Any]] = {}
    all_paths: list[str] = []

    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsActive():
            continue
        if not prim.IsA(UsdGeom.Mesh):
            continue
        img = UsdGeom.Imageable(prim)
        if img.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        purpose = img.ComputePurpose()
        if purpose in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
            continue

        mesh = UsdGeom.Mesh(prim)
        pts_raw = mesh.GetPointsAttr().Get()
        counts_raw = mesh.GetFaceVertexCountsAttr().Get()
        indices_raw = mesh.GetFaceVertexIndicesAttr().Get()
        if not pts_raw or not counts_raw or not indices_raw:
            continue

        pts_loc = np.asarray(pts_raw, dtype=np.float64).reshape(-1, 3)
        tris_loc = _fan_triangulate(
            np.asarray(counts_raw, dtype=np.int32), np.asarray(indices_raw, dtype=np.int32)
        )
        if tris_loc.shape[0] == 0:
            continue

        # Full LocalToWorldTransform (row-vector convention in USD: p_world = [p, 1] @ M)
        m_usd = np.asarray(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        rot_m = m_usd[:3, :3]
        trans_v = m_usd[3, :3]
        pts_w = (pts_loc @ rot_m + trans_v[None, :]) * meters_per_unit
        if up_axis == "Y":
            pts_w = pts_w @ norm_rot.T

        # Flip winding on mirrored transforms (det < 0) XOR leftHanded USD orientation
        orient = str(mesh.GetOrientationAttr().Get() or UsdGeom.Tokens.rightHanded)
        flip_wind = (float(np.linalg.det(rot_m)) < 0.0) ^ (orient == str(UsdGeom.Tokens.leftHanded))
        if flip_wind:
            tris_loc = tris_loc[:, [0, 2, 1]].copy()

        dbl_attr = mesh.GetDoubleSidedAttr().Get()
        is_double = bool(dbl_attr) if dbl_attr is not None else False
        explicit_mat, mat_hints = _extract_material_hints(prim, UsdShade)
        sem_data = _extract_semantics(prim)
        obj_path, obj_name = _logical_object_key(prim)
        all_paths.append(obj_path)

        entry = grouped_raw.setdefault(
            obj_path,
            {
                "prim_path": obj_path,
                "name": obj_name,
                "verts": [],
                "tris": [],
                "v_off": 0,
                "double_sided": False,
                "explicit_mat": None,
                "mat_hints": [],
                "semantic_data": None,
            },
        )
        entry["verts"].append(pts_w.astype(np.float32))
        entry["tris"].append((tris_loc + entry["v_off"]).astype(np.int32))
        entry["v_off"] += int(pts_w.shape[0])
        entry["double_sided"] = entry["double_sided"] or is_double
        if explicit_mat and not entry["explicit_mat"]:
            entry["explicit_mat"] = explicit_mat
        entry["mat_hints"].extend(mat_hints)
        if sem_data and not entry["semantic_data"]:
            entry["semantic_data"] = sem_data

    stage_doc = str(stage.GetRootLayer().documentation or "")
    profile = detect_profile(all_paths, stage_doc) if cfg.profile == "auto" else cfg.profile

    if not grouped_raw:
        raise ValueError(f"No visible triangulable UsdGeom.Mesh prims found in {src_path}")

    # Compute scene-wide bounds & interior centroid for structural classification & portal orientation
    all_v_cat = np.vstack([np.vstack(e["verts"]) for e in grouped_raw.values()])
    scene_bmin = np.min(all_v_cat, axis=0)
    scene_bmax = np.max(all_v_cat, axis=0)
    interior_centroid = 0.5 * (scene_bmin + scene_bmax)

    # 2. Classify objects, filter micro-clutter, articulate doors, split semi-open portals & resolve materials
    mat_builder = AcousticMaterialBuilder(fs=cfg.fs, seed=cfg.seed, jitter=cfg.material_jitter)
    rng_door = np.random.default_rng(cfg.door.seed)
    rng_portal = np.random.default_rng(cfg.portal.seed)
    moving_parts = sidecar.get("moving_parts")

    v_chunks: list[np.ndarray] = []
    f_chunks: list[np.ndarray] = []
    m_chunks: list[np.ndarray] = []
    fl_chunks: list[np.ndarray] = []
    o_chunks: list[np.ndarray] = []
    v_total = 0

    compiled_objects: list[CompiledObject] = []
    n_skipped_micro = 0

    for obj_path in sorted(grouped_raw.keys()):
        e = grouped_raw[obj_path]
        ov = np.vstack(e["verts"]).astype(np.float32)
        of = np.vstack(e["tris"]).astype(np.int32)
        obmin = np.min(ov, axis=0)
        obmax = np.max(ov, axis=0)
        max_ext = float(np.max(obmax - obmin))

        label, role = classify_object(
            prim_path=obj_path,
            name=e["name"],
            semantic_data=e["semantic_data"],
            bbox_min=obmin,
            bbox_max=obmax,
            scene_z_min=float(scene_bmin[2]),
            scene_z_max=float(scene_bmax[2]),
        )

        # Skip acoustically negligible micro-clutter (spoons, cords, shampoo bottles < 8 cm)
        if role == "clutter" and max_ext < float(cfg.min_clutter_extent_m):
            n_skipped_micro += 1
            continue

        obj_id = len(compiled_objects)
        room_name = extract_room_name(obj_path)
        preset = resolve_material_preset(
            explicit_preset=e["explicit_mat"],
            material_hints=e["mat_hints"],
            semantic_data=e["semantic_data"],
            label=label,
            role=role,
        )

        base_flag = FLAG_ROOM_WALL if role in ("shell", "portal_door", "portal_window") else FLAG_OBSTACLE
        if e["double_sided"]:
            base_flag |= FLAG_DOUBLE_SIDED
        if role in ("furniture", "appliance", "fixture", "clutter"):
            base_flag |= FLAG_NO_ISM

        portal_state = "none"

        # Door articulation policy (hinged interior doors only; roll-up dock doors split vertically below)
        if role == "portal_door" and label != "rollup_door":
            hinge = _match_hinge_from_sidecar(obj_path, e["name"], moving_parts)
            h_anc, h_ax, h_sgn = hinge if hinge is not None else (None, (0.0, 0.0, 1.0), 1.0)
            if cfg.door.policy == "open_interior_doors":
                ov = articulate_door_vertices(
                    ov, angle_deg=cfg.door.open_angle_deg, hinge_anchor=h_anc, hinge_axis=h_ax, hinge_sign=h_sgn
                )
                portal_state = "open"
            elif cfg.door.policy == "randomize_open_angle":
                ang = float(rng_door.uniform(*cfg.door.angle_range_deg))
                ov = articulate_door_vertices(
                    ov, angle_deg=ang, hinge_anchor=h_anc, hinge_axis=h_ax, hinge_sign=h_sgn
                )
                portal_state = "open"
            else:
                portal_state = "closed"
                base_flag |= FLAG_TRANSMISSIVE_PORTAL

        # Window, roll-up shutter, or explicitly open perimeter vent portal policy
        if role == "portal_window" or label == "rollup_door":
            is_rollup = label == "rollup_door"
            is_always_open = preset == "anechoic_sky_open"
            trans_key = "closed_metal_shutter" if is_rollup else "closed_glass_window"
            split_ax = "vertical" if is_rollup else "horizontal"
            tx_flag = base_flag | FLAG_TRANSMISSIVE_PORTAL

            if is_always_open:
                make_split = True
                open_frac = 1.0
            else:
                make_split = (
                    not cfg.portal.force_all_closed
                    and cfg.portal.semi_open_prob > 0.0
                    and float(rng_portal.random()) < cfg.portal.semi_open_prob
                    and cfg.portal.open_aperture_frac > 0.0
                )
                open_frac = float(cfg.portal.open_aperture_frac) if make_split else 0.0

            if make_split:
                portal_state = "open" if open_frac >= 0.99 else "semi_open"
                cv, cf, open_v, open_f = split_semi_open_portal(
                    ov,
                    of,
                    open_frac=open_frac,
                    interior_centroid=interior_centroid,
                    split_axis=split_ax,
                )
                mid_open = mat_builder.intern("anechoic_sky_open", role=role, flag=FLAG_ANECHOIC_PORTAL)
                n_tris_obj = 0
                if len(cf) > 0:
                    mid_closed = mat_builder.intern(
                        preset, role=role, flag=tx_flag, trans_preset=trans_key
                    )
                    v_chunks.append(cv)
                    f_chunks.append(cf + v_total)
                    m_chunks.append(np.full(len(cf), mid_closed, dtype=np.int32))
                    fl_chunks.append(np.full(len(cf), tx_flag, dtype=np.uint32))
                    o_chunks.append(np.full(len(cf), obj_id, dtype=np.int32))
                    v_total += len(cv)
                    n_tris_obj += len(cf)
                if len(open_f) > 0:
                    v_chunks.append(open_v)
                    f_chunks.append(open_f + v_total)
                    m_chunks.append(np.full(len(open_f), mid_open, dtype=np.int32))
                    fl_chunks.append(np.full(len(open_f), FLAG_ANECHOIC_PORTAL, dtype=np.uint32))
                    o_chunks.append(np.full(len(open_f), obj_id, dtype=np.int32))
                    v_total += len(open_v)
                    n_tris_obj += len(open_f)
            else:
                portal_state = "closed"
                mid_closed = mat_builder.intern(
                    preset, role=role, flag=tx_flag, trans_preset=trans_key
                )
                v_chunks.append(ov)
                f_chunks.append(of + v_total)
                m_chunks.append(np.full(len(of), mid_closed, dtype=np.int32))
                fl_chunks.append(np.full(len(of), tx_flag, dtype=np.uint32))
                o_chunks.append(np.full(len(of), obj_id, dtype=np.int32))
                v_total += len(ov)
                n_tris_obj = len(of)
        else:
            trans_key = ""
            if base_flag & FLAG_TRANSMISSIVE_PORTAL:
                trans_key = "closed_glass_door" if "glass" in preset else "closed_wood_door"
            mid = mat_builder.intern(preset, role=role, flag=base_flag, trans_preset=trans_key)
            v_chunks.append(ov)
            f_chunks.append(of + v_total)
            m_chunks.append(np.full(len(of), mid, dtype=np.int32))
            fl_chunks.append(np.full(len(of), base_flag, dtype=np.uint32))
            o_chunks.append(np.full(len(of), obj_id, dtype=np.int32))
            v_total += len(ov)
            n_tris_obj = len(of)

        obmin2 = np.min(ov, axis=0)
        obmax2 = np.max(ov, axis=0)
        compiled_objects.append(
            CompiledObject(
                obj_id=obj_id,
                prim_path=obj_path,
                name=e["name"],
                label=label,
                role=role,
                room=room_name,
                bbox_min=(float(obmin2[0]), float(obmin2[1]), float(obmin2[2])),
                bbox_max=(float(obmax2[0]), float(obmax2[1]), float(obmax2[2])),
                material_preset=preset,
                portal_state=portal_state,
                level_id=0,
                n_triangles=n_tris_obj,
                double_sided=bool(e["double_sided"]),
            )
        )

    verts = np.ascontiguousarray(np.vstack(v_chunks), dtype=np.float32)
    indices = np.ascontiguousarray(np.vstack(f_chunks), dtype=np.int32)
    tri_mat_ids = np.ascontiguousarray(np.concatenate(m_chunks), dtype=np.int32)
    tri_flags = np.ascontiguousarray(np.concatenate(fl_chunks), dtype=np.uint32)
    tri_obj_ids = np.ascontiguousarray(np.concatenate(o_chunks), dtype=np.int32)
    materials = mat_builder.build()

    # Geometric unit normals (float32)
    v64 = verts.astype(np.float64)
    cross = np.cross(v64[indices[:, 1]] - v64[indices[:, 0]], v64[indices[:, 2]] - v64[indices[:, 0]])
    lens = np.linalg.norm(cross, axis=1, keepdims=True)
    normals = np.ascontiguousarray(
        np.where(lens > 1e-12, cross / np.maximum(lens, 1e-12), np.array([[0.0, 0.0, 1.0]])),
        dtype=np.float32,
    )

    # 3. Extract major ISM planes (PR 1)
    plane_res = extract_major_planes(
        verts, indices, tri_mat_ids, materials, tri_flags=tri_flags, config=cfg.planes
    )

    room_mesh = RoomMeshPacket(
        vertices=verts,
        indices=indices,
        normals=normals,
        tri_mat_ids=tri_mat_ids,
        tri_flags=tri_flags,
        tri_wall_ids=plane_res.tri_plane_ids,
        tri_obj_ids=tri_obj_ids,
    )

    # 4. Extract walkable floor levels (level_id=0) & run Warp Acoustic QA gate
    levels, qa = extract_walkable_levels_and_qa(
        room_mesh=room_mesh,
        materials=materials,
        objects=compiled_objects,
        n_major_planes=plane_res.wall_planes.n_walls,
        walkable_config=cfg.walkable,
        sidecar_rooms=sidecar.get("rooms"),
        device=cfg.qa_device,
    )

    compile_ms = (time.perf_counter() - t0) * 1000.0
    return CompiledAcousticScene(
        scene_id=scene_id or src_path.stem,
        source_path=str(src_path),
        profile=profile,
        fs=int(cfg.fs),
        c=float(cfg.c),
        room_mesh=room_mesh,
        wall_planes=plane_res.wall_planes,
        materials=materials,
        objects=compiled_objects,
        levels=levels,
        qa=qa,
        metadata={
            "up_axis_source": up_axis,
            "meters_per_unit_source": meters_per_unit,
            "n_skipped_micro_clutter": n_skipped_micro,
            "plane_stats": {
                "n_extracted_patches": plane_res.stats.n_extracted_patches,
                "n_directed_planes": plane_res.stats.n_directed_planes,
                "area_coverage_frac": round(plane_res.stats.area_coverage_frac, 4),
            },
            "compile_time_ms": round(compile_ms, 2),
        },
    )
