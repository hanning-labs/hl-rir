"""Serializable Compiled Acoustic Scene IR for USD indoor environments.

Bridges offline OpenUSD compilation (`hlrir.usd`) to fast GPU/CPU simulation
(`hlrir.sim.SceneTraceSession` / `SceneGeometryPacket`). All spatial structures
are indexed by `level_id` so multi-floor houses extend v1 without schema churn.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from hlrir.sim.geometry import (
    MaterialTable,
    RoomMeshPacket,
    SceneGeometryPacket,
    WallPlaneTable,
    build_mesh_scene_packet,
)
from hlrir.sim.tracer import SceneTraceSession

COMPILED_SCENE_SCHEMA_VERSION: int = 1


@dataclass
class CompiledObject:
    """One semantic object extracted from a USD stage."""

    obj_id: int
    prim_path: str
    name: str
    label: str  # clean canonical label: wall, floor, ceiling, door, window, fridge, tv, ...
    role: str  # shell | portal_door | portal_window | furniture | appliance | fixture | clutter
    room: str
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    material_preset: str
    portal_state: str = "none"  # none | closed | open | semi_open
    level_id: int = 0
    n_triangles: int = 0
    double_sided: bool = False

    @property
    def center(self) -> tuple[float, float, float]:
        return tuple(0.5 * (a + b) for a, b in zip(self.bbox_min, self.bbox_max))  # type: ignore[return-value]

    @property
    def size(self) -> tuple[float, float, float]:
        return tuple(b - a for a, b in zip(self.bbox_min, self.bbox_max))  # type: ignore[return-value]

    def to_dict(self) -> dict[str, Any]:
        return {
            "obj_id": int(self.obj_id),
            "prim_path": self.prim_path,
            "name": self.name,
            "label": self.label,
            "role": self.role,
            "room": self.room,
            "bbox_min": [round(float(v), 4) for v in self.bbox_min],
            "bbox_max": [round(float(v), 4) for v in self.bbox_max],
            "material_preset": self.material_preset,
            "portal_state": self.portal_state,
            "level_id": int(self.level_id),
            "n_triangles": int(self.n_triangles),
            "double_sided": bool(self.double_sided),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CompiledObject":
        return cls(
            obj_id=int(d["obj_id"]),
            prim_path=str(d["prim_path"]),
            name=str(d["name"]),
            label=str(d["label"]),
            role=str(d["role"]),
            room=str(d["room"]),
            bbox_min=tuple(float(v) for v in d["bbox_min"]),  # type: ignore[arg-type]
            bbox_max=tuple(float(v) for v in d["bbox_max"]),  # type: ignore[arg-type]
            material_preset=str(d["material_preset"]),
            portal_state=str(d.get("portal_state", "none")),
            level_id=int(d.get("level_id", 0)),
            n_triangles=int(d.get("n_triangles", 0)),
            double_sided=bool(d.get("double_sided", False)),
        )


@dataclass
class FloorLevel:
    """2.5D walkable floor & robot-clearance grid for one building level (`level_id`)."""

    level_id: int
    floor_z: float
    grid_origin_xy: tuple[float, float]
    cell_size_m: float
    walkable_mask: np.ndarray  # (H, W) bool (valid robot-center positions)
    clearance_m: np.ndarray  # (H, W) float32 distance to nearest obstacle/wall
    room_id_grid: np.ndarray  # (H, W) int16 (-1 outside walkable, 0..R-1 room index)
    room_names: list[str] = field(default_factory=list)

    @property
    def walkable_area_m2(self) -> float:
        return float(np.count_nonzero(self.walkable_mask)) * (float(self.cell_size_m) ** 2)

    def cell_to_xy(self, row: int, col: int) -> tuple[float, float]:
        return (
            float(self.grid_origin_xy[0]) + (col + 0.5) * float(self.cell_size_m),
            float(self.grid_origin_xy[1]) + (row + 0.5) * float(self.cell_size_m),
        )

    def xy_to_cell(self, x: float, y: float) -> tuple[int, int]:
        col = int(np.floor((float(x) - float(self.grid_origin_xy[0])) / float(self.cell_size_m)))
        row = int(np.floor((float(y) - float(self.grid_origin_xy[1])) / float(self.cell_size_m)))
        return row, col

    def room_at_xy(self, x: float, y: float) -> str:
        r, c = self.xy_to_cell(x, y)
        h, w = self.room_id_grid.shape
        if 0 <= r < h and 0 <= c < w:
            rid = int(self.room_id_grid[r, c])
            if 0 <= rid < len(self.room_names):
                return self.room_names[rid]
        return "unknown"


@dataclass
class AcousticQAReport:
    """Automated physical sanity & acoustic enclosure QA summary."""

    passed: bool
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    enclosed_volume_m3: float = 0.0
    mean_ceiling_height_m: float = 0.0
    ray_escape_frac: float = 0.0
    unintended_escape_frac: float = 0.0
    walkable_area_m2: float = 0.0
    n_major_planes: int = 0
    n_objects: int = 0
    n_doors: int = 0
    n_windows: int = 0
    bounds_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bounds_max: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "enclosed_volume_m3": round(float(self.enclosed_volume_m3), 2),
            "mean_ceiling_height_m": round(float(self.mean_ceiling_height_m), 3),
            "ray_escape_frac": round(float(self.ray_escape_frac), 4),
            "unintended_escape_frac": round(float(self.unintended_escape_frac), 4),
            "walkable_area_m2": round(float(self.walkable_area_m2), 2),
            "n_major_planes": int(self.n_major_planes),
            "n_objects": int(self.n_objects),
            "n_doors": int(self.n_doors),
            "n_windows": int(self.n_windows),
            "bounds_min": [round(float(v), 4) for v in self.bounds_min],
            "bounds_max": [round(float(v), 4) for v in self.bounds_max],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AcousticQAReport":
        return cls(
            passed=bool(d["passed"]),
            warnings=list(d.get("warnings", [])),
            errors=list(d.get("errors", [])),
            enclosed_volume_m3=float(d.get("enclosed_volume_m3", 0.0)),
            mean_ceiling_height_m=float(d.get("mean_ceiling_height_m", 0.0)),
            ray_escape_frac=float(d.get("ray_escape_frac", 0.0)),
            unintended_escape_frac=float(d.get("unintended_escape_frac", 0.0)),
            walkable_area_m2=float(d.get("walkable_area_m2", 0.0)),
            n_major_planes=int(d.get("n_major_planes", 0)),
            n_objects=int(d.get("n_objects", 0)),
            n_doors=int(d.get("n_doors", 0)),
            n_windows=int(d.get("n_windows", 0)),
            bounds_min=tuple(float(v) for v in d.get("bounds_min", (0.0, 0.0, 0.0))),  # type: ignore[arg-type]
            bounds_max=tuple(float(v) for v in d.get("bounds_max", (0.0, 0.0, 0.0))),  # type: ignore[arg-type]
        )


@dataclass
class CompiledAcousticScene:
    """Self-contained, cacheable compiled USD scene ready for Warp acoustic tracing."""

    scene_id: str
    source_path: str
    profile: str
    fs: int
    c: float
    room_mesh: RoomMeshPacket
    wall_planes: WallPlaneTable
    materials: MaterialTable
    objects: list[CompiledObject]
    levels: list[FloorLevel]
    qa: AcousticQAReport
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def primary_level(self) -> FloorLevel | None:
        return self.levels[0] if self.levels else None

    @property
    def volume_m3(self) -> float:
        return float(self.qa.enclosed_volume_m3) if self.qa.enclosed_volume_m3 > 1.0 else 100.0

    def to_session(
        self,
        *,
        device: str = "auto",
        max_order: int = 2,
        rt_args: dict[str, Any] | None = None,
    ) -> SceneTraceSession:
        """Create a resident Warp BVH `SceneTraceSession` for multi-pose robot tracing."""
        return SceneTraceSession(
            room_mesh=self.room_mesh,
            wall_planes=self.wall_planes,
            materials=self.materials,
            volume_m3=self.volume_m3,
            fs=self.fs,
            c=self.c,
            max_order=max_order,
            rt_args=rt_args,
            device=device,
        )

    def to_packet(
        self,
        mic_positions: np.ndarray,
        source_positions: np.ndarray,
        *,
        robot_asset: Any | None = None,
        robot_pose: tuple[float, float, float, float] | None = None,
        mic_directivities: list[Any] | None = None,
        source_directivities: list[Any] | None = None,
        source_obj_ids: np.ndarray | None = None,
        max_order: int = 2,
        rt_args: dict[str, Any] | None = None,
    ) -> SceneGeometryPacket:
        """Build a `SceneGeometryPacket` directly from this compiled scene."""
        return build_mesh_scene_packet(
            vertices=self.room_mesh.vertices,
            indices=self.room_mesh.indices,
            tri_mat_ids=self.room_mesh.tri_mat_ids,
            tri_flags=self.room_mesh.tri_flags,
            tri_obj_ids=self.room_mesh.tri_obj_ids,
            tri_plane_ids=self.room_mesh.tri_wall_ids,
            wall_planes=self.wall_planes,
            extract_planes=False,
            materials=self.materials,
            mic_positions=mic_positions,
            source_positions=source_positions,
            robot_asset=robot_asset,
            robot_pose=robot_pose,
            mic_directivities=mic_directivities,
            source_directivities=source_directivities,
            source_obj_ids=source_obj_ids,
            fs=self.fs,
            c=self.c,
            max_order=max_order,
            volume_m3=self.volume_m3,
            rt_args=rt_args,
        )

    def save(self, out_dir: str | Path) -> Path:
        """Serialize compiled arrays (`scene.npz`) and metadata (`scene.json`) into `out_dir`."""
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {
            "vertices": self.room_mesh.vertices,
            "indices": self.room_mesh.indices,
            "normals": self.room_mesh.normals,
            "tri_mat_ids": self.room_mesh.tri_mat_ids,
            "tri_flags": self.room_mesh.tri_flags,
            "tri_wall_ids": self.room_mesh.tri_wall_ids,
            "tri_obj_ids": (
                self.room_mesh.tri_obj_ids
                if self.room_mesh.tri_obj_ids is not None
                else np.full((self.room_mesh.n_triangles,), -1, dtype=np.int32)
            ),
            "wp_wall_ids": self.wall_planes.wall_ids,
            "wp_origins": self.wall_planes.origins,
            "wp_normals": self.wall_planes.normals,
            "wp_aabb_min": self.wall_planes.aabb_min,
            "wp_aabb_max": self.wall_planes.aabb_max,
            "wp_damping_amp": self.wall_planes.damping_amp,
            "wp_is_open_sky": self.wall_planes.is_open_sky,
            "mat_absorption": self.materials.absorption,
            "mat_scattering": self.materials.scattering,
            "mat_transmission": self.materials.effective_transmission(),
            "mat_flags": self.materials.flags,
        }
        levels_meta = []
        for i, lv in enumerate(self.levels):
            arrays[f"lvl_{i}_walkable"] = lv.walkable_mask.astype(np.uint8)
            arrays[f"lvl_{i}_clearance"] = lv.clearance_m.astype(np.float32)
            arrays[f"lvl_{i}_room_ids"] = lv.room_id_grid.astype(np.int16)
            levels_meta.append(
                {
                    "level_id": int(lv.level_id),
                    "floor_z": float(lv.floor_z),
                    "grid_origin_xy": [float(lv.grid_origin_xy[0]), float(lv.grid_origin_xy[1])],
                    "cell_size_m": float(lv.cell_size_m),
                    "room_names": list(lv.room_names),
                }
            )
        np.savez_compressed(d / "scene.npz", **arrays)
        meta = {
            "schema_version": COMPILED_SCENE_SCHEMA_VERSION,
            "scene_id": self.scene_id,
            "source_path": self.source_path,
            "profile": self.profile,
            "fs": int(self.fs),
            "c": float(self.c),
            "material_names": list(self.materials.names),
            "objects": [o.to_dict() for o in self.objects],
            "levels": levels_meta,
            "qa": self.qa.to_dict(),
            "metadata": self.metadata,
        }
        (d / "scene.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return d

    @classmethod
    def load(cls, out_dir: str | Path) -> "CompiledAcousticScene":
        """Load a previously saved `CompiledAcousticScene` from `out_dir`."""
        d = Path(out_dir)
        meta = json.loads((d / "scene.json").read_text(encoding="utf-8"))
        with np.load(d / "scene.npz") as z:
            room_mesh = RoomMeshPacket(
                vertices=np.ascontiguousarray(z["vertices"], dtype=np.float32),
                indices=np.ascontiguousarray(z["indices"], dtype=np.int32),
                normals=np.ascontiguousarray(z["normals"], dtype=np.float32),
                tri_mat_ids=np.ascontiguousarray(z["tri_mat_ids"], dtype=np.int32),
                tri_flags=np.ascontiguousarray(z["tri_flags"], dtype=np.uint32),
                tri_wall_ids=np.ascontiguousarray(z["tri_wall_ids"], dtype=np.int32),
                tri_obj_ids=np.ascontiguousarray(z["tri_obj_ids"], dtype=np.int32),
            )
            wall_planes = WallPlaneTable(
                wall_ids=np.ascontiguousarray(z["wp_wall_ids"], dtype=np.int32),
                origins=np.ascontiguousarray(z["wp_origins"], dtype=np.float64),
                normals=np.ascontiguousarray(z["wp_normals"], dtype=np.float64),
                aabb_min=np.ascontiguousarray(z["wp_aabb_min"], dtype=np.float64),
                aabb_max=np.ascontiguousarray(z["wp_aabb_max"], dtype=np.float64),
                damping_amp=np.ascontiguousarray(z["wp_damping_amp"], dtype=np.float64),
                is_open_sky=np.ascontiguousarray(z["wp_is_open_sky"], dtype=bool),
            )
            trans = np.ascontiguousarray(z["mat_transmission"], dtype=np.float32)
            materials = MaterialTable(
                absorption=np.ascontiguousarray(z["mat_absorption"], dtype=np.float32),
                scattering=np.ascontiguousarray(z["mat_scattering"], dtype=np.float32),
                flags=np.ascontiguousarray(z["mat_flags"], dtype=np.uint32),
                names=list(meta["material_names"]),
                transmission=trans if np.any(trans > 0.0) else None,
            )
            levels: list[FloorLevel] = []
            for i, lm in enumerate(meta.get("levels", [])):
                levels.append(
                    FloorLevel(
                        level_id=int(lm["level_id"]),
                        floor_z=float(lm["floor_z"]),
                        grid_origin_xy=(float(lm["grid_origin_xy"][0]), float(lm["grid_origin_xy"][1])),
                        cell_size_m=float(lm["cell_size_m"]),
                        walkable_mask=z[f"lvl_{i}_walkable"].astype(bool),
                        clearance_m=z[f"lvl_{i}_clearance"].astype(np.float32),
                        room_id_grid=z[f"lvl_{i}_room_ids"].astype(np.int16),
                        room_names=list(lm.get("room_names", [])),
                    )
                )

        return cls(
            scene_id=str(meta["scene_id"]),
            source_path=str(meta["source_path"]),
            profile=str(meta["profile"]),
            fs=int(meta["fs"]),
            c=float(meta["c"]),
            room_mesh=room_mesh,
            wall_planes=wall_planes,
            materials=materials,
            objects=[CompiledObject.from_dict(o) for o in meta.get("objects", [])],
            levels=levels,
            qa=AcousticQAReport.from_dict(meta["qa"]),
            metadata=dict(meta.get("metadata", {})),
        )
