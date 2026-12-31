"""Pure-OpenUSD procedural industrial scene generator (zero Blender dependency).

Authors canonical right-handed Z-up meter `.usdc` stages directly via `pxr.Usd` with
calibrated `hlrir:material` bindings, `UsdShade` preview shaders, `SemanticsAPI` labels,
and airtight room shells with exact carved wall openings (windows, vertical roll-up dock
shutters, open perimeter vents, and coupled multi-room doorways).

Supported archetypes (`INDUSTRIAL_ARCHETYPES`):
  1. `high_bay_warehouse`       — 8.5–11.5 m hall, steel pallet racks, forklifts, dock doors
  2. `cnc_factory_floor`        — 6.2–8.8 m shop, CNC cells, conveyor, compressor, hanging baffles
  3. `loading_dock_bay`         — 5.2–7.0 m shipping bay with 2–4 wide roll-up shutters & pallets
  4. `mechanical_plant_room`    — 4.2–5.8 m reverberant concrete plant with chillers & HVAC
  5. `industrial_corridor_lab`  — 22–30 m corridor coupled via open doorways to 2 glass-front labs
  6. `parking_garage_deck`      — 3.2–4.0 m concrete slab, pillar grid, vehicles, open vent portals
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

INDUSTRIAL_ARCHETYPES: tuple[str, ...] = (
    "high_bay_warehouse",
    "cnc_factory_floor",
    "loading_dock_bay",
    "mechanical_plant_room",
    "industrial_corridor_lab",
    "parking_garage_deck",
)

# Subtle preview albedo colors for Quick Look / Isaac Sim / Blender inspection
_MAT_COLORS: dict[str, tuple[float, float, float]] = {
    "industrial_concrete_floor": (0.48, 0.49, 0.50),
    "parking_concrete_slab": (0.44, 0.45, 0.46),
    "poured_concrete": (0.58, 0.58, 0.56),
    "painted_cmu_block": (0.72, 0.73, 0.71),
    "corridor_painted_block": (0.82, 0.84, 0.85),
    "gypsum_drywall": (0.86, 0.86, 0.84),
    "corrugated_metal_roof": (0.42, 0.46, 0.50),
    "acoustic_decking_perforated": (0.55, 0.57, 0.58),
    "acoustic_ceiling_tile": (0.88, 0.88, 0.86),
    "vinyl_tile": (0.76, 0.78, 0.80),
    "metal_warehouse_siding": (0.36, 0.40, 0.44),
    "painted_steel_rack": (0.20, 0.36, 0.58),
    "cardboard_boxes": (0.68, 0.54, 0.36),
    "vehicle_body_metal": (0.78, 0.54, 0.16),
    "glass_clerestory": (0.64, 0.80, 0.88),
    "glass_partition": (0.66, 0.82, 0.90),
    "transit_ceiling_baffle": (0.32, 0.52, 0.48),
    "laminate_countertop": (0.24, 0.25, 0.27),
    "wood_furniture": (0.58, 0.44, 0.30),
    "anechoic_sky_open": (0.52, 0.76, 0.95),
}


def _require_pxr():
    try:
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt  # type: ignore

        return Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
    except ImportError as exc:
        raise ImportError(
            "OpenUSD (`pxr`) is required to generate `.usdc` industrial scenes. "
            'Install with: uv pip install "hl-rir[usd]"'
        ) from exc


class _USDStageBuilder:
    """Compact pure-OpenUSD Z-up meter mesh & material authoring helper."""

    def __init__(self, out_path: Path, *, doc: str) -> None:
        self.Gf, self.Sdf, self.Usd, self.UsdGeom, self.UsdShade, self.Vt = _require_pxr()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists():
            out_path.unlink()
        self.stage = self.Usd.Stage.CreateNew(str(out_path))
        self.UsdGeom.SetStageUpAxis(self.stage, self.UsdGeom.Tokens.z)
        self.UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        self.stage.GetRootLayer().documentation = doc
        self.UsdGeom.Xform.Define(self.stage, "/World")
        self.UsdGeom.Scope.Define(self.stage, "/World/Materials")
        self.stage.SetDefaultPrim(self.stage.GetPrimAtPath("/World"))
        self._mats: dict[str, Any] = {}
        self._scopes: set[str] = {"/World", "/World/Materials"}

    def ensure_scope(self, path: str) -> str:
        if path not in self._scopes:
            self.UsdGeom.Xform.Define(self.stage, path)
            self._scopes.add(path)
        return path

    def _material(self, preset: str) -> Any:
        if preset in self._mats:
            return self._mats[preset]
        safe = "".join(c if c.isalnum() or c == "_" else "_" for c in preset)
        mpath = f"/World/Materials/mat_{safe}"
        mat = self.UsdShade.Material.Define(self.stage, mpath)
        sh = self.UsdShade.Shader.Define(self.stage, f"{mpath}/PreviewSurface")
        sh.CreateIdAttr("UsdPreviewSurface")
        rgb = _MAT_COLORS.get(preset, (0.60, 0.60, 0.60))
        sh.CreateInput("diffuseColor", self.Sdf.ValueTypeNames.Color3f).Set(self.Gf.Vec3f(*rgb))
        if "glass" in preset or preset == "anechoic_sky_open":
            sh.CreateInput("opacity", self.Sdf.ValueTypeNames.Float).Set(0.35)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        self._mats[preset] = mat
        return mat

    def add_mesh(
        self,
        scope: str,
        name: str,
        verts: np.ndarray,
        tris: np.ndarray,
        *,
        material: str,
        semantic: str | None = None,
        double_sided: bool = False,
    ) -> None:
        self.ensure_scope(scope)
        path = f"{scope}/{name}"
        mesh = self.UsdGeom.Mesh.Define(self.stage, path)
        v = np.asarray(verts, dtype=np.float32).reshape(-1, 3)
        f = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
        mesh.CreatePointsAttr(
            self.Vt.Vec3fArray([self.Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in v])
        )
        mesh.CreateFaceVertexCountsAttr(self.Vt.IntArray([3] * len(f)))
        mesh.CreateFaceVertexIndicesAttr(self.Vt.IntArray(f.reshape(-1).tolist()))
        mesh.CreateOrientationAttr(self.UsdGeom.Tokens.rightHanded)
        mesh.CreateDoubleSidedAttr(bool(double_sided))

        prim = mesh.GetPrim()
        self.UsdShade.MaterialBindingAPI.Apply(prim).Bind(self._material(material))
        prim.CreateAttribute("hlrir:material", self.Sdf.ValueTypeNames.String).Set(str(material))
        if semantic:
            prim.CreateAttribute(
                "semantics:Labels:semanticData", self.Sdf.ValueTypeNames.String
            ).Set(str(semantic))

    def add_panel(
        self,
        scope: str,
        name: str,
        *,
        p0_xy: tuple[float, float],
        p1_xy: tuple[float, float],
        z0: float,
        z1: float,
        material: str,
        semantic: str | None = None,
        normal_toward: tuple[float, float, float] | None = None,
        double_sided: bool = False,
    ) -> None:
        verts = np.array(
            [
                [p0_xy[0], p0_xy[1], z0],
                [p1_xy[0], p1_xy[1], z0],
                [p1_xy[0], p1_xy[1], z1],
                [p0_xy[0], p0_xy[1], z1],
            ],
            dtype=np.float64,
        )
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        if normal_toward is not None:
            n = np.cross(verts[1] - verts[0], verts[2] - verts[0])
            ctr = np.mean(verts, axis=0)
            if float(np.dot(n, np.asarray(normal_toward, dtype=np.float64) - ctr)) < 0.0:
                tris = tris[:, [0, 2, 1]]
        self.add_mesh(
            scope, name, verts, tris, material=material, semantic=semantic, double_sided=double_sided
        )

    def add_horiz_rect(
        self,
        scope: str,
        name: str,
        *,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        z: float,
        normal_up: bool,
        material: str,
        semantic: str,
    ) -> None:
        verts = np.array(
            [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], dtype=np.float64
        )
        tris = np.array([[0, 1, 2], [0, 2, 3]] if normal_up else [[0, 2, 1], [0, 3, 2]], dtype=np.int32)
        self.add_mesh(scope, name, verts, tris, material=material, semantic=semantic)

    def add_box(
        self,
        scope: str,
        name: str,
        *,
        center_xy: tuple[float, float],
        sx: float,
        sy: float,
        z0: float,
        z1: float,
        material: str,
        semantic: str | None = None,
        yaw_deg: float = 0.0,
    ) -> None:
        hx, hy = 0.5 * sx, 0.5 * sy
        local = np.array(
            [
                [-hx, -hy, z0],
                [hx, -hy, z0],
                [hx, hy, z0],
                [-hx, hy, z0],
                [-hx, -hy, z1],
                [hx, -hy, z1],
                [hx, hy, z1],
                [-hx, hy, z1],
            ],
            dtype=np.float64,
        )
        if abs(yaw_deg) > 1e-4:
            th = math.radians(yaw_deg)
            c, s = math.cos(th), math.sin(th)
            R = np.array([[c, -s], [s, c]], dtype=np.float64)
            local[:, :2] = local[:, :2] @ R.T
        local[:, 0] += center_xy[0]
        local[:, 1] += center_xy[1]
        # Outward-wound 12 triangles
        tris = np.array(
            [
                [0, 2, 1], [0, 3, 2],  # bottom (-Z)
                [4, 5, 6], [4, 6, 7],  # top (+Z)
                [0, 1, 5], [0, 5, 4],  # south (-Y)
                [1, 2, 6], [1, 6, 5],  # east (+X)
                [2, 3, 7], [2, 7, 6],  # north (+Y)
                [3, 0, 4], [3, 4, 7],  # west (-X)
            ],
            dtype=np.int32,
        )
        self.add_mesh(scope, name, local, tris, material=material, semantic=semantic)

    def add_wall_with_openings(
        self,
        scope: str,
        wall_name: str,
        *,
        p0_xy: tuple[float, float],
        p1_xy: tuple[float, float],
        z0: float,
        z1: float,
        wall_mat: str,
        normal_toward: tuple[float, float, float],
        openings: Sequence[dict[str, Any]] = (),
        double_sided: bool = False,
    ) -> None:
        """Build a solid wall carved cleanly around rectangular openings (no z-fighting)."""
        p0 = np.asarray(p0_xy, dtype=np.float64)
        p1 = np.asarray(p1_xy, dtype=np.float64)
        seg = p1 - p0
        wall_len = float(np.linalg.norm(seg))
        if wall_len < 1e-4:
            return
        u_dir = seg / wall_len

        def _pt(u: float) -> tuple[float, float]:
            q = p0 + u * u_dir
            return (float(q[0]), float(q[1]))

        ops = sorted(openings, key=lambda o: float(o["u0"]))
        strips_v: list[np.ndarray] = []
        strips_f: list[np.ndarray] = []
        v_off = 0

        def _append_quad(ua: float, ub: float, za: float, zb: float) -> None:
            nonlocal v_off
            if ub - ua < 1e-3 or zb - za < 1e-3:
                return
            qa, qb = _pt(ua), _pt(ub)
            qv = np.array(
                [[qa[0], qa[1], za], [qb[0], qb[1], za], [qb[0], qb[1], zb], [qa[0], qa[1], zb]],
                dtype=np.float64,
            )
            qf = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
            n = np.cross(qv[1] - qv[0], qv[2] - qv[0])
            if float(np.dot(n, np.asarray(normal_toward) - np.mean(qv, axis=0))) < 0.0:
                qf = qf[:, [0, 2, 1]]
            strips_v.append(qv)
            strips_f.append(qf + v_off)
            v_off += 4

        cur_u = 0.0
        for op in ops:
            u0 = float(np.clip(op["u0"], cur_u, wall_len))
            u1 = float(np.clip(op["u1"], u0, wall_len))
            vz0 = float(np.clip(op["z0"], z0, z1))
            vz1 = float(np.clip(op["z1"], vz0, z1))
            _append_quad(cur_u, u0, z0, z1)
            _append_quad(u0, u1, z0, vz0)
            _append_quad(u0, u1, vz1, z1)
            cur_u = u1
            if op.get("panel", True):
                self.add_panel(
                    scope,
                    str(op["name"]),
                    p0_xy=_pt(u0),
                    p1_xy=_pt(u1),
                    z0=vz0,
                    z1=vz1,
                    material=str(op["material"]),
                    semantic=str(op["semantic"]),
                    normal_toward=normal_toward,
                    double_sided=bool(op.get("double_sided", False)),
                )
        _append_quad(cur_u, wall_len, z0, z1)

        if strips_v:
            self.add_mesh(
                scope,
                wall_name,
                np.vstack(strips_v),
                np.vstack(strips_f),
                material=wall_mat,
                semantic="wall",
                double_sided=double_sided,
            )

    def add_room_shell(
        self,
        scope: str,
        *,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        z0: float,
        z1: float,
        floor_mat: str,
        wall_mat: str,
        ceil_mat: str,
        wall_openings: dict[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        ctr = (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1))
        wo = wall_openings or {}
        self.add_horiz_rect(
            scope, "floor", x0=x0, x1=x1, y0=y0, y1=y1, z=z0, normal_up=True, material=floor_mat, semantic="floor"
        )
        self.add_horiz_rect(
            scope, "ceiling", x0=x0, x1=x1, y0=y0, y1=y1, z=z1, normal_up=False, material=ceil_mat, semantic="ceiling"
        )
        walls = (
            ("wall_south", (x0, y0), (x1, y0), wo.get("south", [])),
            ("wall_east", (x1, y0), (x1, y1), wo.get("east", [])),
            ("wall_north", (x1, y1), (x0, y1), wo.get("north", [])),
            ("wall_west", (x0, y1), (x0, y0), wo.get("west", [])),
        )
        for wname, pa, pb, ops in walls:
            self.add_wall_with_openings(
                scope,
                wname,
                p0_xy=pa,
                p1_xy=pb,
                z0=z0,
                z1=z1,
                wall_mat=wall_mat,
                normal_toward=ctr,
                openings=ops,
            )

    def save(self) -> None:
        self.stage.GetRootLayer().Save()


# ---------------------------------------------------------------------------
# 6 Parametric Industrial Archetype Builders
# ---------------------------------------------------------------------------


def _build_high_bay_warehouse(b: _USDStageBuilder, rng: np.random.Generator) -> dict[str, Any]:
    L = float(rng.uniform(22.0, 30.0))
    W = float(rng.uniform(14.0, 19.0))
    H = float(rng.uniform(8.5, 11.5))
    scope = "/World/warehouse"
    ceil_mat = str(rng.choice(["corrugated_metal_roof", "acoustic_decking_perforated"]))

    # 2 wide roll-up dock doors on west wall + 3 clerestory windows on north wall
    west_ops = [
        {"u0": 2.2, "u1": 5.8, "z0": 0.0, "z1": 4.0, "name": "rollup_door_0", "material": "metal_warehouse_siding", "semantic": "rollup_door"},
        {"u0": W - 5.8, "u1": W - 2.2, "z0": 0.0, "z1": 4.0, "name": "rollup_door_1", "material": "metal_warehouse_siding", "semantic": "rollup_door"},
    ]
    north_ops = [
        {"u0": 3.0 + i * (L - 8.0) / 3.0, "u1": 6.5 + i * (L - 8.0) / 3.0, "z0": H - 2.2, "z1": H - 0.9,
         "name": f"clerestory_window_{i}", "material": "glass_clerestory", "semantic": "window"}
        for i in range(3)
    ]
    b.add_room_shell(
        scope, x0=0.0, x1=L, y0=0.0, y1=W, z0=0.0, z1=H,
        floor_mat="industrial_concrete_floor", wall_mat="painted_cmu_block", ceil_mat=ceil_mat,
        wall_openings={"west": west_ops, "north": north_ops},
    )

    # Parallel stocked steel pallet racks leaving generous >= 2.8 m aisles & west staging zone
    rack_x0, rack_x1 = 5.5, L - 2.0
    rack_len = rack_x1 - rack_x0
    n_rows = 3 if W >= 16.5 else 2
    ys = np.linspace(2.6, W - 2.6, n_rows)
    rack_h = min(H - 2.0, float(rng.uniform(5.2, 6.8)))
    for r_i, ry in enumerate(ys):
        # Split each rack row with a central cross-aisle so robots navigate freely
        seg_len = 0.5 * (rack_len - 3.2)
        for s_i, cx in enumerate((rack_x0 + 0.5 * seg_len, rack_x1 - 0.5 * seg_len)):
            b.add_box(
                scope, f"pallet_rack_{r_i}_{s_i}",
                center_xy=(cx, float(ry)), sx=seg_len, sy=1.15, z0=0.0, z1=rack_h,
                material="painted_steel_rack", semantic="pallet_rack",
            )
            b.add_box(
                scope, f"pallet_load_{r_i}_{s_i}",
                center_xy=(cx, float(ry)), sx=seg_len - 0.3, sy=1.05, z0=0.2, z1=rack_h - 0.4,
                material="cardboard_boxes", semantic="pallet",
            )

    # Forklift in west staging area + PA speaker + high HVAC air handler
    b.add_box(
        scope, "forklift_0",
        center_xy=(3.0, 0.5 * W + float(rng.uniform(-1.5, 1.5))), sx=2.2, sy=1.15, z0=0.0, z1=2.1,
        material="vehicle_body_metal", semantic="forklift", yaw_deg=float(rng.uniform(-20.0, 20.0)),
    )
    b.add_box(
        scope, "hvac_industrial_0",
        center_xy=(L - 1.2, 0.5 * W), sx=1.4, sy=1.6, z0=H - 1.9, z1=H - 0.3,
        material="vehicle_body_metal", semantic="hvac_industrial",
    )
    b.add_box(
        scope, "pa_speaker_0",
        center_xy=(0.5 * L, 0.25), sx=0.35, sy=0.25, z0=4.2, z1=4.55,
        material="laminate_countertop", semantic="pa_speaker",
    )
    return {"dimensions_m": [round(L, 2), round(W, 2), round(H, 2)], "n_rack_rows": n_rows}


def _build_cnc_factory_floor(b: _USDStageBuilder, rng: np.random.Generator) -> dict[str, Any]:
    L = float(rng.uniform(18.0, 25.0))
    W = float(rng.uniform(12.5, 17.5))
    H = float(rng.uniform(6.4, 8.6))
    scope = "/World/factory"

    west_ops = [
        {"u0": 0.5 * W - 1.8, "u1": 0.5 * W + 1.8, "z0": 0.0, "z1": 3.8,
         "name": "rollup_door_0", "material": "metal_warehouse_siding", "semantic": "rollup_door"}
    ]
    north_ops = [
        {"u0": 3.5, "u1": 7.5, "z0": H - 2.0, "z1": H - 0.8, "name": "window_0", "material": "glass_clerestory", "semantic": "window"},
        {"u0": L - 7.5, "u1": L - 3.5, "z0": H - 2.0, "z1": H - 0.8, "name": "window_1", "material": "glass_clerestory", "semantic": "window"},
    ]
    b.add_room_shell(
        scope, x0=0.0, x1=L, y0=0.0, y1=W, z0=0.0, z1=H,
        floor_mat="industrial_concrete_floor", wall_mat="painted_cmu_block", ceil_mat="corrugated_metal_roof",
        wall_openings={"west": west_ops, "north": north_ops},
    )

    # 4 heavy CNC machine cells along north/south bays
    cnc_xs = [0.28 * L, 0.68 * L]
    for i, cx in enumerate(cnc_xs):
        b.add_box(
            scope, f"cnc_machine_s{i}", center_xy=(cx, 1.55), sx=2.6, sy=1.85, z0=0.0, z1=2.3,
            material="vehicle_body_metal", semantic="cnc_machine",
        )
        b.add_box(
            scope, f"cnc_machine_n{i}", center_xy=(cx, W - 1.55), sx=2.6, sy=1.85, z0=0.0, z1=2.3,
            material="vehicle_body_metal", semantic="cnc_machine",
        )

    # Central conveyor line with wide robot walkways on all sides
    conv_len = min(10.0, L - 8.5)
    b.add_box(
        scope, "conveyor_line_0", center_xy=(0.54 * L, 0.5 * W), sx=conv_len, sy=0.95, z0=0.0, z1=0.95,
        material="painted_steel_rack", semantic="conveyor",
    )
    b.add_box(
        scope, "compressor_skid_0", center_xy=(L - 1.6, 1.4), sx=1.7, sy=1.1, z0=0.0, z1=1.45,
        material="vehicle_body_metal", semantic="compressor",
    )
    b.add_box(
        scope, "pa_speaker_0", center_xy=(0.5 * L, 0.25), sx=0.35, sy=0.25, z0=3.8, z1=4.15,
        material="laminate_countertop", semantic="pa_speaker",
    )
    b.add_box(
        scope, "alarm_beacon_0", center_xy=(0.3, 0.5 * W + 2.4), sx=0.22, sy=0.22, z0=3.0, z1=3.28,
        material="laminate_countertop", semantic="alarm",
    )

    # Overhead hanging acoustic baffles (well above robot headroom >= 2.25 m)
    for b_i, bx in enumerate(np.linspace(3.5, L - 3.5, 4)):
        b.add_panel(
            scope, f"acoustic_baffle_{b_i}",
            p0_xy=(float(bx), 2.0), p1_xy=(float(bx), W - 2.0), z0=H - 1.15, z1=H - 0.35,
            material="transit_ceiling_baffle", semantic="baffle", double_sided=True,
        )
    return {"dimensions_m": [round(L, 2), round(W, 2), round(H, 2)], "n_cnc": 4}


def _build_loading_dock_bay(b: _USDStageBuilder, rng: np.random.Generator) -> dict[str, Any]:
    L = float(rng.uniform(17.0, 24.0))
    W = float(rng.uniform(10.5, 14.0))
    H = float(rng.uniform(5.2, 6.8))
    scope = "/World/loading_dock"

    n_bays = 3 if L >= 19.0 else 2
    bay_centers = np.linspace(3.5, L - 3.5, n_bays)
    south_ops = [
        {"u0": float(c) - 1.65, "u1": float(c) + 1.65, "z0": 0.0, "z1": 3.5,
         "name": f"rollup_door_{i}", "material": "metal_warehouse_siding", "semantic": "rollup_door"}
        for i, c in enumerate(bay_centers)
    ]
    north_ops = [
        {"u0": 0.5 * L - 2.0, "u1": 0.5 * L + 2.0, "z0": 1.2, "z1": 2.4,
         "name": "office_window_0", "material": "glass_partition", "semantic": "window"}
    ]
    b.add_room_shell(
        scope, x0=0.0, x1=L, y0=0.0, y1=W, z0=0.0, z1=H,
        floor_mat="industrial_concrete_floor", wall_mat="painted_cmu_block", ceil_mat="corrugated_metal_roof",
        wall_openings={"south": south_ops, "north": north_ops},
    )

    # Staged freight pallets along north side
    for i, px in enumerate(np.linspace(2.4, L - 2.4, 5)):
        ph = float(rng.uniform(1.1, 1.8))
        b.add_box(
            scope, f"pallet_stack_{i}", center_xy=(float(px), W - 1.4), sx=1.25, sy=1.25, z0=0.0, z1=ph,
            material="cardboard_boxes", semantic="pallet",
        )
    b.add_box(
        scope, "forklift_0", center_xy=(3.2, 0.52 * W), sx=2.2, sy=1.15, z0=0.0, z1=2.1,
        material="vehicle_body_metal", semantic="forklift", yaw_deg=float(rng.uniform(-15.0, 15.0)),
    )
    b.add_box(
        scope, "hvac_industrial_0", center_xy=(L - 1.4, 0.5 * W), sx=1.2, sy=1.2, z0=H - 1.5, z1=H - 0.3,
        material="vehicle_body_metal", semantic="hvac_industrial",
    )
    b.add_box(
        scope, "pa_speaker_0", center_xy=(0.5 * L, W - 0.25), sx=0.35, sy=0.25, z0=3.6, z1=3.95,
        material="laminate_countertop", semantic="pa_speaker",
    )
    b.add_box(
        scope, "alarm_dock_0", center_xy=(1.2, 0.25), sx=0.22, sy=0.22, z0=2.8, z1=3.08,
        material="laminate_countertop", semantic="alarm",
    )
    return {"dimensions_m": [round(L, 2), round(W, 2), round(H, 2)], "n_dock_bays": n_bays}


def _build_mechanical_plant_room(b: _USDStageBuilder, rng: np.random.Generator) -> dict[str, Any]:
    L = float(rng.uniform(10.5, 14.5))
    W = float(rng.uniform(8.0, 11.0))
    H = float(rng.uniform(4.2, 5.6))
    scope = "/World/plant_room"

    west_ops = [
        {"u0": 0.5 * W - 0.55, "u1": 0.5 * W + 0.55, "z0": 0.0, "z1": 2.2,
         "name": "steel_door_0", "material": "vehicle_body_metal", "semantic": "door"}
    ]
    b.add_room_shell(
        scope, x0=0.0, x1=L, y0=0.0, y1=W, z0=0.0, z1=H,
        floor_mat="poured_concrete", wall_mat="painted_cmu_block", ceil_mat="poured_concrete",
        wall_openings={"west": west_ops},
    )

    b.add_box(
        scope, "chiller_compressor_0", center_xy=(0.35 * L, 1.5), sx=2.5, sy=1.3, z0=0.0, z1=1.9,
        material="vehicle_body_metal", semantic="compressor",
    )
    b.add_box(
        scope, "chiller_compressor_1", center_xy=(0.72 * L, 1.5), sx=2.5, sy=1.3, z0=0.0, z1=1.9,
        material="vehicle_body_metal", semantic="compressor",
    )
    b.add_box(
        scope, "hvac_industrial_ahu", center_xy=(0.65 * L, W - 1.4), sx=3.0, sy=1.4, z0=0.0, z1=2.1,
        material="vehicle_body_metal", semantic="hvac_industrial",
    )
    b.add_box(
        scope, "server_rack_control", center_xy=(2.2, W - 0.9), sx=1.1, sy=0.8, z0=0.0, z1=2.15,
        material="painted_steel_rack", semantic="server_rack",
    )
    b.add_box(
        scope, "alarm_plant_0", center_xy=(0.25, 1.2), sx=0.22, sy=0.22, z0=2.6, z1=2.88,
        material="laminate_countertop", semantic="alarm",
    )
    return {"dimensions_m": [round(L, 2), round(W, 2), round(H, 2)]}


def _build_industrial_corridor_lab(b: _USDStageBuilder, rng: np.random.Generator) -> dict[str, Any]:
    L = float(rng.uniform(22.0, 28.0))
    Wc = float(rng.uniform(2.8, 3.4))
    H = float(rng.uniform(3.2, 3.8))
    lab_w, lab_d = 5.4, 4.4
    lab_xs = [(3.5, 3.5 + lab_w), (L - 3.5 - lab_w, L - 3.5)]

    # Main corridor shell with full-height open wall cutouts where the two lab bays couple
    # Note: wall_north runs from (L, Wc) -> (0, Wc), so u = L - x
    north_cutouts = [
        {"u0": L - x1, "u1": L - x0, "z0": 0.0, "z1": H, "panel": False}
        for x0, x1 in lab_xs
    ]
    east_ops = [
        {"u0": 0.4, "u1": Wc - 0.4, "z0": 1.0, "z1": H - 0.5,
         "name": "corridor_window_0", "material": "glass_partition", "semantic": "window"}
    ]
    b.add_room_shell(
        "/World/corridor", x0=0.0, x1=L, y0=0.0, y1=Wc, z0=0.0, z1=H,
        floor_mat="vinyl_tile", wall_mat="corridor_painted_block", ceil_mat="acoustic_ceiling_tile",
        wall_openings={"north": north_cutouts, "east": east_ops},
    )
    b.add_box(
        "/World/corridor", "rolling_cart_0", center_xy=(0.5 * L, 0.55), sx=1.1, sy=0.6, z0=0.0, z1=0.95,
        material="painted_steel_rack", semantic="cart",
    )
    b.add_box(
        "/World/corridor", "pa_speaker_0", center_xy=(0.5 * L, 0.2), sx=0.3, sy=0.2, z0=H - 0.55, z1=H - 0.25,
        material="laminate_countertop", semantic="pa_speaker",
    )
    b.add_box(
        "/World/corridor", "alarm_corridor_0", center_xy=(1.2, 0.2), sx=0.22, sy=0.22, z0=2.4, z1=2.66,
        material="laminate_countertop", semantic="alarm",
    )

    # Two coupled cleanroom/lab bays with double-sided glass partition front & 1.4 m open doorway
    for idx, (lx0, lx1) in enumerate(lab_xs):
        lscope = f"/World/lab_{idx}"
        ly0, ly1 = Wc, Wc + lab_d
        lctr = (0.5 * (lx0 + lx1), 0.5 * (ly0 + ly1), 0.5 * H)
        b.add_horiz_rect(
            lscope, "floor", x0=lx0, x1=lx1, y0=ly0, y1=ly1, z=0.0, normal_up=True, material="vinyl_tile", semantic="floor"
        )
        b.add_horiz_rect(
            lscope, "ceiling", x0=lx0, x1=lx1, y0=ly0, y1=ly1, z=H, normal_up=False, material="acoustic_ceiling_tile", semantic="ceiling"
        )
        for wname, pa, pb in (
            ("wall_east", (lx1, ly0), (lx1, ly1)),
            ("wall_north", (lx1, ly1), (lx0, ly1)),
            ("wall_west", (lx0, ly1), (lx0, ly0)),
        ):
            b.add_wall_with_openings(
                lscope, wname, p0_xy=pa, p1_xy=pb, z0=0.0, z1=H, wall_mat="gypsum_drywall", normal_toward=lctr
            )
        # Double-sided glass partition facing both corridor and lab, with wide open doorway cutout
        door_u0, door_u1 = 0.5 * lab_w - 0.70, 0.5 * lab_w + 0.70
        b.add_wall_with_openings(
            lscope, "glass_partition_wall",
            p0_xy=(lx0, ly0), p1_xy=(lx1, ly0), z0=0.0, z1=H,
            wall_mat="glass_partition", normal_toward=lctr,
            openings=[{"u0": door_u0, "u1": door_u1, "z0": 0.0, "z1": 2.3, "panel": False}],
            double_sided=True,
        )
        b.add_box(
            lscope, f"server_rack_{idx}", center_xy=(lx0 + 0.85, ly1 - 0.75), sx=0.95, sy=0.85, z0=0.0, z1=2.1,
            material="painted_steel_rack", semantic="server_rack",
        )
        b.add_box(
            lscope, f"lab_machinery_{idx}", center_xy=(lx1 - 1.15, ly1 - 0.85), sx=1.5, sy=0.9, z0=0.0, z1=1.35,
            material="vehicle_body_metal", semantic="machinery",
        )
    return {"dimensions_m": [round(L, 2), round(Wc + lab_d, 2), round(H, 2)], "n_labs": 2}


def _build_parking_garage_deck(b: _USDStageBuilder, rng: np.random.Generator) -> dict[str, Any]:
    L = float(rng.uniform(24.0, 32.0))
    W = float(rng.uniform(16.0, 20.0))
    H = float(rng.uniform(3.3, 4.0))
    scope = "/World/parking_garage"

    # Open perimeter ventilation bands (anechoic one-way portals, zero unintended escape)
    def _vent_ops(span: float, tag: str) -> list[dict[str, Any]]:
        n_v = 3
        step = (span - 4.0) / n_v
        return [
            {"u0": 2.0 + i * step + 0.4, "u1": 2.0 + (i + 1) * step - 0.4, "z0": 1.2, "z1": H - 0.35,
             "name": f"vent_portal_{tag}_{i}", "material": "anechoic_sky_open", "semantic": "vent_portal"}
            for i in range(n_v)
        ]

    b.add_room_shell(
        scope, x0=0.0, x1=L, y0=0.0, y1=W, z0=0.0, z1=H,
        floor_mat="parking_concrete_slab", wall_mat="poured_concrete", ceil_mat="poured_concrete",
        wall_openings={"south": _vent_ops(L, "s"), "north": _vent_ops(L, "n")},
    )

    # Structural concrete pillar grid flanking central driving lane
    pillar_xs = np.linspace(5.0, L - 5.0, 3)
    pillar_ys = [5.2, W - 5.2]
    p_idx = 0
    for px in pillar_xs:
        for py in pillar_ys:
            b.add_box(
                scope, f"concrete_pillar_{p_idx}", center_xy=(float(px), float(py)),
                sx=0.55, sy=0.55, z0=0.0, z1=H, material="poured_concrete", semantic="pillar",
            )
            p_idx += 1

    # Parked vehicles in north & south stalls leaving wide central driving lane
    veh_xs = np.linspace(3.6, L - 3.6, 3)
    v_idx = 0
    for vx in veh_xs:
        for vy in (2.5, W - 2.5):
            if float(rng.random()) < 0.80:
                b.add_box(
                    scope, f"vehicle_{v_idx}",
                    center_xy=(float(vx), float(vy)), sx=1.85, sy=4.2, z0=0.0, z1=1.55,
                    material="vehicle_body_metal", semantic="vehicle",
                )
                v_idx += 1

    b.add_box(
        scope, "hvac_industrial_jetfan", center_xy=(0.5 * L, 0.5 * W), sx=1.5, sy=0.65, z0=H - 0.65, z1=H - 0.1,
        material="vehicle_body_metal", semantic="hvac_industrial",
    )
    b.add_box(
        scope, "pa_speaker_0", center_xy=(float(pillar_xs[1]), pillar_ys[0] + 0.35), sx=0.3, sy=0.22, z0=2.6, z1=2.9,
        material="laminate_countertop", semantic="pa_speaker",
    )
    return {"dimensions_m": [round(L, 2), round(W, 2), round(H, 2)], "n_vehicles": v_idx}


_BUILDERS = {
    "high_bay_warehouse": _build_high_bay_warehouse,
    "cnc_factory_floor": _build_cnc_factory_floor,
    "loading_dock_bay": _build_loading_dock_bay,
    "mechanical_plant_room": _build_mechanical_plant_room,
    "industrial_corridor_lab": _build_industrial_corridor_lab,
    "parking_garage_deck": _build_parking_garage_deck,
}


def generate_industrial_usd(
    archetype: str,
    out_path: str | Path,
    *,
    seed: int = 42,
) -> Path:
    """Generate a single parametric industrial `.usdc` scene for `archetype` and `seed`."""
    if archetype not in _BUILDERS:
        raise ValueError(
            f"Unknown industrial archetype {archetype!r}. Choose from: {', '.join(INDUSTRIAL_ARCHETYPES)}"
        )
    out = Path(out_path).resolve()
    rng = np.random.default_rng(int(seed))
    builder = _USDStageBuilder(
        out, doc=f"hl-rir infinirooms industrial archetype={archetype} seed={int(seed)}"
    )
    _BUILDERS[archetype](builder, rng)
    builder.save()
    return out


def generate_industrial_batch(
    out_dir: str | Path,
    *,
    archetypes: Sequence[str] | None = None,
    count_per_archetype: int = 2,
    seed: int = 42,
    verify_qa: bool = True,
    fs: int = 32000,
    resume: bool = True,
) -> list[dict[str, Any]]:
    """Generate a resumable, optionally QA-verified batch of industrial `.usdc` scenes."""
    selected = list(archetypes) if archetypes else list(INDUSTRIAL_ARCHETYPES)
    for arch in selected:
        if arch not in _BUILDERS:
            raise ValueError(f"Unknown industrial archetype: {arch!r}")

    root = Path(out_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    compile_usd_scene = None
    USDCompileConfig = None
    if verify_qa:
        from hlrir.usd.compiler import USDCompileConfig as _UCC, compile_usd_scene as _compile

        compile_usd_scene = _compile
        USDCompileConfig = _UCC

    for a_idx, arch in enumerate(selected):
        for k in range(int(count_per_archetype)):
            sc_seed = int((seed * 1009 + a_idx * 97 + k * 13 + 7) & 0x7FFFFFFF)
            scene_id = f"{arch}_s{sc_seed}"
            usd_path = root / f"{scene_id}.usdc"
            if not (resume and usd_path.is_file()):
                generate_industrial_usd(arch, usd_path, seed=sc_seed)

            rec: dict[str, Any] = {
                "scene_id": scene_id,
                "domain": "industrial",
                "archetype": arch,
                "seed": sc_seed,
                "usd_path": str(usd_path),
            }
            if verify_qa and compile_usd_scene is not None and USDCompileConfig is not None:
                compiled = compile_usd_scene(
                    usd_path, config=USDCompileConfig(fs=fs, seed=sc_seed), scene_id=scene_id
                )
                rec["qa_passed"] = bool(compiled.qa.passed)
                rec["qa_errors"] = list(compiled.qa.errors)
                rec["volume_m3"] = round(float(compiled.qa.enclosed_volume_m3), 2)
                rec["mean_ceiling_height_m"] = round(float(compiled.qa.mean_ceiling_height_m), 2)
                rec["walkable_area_m2"] = round(float(compiled.qa.walkable_area_m2), 2)
                rec["n_major_planes"] = int(compiled.qa.n_major_planes)
            records.append(rec)

    (root / "industrial_manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records
