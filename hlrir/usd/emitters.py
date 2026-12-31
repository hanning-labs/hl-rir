"""Semantic emitter extraction & room-facing acoustic surface anchoring for USD scenes.

Extracts three emitter families from a `CompiledAcousticScene` using clean, simple labels:
  1. Object-anchored emitters (`fridge`, `tv`, `faucet`, `dishwasher`, `washer`, `microwave`,
     `oven`, `hvac`, `small_appliance`, `door`, `toilet`, `sink`) with multi-part clustering
     and room-facing surface anchoring (never trapped inside solid geometry).
  2. Contextual virtual emitters (`speech`, `footsteps`, `outdoor_ambient` outside windows).
  3. (Robot ego sources are attached per pose in `hlrir.usd.poses`.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from hlrir.usd.schema import CompiledAcousticScene, CompiledObject

# label -> (kind, behavior, vertical_height_fraction)
_OBJECT_EMITTER_TABLE: dict[str, tuple[str, str, float]] = {
    "fridge": ("appliance", "continuous", 0.45),
    "dishwasher": ("appliance", "continuous", 0.50),
    "washer": ("appliance", "continuous", 0.50),
    "microwave": ("appliance", "continuous", 0.50),
    "oven": ("appliance", "intermittent", 0.55),
    "hvac": ("appliance", "continuous", 0.50),
    "small_appliance": ("appliance", "intermittent", 0.65),
    "tv": ("appliance", "speech", 0.50),
    "faucet": ("fixture", "intermittent", 0.70),
    "sink": ("fixture", "intermittent", 0.85),
    "toilet": ("fixture", "intermittent", 0.65),
    "door": ("structure", "intermittent", 0.45),
    # Industrial emitters
    "cnc_machine": ("machinery", "continuous", 0.50),
    "conveyor": ("machinery", "continuous", 0.55),
    "forklift": ("vehicle", "intermittent", 0.45),
    "compressor": ("machinery", "continuous", 0.50),
    "hvac_industrial": ("machinery", "continuous", 0.50),
    "server_rack": ("machinery", "continuous", 0.55),
    "machinery": ("machinery", "continuous", 0.50),
    "rollup_door": ("structure", "intermittent", 0.35),
    "pa_speaker": ("appliance", "speech", 0.50),
    "alarm": ("appliance", "intermittent", 0.50),
}


@dataclass(frozen=True)
class EmitterSpec:
    """Clean, downstream-agnostic semantic sound emitter anchored in 3D world space."""

    source_id: str
    label: str
    kind: str  # appliance | fixture | structure | human | outdoor | ego
    behavior: str  # continuous | intermittent | speech | ambient
    room: str
    position: tuple[float, float, float]
    emitting_normal: tuple[float, float, float]
    source_obj_id: int = -1
    portal_state: str = "none"
    level_id: int = 0
    raw_prim: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "label": self.label,
            "kind": self.kind,
            "behavior": self.behavior,
            "room": self.room,
            "portal_state": self.portal_state,
            "level_id": int(self.level_id),
            "position": [round(float(v), 4) for v in self.position],
            "emitting_normal": [round(float(v), 4) for v in self.emitting_normal],
            "source_obj_id": int(self.source_obj_id),
            "raw_prim": self.raw_prim,
        }


def _walkable_xy_points(compiled: CompiledAcousticScene) -> tuple[np.ndarray, float]:
    """Return `(walkable_xy (K, 2), floor_z)` from the primary level (or fallback scene bounds)."""
    lv = compiled.primary_level
    if lv is not None:
        rr, cc = np.where(lv.walkable_mask)
        if rr.size == 0:
            rr, cc = np.where(lv.clearance_m > 0.0)
        if rr.size > 0:
            pts = np.column_stack(
                [
                    lv.grid_origin_xy[0] + (cc + 0.5) * lv.cell_size_m,
                    lv.grid_origin_xy[1] + (rr + 0.5) * lv.cell_size_m,
                ]
            ).astype(np.float64)
            return pts, float(lv.floor_z)
    bmin = np.asarray(compiled.qa.bounds_min, dtype=np.float64)
    bmax = np.asarray(compiled.qa.bounds_max, dtype=np.float64)
    return np.array([[0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1])]]), float(bmin[2])


def _nearest_walkable_dir(
    xy: np.ndarray, walk_xy: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(unit_dir_toward_walkable (2,), nearest_walk_xy (2,))`."""
    diffs = walk_xy - xy[None, :]
    d2 = np.einsum("ij,ij->i", diffs, diffs)
    best = int(np.argmin(d2))
    p_w = walk_xy[best]
    v = p_w - xy
    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        return np.array([1.0, 0.0], dtype=np.float64), p_w
    return v / norm, p_w


def _surface_anchor_for_bbox(
    bmin: np.ndarray,
    bmax: np.ndarray,
    walk_xy: np.ndarray,
    height_frac: float,
    surface_offset_m: float = 0.03,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Anchor emitter slightly outside the room-facing bbox surface toward walkable floor."""
    ctr_xy = 0.5 * (bmin[:2] + bmax[:2])
    half_xy = np.maximum(0.5 * (bmax[:2] - bmin[:2]), 0.01)
    u_xy, _ = _nearest_walkable_dir(ctr_xy, walk_xy)

    # Ray-AABB exit distance from box center along u_xy
    tx = half_xy[0] / abs(u_xy[0]) if abs(u_xy[0]) > 1e-8 else 1e9
    ty = half_xy[1] / abs(u_xy[1]) if abs(u_xy[1]) > 1e-8 else 1e9
    t_exit = min(tx, ty)
    anchor_xy = ctr_xy + (t_exit + float(surface_offset_m)) * u_xy
    z = float(bmin[2] + np.clip(height_frac, 0.05, 0.95) * max(bmax[2] - bmin[2], 0.05))
    return (float(anchor_xy[0]), float(anchor_xy[1]), z), (float(u_xy[0]), float(u_xy[1]), 0.0)


def _cluster_same_label_objects(
    objs: list[CompiledObject], merge_dist_m: float = 0.85
) -> list[tuple[CompiledObject, np.ndarray, np.ndarray]]:
    """Merge multi-part objects of the same label (e.g., fridge surround + fresh/freezer doors)."""
    by_label: dict[str, list[CompiledObject]] = {}
    for o in objs:
        by_label.setdefault(o.label, []).append(o)

    clusters: list[tuple[CompiledObject, np.ndarray, np.ndarray]] = []
    for _, grp in sorted(by_label.items()):
        used = [False] * len(grp)
        for i, oi in enumerate(grp):
            if used[i]:
                continue
            used[i] = True
            members = [oi]
            bmin = np.asarray(oi.bbox_min, dtype=np.float64)
            bmax = np.asarray(oi.bbox_max, dtype=np.float64)
            changed = True
            while changed:
                changed = False
                ctr = 0.5 * (bmin + bmax)
                for j, oj in enumerate(grp):
                    if used[j]:
                        continue
                    jmin = np.asarray(oj.bbox_min, dtype=np.float64)
                    jmax = np.asarray(oj.bbox_max, dtype=np.float64)
                    jctr = 0.5 * (jmin + jmax)
                    gap = np.maximum(0.0, np.maximum(bmin - jmax, jmin - bmax))
                    if float(np.linalg.norm(jctr - ctr)) <= merge_dist_m or float(np.linalg.norm(gap)) <= 0.15:
                        used[j] = True
                        members.append(oj)
                        bmin = np.minimum(bmin, jmin)
                        bmax = np.maximum(bmax, jmax)
                        changed = True
            # Primary member = largest bounding volume (deterministic tie-break on obj_id)
            primary = max(
                members,
                key=lambda m: (float(np.prod(np.maximum(m.size, 1e-3))), -m.obj_id),
            )
            clusters.append((primary, bmin, bmax))
    return clusters


def _farthest_subset(pts: np.ndarray, k: int, rng: np.random.Generator, seed_pts: np.ndarray | None = None) -> np.ndarray:
    """Pick up to `k` spatially spread points from `pts` using farthest-point sampling."""
    if pts.shape[0] == 0 or k <= 0:
        return np.zeros((0, 2), dtype=np.float64)
    chosen: list[np.ndarray] = []
    if seed_pts is not None and seed_pts.shape[0] > 0:
        d2 = np.min(np.sum((pts[:, None, :] - seed_pts[None, :, :]) ** 2, axis=-1), axis=1)
    else:
        first = int(rng.integers(0, pts.shape[0]))
        chosen.append(pts[first])
        d2 = np.sum((pts - pts[first]) ** 2, axis=1)
    while len(chosen) < k:
        nxt = int(np.argmax(d2))
        if float(d2[nxt]) < 1e-4 and chosen:
            break
        chosen.append(pts[nxt])
        d2 = np.minimum(d2, np.sum((pts - pts[nxt]) ** 2, axis=1))
    return np.asarray(chosen, dtype=np.float64)


def extract_scene_emitters(
    compiled: CompiledAcousticScene,
    *,
    rng: np.random.Generator | None = None,
    n_speech: int = 2,
    n_footsteps: int = 1,
    include_outdoor_portals: bool = True,
    max_object_emitters: int = 12,
    max_doors: int = 2,
) -> list[EmitterSpec]:
    """Extract object-anchored, human/footstep virtual, and exterior window portal emitters."""
    rng = rng if rng is not None else np.random.default_rng(42)
    walk_xy, floor_z = _walkable_xy_points(compiled)
    lv = compiled.primary_level

    def _room_for(xy: tuple[float, float], fallback: str = "unknown") -> str:
        if fallback and fallback != "unknown":
            return fallback
        return lv.room_at_xy(xy[0], xy[1]) if lv is not None else "unknown"

    emitters: list[EmitterSpec] = []
    label_counts: dict[str, int] = {}

    def _next_id(lbl: str) -> str:
        idx = label_counts.get(lbl, 0)
        label_counts[lbl] = idx + 1
        return f"{lbl}_{idx}"

    # 1. Object-anchored emitters (clustered per label)
    cand_objs = [o for o in compiled.objects if o.label in _OBJECT_EMITTER_TABLE]
    clusters = _cluster_same_label_objects(cand_objs)

    # Prefer faucet over overlapping sink within 0.6 m
    faucet_ctrs = [0.5 * (bmin + bmax) for o, bmin, bmax in clusters if o.label == "faucet"]
    filtered_clusters = []
    door_count = 0
    # Prioritize appliances, machinery & fixtures before doors
    clusters.sort(
        key=lambda c: (1 if c[0].label in ("door", "rollup_door") else 0, c[0].label, c[0].obj_id)
    )
    for primary, bmin, bmax in clusters:
        if primary.label == "sink" and faucet_ctrs:
            ctr = 0.5 * (bmin + bmax)
            if any(float(np.linalg.norm(ctr - fc)) < 0.65 for fc in faucet_ctrs):
                continue
        if primary.label in ("door", "rollup_door"):
            if door_count >= max_doors:
                continue
            door_count += 1
        filtered_clusters.append((primary, bmin, bmax))
        if len(filtered_clusters) >= max_object_emitters:
            break

    for primary, bmin, bmax in filtered_clusters:
        kind, behavior, h_frac = _OBJECT_EMITTER_TABLE[primary.label]
        pos, norm = _surface_anchor_for_bbox(bmin, bmax, walk_xy, h_frac, surface_offset_m=0.03)
        emitters.append(
            EmitterSpec(
                source_id=_next_id(primary.label),
                label=primary.label,
                kind=kind,
                behavior=behavior,
                room=_room_for((pos[0], pos[1]), primary.room),
                position=pos,
                emitting_normal=norm,
                source_obj_id=primary.obj_id,
                portal_state=primary.portal_state,
                level_id=primary.level_id,
                raw_prim=primary.prim_path,
            )
        )

    # 2. Contextual virtual human speech emitters (seated near seating furniture + standing in walkable space)
    speech_xy_used: list[np.ndarray] = []
    seating = [o for o in compiled.objects if o.label in ("sofa", "chair", "table", "desk")]
    if seating and n_speech > 0:
        # Subsample seating deterministically with spread
        seat_ctrs = np.array([o.center[:2] for o in seating], dtype=np.float64)
        picked_seat = _farthest_subset(seat_ctrs, min(len(seating), max(1, n_speech // 2)), rng)
        for s_xy in picked_seat:
            u_xy, p_w = _nearest_walkable_dir(s_xy, walk_xy)
            # Anchor at mouth height slightly toward walkable room air
            ax = float(0.65 * p_w[0] + 0.35 * s_xy[0])
            ay = float(0.65 * p_w[1] + 0.35 * s_xy[1])
            speech_xy_used.append(np.array([ax, ay]))
            emitters.append(
                EmitterSpec(
                    source_id=_next_id("speech"),
                    label="speech",
                    kind="human",
                    behavior="speech",
                    room=_room_for((ax, ay)),
                    position=(ax, ay, floor_z + 1.15),
                    emitting_normal=(float(u_xy[0]), float(u_xy[1]), 0.0),
                    source_obj_id=-1,
                    level_id=0,
                )
            )

    rem_speech = max(0, int(n_speech) - len(speech_xy_used))
    if rem_speech > 0 and walk_xy.shape[0] > 0:
        seed_arr = np.asarray(speech_xy_used) if speech_xy_used else None
        extra_xy = _farthest_subset(walk_xy, rem_speech, rng, seed_pts=seed_arr)
        for p_xy in extra_xy:
            yaw = float(rng.uniform(-np.pi, np.pi))
            emitters.append(
                EmitterSpec(
                    source_id=_next_id("speech"),
                    label="speech",
                    kind="human",
                    behavior="speech",
                    room=_room_for((float(p_xy[0]), float(p_xy[1]))),
                    position=(float(p_xy[0]), float(p_xy[1]), floor_z + 1.55),
                    emitting_normal=(float(np.cos(yaw)), float(np.sin(yaw)), 0.0),
                    source_obj_id=-1,
                    level_id=0,
                )
            )

    # 3. Contextual virtual footsteps emitters on walkable floor
    if n_footsteps > 0 and walk_xy.shape[0] > 0:
        foot_xy = _farthest_subset(walk_xy, int(n_footsteps), rng)
        for p_xy in foot_xy:
            emitters.append(
                EmitterSpec(
                    source_id=_next_id("footsteps"),
                    label="footsteps",
                    kind="human",
                    behavior="intermittent",
                    room=_room_for((float(p_xy[0]), float(p_xy[1]))),
                    position=(float(p_xy[0]), float(p_xy[1]), floor_z + 0.06),
                    emitting_normal=(0.0, 0.0, 1.0),
                    source_obj_id=-1,
                    level_id=0,
                )
            )

    # 4. Exterior / window & roll-up dock portal ambient emitters (0.60 m outside each portal)
    if include_outdoor_portals:
        portals = [
            o for o in compiled.objects if o.role == "portal_window" or o.label == "rollup_door"
        ]
        win_clusters = _cluster_same_label_objects(portals, merge_dist_m=1.2)
        for primary, bmin, bmax in win_clusters[:3]:
            ctr_xy = 0.5 * (bmin[:2] + bmax[:2])
            u_in, _ = _nearest_walkable_dir(ctr_xy, walk_xy)
            u_out = -u_in
            half_xy = np.maximum(0.5 * (bmax[:2] - bmin[:2]), 0.02)
            tx = half_xy[0] / abs(u_out[0]) if abs(u_out[0]) > 1e-8 else 1e9
            ty = half_xy[1] / abs(u_out[1]) if abs(u_out[1]) > 1e-8 else 1e9
            ext_xy = ctr_xy + (min(tx, ty) + 0.60) * u_out
            z_mid = 0.5 * float(bmin[2] + bmax[2])
            emitters.append(
                EmitterSpec(
                    source_id=_next_id("outdoor_ambient"),
                    label="outdoor_ambient",
                    kind="outdoor",
                    behavior="ambient",
                    room="exterior",
                    position=(float(ext_xy[0]), float(ext_xy[1]), z_mid),
                    emitting_normal=(float(u_in[0]), float(u_in[1]), 0.0),
                    source_obj_id=-1,
                    portal_state=primary.portal_state,
                    level_id=primary.level_id,
                    raw_prim=primary.prim_path,
                )
            )

    return emitters
