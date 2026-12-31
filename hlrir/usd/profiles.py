"""Dataset profiles (`infinigen`, `internscenes`, `generic`) & geometry-guarded semantic classifier.

Combines USD `SemanticsAPI`, ancestor room scopes, prim naming conventions, and physical
bounding-box sanity checks so cabinet doors are never mistaken for room doors, drinking
glasses are never mistaken for windows, and fridge-top clutter is never tagged as a fridge.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_PREFIX_STRIP_RE = re.compile(r"^(r\d+i\d+_|tex_|sm_|mi_|obj_|mesh_)", re.IGNORECASE)
_SUFFIX_STRIP_RE = re.compile(r"(factory|_\d+|_part_\d+|_body|_mesh)$", re.IGNORECASE)
_INTERNSCENES_RE = re.compile(r"(kujiale_|grscenes|internscenes|/r\d+i\d+_)", re.IGNORECASE)

_ROOM_TOKENS: tuple[tuple[str, str], ...] = (
    ("living_room", "living_room"),
    ("livingroom", "living_room"),
    ("dining_room", "dining_room"),
    ("diningroom", "dining_room"),
    ("study_room", "study_room"),
    ("studyroom", "study_room"),
    ("kitchen", "kitchen"),
    ("bedroom", "bedroom"),
    ("bathroom", "bathroom"),
    ("restroom", "bathroom"),
    ("hallway", "hallway"),
    ("corridor", "hallway"),
    ("balcony", "balcony"),
    ("storage", "storage"),
    ("closet", "storage"),
    ("laundry", "laundry"),
    ("office", "office"),
    ("garage", "garage"),
    ("entry", "hallway"),
    ("foyer", "hallway"),
)

# Small decorative/clutter tokens that must NEVER trigger appliance/door/window matches
_CLUTTER_EXCLUSIONS: tuple[str, ...] = (
    "top_item",
    "door_handle",
    "handle",
    "knob",
    "hinge",
    "doorsill",
    "spoon",
    "fork",
    "knife",
    "cup",
    "mug",
    "tumbler",
    "bottle",
    "book",
    "paper",
    "cord",
    "wire",
    "cable",
    "toy",
    "scrap",
    "slipper",
    "sandal",
    "shoe",
    "cosmetic",
    "bathroom_product",
    "vase",
    "plate",
    "bowl",
    "tray",
    "outlet",
    "switch",
    "spot",
    "rod",
    "lid",
    "bag",
    "plush",
    "ball",
    "tissue",
    "ornament",
    "painting",
    "wall_decoration",
    "wine_set",
    "office_supply",
    "cubby_item",
    "jacket",
    "blanket",
    "coat",
    "strap",
)

# (keywords, canonical_label, role, min_max_extent_m)
_SEMANTIC_RULES: tuple[tuple[tuple[str, ...], str, str, float], ...] = (
    (("refrigerator", "fridge", "fresh_door", "freezer_door"), "fridge", "appliance", 0.35),
    (("dishwasher",), "dishwasher", "appliance", 0.35),
    (("washing_machine", "washer", "dryer"), "washer", "appliance", 0.35),
    (("microwave",), "microwave", "appliance", 0.22),
    (("range_hood", "hood", "hvac", "air_conditioner", "vent"), "hvac", "appliance", 0.20),
    (("oven", "stove", "cooker", "cooktop"), "oven", "appliance", 0.25),
    (("toaster", "kettle", "coffee", "electric_appliance"), "small_appliance", "appliance", 0.12),
    (("television", "tv", "monitor", "screen"), "tv", "appliance", 0.28),
    (("faucet", "tap"), "faucet", "fixture", 0.05),
    (("sink", "basin"), "sink", "fixture", 0.22),
    (("toilet", "closestool"), "toilet", "fixture", 0.25),
    (("bathtub", "shower"), "bathtub", "fixture", 0.50),
    (("sofa", "couch", "loveseat"), "sofa", "furniture", 0.70),
    (("bedding", "mattress", "bed"), "bed", "furniture", 0.80),
    (("curtain", "drape", "blind"), "curtain", "furniture", 0.40),
    (("carpet", "rug"), "rug", "furniture", 0.40),
    (("dining_table", "coffee_table", "side_table", "table"), "table", "furniture", 0.30),
    (("desk",), "desk", "furniture", 0.50),
    (("chair", "armchair", "stool", "bench"), "chair", "furniture", 0.25),
    (("countertop", "counter", "island"), "counter", "furniture", 0.40),
    (("bookshelf", "bookcase", "shelf", "rack"), "shelf", "furniture", 0.30),
    (("wardrobe", "dresser", "closet", "cabinet", "drawer", "tall_panel", "storage"), "cabinet", "furniture", 0.25),
    (("mirror",), "mirror", "furniture", 0.25),
    (("plant", "succulent", "pothos", "tree", "foliage"), "plant", "furniture", 0.15),
    (("pillow", "cushion"), "pillow", "furniture", 0.18),
    (("chandelier", "ceiling_light", "lamp"), "lamp", "furniture", 0.15),
)


def detect_profile(prim_paths: Sequence[str], stage_doc: str = "") -> str:
    """Auto-detect USD dataset profile (`infinigen`, `internscenes`, or `generic`)."""
    sample = " ".join(prim_paths[:400])
    if "Factory" in sample or "infinigen" in stage_doc.lower():
        return "infinigen"
    if _INTERNSCENES_RE.search(sample) or "internscenes" in stage_doc.lower():
        return "internscenes"
    return "generic"


def extract_room_name(prim_path: str) -> str:
    """Extract normalized room name from USD ancestor scope path (or `'unknown'`)."""
    low = prim_path.lower()
    for token, canonical in _ROOM_TOKENS:
        if token in low:
            return canonical
    return "unknown"


def _normalize_name(raw: str) -> str:
    s = raw.strip()
    for _ in range(3):
        s2 = _PREFIX_STRIP_RE.sub("", s)
        s2 = _SUFFIX_STRIP_RE.sub("", s2)
        if s2 == s:
            break
        s = s2
    return s.lower()


def classify_object(
    *,
    prim_path: str,
    name: str,
    semantic_data: str | None,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    scene_z_min: float,
    scene_z_max: float,
) -> tuple[str, str]:
    """Return `(clean_label, role)` using semantics, prim naming & physical bbox guards."""
    size = np.maximum(np.asarray(bbox_max, dtype=float) - np.asarray(bbox_min, dtype=float), 0.0)
    dx, dy, dz = float(size[0]), float(size[1]), float(size[2])
    max_ext = max(dx, dy, dz)
    horiz_max = max(dx, dy)
    horiz_min = min(dx, dy)

    # Search semantic_data, cleaned leaf name, and immediate parent name
    parts = [p for p in prim_path.split("/") if p]
    parent = parts[-2] if len(parts) >= 2 else ""
    text_tokens = [t for t in (semantic_data or "", name, parent) if t]
    joined = " ".join(_normalize_name(t) for t in text_tokens)
    raw_joined = " ".join(text_tokens).lower()

    # 1. Explicit structural shell checks first
    if any(k in joined for k in ("floor", "ground")) and dz < 0.60:
        return "floor", "shell"
    if any(k in joined for k in ("ceiling", "roof")) and dz < 0.80:
        return "ceiling", "shell"
    if any(k in joined for k in ("wall", "pillar", "column", "partition")) and not any(
        ex in raw_joined for ex in ("wall_decoration", "painting", "outlet", "mirror")
    ):
        return "wall", "shell"

    # 2. Clutter exclusions before door/window/appliance matching (stops fridge_top_item, glass_spoon, door_handle)
    if any(ex in raw_joined for ex in _CLUTTER_EXCLUSIONS):
        return "clutter", "clutter"

    # 3. Appliance/fixture overrides that contain 'door' (fridge door, oven door)
    for kws, label, role, min_sz in _SEMANTIC_RULES[:8]:
        if any(k in raw_joined for k in kws) and max_ext >= min_sz:
            return label, role

    # 4. Geometry-guarded Room Door vs. Cabinet Door
    if any(k in raw_joined for k in ("door", "leaf")):
        # Room door leaf: tall vertical panel (~1.5..2.8 m) with narrow thickness
        if dz >= 1.50 and horiz_max >= 0.45 and horiz_min <= 0.55:
            return "door", "portal_door"
        if max_ext >= 0.20:
            return "cabinet", "furniture"
        return "clutter", "clutter"

    # 5. Geometry-guarded Window vs. Drinking Glass (avoid matching 'panel' on 'pane')
    if any(k in raw_joined for k in ("window", "glazing", "glass", "glass_pane", "window_pane")):
        if dz >= 0.35 and horiz_max >= 0.35 and horiz_min <= 0.55:
            return "window", "portal_window"
        return "clutter", "clutter"

    # 6. Remaining furniture & fixture rules with size guards
    for kws, label, role, min_sz in _SEMANTIC_RULES[8:]:
        if any(k in raw_joined for k in kws) and max_ext >= min_sz:
            return label, role

    # 7. Pure geometric structural fallback for untagged USD meshes
    z_span = max(scene_z_max - scene_z_min, 0.5)
    z_mid = 0.5 * (float(bbox_min[2]) + float(bbox_max[2]))
    if dz < 0.25 and (dx * dy) >= 2.0:
        if abs(z_mid - scene_z_min) <= 0.15 * z_span:
            return "floor", "shell"
        if abs(z_mid - scene_z_max) <= 0.15 * z_span:
            return "ceiling", "shell"
    if dz >= 1.80 and horiz_max >= 1.0 and horiz_min <= 0.40:
        return "wall", "shell"

    return "clutter", "clutter"


def load_sidecar_metadata(usd_path: str | Path) -> dict[str, Any]:
    """Load optional sibling sidecars (`rooms.json`, `moving_parts.json`) when present."""
    p = Path(usd_path).resolve()
    out: dict[str, Any] = {}
    search_dirs = [p.parent, p.parent.parent, p.parent.parent.parent]
    for d in search_dirs:
        if "rooms" not in out and (d / "rooms.json").is_file():
            try:
                out["rooms"] = json.loads((d / "rooms.json").read_text(encoding="utf-8"))
            except Exception:
                pass
        if "moving_parts" not in out and (d / "moving_parts.json").is_file():
            try:
                out["moving_parts"] = json.loads((d / "moving_parts.json").read_text(encoding="utf-8"))
            except Exception:
                pass
    return out
