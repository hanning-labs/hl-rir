"""OpenUSD indoor scene compiler (`hlrir.usd`, optional extra `hl-rir[usd]`).

Compiles Infinigen Indoors, InternScenes, and generic OpenUSD (`.usd`/`.usdc`/`.usda`)
apartments into cached, solver-ready `CompiledAcousticScene` objects for `hlrir.sim`.
"""

from __future__ import annotations

from hlrir.usd.compiler import USDCompileConfig, compile_usd_scene
from hlrir.usd.materials import (
    PORTAL_TRANSMISSION_PRESETS,
    AcousticMaterialBuilder,
    resolve_material_preset,
)
from hlrir.usd.portals import (
    DoorConfig,
    PortalConfig,
    articulate_door_vertices,
    split_semi_open_portal,
)
from hlrir.usd.profiles import classify_object, detect_profile, extract_room_name
from hlrir.usd.schema import (
    COMPILED_SCENE_SCHEMA_VERSION,
    AcousticQAReport,
    CompiledAcousticScene,
    CompiledObject,
    FloorLevel,
)
from hlrir.usd.spatial import WalkableConfig, extract_walkable_levels_and_qa

__all__ = [
    "COMPILED_SCENE_SCHEMA_VERSION",
    "PORTAL_TRANSMISSION_PRESETS",
    "AcousticMaterialBuilder",
    "AcousticQAReport",
    "CompiledAcousticScene",
    "CompiledObject",
    "DoorConfig",
    "FloorLevel",
    "PortalConfig",
    "USDCompileConfig",
    "WalkableConfig",
    "articulate_door_vertices",
    "classify_object",
    "compile_usd_scene",
    "detect_profile",
    "extract_room_name",
    "extract_walkable_levels_and_qa",
    "resolve_material_preset",
    "split_semi_open_portal",
]
