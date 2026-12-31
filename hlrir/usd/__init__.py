"""OpenUSD indoor scene compiler & robot RIR bank pipeline (`hlrir.usd`, extra `hl-rir[usd]`).

Compiles Infinigen Indoors, InternScenes, and generic OpenUSD (`.usd`/`.usdc`/`.usda`)
apartments into cached `CompiledAcousticScene` assets, extracts semantic emitters,
samples multi-room robot poses, and generates scene-amortized RIR banks + clean manifests.
"""

from __future__ import annotations

from hlrir.usd.bank import (
    USD_BANK_DESIGN_VERSION,
    USD_BANK_GENERATOR_TAG,
    USDBankConfig,
    generate_usd_robot_bank,
)
from hlrir.usd.compiler import USDCompileConfig, compile_usd_scene
from hlrir.usd.emitters import EmitterSpec, extract_scene_emitters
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
from hlrir.usd.poses import (
    RobotPoseSample,
    classify_source_visibilities,
    sample_robot_poses,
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
    "USD_BANK_DESIGN_VERSION",
    "USD_BANK_GENERATOR_TAG",
    "AcousticMaterialBuilder",
    "AcousticQAReport",
    "CompiledAcousticScene",
    "CompiledObject",
    "DoorConfig",
    "EmitterSpec",
    "FloorLevel",
    "PortalConfig",
    "RobotPoseSample",
    "USDBankConfig",
    "USDCompileConfig",
    "WalkableConfig",
    "articulate_door_vertices",
    "classify_object",
    "classify_source_visibilities",
    "compile_usd_scene",
    "detect_profile",
    "extract_room_name",
    "extract_scene_emitters",
    "extract_walkable_levels_and_qa",
    "generate_usd_robot_bank",
    "resolve_material_preset",
    "sample_robot_poses",
    "split_semi_open_portal",
]
