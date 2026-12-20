#!/usr/bin/env python
"""Thin CLI wrapper for mono multi-environment RIR bank generation (`hl-rir gen-mono`)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from hlrir.banks import (  # noqa: E402, F401
    ALL_ENVS,
    BUILDERS,
    CENTER_FREQS,
    DB_ABSORPTION,
    DB_SCATTER_KEYS,
    DB_SCATTERING,
    DEFAULT_ROLE_POOLS,
    ENV_CATEGORIES,
    ENV_DEFAULT_COUNTS,
    ENV_INFOS,
    ENV_OFFSETS,
    SURFACE_PRESETS,
    SYNTH_DESIGN_VERSION as DESIGN_VERSION,
    generate_synth_task as generate_task,
    main_synth as main,
    make_material,
    pick,
    process_rir,
    write_float_wav,
    write_summary,
)

if __name__ == "__main__":
    main()
