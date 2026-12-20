#!/usr/bin/env python
"""Thin CLI wrapper for robot N-mic array RIR bank generation (`hl-rir gen-robot`)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from hlrir.banks import (  # noqa: E402, F401
    ALL_ENVS,
    CENTER_FREQS,
    ENV_CATEGORIES,
    ENV_INFOS,
    GENERATOR_TAG,
    ROBOT_DESIGN_VERSION as DESIGN_VERSION,
    ROBOT_ENVS,
    _sample_perimeter_points,
    generate_robot_task as generate_task,
    main_robot as main,
    write_robot_readme as write_readme,
)

if __name__ == "__main__":
    main()
