"""Optional MuJoCo Menagerie real-CAD robot catalog & cached downloader.

Maps upstream `google-deepmind/mujoco_menagerie` robot folders to canonical
`hlrir` acoustic form-factor archetypes (so real CAD STLs automatically inherit
accurate quadruped/UAV/humanoid/manipulator mic arrays, housing filters, ego
sources, and 3D altitude rules) without bloating the git repository.
"""

from __future__ import annotations

import os
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MENAGERIE_REPO: str = "google-deepmind/mujoco_menagerie"
DEFAULT_MENAGERIE_REF: str = "main"


@dataclass(frozen=True)
class MenagerieSpec:
    """Metadata mapping a MuJoCo Menagerie model to an `hlrir` acoustic archetype."""

    name: str
    repo_dir: str
    xml_file: str
    profile_archetype: str
    keyframe: str = "home"
    description: str = ""


MENAGERIE_CATALOG: dict[str, MenagerieSpec] = {
    "unitree_go2": MenagerieSpec(
        name="unitree_go2",
        repo_dir="unitree_go2",
        xml_file="go2.xml",
        profile_archetype="quadruped_dog",
        keyframe="home",
        description="Unitree Go2 quadruped CAD STLs (maps to quadruped_dog acoustic profile).",
    ),
    "boston_dynamics_spot": MenagerieSpec(
        name="boston_dynamics_spot",
        repo_dir="boston_dynamics_spot",
        xml_file="spot.xml",
        profile_archetype="quadruped_dog",
        keyframe="home",
        description="Boston Dynamics Spot quadruped CAD STLs (maps to quadruped_dog acoustic profile).",
    ),
    "unitree_h1": MenagerieSpec(
        name="unitree_h1",
        repo_dir="unitree_h1",
        xml_file="h1.xml",
        profile_archetype="tall_humanoid",
        keyframe="stand",
        description="Unitree H1 full-size humanoid CAD STLs (maps to tall_humanoid acoustic profile).",
    ),
    "skydio_x2": MenagerieSpec(
        name="skydio_x2",
        repo_dir="skydio_x2",
        xml_file="x2.xml",
        profile_archetype="quadrotor_uav",
        keyframe="hover",
        description="Skydio X2 quadrotor drone CAD STLs (maps to quadrotor_uav acoustic profile).",
    ),
    "franka_emika_panda": MenagerieSpec(
        name="franka_emika_panda",
        repo_dir="franka_emika_panda",
        xml_file="panda.xml",
        profile_archetype="tabletop_manipulator",
        keyframe="home",
        description="Franka Emika Panda desktop arm CAD STLs (maps to tabletop_manipulator profile).",
    ),
    "google_robot": MenagerieSpec(
        name="google_robot",
        repo_dir="google_robot",
        xml_file="robot.xml",
        profile_archetype="warehouse_amr",
        keyframe="home",
        description="Google Robot mobile manipulator CAD STLs (maps to warehouse_amr acoustic profile).",
    ),
}


def default_menagerie_cache_dir() -> Path:
    """Return local cache directory for downloaded MuJoCo Menagerie robot folders."""
    env = os.environ.get("HLRIR_MENAGERIE_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return Path.home() / ".cache" / "hlrir" / "menagerie"


def list_menagerie_robots() -> list[str]:
    """Return sorted names of supported `menagerie:<name>` catalog entries."""
    return sorted(MENAGERIE_CATALOG.keys())


def infer_menagerie_archetype(source: str | Path) -> str | None:
    """Infer canonical `ROBOT_PROFILES` archetype from a `menagerie:<name>` spec or local path."""
    s = str(source).strip().lower()
    if s.startswith("menagerie:"):
        key = s.split(":", 1)[1].strip()
        spec = MENAGERIE_CATALOG.get(key)
        return spec.profile_archetype if spec is not None else None
    for key, spec in MENAGERIE_CATALOG.items():
        if key in s or spec.repo_dir.lower() in s:
            return spec.profile_archetype
    return None


def _download_file(url: str, dst: Path, *, timeout_s: float = 30.0) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "hl-rir"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        dst.write_bytes(resp.read())


def fetch_menagerie_robot(
    name: str,
    *,
    cache_dir: str | Path | None = None,
    repo: str = DEFAULT_MENAGERIE_REPO,
    ref: str = DEFAULT_MENAGERIE_REF,
    force: bool = False,
) -> Path:
    """Download a single MuJoCo Menagerie robot MJCF + its referenced meshes into local cache.

    Parses `<asset><mesh file="..."/></asset>` directly from the MJCF XML and fetches
    raw files from GitHub (avoiding GitHub REST API rate limits).
    """
    key = name.split(":", 1)[1].strip() if name.startswith("menagerie:") else name.strip()
    if key not in MENAGERIE_CATALOG:
        raise ValueError(
            f"Unknown MuJoCo Menagerie model {name!r}. Available: {list_menagerie_robots()}"
        )
    spec = MENAGERIE_CATALOG[key]
    root = Path(cache_dir).expanduser().resolve() if cache_dir else default_menagerie_cache_dir()
    model_dir = root / spec.repo_dir
    xml_local = model_dir / spec.xml_file
    base_url = f"https://raw.githubusercontent.com/{repo}/{ref}/{spec.repo_dir}"

    if force or not xml_local.is_file():
        _download_file(f"{base_url}/{spec.xml_file}", xml_local)

    # Parse XML to fetch any referenced mesh files (and license) without GitHub API calls
    tree = ET.parse(xml_local)
    xml_root = tree.getroot()
    compiler = xml_root.find("compiler")
    meshdir_rel = compiler.attrib.get("meshdir", ".").strip("/") if compiler is not None else "."

    rel_files: set[str] = set()
    for m in xml_root.findall(".//asset/mesh"):
        f_rel = m.attrib.get("file")
        if not f_rel:
            continue
        joined = f"{meshdir_rel}/{f_rel}" if meshdir_rel and meshdir_rel != "." else f_rel
        rel_files.add(joined.lstrip("./"))

    for rel in sorted(rel_files):
        dst = model_dir / rel
        if force or not dst.is_file():
            _download_file(f"{base_url}/{rel}", dst)

    return xml_local
