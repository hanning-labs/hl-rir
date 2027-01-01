"""MuJoCo Menagerie real-CAD robot catalog & cached downloader.

Provides curated metadata and a zero-dependency raw-GitHub downloader for real
`google-deepmind/mujoco_menagerie` MJCF + STL/OBJ robot models so `hl-rir` traces
authentic CAD meshes without bundling hundreds of megabytes of STLs in git.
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
    """Metadata for a `google-deepmind/mujoco_menagerie` robot model."""

    name: str
    repo_dir: str
    xml_file: str
    category: str  # humanoid | quadruped | amr | uav | manipulator
    keyframe: str = "home"
    bundled: bool = False
    description: str = ""


MENAGERIE_CATALOG: dict[str, MenagerieSpec] = {
    "unitree_g1": MenagerieSpec(
        name="unitree_g1",
        repo_dir="unitree_g1",
        xml_file="g1.xml",
        category="humanoid",
        keyframe="stand",
        bundled=True,
        description="Unitree G1 29-DOF compact humanoid (bundled locally, 393k CAD tris).",
    ),
    "unitree_h1": MenagerieSpec(
        name="unitree_h1",
        repo_dir="unitree_h1",
        xml_file="h1.xml",
        category="humanoid",
        keyframe="stand",
        description="Unitree H1 full-size 1.80 m humanoid.",
    ),
    "unitree_go2": MenagerieSpec(
        name="unitree_go2",
        repo_dir="unitree_go2",
        xml_file="go2.xml",
        category="quadruped",
        keyframe="home",
        description="Unitree Go2 agile quadruped robot.",
    ),
    "boston_dynamics_spot": MenagerieSpec(
        name="boston_dynamics_spot",
        repo_dir="boston_dynamics_spot",
        xml_file="spot.xml",
        category="quadruped",
        keyframe="home",
        description="Boston Dynamics Spot industrial inspection quadruped.",
    ),
    "anybotics_anymal_c": MenagerieSpec(
        name="anybotics_anymal_c",
        repo_dir="anybotics_anymal_c",
        xml_file="anymal_c.xml",
        category="quadruped",
        keyframe="standing",
        description="ANYbotics ANYmal C rugged industrial quadruped.",
    ),
    "hello_robot_stretch_3": MenagerieSpec(
        name="hello_robot_stretch_3",
        repo_dir="hello_robot_stretch_3",
        xml_file="stretch.xml",
        category="amr",
        keyframe="home",
        description="Hello Robot Stretch 3 wheeled domestic/indoor mobile manipulator.",
    ),
    "google_robot": MenagerieSpec(
        name="google_robot",
        repo_dir="google_robot",
        xml_file="robot.xml",
        category="amr",
        keyframe="home",
        description="Google Robot wheeled mobile manipulator with sensor mast.",
    ),
    "skydio_x2": MenagerieSpec(
        name="skydio_x2",
        repo_dir="skydio_x2",
        xml_file="x2.xml",
        category="uav",
        keyframe="hover",
        description="Skydio X2 autonomous inspection quadrotor UAV.",
    ),
    "bitcraze_crazyflie_2": MenagerieSpec(
        name="bitcraze_crazyflie_2",
        repo_dir="bitcraze_crazyflie_2",
        xml_file="cf2.xml",
        category="uav",
        keyframe="hover",
        description="Bitcraze Crazyflie 2 indoor nano-quadrotor UAV.",
    ),
    "franka_emika_panda": MenagerieSpec(
        name="franka_emika_panda",
        repo_dir="franka_emika_panda",
        xml_file="panda.xml",
        category="manipulator",
        keyframe="home",
        description="Franka Emika Panda 7-DOF tabletop robotic manipulator.",
    ),
}


def default_menagerie_cache_dir() -> Path:
    """Return local cache directory for downloaded MuJoCo Menagerie robot folders."""
    env = os.environ.get("HLRIR_MENAGERIE_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return Path.home() / ".cache" / "hlrir" / "menagerie"


def list_menagerie_robots() -> list[str]:
    """Return sorted names of all supported MuJoCo Menagerie models."""
    return sorted(MENAGERIE_CATALOG.keys())


def is_menagerie_cached(name: str, *, cache_dir: str | Path | None = None) -> bool:
    """Return True if `name` is bundled locally or already cached on disk."""
    key = name.split(":", 1)[1].strip() if name.startswith("menagerie:") else name.strip()
    spec = MENAGERIE_CATALOG.get(key)
    if spec is None:
        return False
    if spec.bundled:
        return True
    root = Path(cache_dir).expanduser().resolve() if cache_dir else default_menagerie_cache_dir()
    return (root / spec.repo_dir / spec.xml_file).is_file()


def infer_menagerie_archetype(source: str | Path) -> str | None:
    """Infer canonical Menagerie model key from a `menagerie:<name>`, bare name, or local path."""
    s = str(source).strip().lower()
    if s.startswith("menagerie:"):
        key = s.split(":", 1)[1].strip()
        return key if key in MENAGERIE_CATALOG else None
    if s in MENAGERIE_CATALOG:
        return s
    for key, spec in MENAGERIE_CATALOG.items():
        if key in s or spec.repo_dir.lower() in s:
            return key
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
    """Download a MuJoCo Menagerie robot MJCF + all referenced meshes into local cache.

    Parses `<include>` and `<asset><mesh file="..."/>` directly from the MJCF XML and
    fetches raw files from GitHub (avoiding GitHub REST API rate limits).
    """
    key = name.split(":", 1)[1].strip() if name.startswith("menagerie:") else name.strip()
    if key not in MENAGERIE_CATALOG:
        raise ValueError(
            f"Unknown MuJoCo Menagerie model {name!r}. Available: {list_menagerie_robots()}"
        )
    spec = MENAGERIE_CATALOG[key]
    if spec.bundled and not force:
        from hlrir.envs.stl_robot import ASSETS_ROBOTS_DIR, BUILTIN_ROBOT_ASSETS

        bundled_p = ASSETS_ROBOTS_DIR / BUILTIN_ROBOT_ASSETS[key]
        if bundled_p.is_file():
            return bundled_p

    root = Path(cache_dir).expanduser().resolve() if cache_dir else default_menagerie_cache_dir()
    model_dir = root / spec.repo_dir
    xml_local = model_dir / spec.xml_file
    base_url = f"https://raw.githubusercontent.com/{repo}/{ref}/{spec.repo_dir}"

    if force or not xml_local.is_file():
        _download_file(f"{base_url}/{spec.xml_file}", xml_local)

    # Walk primary XML + any included XMLs to download all referenced mesh assets
    to_parse = [xml_local]
    parsed: set[Path] = set()
    rel_files: set[str] = set()

    while to_parse:
        cur_xml = to_parse.pop()
        if cur_xml in parsed:
            continue
        parsed.add(cur_xml)
        tree = ET.parse(cur_xml)
        xml_root = tree.getroot()
        compiler = xml_root.find("compiler")
        meshdir_rel = (
            (compiler.attrib.get("meshdir") or compiler.attrib.get("assetdir") or ".").strip("/")
            if compiler is not None
            else "."
        )

        for inc in xml_root.findall(".//include"):
            inc_rel = inc.attrib.get("file")
            if inc_rel:
                inc_dst = (cur_xml.parent / inc_rel).resolve()
                inc_rel_repo = inc_dst.relative_to(model_dir).as_posix()
                if force or not inc_dst.is_file():
                    _download_file(f"{base_url}/{inc_rel_repo}", inc_dst)
                to_parse.append(inc_dst)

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
