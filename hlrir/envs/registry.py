"""Unified registry and high-level builders for the 10 realistic RIR environments."""

from __future__ import annotations

import numpy as np
import pyroomacoustics as pra
import pyroomacoustics.random as pra_random

from hlrir.envs.builders import ENV_BUILDERS, ENV_INFOS
from hlrir.envs.geometry import sample_free_point
from hlrir.envs.robot import attach_robot_array
from hlrir.envs.schema import (
    EnvInfo,
    EnvironmentScene,
    MicArraySpec,
    SourceSpec,
)

ALL_ENVS: tuple[str, ...] = tuple(ENV_INFOS.keys())

# Deterministic per-env RNG offsets so (base_seed, env, idx) streams never collide.
ENV_OFFSETS: dict[str, int] = {
    "l_shaped_apartment": 10_000_000,
    "domestic_kitchen": 11_000_000,
    "hospital_corridor": 12_000_000,
    "warehouse_aisles": 13_000_000,
    "open_plan_office": 14_000_000,
    "retail_supermarket": 15_000_000,
    "parking_deck_pillars": 16_000_000,
    "transit_concourse": 17_000_000,
    "stairwell_atrium": 18_000_000,
    "urban_street_canyon": 19_000_000,
}

ENV_CATEGORIES: tuple[str, ...] = (
    "non_convex",
    "cluttered",
    "acoustic_regime",
    "semi_outdoor",
)


def list_envs(category: str | None = None) -> list[str]:
    """List available realistic environment names, optionally filtered by category.

    Categories: `"non_convex"`, `"cluttered"`, `"acoustic_regime"`, `"semi_outdoor"`.
    """
    if category is None:
        return list(ALL_ENVS)
    return [name for name, info in ENV_INFOS.items() if info.category == category]


def get_env_info(env_name: str) -> EnvInfo:
    if env_name not in ENV_INFOS:
        raise KeyError(
            f"Unknown environment {env_name!r}. Available: {', '.join(ALL_ENVS)}"
        )
    return ENV_INFOS[env_name]


def _seed_pra(seed: int) -> None:
    """Seed pyroomacoustics / libroom RNG deterministically and pin 1 thread."""
    s32 = int(seed) % (2**31 - 1)
    pra_random.seed(numpy=s32, libroom=s32)
    pra.constants.set("num_threads", 1)


def build_scene(
    env_name: str,
    *,
    seed: int = 42,
    fs: int = 32000,
    robot: bool = False,
    n_mics: int | None = None,
    layout: str | None = None,
    compute_rir: bool = True,
    add_default_sources: bool = True,
    rng: np.random.Generator | None = None,
    **builder_kwargs,
) -> EnvironmentScene:
    """Build any registered realistic RIR environment in a single call.

    Args:
        env_name: Registered environment key (see `list_envs()`).
        seed: Deterministic RNG seed for room geometry, materials, and libroom.
        fs: Sample rate in Hz (default 32000).
        robot: If True, attaches a rotated robot chassis + N-mic array + ego source.
        n_mics: Optional mic count when `robot=True` (default Uniform{2..8}).
        layout: Optional robot layout (`top_ring_turret`, `perimeter_faces`, `front_linear_bar`).
        compute_rir: If True (default), runs `scene.compute_rir()` before returning.
        add_default_sources: If True (default), populates mic + event/noise (+ ego) sources.
        rng: Optional pre-existing numpy Generator (otherwise created from `seed`).
    """
    if env_name not in ENV_BUILDERS:
        raise KeyError(
            f"Unknown environment {env_name!r}. Available: {', '.join(ALL_ENVS)}"
        )

    _seed_pra(seed)
    gen = rng if rng is not None else np.random.default_rng(seed=seed)

    scene, hints = ENV_BUILDERS[env_name](gen, fs, seed, **builder_kwargs)

    if robot:
        attach_robot_array(
            scene,
            gen,
            n_mics=n_mics,
            layout=layout,
            add_ego_source=add_default_sources,
            add_event_noise_sources=add_default_sources,
            src_z_range=hints.src_z_range,
            wall_margin=min(hints.wall_margin, 0.50),
            min_src_mic_dist=hints.min_src_mic_dist,
        )
    elif add_default_sources:
        mic_pos = sample_free_point(
            gen,
            scene.spec.footprint_xy,
            scene.spec.height,
            hints.mic_z_range,
            scene.spec.obstacles,
            wall_margin=hints.wall_margin,
            obstacle_margin=0.18,
        )
        event_src = sample_free_point(
            gen,
            scene.spec.footprint_xy,
            scene.spec.height,
            hints.src_z_range,
            scene.spec.obstacles,
            wall_margin=hints.wall_margin,
            obstacle_margin=0.18,
            min_dist_to=[mic_pos],
            min_dist=hints.min_src_mic_dist,
        )
        noise_src = sample_free_point(
            gen,
            scene.spec.footprint_xy,
            scene.spec.height,
            hints.src_z_range,
            scene.spec.obstacles,
            wall_margin=hints.wall_margin,
            obstacle_margin=0.18,
            min_dist_to=[mic_pos, event_src],
            min_dist=hints.min_src_mic_dist,
        )
        scene.room.add_microphone(mic_pos)
        scene.room.add_source(event_src)
        scene.room.add_source(noise_src)

        scene.spec.mic_array = MicArraySpec(
            positions=np.asarray([mic_pos], dtype=float),
            layout="single",
            n_mics=1,
        )
        scene.spec.sources.append(
            SourceSpec(
                index=0,
                role="event",
                position=(event_src[0], event_src[1], event_src[2]),
                label="Target event",
            )
        )
        scene.spec.sources.append(
            SourceSpec(
                index=1,
                role="noise",
                position=(noise_src[0], noise_src[1], noise_src[2]),
                label="Background noise",
            )
        )
        scene.populate_geometry_acoustics()

    if compute_rir and add_default_sources:
        scene.compute_rir()

    return scene


def build_robot_scene(
    env_name: str,
    *,
    seed: int = 42,
    fs: int = 32000,
    n_mics: int | None = None,
    layout: str | None = None,
    compute_rir: bool = True,
    **kwargs,
) -> EnvironmentScene:
    """Convenience wrapper for `build_scene(..., robot=True)`."""
    return build_scene(
        env_name,
        seed=seed,
        fs=fs,
        robot=True,
        n_mics=n_mics,
        layout=layout,
        compute_rir=compute_rir,
        **kwargs,
    )
