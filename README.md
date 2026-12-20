# hl-rir — Realistic Architectural RIR Synthesis, Robot Mic Arrays & Acoustic Visualization

Standalone Hanning Labs Room Impulse Response (`hlrir`) library for generating
physically coherent mono and spatially coherent N-channel robot microphone-array
RIR banks and visualizing or animating acoustic wave
propagation in arbitrary 2D/3D environments.

Built on `pyroomacoustics` (>=0.11.0), `numpy`, `scipy`, `matplotlib`, and
`pillow` (`requires-python >= 3.12`).

---

## Quickstart

```bash
# Install into .venv (uv)
uv sync

# Run standalone verification suites
.venv/bin/python tests/test_envs.py -v   # 15/15 PASS
.venv/bin/python tests/test_viz.py       # 34/34 PASS

# Explore the pre-rendered demo gallery (10/10 wavefront MP4s, sheets, orbits, offline 3D HTML)
open docs/figures/rir_viz/index.html
```

---

## The 10 Realistic Architectural Environments (`hlrir.envs`)

All 10 legacy ShoeBox presets were retired after the
[2026-12-20 sanity-check audit](docs/rir-env-sanity-check.md) and replaced by 10
realistic non-convex, cluttered, distinct-regime, and semi-outdoor scenes:

| Environment | Category | Geometry & Acoustic Character |
|---|---|---|
| `l_shaped_apartment` | `non_convex` | L-shaped living/dining + study wing, interior partition with open doorway + lintel, soft/wood furnishings. |
| `domestic_kitchen` | `acoustic_regime` | Compact hard-reflective tiled kitchen with L-counter cabinetry, tall fridge/pantry block, and central island. |
| `hospital_corridor` | `non_convex` | T-junction clinical hallway with recessed nurse-station alcove, counter, and medical carts (around-the-corner NLOS). |
| `warehouse_aisles` | `cluttered` | High-bay warehouse with parallel rows of tall stocked steel pallet racks split by a cross-aisle (aisle flutter & occlusion). |
| `open_plan_office` | `cluttered` | Open office with glass-walled corner conference room (open doorway + table) and mid-height fabric cubicle clusters. |
| `retail_supermarket` | `cluttered` | Commercial grocery floor with stocked shelving gondolas, checkout counters, terrazzo floor, and glass storefront. |
| `parking_deck_pillars` | `cluttered` | Concrete parking deck with floor-to-ceiling structural pillar grid and parked vehicle obstacles. |
| `transit_concourse` | `acoustic_regime` | Long hard subterranean platform hall with central column colonnade, ticket kiosk, and open track tunnel portal. |
| `stairwell_atrium` | `acoustic_regime` | Tall multi-story concrete/masonry shaft with staggered horizontal landing slabs (vertical acoustic chimney). |
| `urban_street_canyon` | `semi_outdoor` | Ray-traced street canyon with reflective facades, true anechoic sky (`α=1.0`), loading canopy, and delivery truck (robot-compatible). |

### Key Physics & Robot-Array Guarantees (`robot_v2`)

Every scene and robot-array overlay enforces the fixes established in
[`docs/rir-env-sanity-check.md`](docs/rir-env-sanity-check.md):

- **Oriented 3D obstacles with `libroom`-correct normals:** Robot chassis,
  turret, and all internal obstacles rotate cleanly by `yaw_rad` with closed
  6-face **inward-into-solid** (= air-outward) normals so diffuse Lambertian
  scattering stays in room air and polygonal ISM computes obstacle occlusion &
  reflections accurately.
- **Open-air underbody ego-noise path:** The robot chassis sits on realistic
  wheel clearance (`z0 ~ U(0.06, 0.10) m`, closed bottom face) with `ego_src` in
  the open underbody air gap so `ego_rir` couples naturally to room acoustics.
- **Physically coherent per-robot cavity/mesh DSP:** `sample_cavity_filter`
  draws one per-channel capsule filter bank (`CavityFilterSpec`) per robot and
  applies it identically across `event_rir`, `noise_rir`, and `ego_rir`.
- **Geometric onset & diffraction floor:** Deterministic `t_min` onset alignment
  preserves full `fdl2` fractional-delay pre-ringing with a `9 ms` direct window
  and a causal low-pass diffraction bypass floor so optically shadowed outdoor
  channels never degenerate to all-zero waveforms.
- **Calibrated materials & ray tracing:** Flat 16 kHz high-frequency extension
  with post-resample `[0.01, 0.98]` clamping (zero `α=0.000` mirror bands),
  true `α=1.0` anechoic sky/portals, robot `receiver_radius <= 0.20 m`,
  volume-scaled `n_rays`, dynamic `time_thres`, and strict yaw/OBB/polygon
  clearance guards.

---

## Python API Examples

### 1. Build a Mono or Robot N-Mic Scene (`hlrir.envs`)

```python
import hlrir

# List available environments (optionally by category)
print(hlrir.list_envs())                  # all 10 realistic environments
print(hlrir.list_envs("cluttered"))       # 4 cluttered environments

# Build a 6-mic robot scene (top_ring_turret / perimeter_faces / front_linear_bar)
scene = hlrir.build_robot_scene(
    "warehouse_aisles",
    seed=42,
    fs=32000,
    n_mics=6,
    layout="top_ring_turret",
)

print(scene.acoustics)                    # RT60, Sabine/Eyring, DRR, distances
print(scene.room.rir[0][0].shape)         # raw RIR: mic 0, event source 0

# Apply one shared per-robot cavity/mesh filter across event, noise, and ego paths
import numpy as np
rng = np.random.default_rng(42)
cavity = hlrir.sample_cavity_filter(n_mics=6, fs=32000, rng=rng)
event_rir = hlrir.process_n_ch_rir(
    [scene.room.rir[m][0] for m in range(6)],
    fs=32000,
    cavity_spec=cavity,
    t_min_s=scene.acoustics.event_dist_min_m / scene.room.c,
)
```

### 2. Visualize, Animate & Export Offline 3D HTML (`hlrir.viz`)

`hlrir.viz` accepts **any** `hlrir.EnvironmentScene`, **any** raw
`pyroomacoustics.Room` / `ShoeBox` (2D or 3D, convex or non-convex, with or
without computed RIRs), or a saved bank manifest/`.npz`:

```python
import hlrir

scene = hlrir.build_robot_scene("l_shaped_apartment", seed=42, n_mics=6)

# 1. Multi-panel architectural + acoustic diagnostic sheet (PNG)
hlrir.visualize_env(scene, out="apartment_sheet.png")

# 2. Synchronized wavefront propagation + RIR/EDC cursor animation (MP4 or GIF)
hlrir.animate_wavefront(scene, out="apartment_wavefront.mp4")

# 3. 360-degree 3D cutaway architectural turntable orbit (MP4 or GIF)
hlrir.animate_orbit(scene, out="apartment_orbit.mp4")

# 4. Self-contained zero-CDN offline interactive 3D HTML viewer
hlrir.export_interactive_html(scene, out="apartment_viewer.html")
```

---

## CLI Bank Generation (`hl-sed`-Compatible)

Both bank generators are deterministic per `(seed, idx)`, resumable by output
file existence, and emit WAV/NPZ/manifest schemas directly consumable by
`../hl-sed/hlsed/spatial.py` (`load_n_ch_rirs`, `load_ego_rir`,
`augment_mono_with_n_ch_rir`) and `hlsed.onthe_fly.OpenEndedSEDataset`:

```bash
# Mono multi-environment RIR bank (DESIGN_VERSION=3, default out: data/rir_synth_v3)
.venv/bin/python scripts/gen_synth_rir_bank.py \
    --out_dir data/rir_synth_v3 --fs 32000 --workers 8 --seed 2026

# Generate a single category or subset
.venv/bin/python scripts/gen_synth_rir_bank.py \
    --out_dir data/rir_synth_v3 --only_envs cluttered --workers 8

# Robot N-mic array RIR bank (robot_v2, DESIGN_VERSION=2, default out: data/rir_robot_v2)
# Emits npz/robot_<idx:05d>.npz with event_rir, noise_rir, ego_rir (N, L) + geometry
.venv/bin/python scripts/gen_robot_rir_bank.py \
    --out_dir data/rir_robot_v2 --rooms 2000 --fs 32000 --workers 8 --seed 2027

# Point directly into sibling hl-sed when regenerating robot_v2 training/holdout banks:
.venv/bin/python scripts/gen_robot_rir_bank.py \
    --out_dir ../hl-sed/data/rir_robot_v2 --rooms 2000 --fs 32000 --workers 8 --seed 2027

# Render full visualization & animation gallery (or --quick for a fast 4-env smoke render)
.venv/bin/python scripts/render_rir_env_demos.py --out_dir docs/figures/rir_viz
.venv/bin/python scripts/render_rir_env_demos.py --quick --out_dir /tmp/hlrir_demos
```

---

## Demo Gallery & Documentation

- **Interactive gallery:** [`docs/figures/rir_viz/index.html`](docs/figures/rir_viz/index.html)
  — pre-rendered showcase containing **10/10** realistic-environment wavefront
  propagation MP4s + keyframe previews (plus custom pentagon wavefront), **14**
  diagnostic sheets, **3** 3D cutaway orbits, and **4** zero-CDN offline
  interactive 3D HTML viewers.
- **Historical sanity-check audit:**
  [`docs/rir-env-sanity-check.md`](docs/rir-env-sanity-check.md) — full
  quantitative audit of the legacy `v2` / `robot_v1` generators (5 Critical, 6
  High, 5 Medium, 4 Low findings) that motivated `hlrir` and `robot_v2`.

---

## Repository Layout

```text
hl-rir/
├── hlrir/
│   ├── __init__.py               # Top-level re-exports (hlrir.envs + hlrir.viz)
│   ├── envs/                     # 7 modules: architectural builders & robot array
│   │   ├── __init__.py
│   │   ├── builders.py           # 10 realistic architectural environment builders
│   │   ├── geometry.py           # 2D polygons, OrientedBox, inward-normal walls, RT config
│   │   ├── materials.py          # Presets + pra DB, flat 16 kHz clamp, alpha=1.0 sky
│   │   ├── registry.py           # ALL_ENVS (10), list_envs, build_scene, build_robot_scene
│   │   ├── robot.py              # Rotated chassis/turret, CavityFilterSpec, onset DSP
│   │   └── schema.py             # SceneSpec, EnvironmentScene, RT60/DRR, diffraction floor
│   └── viz/                      # 8 modules: universal 2D/3D viz & animation
│       ├── __init__.py
│       ├── acoustics.py          # Schroeder RT60/EDT, ITD/ILD, ray wavefront tracing
│       ├── animate.py            # Wavefront & 3D orbit MP4/GIF (AVFoundation fallback)
│       ├── geometry.py           # Ear-clipping triangulation, non-overlapping floor labels
│       ├── interactive.py        # Self-contained zero-CDN offline 3D HTML viewer
│       ├── palette.py            # Material/absorption color palette
│       ├── scene.py              # Universal normalizer (pra.Room, SceneSpec, bank npz)
│       └── static_sheet.py       # Publication-grade multi-panel diagnostic sheets
├── scripts/
│   ├── gen_synth_rir_bank.py     # Mono RIR bank CLI (DESIGN_VERSION=3)
│   ├── gen_robot_rir_bank.py     # Robot N-mic RIR bank CLI (robot_v2, DESIGN_VERSION=2)
│   └── render_rir_env_demos.py   # Gallery & wavefront demo renderer
├── tests/
│   ├── test_envs.py              # 15/15 standalone env, physics, robot & CLI tests
│   └── test_viz.py               # 34/34 standalone viz, animation & HTML tests
└── docs/
    ├── rir-env-sanity-check.md   # 2026-12-20 RIR audit report
    └── figures/rir_viz/          # Pre-rendered gallery (index.html, MP4s, PNGs, HTMLs)
```
