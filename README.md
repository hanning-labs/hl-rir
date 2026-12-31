# hl-rir — Realistic Architectural RIR Synthesis, Robot Mic Arrays & Acoustic Visualization

https://github.com/user-attachments/assets/38d3dd18-8f7f-4ab1-8e97-41af5b79b644

Standalone Hanning Labs Room Impulse Response (`hlrir`) library for generating
physically coherent mono and spatially coherent N-channel robot microphone-array
RIR banks over **full CAD STL robot meshes** (393,270 triangles for the bundled
Unitree G1) and visualizing or animating acoustic wave propagation in arbitrary
2D/3D architectural environments.

Powered by **NVIDIA Warp (`warp-lang`)** BVH acoustic ray tracing (`warp-gpu` on
CUDA GPUs and `warp-cpu` on CPU/macOS) + standalone exact analytical Image Source
Method (orders 0–2), alongside `pyroomacoustics`, `numpy`, `scipy`, `matplotlib`,
and `pillow` (`requires-python >= 3.11`).

---

## Quickstart

```bash
# Install from PyPI:
uv pip install hl-rir

# Or clone and sync from source:
gh repo clone hanning-labs/hl-rir
cd hl-rir
uv sync
```

---

## Acoustic Engine (NVIDIA Warp BVH + Exact ISM)

`hl-rir` defaults to `--backend auto` (`warp-gpu` on CUDA GPUs, falling back to
`warp-cpu` on CPU-only hosts):

- **Full CAD STL Robot Ray Tracing**: All **393,270** triangles of the bundled
  Unitree G1 (or any user-supplied `.stl`, `.obj`, or MuJoCo Menagerie `.xml`
  robot) are traced directly in a cached local-frame `wp.Mesh` BVH — zero convex-hull
  or voxel-decimation proxy approximations.
- **Standalone Exact ISM (Orders 0–2)**: Analytical `float64` image-source
  enumeration with Warp BVH shadow/reflection validation against every room wall,
  obstacle, and robot CAD triangle, synthesized with sub-sample Hann-windowed sinc.
- **Simultaneous 8-Band Ray Tracing + Diffuse Rain**: All 8 octave bands
  (`125 Hz – 16 kHz`) traced in one pass per ray with frequency-dependent
  absorption, $O(1)$-variance scattering, and true anechoic open-sky termination.
- **Analytic `CardioidFamily` Directivity**: Continuous exact $g(\theta)$ in ISM
  and $g(\theta)^2$ in RT (`omni`, `subcardioid`, `cardioid`, `hypercardioid`,
  `figure8`), plus 64-direction Fibonacci mode for measured/HRTF patterns.
- **GPU Producer-Consumer Bank Pipeline**: `hl-rir gen-robot --backend warp-gpu`
  holds one persistent CUDA context and cached 393k-triangle robot BVH on the GPU
  while overlapping housing DSP and `.npz` compression on background CPU threads.

---

## Environments (`hlrir.envs`)

All 17 realistic architectural environments span 4 categories (`non_convex`,
`cluttered`, `acoustic_regime`, `semi_outdoor`):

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
| `urban_street_canyon` | `semi_outdoor` | Ray-traced street canyon with reflective facades, true anechoic sky (`α=1.0`), loading canopy, and delivery truck. |
| `suburban_campus_courtyard` | `semi_outdoor` | Semi-outdoor courtyard enclosed by low facades, benches, trees, and anechoic open sky. |
| `loading_bay_threshold` | `semi_outdoor` | Coupled indoor loading bay opening through a wide portal onto an outdoor concrete apron. |
| `bedroom_ensuite_coupled` | `non_convex` | Soft-furnished bedroom coupled through an open doorway to a hard-tiled en-suite bathroom. |
| `cafe_restaurant_dining` | `cluttered` | Lively dining room with tables, chairs, counter bar, and occupant sound-absorption obstacles. |
| `cnc_manufacturing_floor` | `cluttered` | Hard industrial shop floor with heavy machine enclosures, workbenches, and overhead baffling. |
| `vehicle_cabin_interior` | `acoustic_regime` | Micro-volume (4–8 m³) ultra-dry cabin with carpeted floor, glass windows, and seat blocks. |
| `vaulted_gym_hangar` | `acoustic_regime` | Large open-span high-ceiling (10–15 m) reverberant hall with bleachers and hanging baffles. |

---

## Python API & CLI Examples

### 1. Build a Mono or Robot N-Mic Scene (`hlrir.envs`)

```python
import hlrir

# List available environments (optionally by category)
print(hlrir.list_envs())                  # all 17 realistic environments
print(hlrir.list_envs("cluttered"))

# Build a 6-mic Unitree G1 robot scene (defaults to --backend auto: warp-gpu -> warp-cpu)
scene = hlrir.build_robot_scene(
    "warehouse_aisles",
    seed=42,
    fs=32000,
    n_mics=6,
    layout="head_and_chest",
    directivity="subcardioid",
)

print(scene.acoustics)                    # RT60, Sabine/Eyring, DRR, distances
print(scene.robot_mesh.total_cad_triangles)  # 393,270 full CAD triangles
print(scene.room.rir[0][0].shape)         # raw RIR: mic 0, event source 0

# Apply one shared per-robot housing filter across event, noise, and ego paths
import numpy as np
rng = np.random.default_rng(42)
housing = hlrir.sample_housing_filter(n_mics=6, fs=32000, rng=rng)
event_rir = hlrir.process_n_ch_rir(
    [scene.room.rir[m][0] for m in range(6)],
    fs=32000,
    cavity_spec=housing,
    t_min_s=scene.min_propagation_time_s(0),
)
```

### 2. CLI Bank Generation & Visualization (`hl-rir`)

```bash
# Generate an N-channel Unitree G1 robot RIR bank on GPU (or auto-fallback to CPU)
hl-rir gen-robot --out-dir data/rir_robot_v2 --rooms 200 --backend auto --n-rays 100000

# Render a dark-theme architectural + acoustic diagnostic sheet (PNG)
hl-rir viz l_shaped_apartment --robot --n-mics 6 --layout head_and_chest \
  --directivity subcardioid --theme hanning_dark -o apartment_sheet.png

# Export a self-contained offline 3D interactive HTML viewer
hl-rir html domestic_kitchen --robot -o kitchen_viewer.html
```

### 3. Profiling & RTX 3090 Benchmarks (`scripts/profile_backends.py`)

Measured on **AMD Ryzen 5 9600X + NVIDIA GeForce RTX 3090 (24 GB)** at 32 kHz, tracing all **393,270** Unitree G1 CAD STL triangles (`benchmarks/step5_3090_profile.md` & `benchmarks/step5_3090_bank_profile.md`):

| Case | `warp-cpu` (393k CAD tris) | `warp-gpu` (393k CAD tris) | `warp-gpu` RT | Peak VRAM |
|---|---:|---:|---:|---:|
| `shoebox_parity` (50k rays) | 582.9 ms | **6.4 ms** | **4.2 ms** (12.0 M rays/s) | 0.8 MB |
| `kitchen_g1` | 6,329.0 ms | **1,069.8 ms** | 784.5 ms | 78.1 MB |
| `apt_g1_dir` (analytic `subcardioid`) | 8,549.7 ms | **823.2 ms** | 516.2 ms | 78.1 MB |
| `warehouse_g1` | 23,477.0 ms | **1,467.2 ms** | 882.1 ms | 78.1 MB |
| `canyon_g1` (open sky) | 1,476.4 ms | **473.3 ms** | 164.2 ms | 78.1 MB |
| `g1_shadow_ild` (`ILD = 8.59 dB`) | 2,181.3 ms | **240.5 ms** | **95.5 ms** | 78.1 MB |
| 50-room `gen-robot` bank (6-mic, 17 envs) | — | **57.2 s** (**0.87 rooms/s**) | 525.5 ms median | 312.2 MB |

```bash
# Single-scene 6-case suite (warp-cpu vs warp-gpu)
python scripts/profile_backends.py --step rtx3090 --backends warp-cpu,warp-gpu --out-dir benchmarks

# End-to-end 50-room gen-robot throughput benchmark
python scripts/profile_backends.py --step rtx3090_bank --backends warp-gpu \
  --bank-rooms 50 --out-dir benchmarks
```
