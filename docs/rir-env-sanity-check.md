# RIR Synthesis Environments & Robot-Array Sanity-Check Audit (`hl-sed`, `pyroomacoustics 0.11.0`)

**Date:** 2026-12-20 · **Auditor:** `@auditor` · **Scope:** `scripts/gen_synth_rir_bank.py`, `scripts/gen_robot_rir_bank.py`, `scripts/gen_robot_envs_visual.py`, `hlsed/spatial.py`, `data/rir_robot_v1_manifest.jsonl` (1,800 rooms), `data/rir_robot_v1_dev/` (4 NPZs).

> **Migration & resolution note (2026-12-20):** Originally conducted inside sibling repo `hl-sed` against the legacy ShoeBox `v2`/`robot_v1` generators and migrated to `hl-rir`. All **C1–C5**, **H1–H6**, **M1/M3/M4/M5**, and **L1/L3/L4** defects documented below are fixed in `hlrir.envs` (`scripts/gen_synth_rir_bank.py` `v3` and `scripts/gen_robot_rir_bank.py` `robot_v2`), and all 10 legacy ShoeBox environments have been replaced by 10 realistic architectural environments. This historical audit is preserved verbatim for provenance and as a warning against legacy `hl-sed/data/rir_robot_v1*` banks.

---

## Executive Summary & Priority Fix List

The existing RIR banks contain **five Critical physics/DSP defects** and **six High-severity realism/geometry defects** that materially corrupt both `data/rir_robot_v1` and `data/rir_synth_v2` if regenerated as-is:

1. **Unrotated robot chassis & turret (`Critical` · C1):** Mics rotate by `yaw_rad`, but the simulated chassis box, turret box, ego source, and source-exclusion AABB stay axis-aligned. Across the shipped 1,800-room manifest, **598 rooms (33.2%)** — **83.3% of `perimeter_faces`** and **56.3% of `front_linear_bar`** — trap microphones inside the solid chassis (`1,407` individual mics).
2. **Inverted obstacle wall normals (`Critical` · C2):** `_add_box_walls` builds outward-facing normals, opposite to `libroom`'s convention (normals point *out of the air volume*, i.e., *into* solid obstacles). External rays striking the chassis Lambertian-scatter **into the hollow box interior** (`99.99` trapped energy vs `0.0000` with inward normals), and polygonal ISM generates **zero** chassis reflections.
3. **Ego-noise source trapped in a sealed box (`Critical` · C3):** The chassis sits flush on the floor (`z = 0.0..H`, `skip_bottom=True`) with zero ground clearance. `ego_src` is acoustically sealed inside the box and leaks to mics only via oversized `receiver_radius` spheres or trapped mics — producing a flat **`0.21–0.28 s`** box-cavity `ego_rir` duration across every room from a `0.33 s` living room to a `15.9 s` garage.
4. **Independent random cavity/mesh filters per source on the same robot (`Critical` · C4):** Calling `process_n_ch_rir` separately for `event_rir`, `noise_rir`, and `ego_rir` draws unrelated resonances (`2.8–5.8 kHz`) and low-pass cutoffs (`10.9–14.7 kHz`) on the *exact same mics*, creating a **`7.5 dB` median (`29.1 dB` max)** spectral-coloration shortcut that SED models can exploit to separate events from noise.
5. **`argmax(abs)` onset trimming destroys direct paths (`Critical` · C5):** In reverberant rooms or shadowed arrays, `argmax(abs)` locks onto late reflections **up to `125.6 ms` late** (`corridor` p90 error `85.5 ms`, `industrial` `62.9 ms`, `parking_garage` `55.4 ms`; `18.5%` of robot rooms `> 2 ms` off) and slices off **`3.5%–16.5%`** of direct-path fractional-delay pre-ringing energy.
6. **High-severity physics & geometry gaps (`H1–H6`):** Empty-box RT60 blowups up to **`22.6 s` measured / `41.4 s` Sabine** with **`75%–95%`** of large rooms cliff-truncated at `time_thres = 10.0 s` (`H1`); `receiver_radius` (`0.30–0.80 m`) exceeding chassis size and causing sphere-through-wall leakage + Vorlaender ray starvation (`H2`); 6-band DB materials linearly extrapolating to **`α = 0.000` (perfect mirror)** at 8–16 kHz in up to **`65%`** of residential rooms (`H3`); narrow-corridor wall clipping once chassis rotates (`H4`); missing source-to-mic distance guards (`H5`); and `outdoor_yard` `0.999` sky absorption creating **59 ghost sky echoes** (`H6`).

> **Bottom line for `@env-builder`:** Fix **C1–C5** and **H1–H6** in `hlsed/rir_envs/` and wire them back into `scripts/gen_synth_rir_bank.py` and `scripts/gen_robot_rir_bank.py` before generating any new bank. Do not rely on `data/rir_robot_v1` as an uncorrupted baseline for spatial-cue or ego-noise experiments.

### Report Contents
1. [Audit Methodology & Empirical Coverage](#1-audit-methodology--empirical-coverage)
2. [Summary Issue Matrix](#2-summary-issue-matrix)
3. [Critical Findings (C1–C5)](#3-critical-findings-c1c5)
4. [High-Severity Findings (H1–H6)](#4-high-severity-findings-h1h6)
5. [Medium & Low Findings (M1–M5, L1–L4)](#5-medium--low-findings-m1m5-l1l4)
6. [Quantitative Reference Tables](#6-quantitative-reference-tables)
7. [Concrete Fix Checklist for `@env-builder` & Verification Criteria for `@verifier`](#7-concrete-fix-checklist-for-env-builder--verification-criteria-for-verifier)

---

## 1. Audit Methodology & Empirical Coverage

All findings are backed by code inspection of `pyroomacoustics 0.11.0` (`room.py`, `parameters.py`, `simulation/ism.py`, `simulation/rt.py`, `libroom` C++ calls) and reproducible experiments executed in `.venv/bin/python`:

- **Manifest & dev-bank inspection:** All **1,800 rooms** in `data/rir_robot_v1_manifest.jsonl` plus waveforms/geometry in all **4 NPZs** in `data/rir_robot_v1_dev/`.
- **Live v2 simulations:** **20 seeds × 10 environments (200 rooms)** via `scripts/gen_synth_rir_bank.py` builders at `fs = 32000 Hz`.
- **Live robot-array simulations:** **15 seeds × 9 indoor environments (135 rooms)** via `scripts/gen_robot_rir_bank.py` at `fs = 32000 Hz`.
- **Controlled A/B physics probes:** Direct `libroom.Room` normal polarity & scattering tests, barrier sphere-penetration sweeps (`r = 0.03..0.80 m`), ego-cavity escape tests (`gap = 0.0` vs `0.08 m`), chassis/turret shadowing & GCC-PHAT ITD/ILD benchmarks across 5 configurations, `outdoor_yard` `0.999` vs `1.0` ISM & hybrid RT tests, `time_thres` (`10 / 25 / 50 s`) RT60 bias tests, and 500-trial cavity-filter transfer-function comparisons.
- **High-N Monte Carlo geometry sweeps:** `10,000` draws/env for v2 source-mic proximity, `50,000` corridor draws for wall clipping, and `20,000` residential draws for source-chassis/turret collisions.

---

## 2. Summary Issue Matrix

Ordered strictly by severity and downstream impact.

| ID | Severity | Area | File & Lines | Short Summary |
|---|---|---|---|---|
| **C1** | Critical | Robot geometry | `scripts/gen_robot_rir_bank.py:130-171, 253-260, 276-283, 287-309, 368-386` | Chassis/turret/ego stay axis-aligned while mics rotate by `yaw_rad`; **33.2%** of rooms trap mics inside solid chassis. |
| **C2** | Critical | `libroom` physics | `scripts/gen_robot_rir_bank.py:147-158` | Obstacle normals face outward instead of into solid; rays Lambertian-scatter *into* the chassis; ISM creates `0` chassis reflections. |
| **C3** | Critical | Ego-noise physics | `scripts/gen_robot_rir_bank.py:252-260, 304-309` | Chassis `z=(0.0, H)` seals floor flush; `ego_src` is trapped inside box (constant `~0.25 s` duration across all room RT60s). |
| **C4** | Critical | Robot DSP | `scripts/gen_robot_rir_bank.py:333-347, 447-449` | `process_n_ch_rir` draws *different* cavity/mesh filters for event, noise, and ego on the same robot (`7.5 dB` median, `29.1 dB` max mismatch). |
| **C5** | Critical | RIR onset DSP | `scripts/gen_synth_rir_bank.py:705-716`, `scripts/gen_robot_rir_bank.py:349-356` | `argmax(abs)` onset misses direct arrival by up to `125.6 ms` in reverberant/shadowed cases and chops `3.5–16.5%` of pre-ringing. |
| **H1** | High | Acoustics & RT60 | `scripts/gen_synth_rir_bank.py:285-320, 474-656` | Empty hard shoeboxes hit `15–22.6 s` measured (`41.4 s` Sabine) RT60; `75–95%` of large rooms hard-truncated at `time_thres=10 s`. |
| **H2** | High | Ray tracing params | `scripts/gen_synth_rir_bank.py:319..655`, `scripts/gen_robot_rir_bank.py:404` | `receiver_radius` (`0.30–0.80 m`) is `0.9–2.5×` chassis width (sphere-through-wall leakage + `-6.3 dB` near-wall bias); `n_rays` starved (`0.35 hits/bin`). |
| **H3** | High | Material resampling | `scripts/gen_synth_rir_bank.py:146-147, 226-244` | `pra` linear extrapolation drives 6-band DB materials (`ceiling_plasterboard`, `linoleum_on_concrete`) to **`α = 0.000`** at 8–16 kHz. |
| **H4** | High | Corridor geometry | `scripts/gen_robot_rir_bank.py:409-414` | `margin_r` drops to `0.45 m` in `2.0 m` corridors, below rotated half-diagonal (`0.57 m`) and mic extent (`0.465 m`); clips walls / places mic outside room. |
| **H5** | High | Source placement | `scripts/gen_synth_rir_bank.py:747-761`, `scripts/gen_robot_rir_bank.py:368-386` | No min source-mic distance guard in v2 (`min 5.9 cm`); robot exclusion ignores yaw, turret, and mics (`min 10.3 cm`). |
| **H6** | High | Outdoor realism | `scripts/gen_synth_rir_bank.py:136, 361-390` | `anechoic_sky_open = 0.999` produces `59` ghost sky/open-wall reflections (`22` above `-60 dB`), doubling outdoor RT60; `1.0` works cleanly in ISM & hybrid RT. |
| **M1** | Medium | Metadata integrity | `scripts/gen_synth_rir_bank.py:339-354, 421-425, 462-466, 567-579, 614-618` | 5/10 builders omit/mislog wall materials (`95.5%` mismatch in `office`, `~95%+` in `residential`). |
| **M2** | Medium | Downstream spatial | `hlsed/spatial.py:237-240` | Circular mic subsampling wraps `N-1 -> 0` on `front_linear_bar` (open line), jumping across the entire bumper. |
| **M3** | Medium | RT60 compute / safety | `scripts/gen_robot_rir_bank.py:451-454`, `scripts/gen_synth_rir_bank.py:772-775` | `room.measure_rt60()[0][0]` computes all `N×3` RIRs (`15–16×` wasted time) and falls back to Sabine if any unused RIR fails. |
| **M4** | Medium | Resume bookkeeping | `scripts/gen_synth_rir_bank.py:951, 969, 988-989` | `write_summary` uses only newly generated `rows`, clobbering full-bank `summary.csv` on resumed runs. |
| **M5** | Medium | Direct window | `scripts/gen_robot_rir_bank.py:354-356` | `6 ms` direct window is tight against max array aperture (`3.41 ms`) + pre-ringing pad (`1.25 ms`) + filter delay. |
| **L1** | Low | Spurious warning | `scripts/gen_synth_rir_bank.py:318, 500, 544, 621` | `ShoeBox(..., ray_tracing=True)` triggers `>100000 rays` `UserWarning` before `set_ray_tracing` overrides it. |
| **L2** | Low | Visual audit script | `scripts/gen_robot_envs_visual.py:250-271, 361-371` | Draws rotated chassis (hiding C1) and computes room-scaled zoom inset (`23 m` box in a `60 m` garage). |
| **L3** | Low | Dead code & margins | `scripts/gen_synth_rir_bank.py:154-195, 302, 526`, `scripts/gen_robot_rir_bank.py:284` | Unused `DEFAULT_ROLE_POOLS` / `DB_SCATTER_KEYS`; `np.str_` stored in `rm.used`; `top_ring_turret` min turret-corner clearance `4.3 mm`. |
| **L4** | Low | Stale documentation | `scripts/gen_robot_rir_bank.py:61-63, 554-556, 583-584` | Docstrings claim ISM cannot see obstacles; after `_inject_walls_into_engine`, polygonal ISM *does* occlude and reflect off obstacles. |

---

## 3. Critical Findings (C1–C5)

### C1. Unrotated Chassis & Turret While Microphones Rotate by `yaw_rad`
- **Locations:** `scripts/gen_robot_rir_bank.py:130-171` (`_add_box_walls`), `:253-260` (chassis), `:276-283` (turret), `:287, 295, 301` (mic rotation), `:305-309` (`ego_noise_pos`), `:368-386` (`_sample_outside_chassis`).
- **Mechanism:** `_add_box_walls` takes axis-aligned `(x_range, y_range, z_range)` tuples and never accepts or applies `yaw_rad`. Both the main body `[cx±L/2, cy±W/2, 0..H]` and the central turret stay axis-aligned at `yaw = 0°`, while all three mic layouts apply `rot_2d(yaw_rad)`. Whenever `L ≠ W` and `yaw` is non-zero, side-mounted mics (`perimeter_faces`, `front_linear_bar`) rotate straight into the unrotated solid box on one axis and float tens of centimeters into empty air on the other.
- **Quantitative evidence (`data/rir_robot_v1_manifest.jsonl`, 1,800 rooms):**
  - **598 / 1,800 rooms (33.2%)** have `≥1` microphone physically **inside** the simulated unrotated chassis (`1,407` individual mics total).
  - By layout: **`perimeter_faces`: 459 / 551 (83.3%)**; **`front_linear_bar`: 139 / 247 (56.3%)**; `top_ring_turret`: `0 / 1,002 (0.0%)` (because `z = H + 0.015 > H`, though its square turret is also unrotated relative to the rotated ring).
  - **`1,349` side-mounted mics** float `> 5 cm` away from the simulated chassis surface (intended offset: `1.5 cm`).
  - **Dev bank confirmation (`data/rir_robot_v1_dev/npz/robot_00002.npz`):** `perimeter_faces`, 7 mics, `LWH = [0.733, 0.441, 0.495]`, `yaw = 151.8°` — **3 of 7 mics (ch 0, 1, 5)** sit up to `5.5 cm` *inside* the chassis box. Their `event_rir` direct-6 ms ILD is `-7.5 to -9.6 dB` (occluded inside the box) while their `ego_rir` direct-6 ms ILD is `+2.3 to +4.2 dB` vs `-8.8 to -12.6 dB` for the outside mics.
  - **Why it went unnoticed:** `scripts/gen_robot_envs_visual.py:250-271` rotates the drawn chassis and turret polygons by `yaw_deg`, making every diagnostic plot look aligned.
- **Fix:** Replace `_add_box_walls` with an oriented-box builder accepting `(center_xy, L, W, z_range, yaw_rad, material, ...)` and rotate `ego_noise_pos` and `_sample_outside_chassis` into the same robot local frame (OBB check).

### C2. Inverted Obstacle Wall Normals Trap Scattered Rays & Suppress ISM Chassis Reflections
- **Locations:** `scripts/gen_robot_rir_bank.py:147-158` (`faces` winding in `_add_box_walls`).
- **Mechanism:** Direct inspection of `pra.ShoeBox` and `pra.Room.from_corners(...).extrude(...)` (including non-convex L-shaped rooms) proves that `libroom` uses a single normal convention for all walls: **wall normals point OUT of the air volume (into solid)**.
  - Verified on `ShoeBox([10, 8, 4])`: `west` normal `[-1, 0, 0]`, `east` `[+1, 0, 0]`, `floor` `[0, 0, -1]`, `ceiling` `[0, 0, +1]`.
  - In `libroom` C++, Lambertian scattering sends diffuse rays into the `-normal` hemisphere (back into air), and polygonal ISM creates image sources only when `wall.side(source) == -1` (air side).
  - `_add_box_walls` deliberately uses CCW-from-outside winding (**outward normals pointing into room air**).
- **Controlled A/B proof (`400` rays aimed at exterior left face `x = 4.5` of a `1 × 1 × 2 m` box, `scattering = 0.8`):**

  | Configuration | Box Normal Polarity | ISM Images From Box Walls | Aimed RT Energy `FRONT` (outside) | Aimed RT Energy `INSIDE_BOX` | Aimed RT Energy `BEHIND` |
  |---|---|---:|---:|---:|---:|
  | Current (`flip_normals=False`) | Outward (into air) | **0** | `1.280` | **`99.987`** (trapped!) | `0.0607` |
  | Fixed (`flip_normals=True`) | Inward (into solid) | **5** | `2.799` (`2.19×`) | **`0.0000`** | `0.8469` (`14.0×`) |

- **Additional consequence on turret shadowing:** In our `top_ring_turret` A/B test (Section 6.4), inverted turret normals caused rays striking the lit front of the turret to scatter straight *through* the turret interior into the shadowed mic's capture sphere, changing direct-window ILD by `21.3 dB` (`-13.4 dB` vs `-34.7 dB` with corrected normals).
- **Fix:** Reverse face winding (`[list(reversed(f)) for f in faces]`) for all closed 3D solid obstacles (chassis, turret, furniture, pillars, racks, vehicles) so every obstacle face normal points **into the solid** (`dot(n, face_center - box_center) < 0`).

### C3. Floor-Flush Sealed Chassis Traps `ego_src` — Zero Acoustic Coupling to the Room
- **Locations:** `scripts/gen_robot_rir_bank.py:252-260` (`z_range=(0.0, H)`, `skip_bottom=True`), `:304-309` (`ego_noise_pos` at `z ∈ [0.08, 0.75*H]`), `:585-586` (README claim).
- **Mechanism:** Omitting the bottom face (`skip_bottom=True`) while setting `z0 = 0.0` seats the 4 vertical chassis walls flush against the room floor (`z = 0.0`), forming a **100% airtight closed cavity**. There is no air gap under the robot.
- **Controlled proof (ego source at `[cx, cy, 0.25]` inside `0.7 × 0.5 × 0.5 m` box; `mic_top` 1.5 cm above top face, `mic_far` at `[2, 2, 1.5]`):**

  | Normals | `receiver_radius` | Ground Clearance (`z0`) | ISM Visible (`top / far`) | RT Energy `mic_top` | RT Energy `mic_far` |
  |---|---:|---:|---|---:|---:|
  | Outward (current) | `0.05 m` | `0.00 m` (sealed) | `0 / 0` | `65.47` (sphere leaks into box!) | **`0.0000`** |
  | Outward (current) | `0.40 m` | `0.00 m` (sealed) | `0 / 0` | `92.76` (sphere engulfs box!) | `3.72e-6` |
  | Inward (fixed) | `0.05 m` | `0.08 m` (underbody gap) | `0 / 1` | `9.38` | `0.335` (couples to room!) |
  | Inward (fixed) | `0.40 m` | `0.08 m` (underbody gap) | `0 / 1` | `9.27` | `0.492` |

- **Bank-wide proof (`data/rir_robot_v1_manifest.jsonl` + 135-room simulation):**
  - Across all 1,800 rooms, `ego_rir` duration has p10 = `0.178 s`, **p50 = `0.254 s`**, p90 = `0.331 s` — invariant across environments (`residential` p50 `0.205 s` vs `parking_garage` p50 `0.278 s`, even though room RT60 spans `0.33 s` to `22.64 s`!). A `0.6 × 0.5 × 0.5 m` box with `α ≈ 0.06` has Sabine RT60 `= 0.161 × 0.15 / (1.7 × 0.06) ≈ 0.24 s`, proving `ego_rir` is just the sealed-box internal decay.
  - Worse, in **42 / 135 (31.1%)** simulated robot rooms, `ego_src` had non-zero ISM visibility *solely* to the mics trapped inside the unrotated chassis (C1), creating **`50–58 dB`** artificial ego ILD swings (e.g., `data/rir_robot_v1_dev/npz/robot_00009.npz` has direct-6 ms ego ILDs from `+6.33 dB` to `-47.23 dB` — a **`53.6 dB` swing**!).
- **Fix:** Give the chassis realistic wheel/caster ground clearance (`z0 ∈ [0.05, 0.10] m`, with bottom face INCLUDED — `skip_bottom=False` — and inward-into-solid normals), and place `ego_src` in the open air gap underneath (`z ∈ [0.02, z0 - 0.01] m`) or at an exterior vent/motor mount so both external and ego sources live strictly in the room air volume and radiate naturally into the room.

### C4. Independent Random Cavity/Mesh Filters Drawn Per Source on the Same Robot
- **Locations:** `scripts/gen_robot_rir_bank.py:333-347` (`process_n_ch_rir`), `:447-449` (three independent calls for `event_rir`, `noise_rir`, `ego_rir`).
- **Mechanism:** Each call to `process_n_ch_rir` samples brand-new filter parameters: `base_f_res ~ U(2800, 5800) Hz`, `base_q ~ U(1.8, 4.0)`, `base_gain ~ U(0.25, 0.75)`, `base_cutoff ~ U(0.68, 0.92) * nyq`, plus per-channel `±4%` jitter. Consequently, the event signal, ambient noise, and ego noise passing through the *same physical microphone array* receive three different frequency responses.
- **Quantitative evidence (500 Monte Carlo trials, channel 0 `|H_event(f) - H_noise(f)|` at `fs = 32 kHz`):**
  - **Overall max spectral difference:** median **`7.48 dB`**, p90 **`17.03 dB`**, max **`29.11 dB`**.
  - **Cavity resonance band (2.5–6.5 kHz):** median **`2.58 dB`**, p90 **`3.89 dB`**, max **`4.68 dB`**.
  - **Mesh low-pass rolloff band (10–15 kHz):** median **`7.31 dB`**, p90 **`16.16 dB`**, max **`25.82 dB`** (amplified by the digital 2nd-order Butterworth bilinear-transform zero at Nyquist `16 kHz`).
- **Downstream impact (`hlsed/spatial.py` & `hlsed/onthe_fly.py`):** In robot-mode training mixtures (`wet_event + wet_noise + wet_ego`), any CNN/transformer spectrogram backbone can distinguish foreground SED events from background/ego noise using the artificial high-frequency rolloff and resonance mismatch instead of acoustic features.
- **Fix:** Sample per-channel cavity/mesh SOS filter coefficients **once per robot array** (e.g., `sample_mic_cavity_filters(n_mics, fs, rng)`) and apply the exact same per-channel filter bank to `event_raw`, `noise_raw`, and `ego_raw`.

### C5. `argmax(abs)` Onset Alignment Chops Direct Paths (Up to 125.6 ms Late) & Pre-Ringing
- **Locations:** `scripts/gen_synth_rir_bank.py:705-716` (`process_rir`), `scripts/gen_robot_rir_bank.py:349-356` (`process_n_ch_rir`).
- **Mechanism:** Both processors estimate direct arrival via `onset = argmax(abs(rir))` (or `min(argmax)` across mics) and slice `rir[onset:]`. This fails in two distinct ways:
  1. **Late-reflection lock-on:** At large source distances (`10–35 m`) in reverberant rooms (`corridor`, `parking_garage`, `industrial`), the `1/d` direct pulse is smaller than constructive early reflections or ray-tracing noise spikes. In robot arrays, when all mics are shadowed behind the chassis (e.g., `front_linear_bar` facing away from the source), no mic has an ISM direct path. Slicing at `argmax` **deletes the true direct path and early reflections**, corrupts `DRR`, and normalizes by late-reverb energy.
  2. **Pre-ringing truncation:** `pra 0.11.0` uses a symmetric fractional-delay sinc (`frac_delay_length = 81`, half-length = `40` samples = `1.25 ms`) and applies zero-phase `sosfiltfilt` 10 Hz high-pass (`rir_hpf_enable = True`). Slicing at the peak index cuts off the entire rising edge / pre-ringing, losing **`3.5%–16.5%`** of direct-path energy and injecting a discontinuity at sample `0`.
- **Quantitative evidence:**
  - **v2 single-mic bank (200 simulated rooms):** `corridor` onset error p90 = **`85.51 ms`** (max **`125.60 ms`**); `industrial` p90 = **`62.89 ms`** (max `76.97 ms`); `parking_garage` p90 = **`55.43 ms`** (max **`116.18 ms`**); `residential` max `44.26 ms`; `workshop_gym` max `43.36 ms`. Median pre-ringing energy chopped off ranges from `1.6%` (`worship_hall`) to `16.5%` (`corridor`).
  - **Robot N-mic bank (135 simulated rooms):** **`25 / 135 (18.5%)`** have `|ev_onset_err| > 2 ms` (`23 / 135 > 5 ms`, max **`56.19 ms`**). When all mics are shadowed (`9 / 135 = 6.7%`: 6 `front_linear_bar`, 3 `perimeter_faces`), median error is **`9.62 ms`** (max `34.06 ms`).
  - **Dev bank NPZs:** Peak-index spreads across mics are `10.88 ms` (`robot_00002` event) and `28.31 ms` (`robot_00002` noise) — **4.4× to 11.4× larger** than the `2.49 ms` speed-of-sound limit across the `0.85 m` robot!
- **Fix:** Since exact source and mic coordinates are known at synthesis time, compute the deterministic geometric earliest arrival:
  ```python
  fdl2 = pra.constants.get("frac_delay_length") // 2  # 40 samples = 1.25 ms
  t_min = float(np.min(np.linalg.norm(mic_coords - src_pos, axis=1))) / room.c
  pre_pad = fdl2  # preserve full symmetric sinc pre-ringing (~1.25 ms)
  onset = max(0, int(round(t_min * fs)) + fdl2 - pre_pad)  # == max(0, int(round(t_min * fs)))
  ```
  (Note: because `compute_ism_rir` and `compute_rt_rir` both pad by `fdl2`, sample index `int(round(t_min * fs))` sits exactly `fdl2` samples *before* the direct peak — preserving 100% of pre-ringing, guaranteeing exact ITD alignment even when all mics are shadowed, and keeping DRR windows anchored to true physical propagation time!)

---

## 4. High-Severity Findings (H1–H6)

### H1. Extreme RT60 Blowups & `time_thres = 10.0 s` Cliff Truncation
- **Locations:** `scripts/gen_synth_rir_bank.py:285-320` (`industrial`), `:474-502` (`parking_garage`), `:505-546` (`worship_hall`), `:549-583` (`residential`), `:586-623` (`workshop_gym`), `:626-656` (`corridor`), `:433-471` (`restaurant`).
- **Mechanism:** Every indoor environment is an empty sealed rectangular shoebox with no internal furniture, equipment, shelves, vehicles, columns, doorways, or occupants. Combining large volumes (`up to 30,800 m³`) with very low-absorption concrete/tile/marble presets (`α = 0.01–0.03`) produces unrealistic RT60s far above both physical buildings and the script's own docstring targets:
  - `robot_00662` (`industrial`, `31.4 × 25.2 × 12.8 m`, all concrete): **Sabine RT60 = `41.42 s`** (`45.75 s` at 125 Hz, `16.98 s` at 1 kHz; manifest measured = `22.64 s` due to truncation) — longer than the Inchindown oil tank world record!
  - `robot_01271` (`workshop_gym`, `32.4 × 24.8 × 6.9 m`): **Sabine RT60 = `28.56 s`** (measured `20.57 s`; docstring target `1–2.5 s`).
  - `robot_01787` (`parking_garage`, `54.3 × 26.0 × 3.6 m`): **Sabine RT60 = `19.89 s`** (measured `15.87 s`).
  - `robot_00790` (`corridor`, `40.1 × 3.4 × 3.0 m`, ceramic tiles + concrete): **Sabine RT60 = `9.97 s`** (measured `9.73 s`).
  - `robot_01705` (`residential`, `5.9 × 4.1 × 2.6 m`, wood floor + plasterboard): **Sabine RT60 = `1.84 s`** (measured `1.71 s`; docstring target `0.2–0.5 s` — real furnished living rooms are `0.3–0.6 s`).
- **10-second hard truncation:** None of the builders override `pra`'s default `time_thres = 10.0 s`. In our 200-room v2 run, **`95%` of `parking_garage`, `90%` of `worship_hall`, `75%` of `industrial`, `25%` of `corridor`, and `20%` of `workshop_gym`** hit `10.0 s` (`61 / 200 = 30.5%`). In the 1,800-room manifest, **`389 / 1,800 (21.6%)`** have RT60 `> 8 s`, and `112` trimmed event RIRs (`30.8%` of `parking_garage`, `15.3%` of `industrial`) are still above `-60 dB` at `≥ 9.5 s`.
- **Measured RT60 truncation bias (`35 × 25 × 12 m`, `α = 0.015`, Sabine `28.35 s`):**
  - `time_thres = 10.0 s` -> `raw_dur = 10.03 s`, `measure_rt60(60 dB) = 18.41 s` (**-35% bias!**)
  - `time_thres = 25.0 s` -> `raw_dur = 25.03 s`, `measure_rt60(60 dB) = 26.67 s`
  - `time_thres = 50.0 s` -> `raw_dur = 43.00 s`, `measure_rt60(60 dB) = 28.86 s` (matches Sabine `28.35 s`)
- **Fix:** (1) Calibrate wall/ceiling/floor pools and add equivalent-absorption furnishings/openings/internal obstacles so realistic RT60 targets hold (`residential 0.25–0.6 s`, `office 0.35–0.8 s`, `classroom 0.4–0.9 s`, `restaurant 0.5–1.4 s`, `corridor 0.8–2.5 s`, `workshop_gym 1.0–3.0 s`, `industrial 1.5–4.5 s`, `parking_garage 2.0–5.5 s`, `worship_hall 2.5–7.0 s`); (2) set `time_thres` dynamically to `max(10.0, min(20.0, 1.5 * rt60_sabine))` so tails never cliff-truncate before `-60 dB`.

### H2. Ray-Tracing `receiver_radius` vs Robot Scale, Near-Wall Bias & Vorlaender Ray Starvation
- **Locations:** `scripts/gen_synth_rir_bank.py:319, 357, 429, 470, 501, 545, 582, 622, 655`; `scripts/gen_robot_rir_bank.py:404`.
- **Three coupled ray-tracing issues:**
  1. **Sphere-through-obstacle leakage:** The robot bank inherits v2's `receiver_radius` (`0.30–0.80 m`, i.e., **sphere diameters `0.60–1.60 m`**, `0.92×–2.46×` the entire robot chassis and up to `40×` the `4 cm` `front_linear_bar` mic spacing). In a controlled barrier test (40 cm thick solid wall, mic `1.5 cm` behind wall, distance to lit face `0.415 m`), setting `r = 0.60 m` or `0.80 m` caused the mic sphere to poke through to the lit side and record **non-physical early energy** (`bins[3:6]` rose from `0.0000` at `r ≤ 0.35 m` to `1.15e-3` at `0.60 m` and `1.61e-3` at `0.80 m`).
  2. **Near-wall free-air normalization bias:** Because `libroom` normalizes ray hits by `1 / (π r²)` assuming a full sphere in air, placing a `0.35–0.80 m` sphere `1.5 cm` from a solid chassis embeds ~half the sphere inside solid walls (or outside narrow corridor walls), **attenuating front-side early RT energy by `4.3×` (`-6.3 dB`)** (`2.44e-2` at `r = 0.03 m` vs `5.67e-3` at `r = 0.80 m`).
  3. **Vorlaender ray-hit starvation in large rooms:** `pra`'s own sizing formula (`n_rays_target = 20 * V / (π r² c Δt)`) shows `industrial` drops to **`0.35 hits / 4 ms bin`** (median `1.25`), `workshop_gym` to **`0.82`** (median `2.57`), and `worship_hall` to **`1.64`** (median `3.92`) — causing spiky RT histograms that aggravate C5 (`argmax` lock-on).
  4. **Geometrical-acoustics shadowing caveat (`pra 0.11.0`):** Even after fixing C1 & C2, pure ray/ISM acoustics lacks wave diffraction: a `14 cm` turret casts an infinitely sharp optical shadow at all frequencies (`-31 to -53 dB` direct-window ILD even at `125–500 Hz` where real waves diffract around a 14 cm cylinder with `< 1 dB` loss; see Section 6.4).
- **Fix:** For robot arrays, cap `receiver_radius` to `min(0.20, 0.25 * min_room_dim)` (e.g., `0.15–0.20 m` — small enough not to pierce through a `0.45–0.90 m` chassis while avoiding the `100k+` ray explosion of `r = 0.05 m`) and scale `n_rays` from room volume (`np.clip(int(k_hits * V / (pi * r^2 * c * 0.004)), 4000, 30000)` with `k_hits ≈ 5–10`). Document the geometrical-acoustics optical-shadowing limitation (or apply a mild frequency-dependent diffraction floor / low-pass bypass below `c / (2 * obstacle_width)` if physically realistic low-frequency ILD is desired).

### H3. 6-Band DB Materials Linearly Extrapolate to `α = 0.000` (Perfect Mirror) at 8 & 16 kHz
- **Locations:** `scripts/gen_synth_rir_bank.py:146-147` (`DB_ABSORPTION`), `:226-244` (`make_material`), and `pyroomacoustics.acoustics.BaseOctaveFilterBank.__call__`.
- **Mechanism:** At `fs = 32000 Hz`, `room.octave_bands` has **8 bands** (`125..16000 Hz`). **43 of 91** bundled `DB_ABSORPTION` entries have only **6 bands (`125..4000 Hz`)**. `make_material` clips jittered coeffs to `[0.01, 0.95]` *before* `ShoeBox.__init__` calls `mat.resample(room.octave_bands)`. Inside `pra`, `BaseOctaveFilterBank.__call__` runs `scipy.interpolate.interp1d(log2(freqs), coeffs, fill_value="extrapolate", kind="linear")`, linearly extrapolating the last two bands' slope out to 8 kHz and 16 kHz and clamping only at `[0.0, 1.0]`.
- **Concrete broken materials used by v2 builders:**
  - `db:ceiling_plasterboard` (60% of `residential` ceilings, 30% of `corridor`, 25% of `restaurant` & `worship_hall`): `[..., 0.04, 0.02]` at 2–4 kHz -> **`[0.0, 0.0]` at 8 & 16 kHz**!
  - `db:linoleum_on_concrete` (25% of `corridor` & `classroom` floors, 10% of `office`): `[..., 0.03, 0.02]` -> **`[0.01, 0.0]` at 8 & 16 kHz**!
  - `db:perforated_veneered_chipboard`: `[..., 0.68, 0.35]` -> **`[0.02, 0.0]`**; `db:microperforated_glass_sheets`: `[..., 0.10, 0.05]` -> **`[0.0, 0.0]`**.
  - Upward-sloping 6-band materials clamp to `1.000`: `db:carpet_tufted_9.5mm` (`[0.63, 0.88] -> [1.0, 1.0]`), `db:ceiling_fissured_tile` (`[0.92, 0.99] -> [1.0, 1.0]`), `db:fibre_absorber_2`, `db:studio_curtains`.
- **Empirical hit rate (200 simulated v2 rooms):** Rooms containing at least one wall with `α = 0.000` in an octave band: **`residential` 13/20 (65%)**, **`corridor` 10/20 (50%)**, **`restaurant` 7/20 (35%)**, **`worship_hall` 5/20 (25%)**, **`classroom` 3/20 (15%)**.
- **Fix:** In `make_material`, pad any material whose highest `center_freq < fs / 2` by **nearest-value (flat) extension** of its last band out to `16000 Hz` (or resample explicitly with `np.interp` which clamps endpoints flat instead of extrapolating linearly), and clip to `[0.01, 0.98]` *after* resampling!

### H4. Narrow-Corridor Wall Clipping & Mic-Outside-Room Edge Case
- **Locations:** `scripts/gen_robot_rir_bank.py:409-414` (`margin_r` calculation).
- **Mechanism:** `margin_r = max(min(1.3, room_dim[0]/2 - 0.7, room_dim[1]/2 - 0.55), 0.4)`. In `corridor`, `width ~ U(2.0, 3.5) m`. When `width = 2.0 m`, `margin_r = 0.45 m`, which is **smaller** than both:
  - the rotated chassis half-diagonal `hypot(0.90/2, 0.70/2) = 0.570 m` (clips wall by up to `12.0 cm`!), and
  - a rotated `front_linear_bar` / `perimeter_faces` mic radius `0.90/2 + 0.015 = 0.465 m` (places mic `1.5 cm` **outside** the room!).
- **Empirical evidence (50,000 Monte Carlo corridor draws):** `20` rotated-chassis wall clips (`0.040%`) and `1` mic strictly outside the room (`min_mic_wall = -0.0010 m`, `0.002%`). None occurred in the 211 corridor rooms of `rir_robot_v1_manifest.jsonl` purely by low sample count, but fixing C1 without fixing `margin_r` will generate wall-clipping corridors at scale.
- **Fix:** Sample `(L, W, H, yaw)` *before* sampling `robot_center`, compute exact rotated AABB half-extents `hx = 0.5*(L*|cos yaw| + W*|sin yaw|) + offset + wall_clearance` and `hy = 0.5*(L*|sin yaw| + W*|cos yaw|) + offset + wall_clearance` (with `wall_clearance >= 0.20 m`), and sample `robot_center` inside `[hx, Ld - hx] × [hy, Wd - hy]` (and verify all 4 rotated corners + all mics are strictly inside the room polygon and outside all internal obstacles).

### H5. Missing Source-to-Mic Distance Guards (`gen_synth_rir_bank.py` & `gen_robot_rir_bank.py`)
- **Locations:** `scripts/gen_synth_rir_bank.py:747-761`; `scripts/gen_robot_rir_bank.py:368-386`.
- **Evidence:**
  - `gen_synth_rir_bank.py` draws `mic_pos`, `event_src`, `noise_src` independently with **no distance guard**. Across `10,000` draws/env: `office` min = `0.059 m`, `classroom` min = `0.072 m`, `parking_garage` min = `0.084 m`, `workshop_gym` min = `0.085 m`; `residential` has `0.36% < 0.25 m` and `2.15% < 0.50 m`. Near-zero distance triggers `1/r` blowup in `compute_ism_rir` and extreme DRR spikes.
  - `_sample_outside_chassis` in `gen_robot_rir_bank.py` checks only an unrotated lower-chassis AABB (ignoring `yaw_rad`, turret `z ∈ [H, H + 0.16]`, and mic coordinates) and silently accepts an invalid draw after 12 tries. Across `20,000` residential draws: `min_ev_mic = 0.103 m` (`23` rooms `< 0.25 m`).
- **Fix:** Enforce a strict minimum source-to-mic (and source-to-obstacle/chassis/turret OBB) clearance (e.g., `>= 0.50 m` in indoor rooms, `>= 0.35 m` in compact spaces like small residential/kitchens) via rejection sampling with generous retry budget (`>= 200` tries) and explicit error on failure.

### H6. `outdoor_yard` `0.999` Absorption Creates 59 Ghost Sky Echoes & Unnecessarily Excludes Outdoor Robots
- **Locations:** `scripts/gen_synth_rir_bank.py:136` (`anechoic_sky_open`), `:361-390` (`build_outdoor_yard`); `scripts/gen_robot_rir_bank.py:15-17, 121-123`.
- **Mechanism:** `energy_absorption = 0.999` yields pressure reflection factor `sqrt(1 - 0.999) = 0.03162` (`-30 dB` per bounce). In a `40 × 30 × 20 m` yard with 1 facade (`north`) + asphalt ground, `max_order = 3` ISM generates **59 ghost image sources** off the "open sky" and open sides — **22 of them above `-60 dB`** (max `-45.64 dB` relative to direct path!).
- **Controlled comparison (`40 × 30 × 20 m` yard, `src–mic = 5.02 m`):**

  | Mode & Open-Wall `α` | Ghost Sky Images | Ghost Images `> -60 dB` (max rel dB) | Trimmed RIR Dur | Event DRR | Measured RT60 |
  |---|---:|---|---:|---:|---:|
  | Current ISM (`α = 0.999`) | **59** | **22** (`-45.64 dB`) | `0.161 s` | `16.16 dB` | **`0.248 s`** |
  | Fixed ISM (`α = 1.0`) | **0** | **0** (`-∞`) | `0.075 s` | `16.44 dB` | `0.114 s` |
  | Hybrid RT+ISM (`α = 1.0`) | **0** | **0** (`-∞`) | `0.075 s` | `14.73 dB` | `0.115 s` |

- **Key finding:** Setting `anechoic_sky_open = [1.0]*7` eliminates all 59 ghost echoes, keeps `rt60_theory` finite and error-free, and works cleanly with **`ray_tracing=True`**, meaning semi-outdoor/urban-yard environments *can* support robot arrays and obstacle shadowing directly!

---

## 5. Medium & Low Findings (M1–M5, L1–L4)

### M1. Material Metadata Logging Omits/Misreports Walls in 5 of 10 Builders
- **Locations:** `scripts/gen_synth_rir_bank.py:347-353` (`office`), `:421-425` (`classroom`), `:462-466` (`restaurant`), `:567-578` (`residential`), `:614-618` (`workshop_gym`), `:380-387` (`outdoor_yard`).
- **Details:**
  - `office`: logs only `north` as `"wall"`; `south`/`east`/`west` draw independently from `wall_opts` — **`95.5%`** of rooms have unlogged differing walls.
  - `residential`: logs only `north` as `"wall"`; `south` draws independently, `east` is 40% `db:glass_window` / 60% `gypsum_drywall`, and `west` is hardcoded `db:plasterboard` (`~95%+` mismatch).
  - `classroom`: `east` (`70% gypsum_drywall / 30% db:glass_window`) never logged.
  - `restaurant` (`35% db:glass_window`) and `workshop_gym` (`25% glass_clerestory`): `east` never logged.
  - `outdoor_yard`: omits `"ceiling"` (`anechoic_sky_open`) while logging `"wall"` redundantly with `north/south/east/west`.
- **Fix:** Record all 6 surfaces explicitly (`floor`, `ceiling`, `north`, `south`, `east`, `west`) plus scattering profiles in `rm.used`.

### M2. Circular Channel Subsampling Breaks Spatial Contiguity on `front_linear_bar`
- **Location:** `hlsed/spatial.py:237-240`.
- **Issue:** `idx = [(start + i) % n_mics for i in range(out_channels)]` preserves contiguous neighbors on closed rings (`top_ring_turret`, `perimeter_faces`), but on `front_linear_bar` (`15%` of bank, `247/1,800` rooms) mics `0..N-1` lie along an open line. Wrapping `(N-1) -> 0` selects opposite corners of the bumper.
- **Fix:** Either document this known behavior or store `array_layout` / `is_circular` in the NPZ so linear arrays draw `start ∈ [0, n_mics - out_channels]` without wraparound.

### M3. `room.measure_rt60()[0][0]` Wastes 15–16× Time & Couples Failure to Unused RIRs
- **Locations:** `scripts/gen_robot_rir_bank.py:451-454`, `scripts/gen_synth_rir_bank.py:772-775`.
- **Evidence:** On a 6-mic robot room (18 RIRs), `room.measure_rt60()` takes `0.379 s` (`parking_garage`) / `0.336 s` (`industrial`) vs `0.023 s` / `0.022 s` calling `pra.experimental.measure_rt60(room.rir[0][0], fs=fs)` directly (**15–16× faster**). Also, an exception on `ego_rir` forces the entire room to fall back to `rt60_theory("sabine")`.
- **Fix:** Call `pra.experimental.measure_rt60(room.rir[m][0], fs=fs, decay_db=30)` (or median across mics for `source 0`) directly; `decay_db=30` (T30) is also much more resilient than `decay_db=60` on finite ray-traced tails.

### M4. `gen_synth_rir_bank.py` `write_summary` Clobbers `summary.csv` on Resumed Runs
- **Location:** `scripts/gen_synth_rir_bank.py:951, 969, 988-989`.
- **Issue:** `rows` collects only newly generated tasks from the current run; on resume, `write_summary(rows, args.out_dir)` overwrites `summary.csv` omitting all `skipped` rooms.
- **Fix:** Re-read the full `manifest.jsonl` before calling `write_summary` (matching `gen_robot_rir_bank.py:658-665`).

### M5. Tight 6 ms Direct Window in `process_n_ch_rir`
- **Location:** `scripts/gen_robot_rir_bank.py:354-356`.
- **Issue:** Max chassis diagonal (`1.17 m`) has `3.41 ms` cross-array propagation delay; adding a `1.25 ms` pre-ringing pad (C5 fix) reaches `4.66 ms`, leaving `< 1.4 ms` for the farthest mic's direct pulse inside a `6 ms` window.
- **Fix:** Use an `8–10 ms` window (anchored to `t_min`, or compute direct energy over `[t_m - 1 ms, t_m + 5 ms]` per mic `m` so all mics receive identical direct-window integration regardless of propagation delay).

### L1–L4. Low-Severity Hygiene & Documentation Findings
- **L1 (`scripts/gen_synth_rir_bank.py:318, 500, 544, 621`):** `pra.ShoeBox(..., ray_tracing=True)` emits `UserWarning: The number of rays ... > 100000` on large rooms before `set_ray_tracing(...)` runs. Verified that `ShoeBox(..., ray_tracing=False)` + `room.set_ray_tracing(...)` produces bit-identical RIRs (`max_abs_diff = 0.0`) with zero warnings.
- **L2 (`scripts/gen_robot_envs_visual.py:250-271, 361-371`):** Renders chassis/turret rotated by `yaw_deg` (hiding C1), and sets `inset_r = max(0.9*max(L,W), 0.55*max(Ld,Wd)*0.35)` — yielding a `23 m × 23 m` "robot detail" inset in a `60 m` garage.
- **L3 (`scripts/gen_synth_rir_bank.py:154-195, 302, 526`; `scripts/gen_robot_rir_bank.py:284`):** `DEFAULT_ROLE_POOLS` and `DB_SCATTER_KEYS` are unused dead code; `rng.choice` stores `np.str_` in `rm.used`; `top_ring_turret` `ring_radius = 0.75 * turret_w` leaves only `4.3 mm` clearance to the square turret's `45°` corner (`0.7071 * turret_w`). Recommend `ring_radius >= turret_w * 0.85`.
- **L4 (`scripts/gen_robot_rir_bank.py:61-63, 554-556, 583-584`):** Docstrings state ISM sees only the shoebox; in reality `_inject_walls_into_engine` builds a polygonal `libroom.Room` where ISM *does* compute obstacle visibility and (once C2 is fixed) obstacle reflections.

---

## 6. Quantitative Reference Tables

### 6.1 Single-Mic v2 Builders (`scripts/gen_synth_rir_bank.py`, 20 Seeds × 10 Envs = 200 Rooms, 32 kHz)
*Key takeaway: Empty hard rooms (`industrial`, `parking_garage`, `worship_hall`, `corridor`, `workshop_gym`) overshoot realistic RT60s by 2–4×, hit the 10 s truncation cap (`T10s`) up to 95% of the time, suffer 0.000-absorption 8/16 kHz extrapolation (`0abs`) up to 65% of the time, and lose direct paths by 55–125 ms under `argmax` onset slicing.*

| Env | Meas RT60 (min / p50 / max, s) | Sabine p50 (s) | Eyring p50 (s) | Meas / Eyring | DRR p50 (min / max, dB) | Dur p50 / max (s) | `T10s` (/20) | `0abs` (/20) | Onset Err p90 / max (ms) | Pre-Ring Lost p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `industrial` | `4.69 / 9.20 / 22.82` | `9.41` | `9.25` | `1.00` | `-13.4 (-19.6 / 2.3)` | `6.04 / 9.98` | **15** | `0` | **`62.89 / 76.97`** | `3.5%` |
| `office` | `0.35 / 0.59 / 1.32` | `0.54` | `0.48` | `1.19` | `-4.4 (-8.6 / 5.8)` | `0.48 / 0.92` | `0` | `0` | `5.54 / 14.46` | `3.8%` |
| `outdoor_yard` | `0.22 / 0.32 / 0.90` | `1.30` | `0.91` | `0.42` | `3.2 (-3.1 / 22.0)` | `0.23 / 0.44` | `0` | `0` | `1.58 / 3.83` | `12.4%` |
| `classroom` | `0.38 / 0.58 / 2.25` | `0.55` | `0.49` | `1.12` | `-1.9 (-15.8 / 5.0)` | `0.42 / 2.08` | `0` | **3** | `0.02 / 11.57` | `5.0%` |
| `restaurant` | `0.60 / 1.24 / 3.47` | `1.13` | `1.07` | `1.10` | `-7.0 (-16.8 / 7.0)` | `0.90 / 2.78` | `0` | **7** | `0.46 / 25.86` | `4.0%` |
| `parking_garage` | `4.48 / 12.10 / 14.43` | `13.34` | `13.27` | `0.91` | `-16.3 (-20.6 / -3.0)` | `8.06 / 9.90` | **19** | `0` | **`55.43 / 116.18`** | `10.6%` |
| `worship_hall` | `4.07 / 8.10 / 11.88` | `8.27` | `8.14` | `0.99` | `-13.6 (-20.4 / -3.8)` | `5.84 / 9.74` | **18** | **5** | `0.22 / 30.00` | `1.6%` |
| `residential` | `0.37 / 0.61 / 1.53` | `0.62` | `0.58` | `1.09` | `-6.9 (-13.0 / 2.1)` | `0.52 / 1.30` | `0` | **13** | `2.74 / 44.26` | `4.3%` |
| `workshop_gym` | `0.68 / 3.41 / 15.38` | `3.37` | `3.25` | `1.04` | `-9.8 (-19.2 / -0.2)` | `2.39 / 9.53` | **4** | `0` | `2.08 / 43.36` | `4.2%` |
| `corridor` | `2.09 / 5.46 / 9.47` | `5.31` | `5.27` | `1.04` | `-14.1 (-17.3 / -5.5)` | `3.33 / 7.60` | **5** | **10** | **`85.51 / 125.60`** | **`16.5%`** |

### 6.2 Shipped Robot Manifest (`data/rir_robot_v1_manifest.jsonl`, 1,800 Rooms)
*Key takeaway: `ego_rir` duration stays pinned at `0.21–0.28 s` regardless of room RT60 (proving C3 sealed-box trapping), while 21.6% of rooms exceed `8 s` RT60 and `6.2%` of trimmed event RIRs clip at the `10 s` cap.*

| Env | N | RT60 min (s) | RT60 p50 (s) | RT60 p90 (s) | RT60 max (s) | `ev_len` p50 (s) | `ev_len` max (s) | `ego_len` p50 (s) | `ev ≥ 9.5 s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `classroom` | 172 | `0.380` | `0.576` | `0.818` | `2.699` | `0.440` | `2.380` | `0.243` | 0 |
| `corridor` | 211 | `1.830` | `4.334` | `6.981` | `9.726` | `2.857` | `8.270` | `0.273` | 0 |
| `industrial` | 196 | `2.814` | `8.192` | `14.970` | **`22.636`** | `5.501` | `10.058` | `0.276` | **30** |
| `office` | 183 | `0.348` | `0.567` | `0.718` | `1.142` | `0.450` | `0.943` | `0.231` | 0 |
| `parking_garage` | 214 | `3.566` | `12.130` | `14.060` | **`15.869`** | `8.368` | `9.964` | `0.278` | **66** |
| `residential` | 205 | `0.325` | `0.657` | `1.406` | `1.707` | `0.513` | `1.480` | `0.205` | 0 |
| `restaurant` | 197 | `0.447` | `1.173` | `2.780` | `4.360` | `0.908` | `3.791` | `0.240` | 0 |
| `workshop_gym` | 208 | `0.761` | `3.611` | `7.715` | **`20.568`** | `2.899` | `9.998` | `0.259` | **11** |
| `worship_hall` | 214 | `2.504` | `6.631` | `10.514` | `13.228` | `4.751` | `9.892` | `0.266` | **5** |

### 6.3 Robot Geometry Collision Audit (Manifest + Live 135-Room Sim + High-N Monte Carlo)
*Key takeaway: 1 in 3 rooms in `data/rir_robot_v1` (83.3% of `perimeter_faces`) has microphones inside the simulated chassis.*

| Check | Dataset / Sample | Observed Rate | Worst-Case Severity |
|---|---|---:|---|
| Mic inside simulated (unrotated) chassis — all layouts | Manifest (`N = 1,800`) | **598 / 1,800 (33.2%)** | `1,407` mics trapped, up to `7.5+ cm` deep |
| Mic inside simulated chassis — `perimeter_faces` | Manifest (`N = 551`) | **459 / 551 (83.3%)** | `robot_00002`: 3/7 mics inside box |
| Mic inside simulated chassis — `front_linear_bar` | Manifest (`N = 247`) | **139 / 247 (56.3%)** | `robot_00000`: 2/2 mics inside box |
| Side-mounted mics floating `> 5 cm` off chassis | Manifest (`N = 1,800`) | **`1,349` mics** | Intended offset `1.5 cm` |
| `ego_src` has ISM paths (only to trapped mics!) | Live robot sim (`N = 135`) | **42 / 135 (31.1%)** | `ego_ILD` span up to **`58.1 dB`** |
| Rotated chassis clips narrow corridor walls | Monte Carlo (`N = 50,000`) | **20 / 50,000 (0.040%)** | Fails when `width ≈ 2.0 m` (`margin_r = 0.45 m`) |
| Mic outside narrow corridor walls | Monte Carlo (`N = 50,000`) | **1 / 50,000 (0.002%)** | `min_mic_wall = -0.001 m` |
| `event_src` `< 0.25 m` from mic (v2 residential / robot res.) | MC (`10k` / `20k`) | `0.36%` / `0.115%` | v2 `office` min `0.059 m`; robot min `0.103 m` |

### 6.4 Controlled Chassis/Turret Shadowing, ILD & ITD A/B Test (`10 × 8 × 3 m` Office, `yaw = 75°`, `4` Mics)
*Key takeaway: Fixing rotation & normals restores true directional shadowing (e.g., `front_linear_bar` facing away drops `dir_vis` from `[1,1,1,1]` to `[0,0,0,0]`), unshadowed GCC-PHAT ITDs remain accurate within `0–14 μs`, and optical shadowing produces `-31 to -53 dB` direct ILDs while large `r = 0.35 m` leaks early RT energy across the chassis compared to `r = 0.05–0.10 m`.*

| Layout & Source | Config | `dir_vis` | `tot_vis` | Direct-6 ms ILD (dB) | Total ILD (dB) | Peak Spread (ms) | GCC-PHAT ITD Err (μs) |
|---|---|---|---:|---|---|---:|---|
| `perimeter_faces` | `A: no chassis (r=0.35)` | `[1,1,1,1]` | `[63,63,63,63]` | `[-1.4, -1.2, -1.5, 0.0]` | `[-0.6, -0.6, -0.8, 0.0]` | `1.47` | `[0, 8, 3, 0]` |
| (`src` at `+X` side) | `B: current buggy (r=0.35)` | `[1,0,1,0]` | `[37,0,37,0]` | `[-0.1, -10.9, 0.0, -15.5]` | `[-0.6, -0.6, 0.0, -0.1]` | `6.81` | `[1125, 5430, 1122, 0]` |
| | `C: fixed rot+norm (r=0.35)` | `[1,0,0,1]` | `[44,21,31,54]` | `[0.0, -32.9, -26.7, -1.0]` | `[0.0, -9.4, -7.6, -0.4]` | `35.81` | `[0, 1226, 784, 0]` |
| | `D: fixed rot+norm (r=0.10)` | `[1,0,0,1]` | `[44,21,31,54]` | `[0.0, -35.7, -29.5, -1.4]` | `[0.0, -9.8, -5.9, 0.0]` | `35.81` | `[0, 2101, 28, 0]` |
| | `E: fixed rot+norm (r=0.05)` | `[1,0,0,1]` | `[44,21,31,54]` | `[0.0, -52.9, -39.1, -0.2]` | `[0.0, -12.2, -8.8, -0.1]` | `35.81` | `[0, 742, 1653, 0]` |
| `top_ring_turret` | `A: no chassis (r=0.35)` | `[1,1,1,1]` | `[63,63,63,63]` | `[0.0, -0.8, -1.6, -1.0]` | `[0.0, -0.4, -0.6, 0.0]` | `1.03` | `[8, 14, 2, 0]` |
| (`src` at `+X` side) | `B: current buggy (r=0.35)` | `[1,0,1,1]` | `[39,33,34,33]` | `[-1.1, -13.4, -0.5, 0.0]` | `[-0.5, -2.6, -0.8, 0.0]` | `16.09` | `[8, 549, 2, 0]` |
| | `C: fixed rot+norm (r=0.35)` | `[1,0,1,1]` | `[45,41,36,44]` | `[-3.3, -34.7, -3.1, 0.0]` | `[-2.1, -5.4, -2.5, 0.0]` | `16.09` | `[8, 1795, 2, 0]` |
| | `D: fixed rot+norm (r=0.10)` | `[1,0,1,1]` | `[45,41,36,44]` | `[-1.3, -31.5, -1.1, 0.0]` | `[-1.5, -6.4, -2.7, 0.0]` | `15.69` | `[8, 1795, 2, 0]` |
| `front_linear_bar` | `B: current buggy (r=0.35)` | `[1,1,1,1]` | `[40,37,37,38]` | `[-3.3, -1.6, 0.0, 0.0]` | `[-1.3, -0.7, 0.0, -0.1]` | `0.97` | `[9, 6, 12, 0]` |
| (`src` BEHIND bar!) | `C: fixed rot+norm (r=0.35)` | **`[0,0,0,0]`** | `[31,31,31,31]` | `[-3.2, -4.2, 0.0, -0.5]` | `[0.0, -0.8, -0.7, -0.1]` | `0.69` | `[9, 25, 12, 0]` |
| | `D: fixed rot+norm (r=0.10)` | **`[0,0,0,0]`** | `[31,31,31,31]` | `[-5.4, -3.9, -0.6, 0.0]` | `[-0.5, -0.5, -0.6, 0.0]` | `0.69` | `[9, 25, 12, 0]` |

### 6.5 Vorlaender Ray-Hit Density (`hits / 4 ms bin`, Target = `20`) & Receiver Diameter vs Robot
*Key takeaway: Large rooms are severely ray-starved (`0.35–1.64 hits/bin`) even while their `receiver_radius` spheres are `1.1×–2.5×` wider than the entire robot.*

| Env | `n_rays` | `receiver_radius` (m) | `2 × r` vs `0.65 m` Robot | `V` min / mid / max (`m³`) | Hits / 4 ms Bin (min / mid / max) |
|---|---:|---:|---:|---:|---:|
| `industrial` | `7,000` | `0.60` | `1.20 m (1.85×)` | `900 / 8,662 / 30,800` | **`0.35 / 1.25`** `/ 12.07` |
| `office` | `4,000` | `0.35` | `0.70 m (1.08×)` | `26 / 288 / 958` | `2.21 / 7.34 / 80.46` |
| `classroom` | `3,500` | `0.35` | `0.70 m (1.08×)` | `100 / 218 / 398` | `4.65 / 8.50 / 18.46` |
| `restaurant` | `5,000` | `0.45` | `0.90 m (1.38×)` | `134 / 548 / 1,386` | `3.15 / 7.97 / 32.47` |
| `parking_garage` | `9,000` | `0.70` | `1.40 m (2.15×)` | `720 / 2,678 / 6,480` | `2.93 / 7.10 / 26.40` |
| `worship_hall` | `12,000` | `0.80` | `1.60 m (2.46×)` | `2,464 / 8,442 / 20,160` | **`1.64 / 3.92`** `/ 13.43` |
| `residential` | `2,500` | `0.30` | `0.60 m (0.92×)` | `25 / 57 / 104` | `9.33 / 17.05 / 38.48` |
| `workshop_gym` | `6,000` | `0.50` | `1.00 m (1.54×)` | `384 / 2,520 / 7,875` | **`0.82 / 2.57`** `/ 16.84` |
| `corridor` | `4,000` | `0.40` | `0.80 m (1.23×)` | `75 / 235 / 504` | `5.47 / 11.73 / 36.78` |

---

## 7. Concrete Fix Checklist for `@env-builder` & Verification Criteria for `@verifier`

1. **Oriented boxes + inward normals (C1, C2):** Build chassis, turret, and all solid 3D obstacles with `yaw_rad` rotation and **inward-into-solid normals** (`dot(normal, center - box_center) < 0`). Assert in tests that `room.room_engine.contains(mic)` is `True` for all mics and `False` for box interiors.
2. **Raised chassis ground clearance + open-air ego source (C3):** Lift chassis to `z0 ∈ [0.05, 0.10] m` (`skip_bottom=False`, bottom face included with inward `+Z` normal) and place `ego_src` in the open air gap under the robot (`z ∈ [0.02, z0 - 0.01] m`) or on an exterior vent. Assert `ego_rir` duration scales with room RT60 (not stuck at `~0.25 s`).
3. **Shared per-robot cavity/mesh filter bank (C4):** Sample one `(N,)` set of `(f_res, Q, gain, cutoff)` filters per robot and apply it identically to `event_rir`, `noise_rir`, and `ego_rir`. Assert `H_event == H_noise == H_ego` per channel.
4. **Geometric onset alignment + pre-ringing preservation (C5, M5):** Trim at `max(0, int(round(t_min * fs)))` (keeping full `fdl2 = 40`-sample pre-ringing before the direct peak) instead of `argmax(abs)`; widen direct-RMS window to `8–10 ms`. Assert `|direct_peak_sample - fdl2| <= 2` on unshadowed paths.
5. **Flat high-frequency band extension before clipping (H3):** Pad 6-band/7-band materials flat to `16 kHz` before `pra.Material.resample`, then clip to `[0.01, 0.98]`. Assert `min(w.absorption) >= 0.01` across all non-open walls and all 8 octave bands at `32 kHz`.
6. **Realistic RT60 calibration + dynamic `time_thres` + volume-scaled RT params (H1, H2, L1):** Calibrate material pools/obstacles so measured RT60s stay in realistic real-world ranges; cap robot `receiver_radius <= 0.20 m`; scale `n_rays` with volume; set `time_thres = max(10.0, min(20.0, 1.5 * rt60_sabine))`; initialize `ShoeBox(..., ray_tracing=False)` before `set_ray_tracing(...)`.
7. **Polygon/OBB-aware placement & min distances (H4, H5):** Compute exact rotated chassis/mic bounding margins before placing robot (zero wall/obstacle clipping even in `2.0 m` corridors); enforce minimum source-to-mic & source-to-obstacle distances (`>= 0.50 m`, or `>= 0.35 m` in compact rooms).
8. **True anechoic open sky (`α = 1.0`) + semi-outdoor hybrid RT (H6):** Replace `0.999` with `1.0` for open sky/portals; enable hybrid RT+ISM so semi-outdoor environments support robot arrays with zero ghost sky echoes.
9. **Metadata, RT60 efficiency & resume integrity (M1, M3, M4, L3, L4):** Log all 6 walls in `materials`; compute RT60 on event path only (`measure_rt60(rir, fs=fs, decay_db=30)`); re-read full `manifest.jsonl` before `write_summary`; enforce `ring_radius >= 0.85 * turret_w`; update stale ISM-obstacle docstrings.
