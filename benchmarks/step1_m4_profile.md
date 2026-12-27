# hl-rir Backend Profile — `step1_m4`

- **Date**: 2026-12-27 08:17:36 PST
- **Git commit**: `37e6b18-dirty`
- **Host**: `Darwin 25.5.0 (arm64)` | **CPU**: Apple M4 | **GPU**: none (CPU-only host)
- **Python**: `3.12.11` | **pyroomacoustics**: `0.11.1` | **warp**: `not-installed`
- **Sample rate**: `32000 Hz` | **Timed runs**: `3` (after `1` warmup)

## Timing & Throughput (Median ms)

| Case | Backend | Walls | CAD Tris | Rays | r_recv (m) | Build | Pack | BVH | ISM | RT | Synth | Total (ms) | M rays/s | RSS (MB) | VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shoebox_parity` | `libroom` | 6 | 0 | 50,000 | 0.300 | 0.2 | 0.5 | 0.0 | 0.0 | 136.6 | 1.2 | **138.0** | 0.366 | 146.6 | 0.0 |
| `kitchen_g1` | `libroom` | 1028 | 393,270 | 4,358 | 0.090 | 347.0 | 5.5 | 0.0 | 125.4 | 769.0 | 196.0 | **1437.7** | 0.023 | 347.3 | 0.0 |
| `apt_g1_dir` | `libroom` | 1156 | 393,270 | 10,000 | 0.090 | 369.4 | 14.4 | 0.0 | 154.1 | 1914.3 | 201.9 | **2645.8** | 0.021 | 413.3 | 0.0 |
| `warehouse_g1` | `libroom` | 1040 | 393,270 | 25,000 | 0.090 | 346.6 | 6.3 | 0.0 | 123.3 | 3069.4 | 529.0 | **4069.5** | 0.033 | 468.5 | 0.0 |
| `canyon_g1` | `libroom` | 1072 | 393,270 | 30,000 | 0.090 | 340.7 | 8.5 | 0.0 | 129.0 | 138.9 | 216.5 | **825.0** | 0.864 | 468.5 | 0.0 |
| `g1_shadow_ild` | `libroom` | 1022 | 393,270 | 25,000 | 0.090 | 308.7 | 5.1 | 0.0 | 31.6 | 291.2 | 77.4 | **709.3** | 0.086 | 468.5 | 0.0 |

## Acoustic Quality & Parity Metrics

| Case | Backend | RT60 (s) | DRR (dB) | ILD (dB) | Direct E (vs 1/d²) | ITD m1-m0 (samp) | Dead/NaN | vs Baseline (Speedup / RT60% / DRR Δ / EDC RMS) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `shoebox_parity` | `libroom` | 0.534 | -9.37 | — | 0.11260 (+1.34%) | — | 0/0 | 1.05x / +0.00% / +0.00 dB / 0.00 dB |
| `kitchen_g1` | `libroom` | 0.620 | -6.04 | 2.79 | — | 1 | 0/0 | 0.95x / +0.00% / +0.00 dB / 0.00 dB |
| `apt_g1_dir` | `libroom` | 0.571 | -3.57 | 1.73 | — | 732 | 0/0 | 0.97x / +0.00% / +0.00 dB / 0.00 dB |
| `warehouse_g1` | `libroom` | 2.591 | -30.28 | 4.46 | — | 991 | 0/0 | 1.00x / +0.00% / +0.00 dB / 0.00 dB |
| `canyon_g1` | `libroom` | 1.134 | -8.70 | 3.07 | — | -98 | 0/0 | 1.01x / +0.00% / +0.00 dB / 0.00 dB |
| `g1_shadow_ild` | `libroom` | 1.071 | 4.92 | 5.76 | — | 11 | 0/0 | 1.01x / +0.00% / +0.00 dB / 0.00 dB |
