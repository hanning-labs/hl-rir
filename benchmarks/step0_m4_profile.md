# hl-rir Backend Profile — `step0_m4`

- **Date**: 2026-12-27 08:07:42 PST
- **Git commit**: `a8a5452`
- **Host**: `Darwin 25.5.0 (arm64)` | **CPU**: Apple M4 | **GPU**: none (CPU-only host)
- **Python**: `3.12.11` | **pyroomacoustics**: `0.11.1` | **warp**: `not-installed`
- **Sample rate**: `32000 Hz` | **Timed runs**: `3` (after `1` warmup)

## Timing & Throughput (Median ms)

| Case | Backend | Walls | CAD Tris | Rays | r_recv (m) | Build | Pack | BVH | ISM | RT | Synth | Total (ms) | M rays/s | RSS (MB) | VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shoebox_parity` | `libroom` | 6 | 0 | 50,000 | 0.300 | 0.3 | 0.0 | 0.0 | 0.0 | 142.7 | 1.3 | **144.7** | 0.350 | 145.7 | 0.0 |
| `kitchen_g1` | `libroom` | 1028 | 393,270 | 4,358 | 0.090 | 346.4 | 0.0 | 0.0 | 116.1 | 718.9 | 185.1 | **1365.9** | 0.024 | 326.8 | 0.0 |
| `apt_g1_dir` | `libroom` | 1156 | 393,270 | 10,000 | 0.090 | 369.8 | 0.0 | 0.0 | 150.5 | 1843.3 | 192.7 | **2560.5** | 0.022 | 388.2 | 0.0 |
| `warehouse_g1` | `libroom` | 1040 | 393,270 | 25,000 | 0.090 | 356.9 | 0.0 | 0.0 | 126.0 | 3045.4 | 521.0 | **4080.1** | 0.033 | 443.5 | 0.0 |
| `canyon_g1` | `libroom` | 1072 | 393,270 | 30,000 | 0.090 | 350.1 | 0.0 | 0.0 | 132.5 | 138.1 | 215.3 | **836.1** | 0.869 | 443.5 | 0.0 |
| `g1_shadow_ild` | `libroom` | 1022 | 393,270 | 25,000 | 0.090 | 315.8 | 0.0 | 0.0 | 31.7 | 291.0 | 77.0 | **716.2** | 0.086 | 443.5 | 0.0 |

## Acoustic Quality & Parity Metrics

| Case | Backend | RT60 (s) | DRR (dB) | ILD (dB) | Direct E (vs 1/d²) | ITD m1-m0 (samp) | Dead/NaN | vs Baseline (Speedup / RT60% / DRR Δ / EDC RMS) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `shoebox_parity` | `libroom` | 0.534 | -9.37 | — | 0.11260 (+1.34%) | — | 0/0 | baseline |
| `kitchen_g1` | `libroom` | 0.620 | -6.04 | 2.79 | — | 1 | 0/0 | baseline |
| `apt_g1_dir` | `libroom` | 0.571 | -3.57 | 1.73 | — | 732 | 0/0 | baseline |
| `warehouse_g1` | `libroom` | 2.591 | -30.28 | 4.46 | — | 991 | 0/0 | baseline |
| `canyon_g1` | `libroom` | 1.134 | -8.70 | 3.07 | — | -98 | 0/0 | baseline |
| `g1_shadow_ild` | `libroom` | 1.071 | 4.92 | 5.76 | — | 11 | 0/0 | baseline |
