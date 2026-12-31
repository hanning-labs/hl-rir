# hl-rir Backend Profile — `step5_3090_100k`

- **Date**: 2026-12-30 18:04:03 PST
- **Git commit**: `6b8b06b-dirty`
- **Host**: `Linux 6.18.7-76061807-generic (x86_64)` | **CPU**: AMD Ryzen 5 9600X 6-Core Processor | **GPU**: NVIDIA GeForce RTX 3090, 24576 MiB
- **Python**: `3.12.3` | **pyroomacoustics**: `0.11.1` | **warp**: `1.20.1`
- **Sample rate**: `32000 Hz` | **Timed runs**: `3` (after `1` warmup)

## Timing & Throughput (Median ms)

| Case | Backend | Walls | CAD Tris | Rays | r_recv (m) | Build | Pack | BVH | ISM | RT | Synth | Total (ms) | M rays/s | RSS (MB) | VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shoebox_parity` | `warp-gpu` | 12 | 0 | 100,000 | 0.050 | 0.2 | 0.6 | 0.3 | 0.0 | 4.2 | 1.2 | **6.6** | 23.607 | 466.9 | 1.5 |
| `kitchen_g1` | `warp-gpu` | 84 | 393,270 | 100,000 | 0.050 | 112.8 | 3.8 | 1.4 | 9.3 | 3978.3 | 165.1 | **4267.8** | 0.101 | 608.4 | 78.1 |
| `apt_g1_dir` | `warp-gpu` | 368 | 393,270 | 100,000 | 0.050 | 129.8 | 14.1 | 1.4 | 19.4 | 2133.9 | 168.7 | **2465.9** | 0.187 | 608.4 | 78.1 |
| `warehouse_g1` | `warp-gpu` | 108 | 393,270 | 100,000 | 0.050 | 114.5 | 4.8 | 1.4 | 13.1 | 2276.6 | 451.7 | **2861.4** | 0.176 | 628.4 | 78.1 |
| `canyon_g1` | `warp-gpu` | 188 | 393,270 | 100,000 | 0.050 | 116.2 | 7.4 | 1.4 | 15.2 | 264.1 | 195.6 | **600.6** | 1.515 | 628.4 | 78.1 |
| `g1_shadow_ild` | `warp-gpu` | 72 | 393,270 | 100,000 | 0.050 | 72.5 | 3.3 | 1.4 | 3.2 | 246.8 | 67.0 | **393.6** | 0.405 | 628.4 | 78.1 |

## Acoustic Quality & Parity Metrics

| Case | Backend | RT60 (s) | DRR (dB) | ILD (dB) | Direct E (vs 1/d²) | ITD m1-m0 (samp) | Dead/NaN | vs Baseline (Speedup / RT60% / DRR Δ / EDC RMS) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `shoebox_parity` | `warp-gpu` | 0.520 | -9.24 | — | 0.11200 (+0.80%) | — | 0/0 | 27.34x / -2.44% / +1.60 dB / 0.84 dB |
| `kitchen_g1` | `warp-gpu` | 0.623 | -8.67 | 2.18 | — | -103 | 0/0 | 0.59x / -2.11% / -1.60 dB / 0.81 dB |
| `apt_g1_dir` | `warp-gpu` | 0.572 | -5.45 | 2.37 | — | 645 | 0/0 | 1.90x / +1.87% / -0.11 dB / 2.77 dB |
| `warehouse_g1` | `warp-gpu` | 2.349 | -26.79 | 3.44 | — | -2950 | 0/0 | 3.32x / -3.06% / -0.27 dB / 2.74 dB |
| `canyon_g1` | `warp-gpu` | 1.317 | -7.80 | 4.11 | — | -179 | 0/0 | 1.76x / +20.06% / +2.03 dB / 3.01 dB |
| `g1_shadow_ild` | `warp-gpu` | 1.022 | 2.67 | 6.75 | — | 12 | 0/0 | 3.09x / +3.19% / -0.78 dB / 4.82 dB |
