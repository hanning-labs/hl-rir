# hl-rir Backend Profile — `step5_m4`

- **Date**: 2026-12-30 16:00:00 PST
- **Git commit**: `d19751b-dirty`
- **Host**: `Darwin 25.5.0 (arm64)` | **CPU**: Apple M4 | **GPU**: none (CPU-only host)
- **Python**: `3.12.11` | **pyroomacoustics**: `0.11.1` | **warp**: `1.20.1`
- **Sample rate**: `32000 Hz` | **Timed runs**: `3` (after `1` warmup)

## Timing & Throughput (Median ms)

| Case | Backend | Walls | CAD Tris | Rays | r_recv (m) | Build | Pack | BVH | ISM | RT | Synth | Total (ms) | M rays/s | RSS (MB) | VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shoebox_parity` | `warp-cpu` | 12 | 0 | 50,000 | 0.300 | 0.2 | 0.6 | 0.1 | 0.0 | 552.8 | 1.3 | **555.0** | 0.090 | 186.0 | 0.0 |
| `kitchen_g1` | `warp-cpu` | 84 | 393,270 | 4,360 | 0.090 | 64.4 | 3.5 | 0.2 | 7.7 | 6074.6 | 194.6 | **6345.0** | 0.003 | 439.7 | 0.0 |
| `apt_g1_dir` | `warp-cpu` | 368 | 393,270 | 10,000 | 0.090 | 77.8 | 12.7 | 0.2 | 17.3 | 7858.6 | 172.9 | **8139.6** | 0.005 | 444.8 | 0.0 |
| `warehouse_g1` | `warp-cpu` | 108 | 393,270 | 25,000 | 0.090 | 66.5 | 4.3 | 0.2 | 14.7 | 21794.9 | 519.7 | **22400.8** | 0.005 | 499.1 | 0.0 |
| `canyon_g1` | `warp-cpu` | 188 | 393,270 | 30,000 | 0.090 | 67.6 | 6.6 | 0.2 | 17.1 | 1169.8 | 206.1 | **1468.2** | 0.103 | 499.1 | 0.0 |
| `g1_shadow_ild` | `warp-cpu` | 72 | 393,270 | 25,000 | 0.090 | 38.0 | 3.0 | 0.2 | 3.6 | 1938.5 | 72.9 | **2056.0** | 0.013 | 499.1 | 0.0 |

## Acoustic Quality & Parity Metrics

| Case | Backend | RT60 (s) | DRR (dB) | ILD (dB) | Direct E (vs 1/d²) | ITD m1-m0 (samp) | Dead/NaN | vs Baseline (Speedup / RT60% / DRR Δ / EDC RMS) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `shoebox_parity` | `warp-cpu` | 0.532 | -7.70 | — | 0.11289 (+1.60%) | — | 0/0 | 0.26x / -0.32% / +1.67 dB / 0.19 dB |
| `kitchen_g1` | `warp-cpu` | 0.580 | -7.02 | 2.79 | — | -103 | 0/0 | 0.22x / -6.45% / -0.98 dB / 1.27 dB |
| `apt_g1_dir` | `warp-cpu` | 0.524 | -5.40 | 3.10 | — | 586 | 0/0 | 0.31x / -8.26% / -1.83 dB / 1.85 dB |
| `warehouse_g1` | `warp-cpu` | 2.561 | -23.86 | 2.56 | — | -1751 | 0/0 | 0.18x / -1.16% / +6.42 dB / 4.82 dB |
| `canyon_g1` | `warp-cpu` | 1.297 | -5.99 | 3.97 | — | 5 | 0/0 | 0.57x / +14.42% / +2.71 dB / 9.34 dB |
| `g1_shadow_ild` | `warp-cpu` | 0.846 | 5.47 | 8.59 | — | 12 | 0/0 | 0.35x / -20.99% / +0.55 dB / 7.07 dB |
