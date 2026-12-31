# hl-rir Backend Profile — `step0_3090`

- **Date**: 2026-12-30 17:58:08 PST
- **Git commit**: `d19751b-dirty`
- **Host**: `Linux 6.18.7-76061807-generic (x86_64)` | **CPU**: AMD Ryzen 5 9600X 6-Core Processor | **GPU**: NVIDIA GeForce RTX 3090, 24576 MiB
- **Python**: `3.12.3` | **pyroomacoustics**: `0.11.1` | **warp**: `1.20.1`
- **Sample rate**: `32000 Hz` | **Timed runs**: `3` (after `1` warmup)

## Timing & Throughput (Median ms)

| Case | Backend | Walls | CAD Tris | Rays | r_recv (m) | Build | Pack | BVH | ISM | RT | Synth | Total (ms) | M rays/s | RSS (MB) | VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shoebox_parity` | `libroom` | 6 | 0 | 50,000 | 0.300 | 0.2 | 0.6 | 0.0 | 0.0 | 177.9 | 1.2 | **179.3** | 0.281 | 168.1 | 0.0 |
| `kitchen_g1` | `libroom` | 1028 | 393,270 | 4,358 | 0.090 | 400.7 | 6.4 | 0.0 | 132.7 | 1821.1 | 171.9 | **2526.3** | 0.010 | 310.4 | 0.0 |
| `apt_g1_dir` | `libroom` | 1156 | 393,270 | 10,000 | 0.090 | 419.3 | 17.2 | 0.0 | 166.7 | 3911.0 | 179.2 | **4675.0** | 0.010 | 315.5 | 0.0 |
| `warehouse_g1` | `libroom` | 1040 | 393,270 | 25,000 | 0.090 | 402.5 | 7.5 | 0.0 | 134.7 | 8497.3 | 468.0 | **9504.8** | 0.012 | 322.5 | 0.0 |
| `canyon_g1` | `libroom` | 1072 | 393,270 | 30,000 | 0.090 | 398.8 | 10.4 | 0.0 | 141.1 | 325.2 | 194.9 | **1060.0** | 0.369 | 322.5 | 0.0 |
| `g1_shadow_ild` | `libroom` | 1022 | 393,270 | 25,000 | 0.090 | 351.9 | 6.2 | 0.0 | 31.9 | 766.1 | 70.2 | **1218.3** | 0.033 | 322.5 | 0.0 |

## Acoustic Quality & Parity Metrics

| Case | Backend | RT60 (s) | DRR (dB) | ILD (dB) | Direct E (vs 1/d²) | ITD m1-m0 (samp) | Dead/NaN | vs Baseline (Speedup / RT60% / DRR Δ / EDC RMS) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `shoebox_parity` | `libroom` | 0.533 | -10.84 | — | 0.11260 (+1.34%) | — | 0/0 | baseline |
| `kitchen_g1` | `libroom` | 0.636 | -7.07 | 3.07 | — | -103 | 0/0 | baseline |
| `apt_g1_dir` | `libroom` | 0.562 | -5.34 | 3.13 | — | 605 | 0/0 | baseline |
| `warehouse_g1` | `libroom` | 2.423 | -26.52 | 3.36 | — | -9 | 0/0 | baseline |
| `canyon_g1` | `libroom` | 1.097 | -9.83 | 2.57 | — | -131 | 0/0 | baseline |
| `g1_shadow_ild` | `libroom` | 0.991 | 3.45 | 6.58 | — | 11 | 0/0 | baseline |
