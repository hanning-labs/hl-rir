# hl-rir End-to-End Robot Bank Profile — `step5_3090_bank`

- **Date**: 2026-12-30 18:04:47 PST
- **Git commit**: `6b8b06b-dirty`
- **Host**: `Linux 6.18.7-76061807-generic (x86_64)` | **CPU**: AMD Ryzen 5 9600X 6-Core Processor | **GPU**: NVIDIA GeForce RTX 3090, 24576 MiB
- **Python**: `3.12.3` | **pyroomacoustics**: `0.11.1` | **warp**: `1.20.1`
- **Sample rate**: `32000 Hz` | **Bank size**: `50 rooms` (`unitree_g1`, 6-mic `head_and_chest`, all 17 envs)

## End-to-End `gen-robot` Throughput & Verification

| Backend | Workers | CAD Tris | Wall (s) | Throughput (rooms/s) | ms / room | Median ISM (ms) | Median RT (ms) | Peak RSS (MB) | Peak VRAM (MB) | Verified NPZ | Dead/NaN | Speedup vs libroom |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `warp-gpu` | 1 | 393,270 | 57.23 | **0.87** | 1144.5 | 13.0 | 525.5 | 1041.3 | 312.2 | 50/50 (128.22 MB) | 0/0 | baseline |
