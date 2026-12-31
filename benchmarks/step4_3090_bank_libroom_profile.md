# hl-rir End-to-End Robot Bank Profile — `step4_3090_bank_libroom`

- **Date**: 2026-12-30 17:59:26 PST
- **Git commit**: `d19751b-dirty`
- **Host**: `Linux 6.18.7-76061807-generic (x86_64)` | **CPU**: AMD Ryzen 5 9600X 6-Core Processor | **GPU**: NVIDIA GeForce RTX 3090, 24576 MiB
- **Python**: `3.12.3` | **pyroomacoustics**: `0.11.1` | **warp**: `1.20.1`
- **Sample rate**: `32000 Hz` | **Bank size**: `16 rooms` (`unitree_g1`, 6-mic `head_and_chest`, all 17 envs)

## End-to-End `gen-robot` Throughput & Verification

| Backend | Workers | CAD Tris | Wall (s) | Throughput (rooms/s) | ms / room | Median ISM (ms) | Median RT (ms) | Peak RSS (MB) | Peak VRAM (MB) | Verified NPZ | Dead/NaN | Speedup vs libroom |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `libroom` | 8 | 0 | 28.04 | **0.57** | 1752.3 | 209.7 | 5524.8 | 174.0 | 0.0 | 16/16 (43.40 MB) | 0/0 | baseline |
