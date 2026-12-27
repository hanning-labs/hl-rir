# hl-rir End-to-End Robot Bank Profile — `step4_m4_bank`

- **Date**: 2026-12-27 09:21:29 PST
- **Git commit**: `4f0b67a-dirty`
- **Host**: `Darwin 25.5.0 (arm64)` | **CPU**: Apple M4 | **GPU**: none (CPU-only host)
- **Python**: `3.12.11` | **pyroomacoustics**: `0.11.1` | **warp**: `1.20.1`
- **Sample rate**: `32000 Hz` | **Bank size**: `6 rooms` (`unitree_g1`, 6-mic `head_and_chest`, all 17 envs)

## End-to-End `gen-robot` Throughput & Verification

| Backend | Workers | CAD Tris | Wall (s) | Throughput (rooms/s) | ms / room | Median ISM (ms) | Median RT (ms) | Peak RSS (MB) | Peak VRAM (MB) | Verified NPZ | Dead/NaN | Speedup vs libroom |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `libroom` | 4 | 0 | 15.25 | **0.39** | 2541.6 | 168.2 | 942.4 | 168.2 | 0.0 | 6/6 (11.61 MB) | 0/0 | baseline |
| `warp-cpu` | 4 | 393,270 | 65.98 | **0.09** | 10997.4 | 13.0 | 3251.2 | 173.9 | 0.0 | 6/6 (11.68 MB) | 0/0 | 0.23x |
