"""Acoustic signal diagnostics & 3D specular/wavefront tracing for hlrir.viz.

Provides:
  1. Signal-domain RIR metrics (`compute_acoustic_metrics`):
     - Schroeder Energy Decay Curve (EDC in dB)
     - T20 / T30 linear-regression RT60, Early Decay Time (EDT)
     - Direct-to-Reverberant Ratio (DRR), Clarity C50 / C80
     - Multi-channel ITD (microseconds, parabolic GCC) & ILD (dB)
     - Octave-band energy & band-RT60 across 125..8000 Hz
  2. Vectorized 3D Geometric Acoustic Tracer (`trace_specular_paths`,
     `trace_wavefront_rays`):
     - Direct line-of-sight + occlusion checking against all walls & obstacles
     - Exact 1st-order & 2nd-order planar image-source reflection paths with
       full triangle-soup occlusion testing
     - Isotropic wavefront ray fan bouncing off walls/obstacles for crisp
       animated wavefront propagation & interactive 3D scrubbing
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .scene import DEFAULT_OCTAVE_FREQS, VizScene, WallMesh


# ---------------------------------------------------------------------------
# Signal-domain RIR diagnostics
# ---------------------------------------------------------------------------

@dataclass
class AcousticMetrics:
    fs: int
    n_mics: int
    duration_s: float
    onset_samples: np.ndarray  # (N,) int
    onset_times_s: np.ndarray  # (N,) float
    edc_time_s: np.ndarray  # (K,) downsampled time grid for plotting
    edc_db: np.ndarray  # (N, K) normalized Schroeder EDC in dB
    rt60_s: float | None  # median across mics (T20/T30)
    rt60_per_mic: np.ndarray  # (N,) float (NaN if unmeasurable)
    rt60_fit_line: tuple[np.ndarray, np.ndarray] | None  # (t_fit, db_fit) for mic 0
    rt60_method: str
    edt_s: float | None
    drr_db: float | None
    c50_db: float | None
    c80_db: float | None
    itd_us: np.ndarray  # (N,) relative to mic 0 (in microseconds)
    ild_db: np.ndarray  # (N,) direct-window level relative to array mean (dB)
    octave_freqs: np.ndarray  # (B,) Hz
    octave_energy_db: np.ndarray  # (B,) normalized band energy (dB)
    octave_rt60_s: np.ndarray  # (B,) band RT60 (NaN if unmeasurable)


def _schroeder_edc_db(h: np.ndarray) -> np.ndarray:
    """Backward-integrated Schroeder Energy Decay Curve in dB (0 dB at start)."""
    e = np.asarray(h, dtype=np.float64) ** 2
    rev_cum = np.cumsum(e[::-1])[::-1]
    e0 = float(rev_cum[0]) if len(rev_cum) > 0 else 0.0
    if e0 <= 1e-30:
        return np.full(len(h), -80.0, dtype=np.float64)
    return 10.0 * np.log10(np.maximum(rev_cum / e0, 1e-10))


def _estimate_rt60_from_edc(
    edc_db: np.ndarray, fs: int
) -> tuple[float | None, tuple[np.ndarray, np.ndarray] | None, str]:
    """Fit T30 (-5..-35 dB) or T20 (-5..-25 dB) line to Schroeder EDC.

    Guards against sparse discrete-echo (e.g. open-sky outdoor) plateaus where
    the EDC sits flat before a sudden cliff drop — falling back to direct
    observed decay duration when linear-fit R^2 is low.
    """
    n = len(edc_db)
    if n < 8:
        return None, None, "N/A"
    t = np.arange(n, dtype=np.float64) / float(fs)
    idx_60 = np.where(edc_db <= -60.0)[0]
    t_obs_60 = float(t[int(idx_60[0])]) if len(idx_60) > 0 else float(t[-1])

    for label, lo_db, hi_db, mult in (
        ("T30", -5.0, -35.0, 2.0),
        ("T20", -5.0, -25.0, 3.0),
        ("T15", -5.0, -20.0, 4.0),
    ):
        idx_lo = np.where(edc_db <= lo_db)[0]
        idx_hi = np.where(edc_db <= hi_db)[0]
        if len(idx_lo) == 0 or len(idx_hi) == 0:
            continue
        i0 = int(idx_lo[0])
        i1 = int(idx_hi[0])
        if i1 <= i0:
            continue
        # Include i1 so cliff drops at i1 are captured in the segment
        t_seg = t[i0 : i1 + 1]
        y_seg = edc_db[i0 : i1 + 1]
        if len(t_seg) < max(8, int(0.004 * fs)):
            # Very fast anechoic/outdoor decay (< 4 ms across band): direct estimate
            rt_fast = max(float(t[i1] - t[i0]) * mult, t_obs_60)
            if 0.01 <= rt_fast <= 30.0:
                t_line = np.array([t[i0], max(t[i1], t[i0] + rt_fast * 0.5)], dtype=np.float64)
                y_line = np.array([edc_db[i0], max(-60.0, edc_db[i0] - 60.0 * (t_line[1] - t_line[0]) / rt_fast)], dtype=np.float64)
                return rt_fast, (t_line, y_line), f"D{int(abs(hi_db - lo_db))}"
            continue

        slope, intercept = np.polyfit(t_seg, y_seg, 1)
        y_hat = slope * t_seg + intercept
        ss_res = float(np.sum((y_seg - y_hat) ** 2))
        ss_tot = float(np.sum((y_seg - float(np.mean(y_seg))) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

        # Direct band drop check: avoid flat-plateau extrapolation vastly exceeding actual drop
        rt_direct = float(t[i1] - t[i0]) * mult
        if slope < -1e-3 and r2 >= 0.72:
            rt60 = float(-60.0 / slope)
            # Also reject if linear fit overshoots observed -60 dB drop by > 2.2x on sparse tails
            if len(idx_60) > 0 and rt60 > max(t_obs_60 * 2.2, rt_direct * 2.2) and r2 < 0.90:
                pass
            elif 0.02 <= rt60 <= 30.0:
                t_end = min(float(t[-1]), max(t_seg[-1] * 1.12, (-60.0 - intercept) / slope))
                t_line = np.array([t_seg[0], t_end], dtype=np.float64)
                y_line = slope * t_line + intercept
                return rt60, (t_line, y_line), label

        # Fallback for sparse discrete-echo RIRs (non-exponential step decay)
        rt_step = min(rt_direct, t_obs_60 * 1.15) if len(idx_60) > 0 else rt_direct
        if 0.01 <= rt_step <= 30.0:
            slope_step = -60.0 / rt_step
            t_end = min(float(t[-1]), t[i0] + rt_step)
            t_line = np.array([t[i0], t_end], dtype=np.float64)
            y_line = np.clip(edc_db[i0] + slope_step * (t_line - t[i0]), -60.0, 0.0)
            return rt_step, (t_line, y_line), f"D{int(abs(hi_db - lo_db))}"

    if len(idx_60) > 0 and 0.005 <= t_obs_60 <= 30.0:
        return t_obs_60, (np.array([0.0, t_obs_60]), np.array([0.0, -60.0])), "D60"
    return None, None, "N/A"


def _estimate_edt(edc_db: np.ndarray, fs: int) -> float | None:
    idx_10 = np.where(edc_db <= -10.0)[0]
    if len(idx_10) == 0:
        return None
    i1 = int(idx_10[0])
    if i1 < 2:
        return None
    t_seg = np.arange(i1 + 1, dtype=np.float64) / float(fs)
    y_seg = edc_db[: i1 + 1]
    t_direct = float(i1) / float(fs) * 6.0
    if len(t_seg) < 6:
        return t_direct if 0.005 <= t_direct <= 30.0 else None
    slope, intercept = np.polyfit(t_seg, y_seg, 1)
    y_hat = slope * t_seg + intercept
    ss_res = float(np.sum((y_seg - y_hat) ** 2))
    ss_tot = float(np.sum((y_seg - float(np.mean(y_seg))) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    if slope < -1e-3 and r2 >= 0.70:
        val = float(-60.0 / slope)
        if 0.005 <= val <= min(30.0, t_direct * 2.0):
            return val
    return t_direct if 0.005 <= t_direct <= 30.0 else None


def _parabolic_lag_samples(ref: np.ndarray, sig: np.ndarray, max_lag: int) -> float:
    """Sub-sample lag (positive => `sig` arrives AFTER `ref`) via cross-correlation."""
    n = len(ref)
    if n < 8:
        return 0.0
    n_fft = 1 << int(math.ceil(math.log2(2 * n)))
    R = np.fft.rfft(ref, n_fft)
    S = np.fft.rfft(sig, n_fft)
    # Standard cross-correlation (more robust than raw PHAT on sparse impulsive RIRs)
    cc = np.fft.irfft(S * np.conj(R), n_fft)
    max_lag = min(max_lag, n_fft // 2 - 1)
    # Shift lags [-max_lag .. +max_lag]
    pos = cc[: max_lag + 1]
    neg = cc[-max_lag:]
    window = np.concatenate([neg, pos])
    peak = int(np.argmax(window))
    lag = float(peak - max_lag)
    # Parabolic interpolation around peak
    if 0 < peak < len(window) - 1:
        y0, y1, y2 = window[peak - 1], window[peak], window[peak + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            lag += 0.5 * (y0 - y2) / denom
    return lag


def compute_acoustic_metrics(
    rir: np.ndarray,
    fs: int,
    *,
    mic_positions: np.ndarray | None = None,
    sound_speed: float = 343.0,
) -> AcousticMetrics:
    """Compute comprehensive acoustic metrics for a (N_mics, L) or (L,) RIR."""
    h = np.asarray(rir, dtype=np.float64)
    if h.ndim == 1:
        h = h[None, :]
    n_mics, n_samp = h.shape
    duration_s = n_samp / float(fs)

    # Detect direct onset per channel (first peak >= 30% of channel max, fallback argmax)
    onset_samples = np.zeros(n_mics, dtype=int)
    for m in range(n_mics):
        abs_h = np.abs(h[m])
        pk = float(np.max(abs_h)) if n_samp > 0 else 0.0
        if pk <= 1e-12:
            onset_samples[m] = 0
        else:
            above = np.where(abs_h >= 0.30 * pk)[0]
            onset_samples[m] = int(above[0]) if len(above) > 0 else int(np.argmax(abs_h))
    onset_times_s = onset_samples / float(fs)
    t0_idx = int(np.min(onset_samples))

    # Schroeder EDC starting from earliest onset (aligned across channels)
    edc_len = max(n_samp - t0_idx, 1)
    step = max(1, edc_len // 600)
    edc_grid_idx = np.arange(0, edc_len, step)
    edc_time_s = (t0_idx + edc_grid_idx) / float(fs)
    edc_db_ds = np.zeros((n_mics, len(edc_grid_idx)), dtype=np.float64)

    rt60_per_mic = np.full(n_mics, np.nan, dtype=np.float64)
    edts: list[float] = []
    drrs: list[float] = []
    c50s: list[float] = []
    c80s: list[float] = []
    fit_line: tuple[np.ndarray, np.ndarray] | None = None
    fit_method = "N/A"

    for m in range(n_mics):
        tail = h[m, t0_idx:]
        edc_full = _schroeder_edc_db(tail)
        edc_db_ds[m] = edc_full[edc_grid_idx]
        rt, fl, meth = _estimate_rt60_from_edc(edc_full, fs)
        if rt is not None:
            rt60_per_mic[m] = rt
            if fit_line is None:
                fit_line = (fl[0] + t0_idx / float(fs), fl[1])
                fit_method = meth
        edt_val = _estimate_edt(edc_full, fs)
        if edt_val is not None:
            edts.append(edt_val)

        # DRR (+/- 2.5 ms around channel onset)
        c_on = onset_samples[m]
        hw = max(1, int(round(0.0025 * fs)))
        d_lo = max(0, c_on - hw)
        d_hi = min(n_samp, c_on + hw + 1)
        e_dir = float(np.sum(h[m, d_lo:d_hi] ** 2))
        e_tot = float(np.sum(h[m] ** 2))
        e_rev = max(e_tot - e_dir, 1e-20)
        if e_dir > 1e-20 and e_tot > e_dir * 1.0001:
            drrs.append(10.0 * math.log10(e_dir / e_rev))

        # C50 and C80 from channel onset
        for ms, bucket in ((50, c50s), (80, c80s)):
            split = min(n_samp, c_on + int(round(ms * 1e-3 * fs)))
            e_early = float(np.sum(h[m, c_on:split] ** 2))
            e_late = float(np.sum(h[m, split:] ** 2))
            if e_early > 1e-20 and e_late > 1e-20:
                bucket.append(10.0 * math.log10(e_early / e_late))

    valid_rt = rt60_per_mic[np.isfinite(rt60_per_mic)]
    rt60_med = float(np.median(valid_rt)) if len(valid_rt) > 0 else None

    # Inter-channel ITD (µs) and direct-window ILD (dB)
    itd_us = np.zeros(n_mics, dtype=np.float64)
    ild_db = np.zeros(n_mics, dtype=np.float64)
    if n_mics >= 2:
        # Direct window: earliest onset - 2ms to earliest onset + 12ms
        w_lo = max(0, t0_idx - int(round(0.002 * fs)))
        w_hi = min(n_samp, t0_idx + int(round(0.012 * fs)))
        seg = h[:, w_lo:w_hi]
        has_pos = mic_positions is not None and len(mic_positions) == n_mics
        ref = seg[0]
        for m in range(1, n_mics):
            # Bound each mic pair by exact physical acoustic travel limit (||p_m - p_0|| / c)
            if has_pos:
                pair_dist = float(np.linalg.norm(mic_positions[m] - mic_positions[0]))
                max_lag_s = (pair_dist / sound_speed) * 1.10 + 1.5 / float(fs)
            else:
                max_lag_s = 0.004
            max_lag = max(2, int(math.ceil(max_lag_s * fs)))
            lag_samp = _parabolic_lag_samples(ref, seg[m], max_lag)
            if has_pos:
                hard_cap = (float(np.linalg.norm(mic_positions[m] - mic_positions[0])) / sound_speed) * 1.12 + 1.0 / float(fs)
                lag_s = float(np.clip(lag_samp / float(fs), -hard_cap, hard_cap))
            else:
                lag_s = lag_samp / float(fs)
            itd_us[m] = lag_s * 1e6

        # Direct-window RMS per channel -> ILD relative to array mean (dB)
        dir_hi = min(n_samp, t0_idx + int(round(0.008 * fs)))
        dir_seg = h[:, w_lo:max(dir_hi, w_lo + 4)]
        rms = np.sqrt(np.mean(dir_seg**2, axis=1) + 1e-20)
        mean_rms = float(np.mean(rms))
        if mean_rms > 1e-12:
            ild_db = 20.0 * np.log10(np.maximum(rms / mean_rms, 1e-6))

    # Octave-band energy & band RT60 (averaged/primary channel)
    nyq = 0.5 * fs
    oct_freqs = DEFAULT_OCTAVE_FREQS[DEFAULT_OCTAVE_FREQS < nyq * 0.85]
    oct_energy_db = np.full(len(oct_freqs), np.nan, dtype=np.float64)
    oct_rt60 = np.full(len(oct_freqs), np.nan, dtype=np.float64)
    sig0 = h[0, t0_idx:]
    if len(sig0) >= 64:
        raw_e = np.zeros(len(oct_freqs), dtype=np.float64)
        for bi, fc in enumerate(oct_freqs):
            f_lo = fc / math.sqrt(2.0)
            f_hi = min(fc * math.sqrt(2.0), nyq * 0.96)
            if f_lo <= 10.0 or f_hi <= f_lo * 1.05:
                continue
            try:
                sos = butter(3, [f_lo / nyq, f_hi / nyq], btype="bandpass", output="sos")
                band = sosfiltfilt(sos, sig0)
                raw_e[bi] = float(np.sum(band**2))
                b_edc = _schroeder_edc_db(band)
                brt, _, _ = _estimate_rt60_from_edc(b_edc, fs)
                if brt is not None:
                    oct_rt60[bi] = brt
            except Exception:
                pass
        max_e = float(np.max(raw_e))
        if max_e > 1e-20:
            oct_energy_db = 10.0 * np.log10(np.maximum(raw_e / max_e, 1e-6))

    return AcousticMetrics(
        fs=fs,
        n_mics=n_mics,
        duration_s=duration_s,
        onset_samples=onset_samples,
        onset_times_s=onset_times_s,
        edc_time_s=edc_time_s,
        edc_db=edc_db_ds,
        rt60_s=rt60_med,
        rt60_per_mic=rt60_per_mic,
        rt60_fit_line=fit_line,
        rt60_method=fit_method,
        edt_s=float(np.median(edts)) if edts else None,
        drr_db=float(np.median(drrs)) if drrs else None,
        c50_db=float(np.median(c50s)) if c50s else None,
        c80_db=float(np.median(c80s)) if c80s else None,
        itd_us=itd_us,
        ild_db=ild_db,
        octave_freqs=oct_freqs,
        octave_energy_db=oct_energy_db,
        octave_rt60_s=oct_rt60,
    )


def sabine_rt60_estimate(scene: VizScene) -> float | None:
    """Analytical Sabine/Eyring RT60 fallback when RIRs are not computed yet."""
    total_area = 0.0
    total_sa = 0.0
    for w in scene.walls:
        if w.area <= 0:
            continue
        total_area += w.area
        total_sa += w.area * w.mean_absorption
    if total_area <= 1e-6 or total_sa <= 1e-6 or scene.volume_m3 <= 1e-6:
        return None
    alpha_bar = min(total_sa / total_area, 0.995)
    denom = -total_area * math.log(max(1.0 - alpha_bar, 1e-4))
    if denom <= 1e-6:
        return None
    return float(0.161 * scene.volume_m3 / denom)


# ---------------------------------------------------------------------------
# Vectorized 3D Triangle-Soup Ray & Specular Path Tracer
# ---------------------------------------------------------------------------

@dataclass
class SpecularPath:
    """One geometric propagation path from source to microphone."""

    mic_idx: int
    order: int  # 0=direct, 1=1st-order bounce, 2=2nd-order bounce
    points: np.ndarray  # (order + 2, 3) polyline [src, bounce..., mic]
    wall_indices: list[int]
    length_m: float
    arrival_time_s: float
    amplitude: float  # approximate relative pressure amplitude
    occluded: bool = False  # True only for shadowed direct path (shown dashed)


@dataclass
class WavefrontRay:
    """One deterministic multi-bounce ray for expanding wavefront animation."""

    points: np.ndarray  # (K, 3) start + bounce hit points + end
    cum_dist_m: np.ndarray  # (K,) cumulative distance at each vertex
    amplitudes: np.ndarray  # (K-1,) segment pressure amplitude
    wall_indices: list[int]  # length K-2 (wall hit at vertices 1..K-2)


class TriangleSoup:
    """Vectorized Möller–Trumbore ray-triangle intersection structure."""

    def __init__(self, walls: Sequence[WallMesh]) -> None:
        v0s, v1s, v2s, norms, widxs, alphas = [], [], [], [], [], []
        for wi, w in enumerate(walls):
            if len(w.triangles) == 0:
                continue
            a = w.mean_absorption
            for t in w.triangles:
                p0, p1, p2 = w.vertices[t[0]], w.vertices[t[1]], w.vertices[t[2]]
                e1 = p1 - p0
                e2 = p2 - p0
                cr = np.cross(e1, e2)
                area2 = float(np.linalg.norm(cr))
                if area2 < 1e-10:
                    continue
                v0s.append(p0)
                v1s.append(p1)
                v2s.append(p2)
                norms.append(cr / area2)
                widxs.append(wi)
                alphas.append(a)

        self.count = len(v0s)
        if self.count > 0:
            self.v0 = np.asarray(v0s, dtype=np.float64)
            self.v1 = np.asarray(v1s, dtype=np.float64)
            self.v2 = np.asarray(v2s, dtype=np.float64)
            self.e1 = self.v1 - self.v0
            self.e2 = self.v2 - self.v0
            self.normals = np.asarray(norms, dtype=np.float64)
            self.wall_idx = np.asarray(widxs, dtype=np.int32)
            self.alphas = np.asarray(alphas, dtype=np.float64)
        else:
            self.v0 = np.zeros((0, 3))
            self.v1 = np.zeros((0, 3))
            self.v2 = np.zeros((0, 3))
            self.e1 = np.zeros((0, 3))
            self.e2 = np.zeros((0, 3))
            self.normals = np.zeros((0, 3))
            self.wall_idx = np.zeros((0,), dtype=np.int32)
            self.alphas = np.zeros((0,))

    def intersect_ray(
        self,
        origin: np.ndarray,
        direction: np.ndarray,
        *,
        t_min: float = 1e-4,
        t_max: float = 1e6,
        ignore_walls: set[int] | None = None,
    ) -> tuple[float, int, np.ndarray] | None:
        """Return `(t_hit, wall_idx, tri_normal)` of nearest hit, or None."""
        if self.count == 0:
            return None
        d = direction
        h = np.cross(d, self.e2)  # (T, 3)
        a = np.einsum("ij,ij->i", self.e1, h)
        mask = np.abs(a) > 1e-9
        if ignore_walls:
            for iw in ignore_walls:
                mask &= self.wall_idx != iw
        if not np.any(mask):
            return None

        idx_valid = np.nonzero(mask)[0]
        inv_a = 1.0 / a[idx_valid]
        s = origin - self.v0[idx_valid]
        u = inv_a * np.einsum("ij,ij->i", s, h[idx_valid])
        u_ok = (u >= -1e-6) & (u <= 1.0 + 1e-6)
        if not np.any(u_ok):
            return None

        idx_u = idx_valid[u_ok]
        s_u = s[u_ok]
        u_u = u[u_ok]
        inv_au = inv_a[u_ok]
        q = np.cross(s_u, self.e1[idx_u])
        v = inv_au * np.einsum("ij,j->i", q, d)
        v_ok = (v >= -1e-6) & (u_u + v <= 1.0 + 1e-6)
        if not np.any(v_ok):
            return None

        idx_v = idx_u[v_ok]
        t = inv_au[v_ok] * np.einsum("ij,ij->i", self.e2[idx_v], q[v_ok])
        t_ok = (t > t_min) & (t < t_max)
        if not np.any(t_ok):
            return None

        t_hits = t[t_ok]
        idx_hits = idx_v[t_ok]
        best_local = int(np.argmin(t_hits))
        best_tri = int(idx_hits[best_local])
        return float(t_hits[best_local]), int(self.wall_idx[best_tri]), self.normals[best_tri]

    def intersect_rays_batch(
        self,
        origins: np.ndarray,
        directions: np.ndarray,
        *,
        t_min: float = 1e-4,
        t_max: np.ndarray | float = 1e6,
        ignore_walls: np.ndarray | None = None,
        chunk_size: int = 64,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized Möller–Trumbore intersection for a batch of `R` rays.

        Returns `(best_t, best_wall, best_normal)` with shapes `(R,)`, `(R,)`,
        `(R, 3)`. Rays without a hit have `best_t = inf` and `best_wall = -1`.
        """
        origins_arr = np.asarray(origins, dtype=np.float64)
        dirs_arr = np.asarray(directions, dtype=np.float64)
        n_rays = origins_arr.shape[0]
        best_t = np.full(n_rays, np.inf, dtype=np.float64)
        best_wall = np.full(n_rays, -1, dtype=np.int32)
        best_normal = np.zeros((n_rays, 3), dtype=np.float64)
        if n_rays == 0 or self.count == 0:
            return best_t, best_wall, best_normal

        if np.ndim(t_max) == 0:
            t_max_arr = np.full(n_rays, float(t_max), dtype=np.float64)
        else:
            t_max_arr = np.asarray(t_max, dtype=np.float64)
        iw_arr = (
            np.asarray(ignore_walls, dtype=np.int32)
            if ignore_walls is not None
            else None
        )

        for start in range(0, n_rays, chunk_size):
            end = min(start + chunk_size, n_rays)
            o = origins_arr[start:end]  # (B, 3)
            d = dirs_arr[start:end]  # (B, 3)
            bsz = end - start

            h = np.cross(d[:, None, :], self.e2[None, :, :])  # (B, T, 3)
            a = np.einsum("tj,btj->bt", self.e1, h)  # (B, T)
            valid = np.abs(a) > 1e-9
            if iw_arr is not None:
                iw = iw_arr[start:end, None]
                valid &= (iw < 0) | (self.wall_idx[None, :] != iw)

            inv_a = np.zeros_like(a)
            inv_a[valid] = 1.0 / a[valid]
            s_vec = o[:, None, :] - self.v0[None, :, :]  # (B, T, 3)
            u = inv_a * np.einsum("btj,btj->bt", s_vec, h)
            valid &= (u >= -1e-6) & (u <= 1.0 + 1e-6)

            q = np.cross(s_vec, self.e1[None, :, :])  # (B, T, 3)
            v = inv_a * np.einsum("btj,bj->bt", q, d)
            valid &= (v >= -1e-6) & (u + v <= 1.0 + 1e-6)

            t = inv_a * np.einsum("tj,btj->bt", self.e2, q)
            valid &= (t > t_min) & (t < t_max_arr[start:end, None])

            t_masked = np.where(valid, t, np.inf)
            best_tri = np.argmin(t_masked, axis=1)
            rows = np.arange(bsz)
            bt = t_masked[rows, best_tri]
            hit_mask = np.isfinite(bt)

            best_t[start:end] = bt
            best_wall[start:end] = np.where(hit_mask, self.wall_idx[best_tri], -1)
            if np.any(hit_mask):
                best_normal[start:end][hit_mask] = self.normals[best_tri[hit_mask]]

        return best_t, best_wall, best_normal

    def segment_occluded(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        *,
        ignore_walls: set[int] | None = None,
        eps: float = 2e-3,
    ) -> bool:
        """True if any triangle blocks the open segment (p0, p1)."""
        diff = p1 - p0
        dist = float(np.linalg.norm(diff))
        if dist <= 2 * eps:
            return False
        hit = self.intersect_ray(
            p0, diff / dist, t_min=eps, t_max=dist - eps, ignore_walls=ignore_walls
        )
        return hit is not None


def _point_on_wall(pt: np.ndarray, wall: WallMesh, soup: TriangleSoup, wall_idx: int) -> bool:
    """Check if 3D point on wall's plane lies inside any triangle of `wall`."""
    mask = soup.wall_idx == wall_idx
    if not np.any(mask):
        return False
    v0 = soup.v0[mask]
    e1 = soup.e1[mask]
    e2 = soup.e2[mask]
    vp = pt[None, :] - v0
    d00 = np.einsum("ij,ij->i", e1, e1)
    d01 = np.einsum("ij,ij->i", e1, e2)
    d11 = np.einsum("ij,ij->i", e2, e2)
    d20 = np.einsum("ij,ij->i", vp, e1)
    d21 = np.einsum("ij,ij->i", vp, e2)
    denom = d00 * d11 - d01 * d01
    valid = np.abs(denom) > 1e-12
    if not np.any(valid):
        return False
    u = (d11[valid] * d20[valid] - d01[valid] * d21[valid]) / denom[valid]
    v = (d00[valid] * d21[valid] - d01[valid] * d20[valid]) / denom[valid]
    return bool(np.any((u >= -1e-4) & (v >= -1e-4) & (u + v <= 1.0 + 1e-4)))


def _reflect_point_plane(pt: np.ndarray, plane_pt: np.ndarray, normal: np.ndarray) -> np.ndarray:
    d = float(np.dot(pt - plane_pt, normal))
    return pt - 2.0 * d * normal


def _intersect_segment_plane(
    p0: np.ndarray, p1: np.ndarray, plane_pt: np.ndarray, normal: np.ndarray
) -> np.ndarray | None:
    diff = p1 - p0
    denom = float(np.dot(diff, normal))
    if abs(denom) < 1e-9:
        return None
    t = float(np.dot(plane_pt - p0, normal)) / denom
    if t <= 1e-5 or t >= 1.0 - 1e-5:
        return None
    return p0 + t * diff


def trace_specular_paths(
    scene: VizScene,
    source_idx: int = 0,
    *,
    max_order: int = 2,
    mic_indices: Sequence[int] | None = None,
    max_paths_per_mic: int = 18,
) -> list[SpecularPath]:
    """Trace exact direct, 1st-order, and 2nd-order specular paths to mics.

    Works on ANY polygonal room with internal obstacles and full occlusion tests.
    """
    src = scene.primary_source(source_idx)
    if src is None or scene.mics.count == 0:
        return []

    soup = TriangleSoup(scene.walls)
    s_pos = src.position
    c = scene.sound_speed
    target_mics = list(range(scene.mics.count)) if mic_indices is None else list(mic_indices)

    # Candidate reflective walls (skip open boundaries with absorption >= 0.95)
    refl_walls = [
        wi for wi, w in enumerate(scene.walls)
        if w.role != "open_boundary" and w.mean_absorption < 0.95 and w.area > 1e-4
    ]
    # Rank reflective walls by proximity + area to keep 2nd-order fast on complex meshes
    wall_planes = [
        (wi, scene.walls[wi].vertices[0], scene.walls[wi].normal, math.sqrt(max(1.0 - scene.walls[wi].mean_absorption, 0.01)))
        for wi in refl_walls
    ]

    all_paths: list[SpecularPath] = []
    for mi in target_mics:
        m_pos = scene.mics.positions[mi]
        mic_paths: list[SpecularPath] = []

        # Order 0: Direct path
        dist0 = float(np.linalg.norm(m_pos - s_pos))
        occ0 = soup.segment_occluded(s_pos, m_pos)
        mic_paths.append(
            SpecularPath(
                mic_idx=mi,
                order=0,
                points=np.vstack([s_pos, m_pos]),
                wall_indices=[],
                length_m=dist0,
                arrival_time_s=dist0 / c,
                amplitude=1.0 / max(dist0, 0.1) * (0.25 if occ0 else 1.0),
                occluded=occ0,
            )
        )

        # Order 1: single planar bounce
        order1_valid: list[tuple[int, np.ndarray, float]] = []
        if max_order >= 1:
            for wi, p0, n, r_coeff in wall_planes:
                img1 = _reflect_point_plane(s_pos, p0, n)
                hit1 = _intersect_segment_plane(img1, m_pos, p0, n)
                if hit1 is None:
                    continue
                if not _point_on_wall(hit1, scene.walls[wi], soup, wi):
                    continue
                if soup.segment_occluded(s_pos, hit1, ignore_walls={wi}):
                    continue
                if soup.segment_occluded(hit1, m_pos, ignore_walls={wi}):
                    continue
                length = float(np.linalg.norm(hit1 - s_pos) + np.linalg.norm(m_pos - hit1))
                amp = r_coeff / max(length, 0.1)
                mic_paths.append(
                    SpecularPath(
                        mic_idx=mi,
                        order=1,
                        points=np.vstack([s_pos, hit1, m_pos]),
                        wall_indices=[wi],
                        length_m=length,
                        arrival_time_s=length / c,
                        amplitude=amp,
                        occluded=False,
                    )
                )
                order1_valid.append((wi, img1, r_coeff))

        # Order 2: 2-bounce specular paths among top reflective surfaces
        if max_order >= 2 and len(wall_planes) > 0:
            # Keep top 16 walls by area/proximity to avoid O(W^2) explosion on dense meshes
            ranked_w = sorted(
                wall_planes,
                key=lambda item: float(np.linalg.norm(scene.walls[item[0]].centroid - 0.5 * (s_pos + m_pos))) / (scene.walls[item[0]].area ** 0.25 + 0.5),
            )[:16]
            seen_2: set[tuple[int, int]] = set()
            for wi1, p1, n1, r1 in ranked_w:
                img1 = _reflect_point_plane(s_pos, p1, n1)
                for wi2, p2, n2, r2 in ranked_w:
                    if wi1 == wi2 or (wi1, wi2) in seen_2:
                        continue
                    # Skip coplanar duplicates (e.g. split triangles of same face)
                    if abs(float(np.dot(n1, n2))) > 0.999 and abs(float(np.dot(p2 - p1, n1))) < 1e-3:
                        continue
                    img2 = _reflect_point_plane(img1, p2, n2)
                    hit2 = _intersect_segment_plane(img2, m_pos, p2, n2)
                    if hit2 is None or not _point_on_wall(hit2, scene.walls[wi2], soup, wi2):
                        continue
                    hit1 = _intersect_segment_plane(img1, hit2, p1, n1)
                    if hit1 is None or not _point_on_wall(hit1, scene.walls[wi1], soup, wi1):
                        continue
                    if soup.segment_occluded(s_pos, hit1, ignore_walls={wi1}):
                        continue
                    if soup.segment_occluded(hit1, hit2, ignore_walls={wi1, wi2}):
                        continue
                    if soup.segment_occluded(hit2, m_pos, ignore_walls={wi2}):
                        continue
                    seen_2.add((wi1, wi2))
                    length = float(
                        np.linalg.norm(hit1 - s_pos)
                        + np.linalg.norm(hit2 - hit1)
                        + np.linalg.norm(m_pos - hit2)
                    )
                    mic_paths.append(
                        SpecularPath(
                            mic_idx=mi,
                            order=2,
                            points=np.vstack([s_pos, hit1, hit2, m_pos]),
                            wall_indices=[wi1, wi2],
                            length_m=length,
                            arrival_time_s=length / c,
                            amplitude=(r1 * r2) / max(length, 0.1),
                            occluded=False,
                        )
                    )

        # Keep direct path + strongest/earliest reflections up to cap
        direct = [p for p in mic_paths if p.order == 0]
        refls = sorted(
            [p for p in mic_paths if p.order > 0],
            key=lambda p: (p.order, p.arrival_time_s),
        )[: max(0, max_paths_per_mic - len(direct))]
        all_paths.extend(direct + refls)

    return all_paths


def _point_inside_any_obstacle(pt: np.ndarray, scene: VizScene, margin: float = 0.04) -> bool:
    for obs in scene.obstacles:
        lo = obs.bbox[0] - margin
        hi = obs.bbox[1] + margin
        if np.all(pt >= lo) and np.all(pt <= hi):
            return True
    return False


def _select_obstacle_rich_slice_z(
    scene: VizScene, s_pos: np.ndarray, default_z: float
) -> float:
    """Pick a clear horizontal z height that intersects the most non-overhead objects."""
    z_lo = float(scene.bbox[0, 2]) + 0.12
    z_hi = float(scene.bbox[1, 2]) - 0.12
    if z_hi <= z_lo:
        return float(s_pos[2])

    non_overhead = [
        o for o in scene.obstacles
        if o.kind not in ("robot_chassis", "robot_turret", "canopy")
        and (float(o.bbox[0, 2]) - float(scene.bbox[0, 2])) <= 1.6
    ]
    if not non_overhead:
        return float(np.clip(default_z, z_lo, z_hi))

    # Candidate z slices: obstacle mid-heights, furniture interaction heights, and default_z
    cands: list[float] = [float(np.clip(default_z, z_lo, z_hi)), float(np.clip(0.73, z_lo, z_hi))]
    for o in non_overhead:
        oz0, oz1 = float(o.bbox[0, 2]), float(o.bbox[1, 2])
        if oz1 > oz0 + 0.01:
            cands.append(float(np.clip(0.5 * (oz0 + oz1), z_lo, z_hi)))
            cands.append(float(np.clip(oz1 - 0.03, z_lo, z_hi)))

    best_z = float(np.clip(default_z, z_lo, z_hi))
    best_score = (-1, -1, -float("inf"))
    for cz in cands:
        pt = np.array([s_pos[0], s_pos[1], cz], dtype=float)
        if _point_inside_any_obstacle(pt, scene, margin=0.05):
            continue
        # Count distinct composite objects / standalone obstacles AND total sub-parts sliced at cz
        hit_groups: set[str] = set()
        n_parts = 0
        for o in non_overhead:
            if float(o.bbox[0, 2]) <= cz <= float(o.bbox[1, 2]):
                hit_groups.add(o.object_id or o.name)
                n_parts += 1
        score = (len(hit_groups), n_parts, -abs(cz - default_z))
        if score > best_score:
            best_score = score
            best_z = cz
    return best_z


def trace_wavefront_rays(
    scene: VizScene,
    source_idx: int = 0,
    *,
    n_rays: int = 72,
    max_bounces: int = 3,
    mode_3d: bool = False,
    plane: str = "xy",
    max_dist_m: float | None = None,
    slice_z: float | None = None,
) -> list[WavefrontRay]:
    """Trace an isotropic deterministic ray fan bouncing through the 3D scene.

    - `mode_3d=False, plane="xy"`: horizontal fan in XY (launched at a smart
      source/mic obstacle-interaction height when clear, so mid-height cubicles,
      counters, racks, and vehicles visibly shadow & scatter the wavefront!).
    - `mode_3d=False, plane="xz"` or `"yz"`: vertical elevation fan (ideal for
      tall vertical shafts like stairwells / atriums with staggered landings!).
    - `mode_3d=True`: Fibonacci-sphere 3D ray bundle (for interactive 3D).
    """
    src = scene.primary_source(source_idx)
    if src is None:
        return []
    soup = TriangleSoup(scene.walls)
    s_pos = src.position.copy()
    diag = float(np.linalg.norm(scene.dims))
    if max_dist_m is None:
        max_dist_m = max(diag * 2.5, 10.0)

    plane_l = (plane or "xy").lower()
    dirs: list[np.ndarray] = []
    if mode_3d:
        golden = math.pi * (3.0 - math.sqrt(5.0))
        for i in range(n_rays):
            y = 1.0 - (2.0 * (i + 0.5)) / n_rays
            r = math.sqrt(max(1.0 - y * y, 0.0))
            theta = golden * i
            dirs.append(np.array([math.cos(theta) * r, math.sin(theta) * r, y], dtype=float))
    elif plane_l == "xz":
        angles = np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False)
        for a in angles:
            dirs.append(np.array([math.cos(a), 0.0, math.sin(a)], dtype=float))
    elif plane_l == "yz":
        angles = np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False)
        for a in angles:
            dirs.append(np.array([0.0, math.cos(a), math.sin(a)], dtype=float))
    else:
        # Horizontal XY slice: choose an obstacle-rich horizontal elevation (or explicit slice_z)
        # when clear at (src_x, src_y) so furniture, tables, chairs, cars, and walls all interact
        # visibly with the 2D wavefront.
        z_lo = float(scene.bbox[0, 2]) + 0.12
        z_hi = float(scene.bbox[1, 2]) - 0.12
        if slice_z is not None:
            cand_z = float(np.clip(float(slice_z), z_lo, z_hi))
        else:
            mic_z = float(scene.mics.centroid[2]) if scene.mics.count > 0 else float(s_pos[2])
            default_z = float(np.clip(0.25 * s_pos[2] + 0.75 * mic_z, z_lo, z_hi))
            cand_z = _select_obstacle_rich_slice_z(scene, s_pos, default_z)
        cand_pt = np.array([s_pos[0], s_pos[1], cand_z], dtype=float)
        if not _point_inside_any_obstacle(cand_pt, scene, margin=0.05):
            s_pos = cand_pt
        angles = np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False)
        for a in angles:
            dirs.append(np.array([math.cos(a), math.sin(a), 0.0], dtype=float))

    dirs_arr = np.asarray(dirs, dtype=np.float64)
    if dirs_arr.shape[0] == 0:
        return []
    norms_d = np.maximum(np.linalg.norm(dirs_arr, axis=1, keepdims=True), 1e-12)
    dirs_arr = dirs_arr / norms_d

    n_actual = dirs_arr.shape[0]
    pts_list: list[list[np.ndarray]] = [[s_pos.copy()] for _ in range(n_actual)]
    dists_list: list[list[float]] = [[0.0] for _ in range(n_actual)]
    amps_list: list[list[float]] = [[] for _ in range(n_actual)]
    whits_list: list[list[int]] = [[] for _ in range(n_actual)]

    cur_orig = np.tile(s_pos, (n_actual, 1))
    cur_dir = dirs_arr.copy()
    cur_amp = np.ones(n_actual, dtype=np.float64)
    cur_dist = np.zeros(n_actual, dtype=np.float64)
    last_wall = np.full(n_actual, -1, dtype=np.int32)
    alive = np.arange(n_actual, dtype=np.int32)

    for _ in range(max_bounces + 1):
        if alive.size == 0:
            break
        rem = max_dist_m - cur_dist[alive]
        keep = (rem > 1e-3) & (cur_amp[alive] >= 0.05)
        alive = alive[keep]
        if alive.size == 0:
            break
        rem = max_dist_m - cur_dist[alive]

        t_hits, w_hits, tri_norms = soup.intersect_rays_batch(
            cur_orig[alive],
            cur_dir[alive],
            t_min=1e-3,
            t_max=rem,
            ignore_walls=last_wall[alive],
        )

        next_alive: list[int] = []
        for k in range(alive.size):
            r_idx = int(alive[k])
            w_idx = int(w_hits[k])
            amp_k = float(cur_amp[r_idx])
            if w_idx < 0:
                rem_k = float(rem[k])
                pts_list[r_idx].append(cur_orig[r_idx] + rem_k * cur_dir[r_idx])
                dists_list[r_idx].append(float(cur_dist[r_idx]) + rem_k)
                amps_list[r_idx].append(amp_k)
                continue

            t_hit = float(t_hits[k])
            hit_pt = cur_orig[r_idx] + t_hit * cur_dir[r_idx]
            new_dist = float(cur_dist[r_idx]) + t_hit
            pts_list[r_idx].append(hit_pt)
            dists_list[r_idx].append(new_dist)
            amps_list[r_idx].append(amp_k)
            cur_dist[r_idx] = new_dist

            wall = scene.walls[w_idx]
            if wall.role == "open_boundary" or wall.mean_absorption >= 0.95:
                # Ray escapes outdoors — stop!
                continue

            whits_list[r_idx].append(w_idx)
            d_vec = cur_dir[r_idx]
            n = tri_norms[k].copy()
            if float(np.dot(d_vec, n)) > 0:
                n = -n
            d_ref = d_vec - 2.0 * float(np.dot(d_vec, n)) * n
            d_ref /= max(float(np.linalg.norm(d_ref)), 1e-12)
            cur_dir[r_idx] = d_ref
            cur_amp[r_idx] = amp_k * math.sqrt(max(1.0 - wall.mean_absorption, 0.02))
            cur_orig[r_idx] = hit_pt + 2e-3 * n
            last_wall[r_idx] = w_idx
            next_alive.append(r_idx)

        alive = np.asarray(next_alive, dtype=np.int32)

    rays: list[WavefrontRay] = []
    for r_idx in range(n_actual):
        if len(pts_list[r_idx]) >= 2:
            rays.append(
                WavefrontRay(
                    points=np.asarray(pts_list[r_idx], dtype=np.float64),
                    cum_dist_m=np.asarray(dists_list[r_idx], dtype=np.float64),
                    amplitudes=np.asarray(amps_list[r_idx], dtype=np.float64),
                    wall_indices=whits_list[r_idx],
                )
            )
    return rays


@dataclass
class PackedWavefrontRays:
    """Contiguous 2D-projected ray pack for vectorized per-frame wavefront eval."""

    n_rays: int
    pts_2d: np.ndarray        # (R, M, 2)
    cum_dist: np.ndarray      # (R, M), inf-padded past last valid vertex
    seg_len: np.ndarray       # (R, M - 1), clamped >= 1e-9
    seg_amp: np.ndarray       # (R, M - 1)
    chain_id: np.ndarray      # (R, M - 1) int64; 0 = direct, >= 1 = exact wall-hit chain
    max_dist: np.ndarray      # (R,)
    n_segs: np.ndarray        # (R,) int32
    hit_xy: np.ndarray        # (H, 2) bounce impact coordinates
    hit_dist: np.ndarray      # (H,) bounce cumulative distance
    hit_ray_idx: np.ndarray   # (H,) int32 originating ray index
    hit_order: np.ndarray     # (H,) int32 bounce order (1, 2, ...)
    hit_amp: np.ndarray       # (H,) amplitude entering bounce


@dataclass
class WavefrontFrameState:
    """Vectorized wavefront particle positions, tails, and bounce chains at one frame."""

    active: np.ndarray        # (R,) bool
    seg: np.ndarray           # (R,) int32 bounce order (0 = direct, 1+ = reflected)
    pos: np.ndarray           # (R, 2) current particle tip
    p_mid: np.ndarray         # (R, 2) midpoint of tapered trail
    p_back: np.ndarray        # (R, 2) back end of tapered trail
    amp: np.ndarray           # (R,) pressure amplitude
    chain_id: np.ndarray      # (R,) int64 bounce wall-history signature


def pack_wavefront_rays(
    rays: Sequence[WavefrontRay], ax0: int, ax1: int
) -> PackedWavefrontRays:
    """Pack a sequence of `WavefrontRay`s into dense arrays for fast animation."""
    n_rays = len(rays)
    if n_rays == 0:
        return PackedWavefrontRays(
            n_rays=0,
            pts_2d=np.zeros((0, 2, 2), dtype=np.float64),
            cum_dist=np.zeros((0, 2), dtype=np.float64),
            seg_len=np.ones((0, 1), dtype=np.float64),
            seg_amp=np.zeros((0, 1), dtype=np.float64),
            chain_id=np.zeros((0, 1), dtype=np.int64),
            max_dist=np.zeros((0,), dtype=np.float64),
            n_segs=np.zeros((0,), dtype=np.int32),
            hit_xy=np.zeros((0, 2), dtype=np.float64),
            hit_dist=np.zeros((0,), dtype=np.float64),
            hit_ray_idx=np.zeros((0,), dtype=np.int32),
            hit_order=np.zeros((0,), dtype=np.int32),
            hit_amp=np.zeros((0,), dtype=np.float64),
        )

    max_verts = max(len(r.points) for r in rays)
    max_segs = max_verts - 1
    pts_2d = np.zeros((n_rays, max_verts, 2), dtype=np.float64)
    cum_dist = np.full((n_rays, max_verts), np.inf, dtype=np.float64)
    seg_len = np.ones((n_rays, max_segs), dtype=np.float64)
    seg_amp = np.zeros((n_rays, max_segs), dtype=np.float64)
    chain_id = np.zeros((n_rays, max_segs), dtype=np.int64)
    max_dist = np.zeros(n_rays, dtype=np.float64)
    n_segs = np.zeros(n_rays, dtype=np.int32)

    chain_map: dict[tuple[int, ...], int] = {}
    hit_xy_list: list[tuple[float, float]] = []
    hit_dist_list: list[float] = []
    hit_ray_list: list[int] = []
    hit_order_list: list[int] = []
    hit_amp_list: list[float] = []

    for i, r in enumerate(rays):
        k = len(r.points)
        ns = k - 1
        pts_2d[i, :k, 0] = r.points[:, ax0]
        pts_2d[i, :k, 1] = r.points[:, ax1]
        cum_dist[i, :k] = r.cum_dist_m
        seg_len[i, :ns] = np.maximum(np.diff(r.cum_dist_m), 1e-9)
        n_a = min(len(r.amplitudes), ns)
        seg_amp[i, :n_a] = r.amplitudes[:n_a]
        if n_a < ns and n_a > 0:
            seg_amp[i, n_a:ns] = r.amplitudes[n_a - 1]
        max_dist[i] = float(r.cum_dist_m[-1])
        n_segs[i] = ns

        # Map each bounce history prefix (w0, ..., w_{s-1}) to a unique chain ID
        for s in range(1, ns):
            key = tuple(r.wall_indices[:s])
            cid = chain_map.get(key)
            if cid is None:
                cid = len(chain_map) + 1
                chain_map[key] = cid
            chain_id[i, s] = cid

        # Bounce vertices (interior vertices 1 .. k-2) for wall-impact flashes
        for b_i in range(1, k - 1):
            hit_xy_list.append((float(r.points[b_i, ax0]), float(r.points[b_i, ax1])))
            hit_dist_list.append(float(r.cum_dist_m[b_i]))
            hit_ray_list.append(i)
            hit_order_list.append(b_i)
            hit_amp_list.append(float(r.amplitudes[min(b_i - 1, len(r.amplitudes) - 1)]))

    if hit_xy_list:
        hit_xy = np.asarray(hit_xy_list, dtype=np.float64)
        hit_dist = np.asarray(hit_dist_list, dtype=np.float64)
        hit_ray_idx = np.asarray(hit_ray_list, dtype=np.int32)
        hit_order = np.asarray(hit_order_list, dtype=np.int32)
        hit_amp = np.asarray(hit_amp_list, dtype=np.float64)
    else:
        hit_xy = np.zeros((0, 2), dtype=np.float64)
        hit_dist = np.zeros((0,), dtype=np.float64)
        hit_ray_idx = np.zeros((0,), dtype=np.int32)
        hit_order = np.zeros((0,), dtype=np.int32)
        hit_amp = np.zeros((0,), dtype=np.float64)

    return PackedWavefrontRays(
        n_rays=n_rays,
        pts_2d=pts_2d,
        cum_dist=cum_dist,
        seg_len=seg_len,
        seg_amp=seg_amp,
        chain_id=chain_id,
        max_dist=max_dist,
        n_segs=n_segs,
        hit_xy=hit_xy,
        hit_dist=hit_dist,
        hit_ray_idx=hit_ray_idx,
        hit_order=hit_order,
        hit_amp=hit_amp,
    )


def evaluate_packed_wavefront(
    packed: PackedWavefrontRays,
    dist_m: float,
    *,
    tail_m: float = 0.35,
    direct_tail_m: float = 0.14,
) -> WavefrontFrameState:
    """Evaluate all packed wavefront rays simultaneously at travel distance `dist_m`."""
    r = packed.n_rays
    if r == 0:
        return WavefrontFrameState(
            active=np.zeros((0,), dtype=bool),
            seg=np.zeros((0,), dtype=np.int32),
            pos=np.zeros((0, 2), dtype=np.float64),
            p_mid=np.zeros((0, 2), dtype=np.float64),
            p_back=np.zeros((0, 2), dtype=np.float64),
            amp=np.zeros((0,), dtype=np.float64),
            chain_id=np.zeros((0,), dtype=np.int64),
        )

    active = (dist_m > 1e-4) & (dist_m <= packed.max_dist)
    seg = np.sum(packed.cum_dist[:, 1:] < dist_m, axis=1, dtype=np.int32)
    seg = np.minimum(seg, packed.n_segs - 1)
    rows = np.arange(r)

    p0 = packed.pts_2d[rows, seg]
    p1 = packed.pts_2d[rows, seg + 1]
    d0 = packed.cum_dist[rows, seg]
    slen = packed.seg_len[rows, seg]
    amp = packed.seg_amp[rows, seg]
    cid = packed.chain_id[rows, seg]

    frac = np.clip((dist_m - d0) / slen, 0.0, 1.0)
    eff_tail = np.where(seg == 0, direct_tail_m, tail_m)
    d_back = np.maximum(dist_m - eff_tail, d0)
    frac_back = np.clip((d_back - d0) / slen, 0.0, 1.0)
    frac_mid = 0.5 * (frac_back + frac)

    delta = p1 - p0
    pos = p0 + frac[:, None] * delta
    p_mid = p0 + frac_mid[:, None] * delta
    p_back = p0 + frac_back[:, None] * delta

    return WavefrontFrameState(
        active=active,
        seg=seg,
        pos=pos,
        p_mid=p_mid,
        p_back=p_back,
        amp=amp,
        chain_id=cid,
    )


@dataclass
class PackedWavefrontRays3D:
    """Contiguous 3D ray pack for vectorized 3D spherical wavefront animation."""

    n_rays: int
    pts_3d: np.ndarray        # (R, M, 3)
    cum_dist: np.ndarray      # (R, M), inf-padded past last valid vertex
    seg_len: np.ndarray       # (R, M - 1), clamped >= 1e-9
    seg_amp: np.ndarray       # (R, M - 1)
    max_dist: np.ndarray      # (R,)
    n_segs: np.ndarray        # (R,) int32
    hit_xyz: np.ndarray       # (H, 3) bounce impact coordinates in 3D
    hit_dist: np.ndarray      # (H,) bounce cumulative distance
    hit_ray_idx: np.ndarray   # (H,) int32 originating ray index
    hit_order: np.ndarray     # (H,) int32 bounce order (1, 2, ...)
    hit_amp: np.ndarray       # (H,) amplitude entering bounce
    hit_is_obs: np.ndarray    # (H,) bool: True if bounce hit an internal object/furniture


@dataclass
class WavefrontFrameState3D:
    """Vectorized 3D wavefront particle positions and tapered trails at one frame."""

    active: np.ndarray        # (R,) bool
    seg: np.ndarray           # (R,) int32 bounce order (0 = direct, 1+ = reflected)
    pos: np.ndarray           # (R, 3) current particle tip
    p_mid: np.ndarray         # (R, 3) midpoint of tapered trail
    p_back: np.ndarray        # (R, 3) back end of tapered trail
    amp: np.ndarray           # (R,) pressure amplitude


def pack_wavefront_rays_3d(
    rays: Sequence[WavefrontRay],
    walls: Sequence[WallMesh] | None = None,
) -> PackedWavefrontRays3D:
    """Pack a 3D `WavefrontRay` bundle into dense `(R, M, 3)` arrays for 3D animation."""
    n_rays = len(rays)
    if n_rays == 0:
        return PackedWavefrontRays3D(
            n_rays=0,
            pts_3d=np.zeros((0, 2, 3), dtype=np.float64),
            cum_dist=np.zeros((0, 2), dtype=np.float64),
            seg_len=np.ones((0, 1), dtype=np.float64),
            seg_amp=np.zeros((0, 1), dtype=np.float64),
            max_dist=np.zeros((0,), dtype=np.float64),
            n_segs=np.zeros((0,), dtype=np.int32),
            hit_xyz=np.zeros((0, 3), dtype=np.float64),
            hit_dist=np.zeros((0,), dtype=np.float64),
            hit_ray_idx=np.zeros((0,), dtype=np.int32),
            hit_order=np.zeros((0,), dtype=np.int32),
            hit_amp=np.zeros((0,), dtype=np.float64),
            hit_is_obs=np.zeros((0,), dtype=bool),
        )

    max_verts = max(len(r.points) for r in rays)
    max_segs = max_verts - 1
    pts_3d = np.zeros((n_rays, max_verts, 3), dtype=np.float64)
    cum_dist = np.full((n_rays, max_verts), np.inf, dtype=np.float64)
    seg_len = np.ones((n_rays, max_segs), dtype=np.float64)
    seg_amp = np.zeros((n_rays, max_segs), dtype=np.float64)
    max_dist = np.zeros(n_rays, dtype=np.float64)
    n_segs = np.zeros(n_rays, dtype=np.int32)

    hit_xyz_list: list[tuple[float, float, float]] = []
    hit_dist_list: list[float] = []
    hit_ray_list: list[int] = []
    hit_order_list: list[int] = []
    hit_amp_list: list[float] = []
    hit_obs_list: list[bool] = []

    n_walls = len(walls) if walls is not None else 0
    for i, r in enumerate(rays):
        k = len(r.points)
        ns = k - 1
        pts_3d[i, :k, :] = r.points[:, :3]
        cum_dist[i, :k] = r.cum_dist_m
        seg_len[i, :ns] = np.maximum(np.diff(r.cum_dist_m), 1e-9)
        n_a = min(len(r.amplitudes), ns)
        seg_amp[i, :n_a] = r.amplitudes[:n_a]
        if n_a < ns and n_a > 0:
            seg_amp[i, n_a:ns] = r.amplitudes[n_a - 1]
        max_dist[i] = float(r.cum_dist_m[-1])
        n_segs[i] = ns

        for b_i in range(1, k - 1):
            p = r.points[b_i]
            hit_xyz_list.append((float(p[0]), float(p[1]), float(p[2])))
            hit_dist_list.append(float(r.cum_dist_m[b_i]))
            hit_ray_list.append(i)
            hit_order_list.append(b_i)
            hit_amp_list.append(float(r.amplitudes[min(b_i - 1, len(r.amplitudes) - 1)]))
            is_obs = False
            if walls is not None and (b_i - 1) < len(r.wall_indices):
                wi = int(r.wall_indices[b_i - 1])
                if 0 <= wi < n_walls:
                    is_obs = bool(walls[wi].is_obstacle)
            hit_obs_list.append(is_obs)

    if hit_xyz_list:
        hit_xyz = np.asarray(hit_xyz_list, dtype=np.float64)
        hit_dist = np.asarray(hit_dist_list, dtype=np.float64)
        hit_ray_idx = np.asarray(hit_ray_list, dtype=np.int32)
        hit_order = np.asarray(hit_order_list, dtype=np.int32)
        hit_amp = np.asarray(hit_amp_list, dtype=np.float64)
        hit_is_obs = np.asarray(hit_obs_list, dtype=bool)
    else:
        hit_xyz = np.zeros((0, 3), dtype=np.float64)
        hit_dist = np.zeros((0,), dtype=np.float64)
        hit_ray_idx = np.zeros((0,), dtype=np.int32)
        hit_order = np.zeros((0,), dtype=np.int32)
        hit_amp = np.zeros((0,), dtype=np.float64)
        hit_is_obs = np.zeros((0,), dtype=bool)

    return PackedWavefrontRays3D(
        n_rays=n_rays,
        pts_3d=pts_3d,
        cum_dist=cum_dist,
        seg_len=seg_len,
        seg_amp=seg_amp,
        max_dist=max_dist,
        n_segs=n_segs,
        hit_xyz=hit_xyz,
        hit_dist=hit_dist,
        hit_ray_idx=hit_ray_idx,
        hit_order=hit_order,
        hit_amp=hit_amp,
        hit_is_obs=hit_is_obs,
    )


def evaluate_packed_wavefront_3d(
    packed: PackedWavefrontRays3D,
    dist_m: float,
    *,
    tail_m: float = 0.35,
    direct_tail_m: float = 0.16,
) -> WavefrontFrameState3D:
    """Evaluate all packed 3D wavefront rays simultaneously at travel distance `dist_m`."""
    r = packed.n_rays
    if r == 0:
        return WavefrontFrameState3D(
            active=np.zeros((0,), dtype=bool),
            seg=np.zeros((0,), dtype=np.int32),
            pos=np.zeros((0, 3), dtype=np.float64),
            p_mid=np.zeros((0, 3), dtype=np.float64),
            p_back=np.zeros((0, 3), dtype=np.float64),
            amp=np.zeros((0,), dtype=np.float64),
        )

    active = (dist_m > 1e-4) & (dist_m <= packed.max_dist)
    seg = np.sum(packed.cum_dist[:, 1:] < dist_m, axis=1, dtype=np.int32)
    seg = np.minimum(seg, packed.n_segs - 1)
    rows = np.arange(r)

    p0 = packed.pts_3d[rows, seg]
    p1 = packed.pts_3d[rows, seg + 1]
    d0 = packed.cum_dist[rows, seg]
    slen = packed.seg_len[rows, seg]
    amp = packed.seg_amp[rows, seg]

    frac = np.clip((dist_m - d0) / slen, 0.0, 1.0)
    eff_tail = np.where(seg == 0, direct_tail_m, tail_m)
    d_back = np.maximum(dist_m - eff_tail, d0)
    frac_back = np.clip((d_back - d0) / slen, 0.0, 1.0)
    frac_mid = 0.5 * (frac_back + frac)

    delta = p1 - p0
    pos = p0 + frac[:, None] * delta
    p_mid = p0 + frac_mid[:, None] * delta
    p_back = p0 + frac_back[:, None] * delta

    return WavefrontFrameState3D(
        active=active,
        seg=seg,
        pos=pos,
        p_mid=p_mid,
        p_back=p_back,
        amp=amp,
    )


def evaluate_polyline_at_dist(
    points: np.ndarray, cum_dist: np.ndarray, dist: float
) -> tuple[np.ndarray, int]:
    """Return `(pos_3d, segment_idx)` along a polyline at distance `dist`."""
    if dist <= 0.0:
        return points[0].copy(), 0
    if dist >= cum_dist[-1]:
        return points[-1].copy(), len(points) - 2
    seg = int(np.searchsorted(cum_dist, dist, side="right") - 1)
    seg = max(0, min(seg, len(points) - 2))
    seg_len = max(float(cum_dist[seg + 1] - cum_dist[seg]), 1e-9)
    frac = (dist - cum_dist[seg]) / seg_len
    return points[seg] + frac * (points[seg + 1] - points[seg]), seg


def synthetic_echogram_rir(
    paths: Sequence[SpecularPath], n_mics: int, fs: int = 16000, duration_s: float = 0.12
) -> np.ndarray:
    """Create a clean geometric impulse echogram when `room.rir` has not been computed yet."""
    n_samp = max(int(round(duration_s * fs)), 64)
    h = np.zeros((max(n_mics, 1), n_samp), dtype=np.float32)
    for p in paths:
        idx = int(round(p.arrival_time_s * fs))
        if 0 <= p.mic_idx < h.shape[0] and 0 <= idx < n_samp:
            h[p.mic_idx, idx] += float(p.amplitude)
    # Normalize peak to 1.0
    pk = float(np.max(np.abs(h)))
    if pk > 1e-12:
        h /= pk
    return h
