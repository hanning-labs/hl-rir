"""Shared RIR tail synthesis & ISM merge matching `pyroomacoustics.Room.compute_rir`."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyroomacoustics as pra
from pyroomacoustics.simulation.rt import compute_rt_rir
from pyroomacoustics.utilities import design_highpass_filter_sos
from scipy.signal import sosfiltfilt


def histograms_to_rirs_from_packet(
    *,
    mic_positions: np.ndarray,
    source_positions: np.ndarray,
    rt_histograms: list[list[list[np.ndarray]]] | None,
    rt_directional_responses: list[dict[str, Any]] | None,
    ism_rirs: list[list[np.ndarray]] | None = None,
    volume_m3: float,
    hist_bin_size: float,
    hist_bin_size_samples: int,
    c: float,
    fs: int,
    octave_bands: Any | None = None,
    air_abs_coeffs: np.ndarray | None = None,
    apply_hpf: bool = True,
) -> list[list[np.ndarray]]:
    """Packet-native `(n_mics, n_srcs)` RIR synthesis from RT histograms + optional ISM RIRs."""
    mics = np.asarray(mic_positions, dtype=np.float64).reshape(-1, 3)
    srcs = np.asarray(source_positions, dtype=np.float64).reshape(-1, 3)
    n_mics, n_srcs = int(mics.shape[0]), int(srcs.shape[0])
    if n_mics == 0 or n_srcs == 0:
        return []

    fdl = int(pra.constants.get("frac_delay_length"))
    rir_hpf_sos = None
    if apply_hpf and pra.constants.get("rir_hpf_enable"):
        rir_hpf_sos = design_highpass_filter_sos(
            fs,
            pra.constants.get("rir_hpf_fc"),
            **pra.constants.get("rir_hpf_kwargs"),
        )

    rirs: list[list[np.ndarray]] = []
    for m in range(n_mics):
        mic_rirs: list[np.ndarray] = []
        for s in range(n_srcs):
            parts: list[np.ndarray] = []
            if ism_rirs is not None:
                parts.append(np.asarray(ism_rirs[m][s], dtype=np.float64))

            if rt_histograms is not None and rt_directional_responses is not None:
                t0 = float(np.linalg.norm(srcs[s] - mics[m]) / float(c))
                ir_rt = compute_rt_rir(
                    t0,
                    rt_histograms[m][s],
                    rt_directional_responses[m],
                    float(hist_bin_size),
                    int(hist_bin_size_samples),
                    float(volume_m3),
                    fdl,
                    float(c),
                    int(fs),
                    octave_bands,
                    air_abs_coeffs=air_abs_coeffs,
                )
                parts.append(ir_rt)

            if not parts:
                raise ValueError("Neither ISM nor RT contributions provided to histograms_to_rirs")
            if len(parts) == 1:
                rir = parts[0]
            else:
                max_len = max(r.shape[0] for r in parts)
                rir = np.zeros(max_len, dtype=np.float64)
                for r in parts:
                    rir[: r.shape[0]] += r

            if rir_hpf_sos is not None:
                rir = np.ascontiguousarray(sosfiltfilt(rir_hpf_sos, rir))

            mic_rirs.append(rir)
        rirs.append(mic_rirs)

    return rirs


def histograms_to_rirs(
    room: pra.Room,
    rt_histograms: list[list[list[np.ndarray]]] | None,
    rt_directional_responses: list[dict[str, Any]] | None,
    *,
    ism_rirs: list[list[np.ndarray]] | None = None,
    volume_m3: float | None = None,
    hist_bin_size: float | None = None,
    hist_bin_size_samples: int | None = None,
    apply_hpf: bool = True,
) -> list[list[np.ndarray]]:
    """Backwards-compatible `pra.Room` wrapper around `histograms_to_rirs_from_packet`."""
    if room.mic_array is None or not room.sources:
        return []
    hbs = float(hist_bin_size if hist_bin_size is not None else room.rt_args["hist_bin_size"])
    hbss = int(
        hist_bin_size_samples
        if hist_bin_size_samples is not None
        else room.rt_args.get("hist_bin_size_samples", max(1, int(round(hbs * room.fs))))
    )
    return histograms_to_rirs_from_packet(
        mic_positions=room.mic_array.R.T,
        source_positions=np.vstack([np.asarray(s.position, dtype=np.float64) for s in room.sources]),
        rt_histograms=rt_histograms,
        rt_directional_responses=rt_directional_responses,
        ism_rirs=ism_rirs,
        volume_m3=float(volume_m3) if volume_m3 is not None else float(room.get_volume()),
        hist_bin_size=hbs,
        hist_bin_size_samples=hbss,
        c=float(room.c),
        fs=int(room.fs),
        octave_bands=getattr(room, "octave_bands", None),
        air_abs_coeffs=getattr(room, "air_absorption", None),
        apply_hpf=apply_hpf,
    )
