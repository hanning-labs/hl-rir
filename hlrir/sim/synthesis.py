"""Shared RIR tail synthesis & ISM merge matching `pyroomacoustics.Room.compute_rir`."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyroomacoustics as pra
from pyroomacoustics.simulation.rt import compute_rt_rir
from pyroomacoustics.utilities import design_highpass_filter_sos
from scipy.signal import sosfiltfilt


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
    """Synthesize `(n_mics, n_srcs)` raw RIRs from RT histograms + optional ISM RIRs.

    Mirrors `pra.Room.compute_rir()` exactly: Poisson pulse sequence, directional
    response convolution, `AntoniOctaveFilterBank` synthesis/analysis, air absorption,
    `fdl2` padding, ISM summation, and optional `rir_hpf_enable` `sosfiltfilt`.
    """
    n_mics = int(room.mic_array.M) if room.mic_array is not None else 0
    n_srcs = len(room.sources)
    if n_mics == 0 or n_srcs == 0:
        return []

    vol = float(volume_m3) if volume_m3 is not None else float(room.get_volume())
    fdl = int(pra.constants.get("frac_delay_length"))
    hbs = float(hist_bin_size if hist_bin_size is not None else room.rt_args["hist_bin_size"])
    hbss = int(
        hist_bin_size_samples
        if hist_bin_size_samples is not None
        else room.rt_args.get("hist_bin_size_samples", max(1, int(round(hbs * room.fs))))
    )

    rir_hpf_sos = None
    if apply_hpf and pra.constants.get("rir_hpf_enable"):
        rir_hpf_sos = design_highpass_filter_sos(
            room.fs,
            pra.constants.get("rir_hpf_fc"),
            **pra.constants.get("rir_hpf_kwargs"),
        )

    rirs: list[list[np.ndarray]] = []
    for m, mic in enumerate(room.mic_array.R.T):
        mic_rirs: list[np.ndarray] = []
        for s, src in enumerate(room.sources):
            parts: list[np.ndarray] = []

            if ism_rirs is not None:
                parts.append(np.asarray(ism_rirs[m][s], dtype=np.float64))

            if rt_histograms is not None and rt_directional_responses is not None:
                t0 = float(np.linalg.norm(np.asarray(src.position) - np.asarray(mic)) / room.c)
                ir_rt = compute_rt_rir(
                    t0,
                    rt_histograms[m][s],
                    rt_directional_responses[m],
                    hbs,
                    hbss,
                    vol,
                    fdl,
                    room.c,
                    room.fs,
                    room.octave_bands,
                    air_abs_coeffs=room.air_absorption,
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
