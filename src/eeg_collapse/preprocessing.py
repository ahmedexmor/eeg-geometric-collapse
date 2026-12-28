# Copyright 2026 Ahmed El Badaoui and co-authors
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""EEG signal preprocessing utilities: Butterworth bandpass, DE, and SNR.

Cleaned, path-agnostic versions extracted from the research utilities accompanying
El Badaoui et al., Signals 2026, 7(4), 76 (DOI: 10.3390/signals7040076).
"""

from __future__ import annotations

import numpy as np
import scipy.signal

DEFAULT_EEG_BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 3.0),
    "theta": (4.0, 7.0),
    "alpha": (8.0, 13.0),
    "beta": (14.0, 30.0),
    "gamma": (31.0, 50.0),
}

_FILTER_CACHE: dict[tuple[float, float, float, int], tuple[np.ndarray, np.ndarray]] = {}


def butter_bandpass_coeffs(
    low: float,
    high: float,
    sample_rate: float,
    order: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached Butterworth bandpass filter coefficients ``(b, a)``."""
    key = (float(low), float(high), float(sample_rate), int(order))
    if key not in _FILTER_CACHE:
        nyq = 0.5 * sample_rate
        low_f = max(0.1, min(low, nyq - 0.5))
        high_f = min(high, nyq - 0.5)
        if low_f >= high_f:
            raise ValueError(
                f"Invalid bandpass range [{low_f}, {high_f}] Hz for sample_rate={sample_rate}."
            )
        b, a = scipy.signal.butter(order, [low_f / nyq, high_f / nyq], btype="band")
        _FILTER_CACHE[key] = (b, a)
    return _FILTER_CACHE[key]


def bandpass_filter(
    signal: np.ndarray,
    low: float,
    high: float,
    sample_rate: float = 128.0,
    order: int = 3,
    axis: int = -1,
) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass filtering along ``axis``."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.shape[axis] < 2:
        raise ValueError("Signal length along filter axis must be >= 2.")
    b, a = butter_bandpass_coeffs(low, high, sample_rate=sample_rate, order=order)
    padlen = min(15, arr.shape[axis] - 1)
    return scipy.signal.filtfilt(b, a, arr, axis=axis, padlen=padlen)


def calculate_differential_entropy(
    signal: np.ndarray,
    sample_rate: float = 128.0,
    bands: dict[str, tuple[float, float]] | None = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """Compute Differential Entropy (DE) across standard EEG frequency bands.

    Assumes Gaussian band-limited signals: DE = 0.5 * log(2 * pi * e * var).

    Parameters
    ----------
    signal : np.ndarray of shape (channels, time_points)
        Multi-channel EEG segment.
    sample_rate : float, default=128.0
        Sampling frequency in Hz.
    bands : dict[str, tuple[float, float]] or None
        Frequency band definitions. Defaults to delta/theta/alpha/beta/gamma.
    eps : float, default=1e-8
        Variance lower bound to prevent log(0).
    """
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"signal must have shape (channels, time_points), got {arr.shape}.")
    active_bands = bands if bands is not None else DEFAULT_EEG_BANDS
    channels = arr.shape[0]
    de_features = np.zeros((channels, len(active_bands)), dtype=np.float64)

    for b_idx, (_, (low, high)) in enumerate(active_bands.items()):
        filtered = bandpass_filter(arr, low, high, sample_rate=sample_rate, axis=-1)
        variances = np.maximum(np.var(filtered, axis=-1), eps)
        de_features[:, b_idx] = 0.5 * np.log(2.0 * np.pi * np.e * variances)

    return de_features


def calculate_eeg_snr(
    signal: np.ndarray,
    noise_reference: np.ndarray | None = None,
    sample_rate: float = 128.0,
    signal_band: tuple[float, float] = (4.0, 13.0),
    noise_min_freq: float = 50.0,
    eps: float = 1e-8,
) -> float:
    """Estimate EEG Signal-to-Noise Ratio (SNR) in decibels (dB).

    When ``noise_reference`` is provided, computes ``10 * log10(mean(s^2) / mean(n^2))``.
    Otherwise estimates signal power from the theta-alpha band and noise power from
    frequencies >= ``noise_min_freq`` via Welch PSD.
    """
    sig = np.asarray(signal, dtype=np.float64)
    if noise_reference is not None:
        noise = np.asarray(noise_reference, dtype=np.float64)
        sig_power = max(float(np.mean(sig**2)), eps)
        noise_power = max(float(np.mean(noise**2)), eps)
        return float(10.0 * np.log10(sig_power / noise_power))

    nperseg = min(sig.shape[-1], 256)
    freqs, psd = scipy.signal.welch(sig, fs=sample_rate, nperseg=nperseg, axis=-1)
    sig_mask = (freqs >= signal_band[0]) & (freqs <= signal_band[1])
    noise_mask = freqs >= noise_min_freq
    sig_power = float(np.sum(psd[..., sig_mask])) if np.any(sig_mask) else eps
    noise_power = float(np.sum(psd[..., noise_mask])) if np.any(noise_mask) else eps
    return float(10.0 * np.log10(max(sig_power, eps) / max(noise_power, eps)))
