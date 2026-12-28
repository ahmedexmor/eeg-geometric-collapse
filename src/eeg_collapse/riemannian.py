# Copyright 2026 Ahmed El Badaoui and co-authors
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""SPD Riemannian manifold diagnostics and Tangent-Geodesic Congruence.

References equations from El Badaoui et al., Signals 2026, 7(4), 76
(DOI: 10.3390/signals7040076), Section 5 & Section 7:
- Spatial covariance: Sigma = (1 / (T - 1)) Y Y^T in P_N (Eq. 23)
- AIRM geodesic distance: d_AIRM(S1, S2) = ||log(S1^{-1/2} S2 S1^{-1/2})||_F (Eq. 24)
- Tangent-space Log-Map (Eq. 25):
  Log_Sref(Si) = Sref^{1/2} log(Sref^{-1/2} Si Sref^{-1/2}) Sref^{1/2}
- Log-Euclidean simplified projection (Sref = I_N): S_i = log(Sigma_i) (Eq. 26)
- Aligned covariance (RPA-style whitening): S_i^aligned = Sref^{-1/2} S_i Sref^{-1/2} (Eq. 38)
- Tangent-Geodesic Congruence: Pearson r between upper-triangular D_AIRM and D_Euclidean.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr

DEFAULT_CONGRUENCE_THRESHOLD = 0.70
DEFAULT_EIG_FLOOR = 1e-6


def ensure_spd(
    matrix: np.ndarray,
    ridge: float = 0.0,
    eig_floor: float = DEFAULT_EIG_FLOOR,
) -> np.ndarray:
    """Symmetrize a matrix and clamp eigenvalues above ``eig_floor``."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected square 2D matrix, got shape {arr.shape}.")
    sym = 0.5 * (arr + arr.T)
    if ridge > 0.0:
        sym = sym + ridge * np.eye(sym.shape[0], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, eig_floor)
    spd = (eigvecs * eigvals) @ eigvecs.T
    return 0.5 * (spd + spd.T)


def _spd_power(
    matrix: np.ndarray, power: float, eig_floor: float = DEFAULT_EIG_FLOOR
) -> np.ndarray:
    spd = ensure_spd(matrix, eig_floor=eig_floor)
    eigvals, eigvecs = np.linalg.eigh(spd)
    powered = np.power(np.maximum(eigvals, eig_floor), power)
    out = (eigvecs * powered) @ eigvecs.T
    return 0.5 * (out + out.T)


def _spd_log(matrix: np.ndarray, eig_floor: float = DEFAULT_EIG_FLOOR) -> np.ndarray:
    spd = ensure_spd(matrix, eig_floor=eig_floor)
    eigvals, eigvecs = np.linalg.eigh(spd)
    log_eigs = np.log(np.maximum(eigvals, eig_floor))
    out = (eigvecs * log_eigs) @ eigvecs.T
    return 0.5 * (out + out.T)


def _spd_exp(matrix: np.ndarray) -> np.ndarray:
    sym = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.clip(eigvals, -50.0, 50.0)
    out = (eigvecs * np.exp(eigvals)) @ eigvecs.T
    return 0.5 * (out + out.T)


def compute_spatial_covariance(
    signal: np.ndarray,
    ridge: float = 1e-5,
    eig_floor: float = DEFAULT_EIG_FLOOR,
) -> np.ndarray:
    """Compute regularized EEG spatial covariance Sigma = (1 / (T - 1)) Y Y^T (Eq. 23)."""
    y = np.asarray(signal, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] < 2:
        raise ValueError(f"signal must have shape (N, T) with T >= 2, got {y.shape}.")
    y_centered = y - np.mean(y, axis=1, keepdims=True)
    cov = (y_centered @ y_centered.T) / float(y.shape[1] - 1)
    return ensure_spd(cov, ridge=ridge, eig_floor=eig_floor)


def airm_distance(
    sigma_1: np.ndarray,
    sigma_2: np.ndarray,
    eig_floor: float = DEFAULT_EIG_FLOOR,
) -> float:
    """Compute Affine-Invariant Riemannian Metric geodesic distance (Eq. 24)."""
    inv_sqrt_1 = _spd_power(sigma_1, -0.5, eig_floor=eig_floor)
    s2 = ensure_spd(sigma_2, eig_floor=eig_floor)
    core = inv_sqrt_1 @ s2 @ inv_sqrt_1
    log_core = _spd_log(core, eig_floor=eig_floor)
    return float(np.linalg.norm(log_core, ord="fro"))


def riemannian_geometric_mean(
    covariances: np.ndarray,
    max_iter: int = 20,
    tol: float = 1e-6,
    eig_floor: float = DEFAULT_EIG_FLOOR,
) -> np.ndarray:
    """Compute the Karcher/Frechet geometric mean of SPD matrices via fixed-point iteration."""
    covs = np.asarray(covariances, dtype=np.float64)
    if covs.ndim != 3 or covs.shape[1] != covs.shape[2]:
        raise ValueError(f"covariances must have shape (M, N, N), got {covs.shape}.")
    spds = [ensure_spd(c, eig_floor=eig_floor) for c in covs]
    mean = ensure_spd(np.mean(spds, axis=0), eig_floor=eig_floor)
    for _ in range(max_iter):
        inv_sqrt = _spd_power(mean, -0.5, eig_floor=eig_floor)
        sqrt_m = _spd_power(mean, 0.5, eig_floor=eig_floor)
        tangent_avg = np.mean(
            [_spd_log(inv_sqrt @ s @ inv_sqrt, eig_floor=eig_floor) for s in spds],
            axis=0,
        )
        step_norm = float(np.linalg.norm(tangent_avg, ord="fro"))
        mean = ensure_spd(sqrt_m @ _spd_exp(tangent_avg) @ sqrt_m, eig_floor=eig_floor)
        if step_norm < tol:
            break
    return mean


def log_map(
    sigma: np.ndarray,
    ref: np.ndarray | None = None,
    whitened: bool = False,
    eig_floor: float = DEFAULT_EIG_FLOOR,
) -> np.ndarray:
    """Map an SPD matrix to a tangent space.

    Parameters
    ----------
    sigma : np.ndarray of shape (N, N)
        Input SPD covariance matrix.
    ref : np.ndarray of shape (N, N) or None
        Reference point Sigma_ref. If None, computes Log-Euclidean map log(Sigma) (Eq. 26).
    whitened : bool, default=False
        If True with ``ref`` provided, returns the RPA-whitened tangent matrix
        log(Sigma_ref^{-1/2} Sigma Sigma_ref^{-1/2}) matching the metric at Sigma_ref.
        If False with ``ref`` provided, returns Eq. 25 verbatim.
    """
    if ref is None:
        return _spd_log(sigma, eig_floor=eig_floor)
    inv_sqrt = _spd_power(ref, -0.5, eig_floor=eig_floor)
    core = inv_sqrt @ ensure_spd(sigma, eig_floor=eig_floor) @ inv_sqrt
    log_core = _spd_log(core, eig_floor=eig_floor)
    if whitened:
        return log_core
    sqrt_r = _spd_power(ref, 0.5, eig_floor=eig_floor)
    out = sqrt_r @ log_core @ sqrt_r
    return 0.5 * (out + out.T)


def rpa_align_covariances(
    covariances: np.ndarray,
    ref: np.ndarray | None = None,
    eig_floor: float = DEFAULT_EIG_FLOOR,
) -> np.ndarray:
    """Align SPD matrices by whitening against ``ref`` (Eq. 38)."""
    covs = np.asarray(covariances, dtype=np.float64)
    if ref is None:
        ref = riemannian_geometric_mean(covs, eig_floor=eig_floor)
    inv_sqrt = _spd_power(ref, -0.5, eig_floor=eig_floor)
    aligned = [
        ensure_spd(inv_sqrt @ ensure_spd(c, eig_floor=eig_floor) @ inv_sqrt, eig_floor=eig_floor)
        for c in covs
    ]
    return np.stack(aligned, axis=0)


def pairwise_airm_distances(
    covariances: np.ndarray,
    eig_floor: float = DEFAULT_EIG_FLOOR,
) -> np.ndarray:
    """Compute symmetric pairwise AIRM geodesic distance matrix."""
    covs = np.asarray(covariances, dtype=np.float64)
    m = covs.shape[0]
    dists = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            d = airm_distance(covs[i], covs[j], eig_floor=eig_floor)
            dists[i, j] = d
            dists[j, i] = d
    return dists


def pairwise_tangent_distances(
    covariances: np.ndarray,
    ref: np.ndarray | None = None,
    whitened: bool = False,
    eig_floor: float = DEFAULT_EIG_FLOOR,
) -> np.ndarray:
    """Compute symmetric pairwise Frobenius distances in tangent space."""
    covs = np.asarray(covariances, dtype=np.float64)
    m = covs.shape[0]
    tangents = np.stack(
        [log_map(c, ref=ref, whitened=whitened, eig_floor=eig_floor) for c in covs],
        axis=0,
    )
    dists = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            d = float(np.linalg.norm(tangents[i] - tangents[j], ord="fro"))
            dists[i, j] = d
            dists[j, i] = d
    return dists


def tangent_geodesic_congruence(
    covariances: np.ndarray,
    ref: np.ndarray | None = None,
    whitened: bool = True,
    eig_floor: float = DEFAULT_EIG_FLOOR,
) -> float:
    """Compute Pearson r between upper-triangular AIRM and tangent-space distances.

    When ``ref`` is provided and ``whitened=True`` (the default), distances are
    evaluated in the whitened tangent coordinates
    ``log(ref^{-1/2} Sigma ref^{-1/2})``, whose Frobenius norm equals the exact
    Riemannian inner-product norm ``||S_i - S_j||_{Sigma_ref}`` at ``Sigma_ref``.
    Pass ``whitened=False`` to compare against unwhitened Frobenius distances of
    verbatim Eq. 25 (``ref^{1/2} log(ref^{-1/2} Sigma ref^{-1/2}) ref^{1/2}``).
    When ``ref=None``, the Log-Euclidean map ``log(Sigma)`` (Eq. 26) is used.

    Returns a float in [-1.0, 1.0]. Values < 0.70 indicate geometric manifold shift.
    """
    covs = np.asarray(covariances, dtype=np.float64)
    if covs.ndim != 3 or covs.shape[0] < 3:
        raise ValueError("Need at least 3 SPD matrices to compute Pearson congruence.")
    d_airm = pairwise_airm_distances(covs, eig_floor=eig_floor)
    d_tan = pairwise_tangent_distances(covs, ref=ref, whitened=whitened, eig_floor=eig_floor)
    tri_idx = np.triu_indices(covs.shape[0], k=1)
    v_airm = d_airm[tri_idx]
    v_tan = d_tan[tri_idx]
    if np.std(v_airm) < 1e-12 or np.std(v_tan) < 1e-12:
        return 0.0
    corr = float(pearsonr(v_airm, v_tan).statistic)
    return float(np.clip(corr, -1.0, 1.0))


def diagnose_congruence(
    r_value: float,
    threshold: float = DEFAULT_CONGRUENCE_THRESHOLD,
) -> str:
    """Map Tangent-Geodesic Congruence r to a diagnostic status label (Table 1 & Table 4)."""
    if r_value < 0.55:
        return "Distance Geometry Distortion"
    if r_value < threshold:
        return "Moderate Spatial Domain Shift"
    return "Isometric Manifold Congruence"
