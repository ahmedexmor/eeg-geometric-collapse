# Copyright 2026 Ahmed El Badaoui and co-authors
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Normalized Rank Uniformity Index (NRUI) for dimensional collapse auditing.

References equations from El Badaoui et al., Signals 2026, 7(4), 76
(DOI: 10.3390/signals7040076), Section 4.2 & Section 6.5:
- Standardized latent matrix: Z_ij = (H_ij - mu_j) / sigma_j (Eq. 16), B > d
- Empirical cross-correlation: C = (1 / B) Z^T Z in R^{d x d} (Eq. 17)
- Eigenvalue simplex distribution: p_i = mu_i / d (Eq. 19)
- NRUI(Z) = -(1 / log(d)) * sum_i p_i * log(p_i + eps) (Eq. 20)
  with default stabilization eps = 1e-8 and paper reference B = 128, d = 64.
- Collapse threshold: NRUI < 0.70 signals dimensional rank collapse.
"""

from __future__ import annotations

import warnings

import numpy as np

DEFAULT_NRUI_EPS = 1e-8
DEFAULT_COLLAPSE_THRESHOLD = 0.70
PAPER_DEFAULT_BATCH_SIZE = 128
PAPER_DEFAULT_DIM = 64


def standardize_latent_batch(
    embeddings: np.ndarray,
    eps: float = DEFAULT_NRUI_EPS,
) -> np.ndarray:
    """Standardize latent embeddings Z across the batch dimension (Eq. 16).

    Constant columns (std <= eps) are left centered at zero rather than
    producing NaNs/Infs.
    """
    h = np.asarray(embeddings, dtype=np.float64)
    if h.ndim != 2:
        raise ValueError(f"embeddings must be a 2D array of shape (B, d), got {h.shape}.")
    mean = np.mean(h, axis=0, keepdims=True)
    std = np.std(h, axis=0, keepdims=True)
    safe_std = np.where(std > eps, std, 1.0)
    z = (h - mean) / safe_std
    z[:, (std.ravel() <= eps)] = 0.0
    return z


def latent_eigenvalue_distribution(
    embeddings: np.ndarray,
    eps: float = DEFAULT_NRUI_EPS,
    warn_small_batch: bool = True,
) -> np.ndarray:
    """Compute normalized covariance eigenvalue simplex vector p_i (Eq. 17-19)."""
    h = np.asarray(embeddings, dtype=np.float64)
    if h.ndim != 2:
        raise ValueError(f"embeddings must be a 2D array of shape (B, d), got {h.shape}.")
    batch_size, dim = h.shape
    if dim < 2:
        raise ValueError(f"Embedding dimension d must be >= 2 for NRUI, got d={dim}.")
    if warn_small_batch and batch_size <= dim:
        warnings.warn(
            f"NRUI expects B > d (paper default B={PAPER_DEFAULT_BATCH_SIZE}, "
            f"d={PAPER_DEFAULT_DIM}); got B={batch_size}, d={dim}. "
            "Small batches force artificial rank deficiency.",
            UserWarning,
            stacklevel=2,
        )

    z = standardize_latent_batch(h, eps=eps)
    cov = (z.T @ z) / float(batch_size)
    cov = 0.5 * (cov + cov.T)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(eigvals, 0.0)[::-1]

    # When all columns are non-constant, sum(eigvals) == d identically (Eq. 19).
    total = float(np.sum(eigvals))
    if total <= eps:
        p = np.zeros(dim, dtype=np.float64)
        p[0] = 1.0
        return p
    return eigvals / total


def compute_nrui(
    embeddings: np.ndarray,
    eps: float = DEFAULT_NRUI_EPS,
    warn_small_batch: bool = True,
) -> float:
    """Compute the Normalized Rank Uniformity Index NRUI(Z) in [0, 1] (Eq. 20).

    Parameters
    ----------
    embeddings : np.ndarray of shape (B, d)
        Latent representation batch. Paper reference defaults: B=128, d=64.
    eps : float, default=1e-8
        Log-stabilization constant inside log(p_i + eps).
    warn_small_batch : bool, default=True
        Emit a UserWarning if B <= d (paper Section 8 limitation).
    """
    p = latent_eigenvalue_distribution(
        embeddings,
        eps=eps,
        warn_small_batch=warn_small_batch,
    )
    dim = p.shape[0]
    entropy = -float(np.sum(p * np.log(p + eps)))
    nrui = entropy / float(np.log(dim))
    return float(np.clip(nrui, 0.0, 1.0))


def is_collapsed(
    nrui_score: float,
    threshold: float = DEFAULT_COLLAPSE_THRESHOLD,
) -> bool:
    """Return True if NRUI falls below the dimensional collapse threshold (0.70)."""
    return bool(nrui_score < threshold)


def diagnose_nrui(
    nrui_score: float,
    threshold: float = DEFAULT_COLLAPSE_THRESHOLD,
) -> str:
    """Map measured NRUI value to a diagnostic status label (Table 1 & Table 4)."""
    if nrui_score < threshold:
        return "Dimensional Rank Collapse"
    if nrui_score < 0.78:
        return "Mild Representation Shrinkage"
    return "Isotropic Variance Preservation"
