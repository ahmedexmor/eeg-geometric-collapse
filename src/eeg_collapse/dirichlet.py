# Copyright 2026 Ahmed El Badaoui and co-authors
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Graph Dirichlet Energy diagnostics for spatial over-smoothing in EEG GCNs.

References equations from El Badaoui et al., Signals 2026, 7(4), 76
(DOI: 10.3390/signals7040076), Section 3:
- Normalized propagation matrix: P = D_tilde^{-1/2} A_tilde D_tilde^{-1/2} (Eq. 9)
- Symmetric normalized Laplacian: L_sym = I_N - P (Eq. 9)
- Graph Dirichlet Energy: E_Dir(H) = Tr(H^T L_sym H) (Eq. 10)
- Exponential decay bound (Theorem 1): E_Dir(H^(l)) <= rho^(2l) E_Dir(H^(0)) (Eq. 11)
  where rho = max(|1 - lambda_2|, |1 - lambda_N|) < 1.

Note on the nullspace of L_sym:
  The zero-eigenvalue eigenvector of L_sym is u_1 = D_tilde^{1/2} 1 (Theorem 1).
  For a constant signal H = c * 1, E_Dir(H) == 0 holds identically on degree-regular
  graphs (or under the unnormalized Laplacian L = D - A).
"""

from __future__ import annotations

import numpy as np

DEFAULT_OVERSMOOTHING_THRESHOLD = 1e-3


def _ensure_square_2d(matrix: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} must be a square 2D array, got shape {arr.shape}.")
    return arr


def propagation_matrix(
    adj: np.ndarray,
    add_self_loops: bool = True,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute symmetric degree-normalized propagation matrix P (Eq. 9).

    Parameters
    ----------
    adj : np.ndarray of shape (N, N)
        Channel adjacency matrix (symmetric non-negative weights recommended).
    add_self_loops : bool, default=True
        If True, forms A_tilde = A + I_N as in standard GCNs (Eq. 1, Eq. 9).
        Set False for hollow-graph regularization checks where diag(A) = 0.
    eps : float, default=1e-12
        Numerical stability floor for inverse square-root degrees.
    """
    a = _ensure_square_2d(adj, "adj").copy()
    if add_self_loops:
        np.fill_diagonal(a, a.diagonal() + 1.0)
    degrees = np.sum(a, axis=1)
    inv_sqrt_deg = np.where(degrees > eps, np.power(np.maximum(degrees, eps), -0.5), 0.0)
    return (inv_sqrt_deg[:, None] * a) * inv_sqrt_deg[None, :]


def normalized_laplacian(
    adj: np.ndarray,
    add_self_loops: bool = True,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute symmetric normalized graph Laplacian L_sym = I_N - P (Eq. 9)."""
    p = propagation_matrix(adj, add_self_loops=add_self_loops, eps=eps)
    n = p.shape[0]
    lap = np.eye(n, dtype=np.float64) - p
    # Symmetrize against tiny floating-point asymmetries.
    return 0.5 * (lap + lap.T)


def dirichlet_energy(features: np.ndarray, laplacian: np.ndarray) -> float:
    """Compute Graph Dirichlet Energy E_Dir(H) = Tr(H^T L_sym H) (Eq. 10).

    Supports node feature matrices of shape (N, d) or batched tensors of shape
    (B, N, d), returning the batch-averaged energy when batched.
    """
    lap = _ensure_square_2d(laplacian, "laplacian")
    h = np.asarray(features, dtype=np.float64)
    if h.ndim == 2:
        if h.shape[0] != lap.shape[0]:
            raise ValueError(
                f"Feature node count ({h.shape[0]}) does not match laplacian ({lap.shape[0]})."
            )
        energy = float(np.sum(h * (lap @ h)))
        return max(0.0, energy)
    if h.ndim == 3:
        if h.shape[1] != lap.shape[0]:
            raise ValueError(
                f"Feature node count ({h.shape[1]}) does not match laplacian ({lap.shape[0]})."
            )
        lh = np.einsum("ij,bjk->bik", lap, h)
        energies = np.sum(h * lh, axis=(1, 2))
        return max(0.0, float(np.mean(energies)))
    raise ValueError(f"features must have shape (N, d) or (B, N, d), got {h.shape}.")


def normalized_dirichlet_energy(
    features: np.ndarray,
    laplacian: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Compute scale-normalized Dirichlet energy E_Dir(H) / ||H||_F^2."""
    h = np.asarray(features, dtype=np.float64)
    if h.ndim == 2:
        denom = float(np.sum(h * h))
    elif h.ndim == 3:
        denom = float(np.mean(np.sum(h * h, axis=(1, 2))))
    else:
        raise ValueError(f"features must have shape (N, d) or (B, N, d), got {h.shape}.")
    if denom <= eps:
        return 0.0
    return dirichlet_energy(h, laplacian) / denom


def layerwise_oversmoothing_ratios(
    layer_features: list[np.ndarray],
    laplacian: np.ndarray,
    eps: float = 1e-12,
) -> dict[str, list[float]]:
    """Compute per-layer Dirichlet energies and retention ratios E_Dir^(l) / E_Dir^(0)."""
    if not layer_features:
        raise ValueError("layer_features must be a non-empty list.")
    energies = [dirichlet_energy(h, laplacian) for h in layer_features]
    e0 = energies[0]
    ratios = [e / e0 if e0 > eps else 0.0 for e in energies]
    step_ratios = [
        energies[i] / energies[i - 1] if energies[i - 1] > eps else 0.0
        for i in range(1, len(energies))
    ]
    return {
        "energies": energies,
        "retention_ratios": ratios,
        "step_ratios": step_ratios,
    }


def subdominant_spectral_radius(laplacian: np.ndarray) -> float:
    """Compute rho = max(|1 - lambda_2|, |1 - lambda_N|) from Theorem 1 (Eq. 11)."""
    lap = _ensure_square_2d(laplacian, "laplacian")
    eigvals = np.linalg.eigvalsh(0.5 * (lap + lap.T))
    if eigvals.size < 2:
        return 0.0
    lambda_2 = float(eigvals[1])
    lambda_n = float(eigvals[-1])
    return max(abs(1.0 - lambda_2), abs(1.0 - lambda_n))


def hollow_graph_adjacency(adj: np.ndarray) -> np.ndarray:
    """Enforce Hollow Graph Regularization by setting diag(A) = 0 (Section 7)."""
    a = _ensure_square_2d(adj, "adj").copy()
    np.fill_diagonal(a, 0.0)
    return a


def build_distance_adjacency(
    num_channels: int,
    decay: float = 5.0,
    threshold: float = 0.1,
    hollow: bool = False,
) -> np.ndarray:
    """Construct a synthetic 1D spatial-prior adjacency matrix for demos/tests."""
    idx = np.arange(num_channels)
    dist = np.abs(idx[:, None] - idx[None, :])
    adj = np.exp(-dist / float(decay))
    adj[adj < threshold] = 0.0
    if hollow:
        np.fill_diagonal(adj, 0.0)
    return adj


def diagnose_oversmoothing(
    energy: float,
    layer_index: int = 3,
    threshold: float = DEFAULT_OVERSMOOTHING_THRESHOLD,
) -> str:
    """Map measured Dirichlet energy to a qualitative diagnostic label (Table 4)."""
    if layer_index >= 3 and energy < threshold:
        return "Severe Over-smoothing" if energy < threshold * 0.1 else "Impending Over-smoothing"
    return "Stable Spatial Contrast"
