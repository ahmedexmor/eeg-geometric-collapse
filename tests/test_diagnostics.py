# Copyright 2026 Ahmed El Badaoui and co-authors
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Analytical unit tests for Dirichlet Energy, NRUI, and Riemannian diagnostics."""

import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eeg_collapse.dirichlet import (
    dirichlet_energy,
    layerwise_oversmoothing_ratios,
    normalized_dirichlet_energy,
    normalized_laplacian,
    propagation_matrix,
    subdominant_spectral_radius,
)
from eeg_collapse.nrui import compute_nrui, is_collapsed
from eeg_collapse.riemannian import (
    airm_distance,
    ensure_spd,
    pairwise_airm_distances,
    riemannian_geometric_mean,
    rpa_align_covariances,
    tangent_geodesic_congruence,
)


class TestDirichletEnergy(unittest.TestCase):
    def test_constant_signal_regular_graph_is_zero(self):
        # Complete graph is degree-regular, so L_sym @ 1 == 0.
        n = 8
        adj = np.ones((n, n), dtype=np.float64) - np.eye(n)
        lap = normalized_laplacian(adj, add_self_loops=True)
        h_const = np.ones((n, 4), dtype=np.float64) * 3.5
        energy = dirichlet_energy(h_const, lap)
        self.assertAlmostEqual(energy, 0.0, places=10)

    def test_null_eigenvector_irregular_graph_is_zero(self):
        # Theorem 1: u_1 = D_tilde^{1/2} 1 is always in null(L_sym).
        adj = np.array(
            [
                [0.0, 1.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        )
        a_tilde = adj + np.eye(4)
        u1 = np.sqrt(np.sum(a_tilde, axis=1, keepdims=True))
        lap = normalized_laplacian(adj, add_self_loops=True)
        self.assertAlmostEqual(dirichlet_energy(u1, lap), 0.0, places=10)

    def test_theorem_1_exponential_decay_bound(self):
        rng = np.random.default_rng(7)
        adj = np.array(
            [
                [0.0, 0.9, 0.4, 0.2, 0.0],
                [0.9, 0.0, 0.8, 0.1, 0.2],
                [0.4, 0.8, 0.0, 0.9, 0.3],
                [0.2, 0.1, 0.9, 0.0, 0.85],
                [0.0, 0.2, 0.3, 0.85, 0.0],
            ]
        )
        p = propagation_matrix(adj, add_self_loops=True)
        lap = normalized_laplacian(adj, add_self_loops=True)
        rho = subdominant_spectral_radius(lap)
        self.assertLess(rho, 1.0)

        h0 = rng.standard_normal((5, 6))
        e0 = dirichlet_energy(h0, lap)
        layers = [h0]
        h = h0
        for layer_idx in range(1, 5):
            h = p @ h
            layers.append(h)
            el = dirichlet_energy(h, lap)
            self.assertLessEqual(el, (rho ** (2 * layer_idx)) * e0 + 1e-10)

        stats = layerwise_oversmoothing_ratios(layers, lap)
        self.assertEqual(len(stats["energies"]), 5)
        self.assertAlmostEqual(stats["retention_ratios"][0], 1.0, places=10)
        self.assertLess(stats["retention_ratios"][-1], stats["retention_ratios"][1])
        self.assertGreaterEqual(normalized_dirichlet_energy(h0, lap), 0.0)


class TestNRUI(unittest.TestCase):
    def test_isotropic_covariance_near_one(self):
        rng = np.random.default_rng(12)
        b, d = 128, 32
        raw = rng.standard_normal((b, d))
        # Orthogonalize columns so (1/B) Z^T Z == I_d exactly.
        q, _ = np.linalg.qr(raw)
        z_iso = q * np.sqrt(b)
        score = compute_nrui(z_iso)
        self.assertGreater(score, 0.999)
        self.assertFalse(is_collapsed(score))

    def test_rank_one_collapsed_below_threshold(self):
        rng = np.random.default_rng(3)
        b, d = 128, 64
        latent_1d = rng.standard_normal((b, 1))
        direction = rng.standard_normal((1, d))
        z_rank1 = latent_1d @ direction
        score = compute_nrui(z_rank1)
        self.assertLess(score, 0.05)
        self.assertTrue(is_collapsed(score))

    def test_small_batch_warns(self):
        rng = np.random.default_rng(0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _ = compute_nrui(rng.standard_normal((16, 32)))
        self.assertTrue(any("B > d" in str(w.message) for w in caught))


class TestRiemannian(unittest.TestCase):
    def _make_spd(self, rng: np.random.Generator, n: int = 6) -> np.ndarray:
        a = rng.standard_normal((n, n * 3))
        return ensure_spd((a @ a.T) / (n * 3), ridge=0.05)

    def test_airm_symmetry_zero_diagonal_and_congruence_invariance(self):
        rng = np.random.default_rng(99)
        s1 = self._make_spd(rng)
        s2 = self._make_spd(rng)
        s3 = self._make_spd(rng)

        self.assertAlmostEqual(airm_distance(s1, s1), 0.0, places=9)
        self.assertAlmostEqual(airm_distance(s1, s2), airm_distance(s2, s1), places=9)

        # Theorem 2 part 1: AIRM is invariant under M in GL(N).
        u, _, vt = np.linalg.svd(rng.standard_normal((6, 6)))
        m = (u * np.geomspace(0.4, 3.0, 6)) @ vt
        d_src = airm_distance(s1, s2)
        d_tgt = airm_distance(m @ s1 @ m.T, m @ s2 @ m.T)
        self.assertAlmostEqual(d_src, d_tgt, places=7)

        dmat = pairwise_airm_distances(np.stack([s1, s2, s3], axis=0))
        np.testing.assert_allclose(dmat, dmat.T, atol=1e-9)
        np.testing.assert_allclose(np.diag(dmat), 0.0, atol=1e-9)

    def test_tangent_geodesic_congruence_bounds(self):
        rng = np.random.default_rng(21)
        covs = np.stack([self._make_spd(rng, n=5) for _ in range(10)], axis=0)
        r_log_euclid = tangent_geodesic_congruence(covs, ref=None)
        self.assertGreaterEqual(r_log_euclid, -1.0)
        self.assertLessEqual(r_log_euclid, 1.0)

        mean = riemannian_geometric_mean(covs)
        # Default whitened=True matches exact Riemannian tangent norm at ref=mean.
        r_ref_whitened = tangent_geodesic_congruence(covs, ref=mean)
        r_ref_explicit = tangent_geodesic_congruence(covs, ref=mean, whitened=True)
        self.assertAlmostEqual(r_ref_whitened, r_ref_explicit, places=12)
        self.assertGreater(r_ref_whitened, 0.8)

        r_ref_unwhitened = tangent_geodesic_congruence(covs, ref=mean, whitened=False)
        self.assertGreaterEqual(r_ref_unwhitened, -1.0)
        self.assertLessEqual(r_ref_unwhitened, 1.0)

        aligned = rpa_align_covariances(covs, ref=mean)
        r_aligned = tangent_geodesic_congruence(aligned, ref=None)
        self.assertGreaterEqual(r_aligned, -1.0)
        self.assertLessEqual(r_aligned, 1.0)
        self.assertGreater(r_aligned, 0.8)


if __name__ == "__main__":
    unittest.main()
