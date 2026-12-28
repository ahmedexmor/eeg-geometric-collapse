# Copyright 2026 Ahmed El Badaoui and co-authors
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Unit tests for EEG preprocessing helpers and statistical significance utilities."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eeg_collapse.preprocessing import (
    bandpass_filter,
    calculate_differential_entropy,
    calculate_eeg_snr,
)
from eeg_collapse.stats import (
    build_significance_matrix,
    format_significance_markdown,
    holm_bonferroni,
    paired_wilcoxon,
)


class TestPreprocessing(unittest.TestCase):
    def test_bandpass_preserves_alpha_and_attenuates_high_freq(self):
        fs = 128.0
        t = np.arange(0, 4, 1.0 / fs)
        alpha = np.sin(2.0 * np.pi * 10.0 * t)
        high_freq = np.sin(2.0 * np.pi * 45.0 * t)
        sig = np.stack([alpha + high_freq, alpha], axis=0)
        filt = bandpass_filter(sig, low=8.0, high=13.0, sample_rate=fs)
        self.assertEqual(filt.shape, sig.shape)
        # Filtered mixed signal should correlate strongly with pure alpha.
        corr = float(np.corrcoef(filt[0, 32:-32], alpha[32:-32])[0, 1])
        self.assertGreater(corr, 0.95)

    def test_differential_entropy_shape_and_finite(self):
        rng = np.random.default_rng(5)
        sig = rng.standard_normal((8, 512))
        de = calculate_differential_entropy(sig, sample_rate=128.0)
        self.assertEqual(de.shape, (8, 5))
        self.assertTrue(np.all(np.isfinite(de)))

    def test_snr_with_reference_and_psd_mode(self):
        rng = np.random.default_rng(11)
        t = np.arange(0, 4, 1.0 / 128.0)
        signal = 2.0 * np.sin(2.0 * np.pi * 10.0 * t)
        noise = 0.2 * rng.standard_normal(t.shape)
        snr_ref = calculate_eeg_snr(signal, noise_reference=noise)
        self.assertGreater(snr_ref, 10.0)

        snr_psd = calculate_eeg_snr(signal + noise, sample_rate=128.0)
        self.assertTrue(np.isfinite(snr_psd))
        self.assertGreater(snr_psd, 5.0)


class TestStats(unittest.TestCase):
    def test_paired_wilcoxon_identical_and_distinct(self):
        a = np.array([0.60, 0.65, 0.70, 0.72, 0.68, 0.75, 0.69, 0.71])
        b = a - 0.08
        same = paired_wilcoxon(a, a)
        self.assertEqual(same.p_value, 1.0)
        self.assertFalse(same.significant)

        diff = paired_wilcoxon(a, b, reference_model="IGM", baseline_model="DGCNN")
        self.assertGreater(diff.mean_diff, 0.07)
        self.assertTrue(diff.significant)

    def test_holm_bonferroni_monotonic(self):
        raw = np.array([0.004, 0.02, 0.04, 0.50])
        adj = holm_bonferroni(raw)
        self.assertAlmostEqual(adj[0], 0.016, places=9)
        self.assertAlmostEqual(adj[1], 0.06, places=9)
        self.assertAlmostEqual(adj[2], 0.08, places=9)
        self.assertAlmostEqual(adj[3], 0.50, places=9)

    def test_significance_matrix_and_markdown(self):
        scores = {
            "DEAP Arousal (2C)": {
                "Ref": np.array([0.70, 0.72, 0.74, 0.69, 0.71, 0.73, 0.75, 0.68]),
                "BaseA": np.array([0.60, 0.61, 0.63, 0.59, 0.62, 0.60, 0.64, 0.58]),
                "BaseB": np.array([0.72, 0.74, 0.73, 0.70, 0.72, 0.74, 0.76, 0.69]),
            }
        }
        mat = build_significance_matrix(scores, reference_model="Ref", apply_holm=True)
        self.assertIn("DEAP Arousal (2C)", mat)
        self.assertTrue(mat["DEAP Arousal (2C)"]["BaseA"]["significant"])
        md = format_significance_markdown(mat)
        self.assertIn("| Dataset & Task | BaseA | BaseB |", md)
        self.assertIn("DEAP Arousal (2C)", md)


if __name__ == "__main__":
    unittest.main()
