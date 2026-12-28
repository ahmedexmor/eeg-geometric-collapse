# Copyright 2026 Ahmed El Badaoui and co-authors
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Smoke tests for DiagnosticProbe, CLI --demo, plotting, and CITATION.cff."""

import sys
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from eeg_collapse.cli import main, run_demo_audit
from eeg_collapse.wrappers import CollapsedEEGProbe, DiagnosticProbe


class TestWrappersAndCLI(unittest.TestCase):
    def test_diagnostic_probe_captures_and_cleans_hooks(self):
        model = CollapsedEEGProbe(num_channels=8, in_features=5, hidden_dim=16, num_layers=2)
        x = torch.randn(4, 8, 5)
        with DiagnosticProbe(model, ["gcn_layers.0", "encoder"]) as probe:
            out = model(x)
            self.assertEqual(out.shape, (4, 3))
            g0 = probe.get_numpy("gcn_layers.0", concat=True)
            enc = probe.get_numpy("encoder", concat=True)
            self.assertEqual(g0.shape, (4, 8, 16))
            self.assertEqual(enc.shape, (4, 16))
        self.assertEqual(len(probe._handles), 0)

    def test_cli_demo_and_plot_export(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            code = main(["--demo", "--output-dir", tmpdir, "--batch-size", "96", "--dim", "32"])
            self.assertEqual(code, 0)
            expected = [
                "dirichlet_energy_decay.png",
                "nrui_collapse_trajectories.png",
                "manifold_distance_congruence.png",
            ]
            for name in expected:
                path = Path(tmpdir) / name
                self.assertTrue(path.exists(), f"Missing plot: {path}")
                self.assertGreater(path.stat().st_size, 1024)

    def test_demo_audit_shows_expected_contrast(self):
        summary = run_demo_audit(seed=42, batch_size=96, dim=32, channels=16)
        self.assertLess(summary["nrui_collapsed"], 0.70)
        self.assertGreater(summary["nrui_regularized"], 0.75)
        self.assertGreater(summary["dirichlet_regularized_last"], summary["dirichlet_collapsed_last"])
        self.assertGreater(summary["congruence_aligned"], summary["congruence_unaligned"])

    def test_citation_cff_valid_yaml(self):
        cff_path = REPO_ROOT / "CITATION.cff"
        self.assertTrue(cff_path.exists())
        data = yaml.safe_load(cff_path.read_text(encoding="utf-8"))
        self.assertEqual(data["cff-version"], "1.2.0")
        self.assertEqual(data["license"], "Apache-2.0")
        self.assertEqual(data["doi"], "10.3390/signals7040076")
        self.assertEqual(len(data["authors"]), 5)
        expected_orcids = [
            "https://orcid.org/0009-0006-0365-4589",
            "https://orcid.org/0000-0001-9632-9246",
            "https://orcid.org/0009-0006-5333-0259",
            "https://orcid.org/0000-0003-1089-9948",
            "https://orcid.org/0000-0002-1456-0661",
        ]
        self.assertEqual([a["orcid"] for a in data["authors"]], expected_orcids)
        self.assertEqual([a["orcid"] for a in data["preferred-citation"]["authors"]], expected_orcids)
        self.assertEqual(data["preferred-citation"]["journal"], "Signals")


if __name__ == "__main__":
    unittest.main()
