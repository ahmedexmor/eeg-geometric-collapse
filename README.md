# eeg-geometric-collapse

[![DOI](https://img.shields.io/badge/DOI-10.3390%2Fsignals7040076-2B4C7E.svg)](https://doi.org/10.3390/signals7040076)
[![MDPI Signals](https://img.shields.io/badge/MDPI%20Signals-Open%20Access-1F2933.svg)](https://doi.org/10.3390/signals7040076)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-C58B2A.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-2B4C7E.svg)](pyproject.toml)

Standalone mathematical diagnostic toolkit accompanying:

> **Representation and Geometric Collapse in Spatiotemporal EEG Classifiers: A Mathematical Diagnostic Framework**  
> Ahmed El Badaoui, Hicham Ben Alla, Manal Hilali, Said Ben Alla, and Abdellah Ezzati  
> *Signals* 2026, 7(4), 76 · [https://doi.org/10.3390/signals7040076](https://doi.org/10.3390/signals7040076)

## Scope

This package provides the three mathematical collapse diagnostics, EEG preprocessing helpers (Butterworth bandpass, Differential Entropy, SNR), paired Wilcoxon signed-rank testing with Holm-Bonferroni correction, a PyTorch forward-hook probe (`DiagnosticProbe`), and publication-style Matplotlib plotting utilities.

> **Honest Scope Note:** This repository is a **standalone diagnostic toolkit**. Model training code for separate research architectures referenced in the paper's benchmark tables (such as IGM and HR-Mamba) is kept in separate repositories and is not included here. Demo probes in `eeg_collapse.wrappers` are minimal synthetic spatiotemporal classifiers used solely to demonstrate the diagnostics.

## The Three Diagnostic Metrics

| Metric | Module | Collapse Threshold |
| :--- | :--- | :--- |
| **Graph Dirichlet Energy** | `eeg_collapse.dirichlet` | $`\mathcal{E}_{\mathrm{Dir}}(\mathbf{H}^{(l)}) < 10^{-3}`$ at $`l \ge 3`$ (over-smoothing) |
| **Normalized Rank Uniformity Index (NRUI)** | `eeg_collapse.nrui` | $`\mathrm{NRUI} < 0.70`$ (dimensional collapse; requires $`B > d`$) |
| **Tangent-Geodesic Congruence** | `eeg_collapse.riemannian` | $`r_{\mathrm{congruence}} < 0.70`$ (manifold distortion) |

**Graph Dirichlet Energy** (spatial over-smoothing):

```math
\mathcal{E}_{\mathrm{Dir}}(\mathbf{H}) = \operatorname{Tr}(\mathbf{H}^\top \mathbf{L}_{\mathrm{sym}} \mathbf{H}), \qquad \mathbf{L}_{\mathrm{sym}} = \mathbf{I}_N - \tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}
```

**Normalized Rank Uniformity Index (NRUI)** (dimensional collapse):

```math
\mathrm{NRUI}(\mathbf{Z}) = -\frac{1}{\log d}\sum_{i=1}^{d} p_i \log(p_i + \epsilon), \qquad p_i = \frac{\mu_i}{d}, \qquad \epsilon = 10^{-8}
```

**Tangent-Geodesic Congruence** (manifold distortion):

Pearson correlation $`r_{\mathrm{congruence}}`$ between upper-triangular pairwise AIRM geodesic distances $`d_{\mathrm{AIRM}}(\mathbf{\Sigma}_i, \mathbf{\Sigma}_j)`$ and tangent-space distances $`\|\mathbf{S}_i - \mathbf{S}_j\|_{\mathbf{\Sigma}_{\mathrm{ref}}}`$ (or $`\|\mathbf{S}_i - \mathbf{S}_j\|_F`$ under the Log-Euclidean map at $`\mathbf{\Sigma}_{\mathrm{ref}} = \mathbf{I}_N`$).

## Installation

```bash
pip install -e ".[dev]"
```

## Quickstart

Run the end-to-end 3-metric diagnostic audit on synthetic spatiotemporal EEG tensors:

```bash
eeg-collapse-audit --demo --output-dir outputs/demo --seed 42 --batch-size 128 --dim 64
```

This prints a summary table comparing a collapsed baseline probe against a regularized demo probe (hollow graph + hypersphere perturbation + RPA-aligned covariance), and saves three diagnostic figures into `outputs/demo/`.

### Python API

```python
import numpy as np
import torch
from eeg_collapse import (
    dirichlet_energy,
    normalized_laplacian,
    compute_nrui,
    tangent_geodesic_congruence,
    DiagnosticProbe,
)

# 1. Graph Dirichlet Energy (Eq. 9-10)
L_sym = normalized_laplacian(adj, add_self_loops=True)
energy = dirichlet_energy(H, L_sym)

# 2. NRUI on latent embeddings (B > d, e.g., B=128, d=64)
nrui_score = compute_nrui(Z, eps=1e-8)

# 3. Tangent-Geodesic Congruence on SPD covariances
# With ref=None: Log-Euclidean map (Eq. 26). With ref=Sigma_ref: whitened=True
# (default) computes the exact Riemannian tangent norm ||S_i - S_j||_{Sigma_ref};
# pass whitened=False for unwhitened Frobenius distance on verbatim Eq. 25.
r_score = tangent_geodesic_congruence(cov_matrices, ref=None)
```

## Benchmark Datasets

Raw datasets are not distributed in this repository. Official portals from the paper:

- **DEAP (32 channels):** <http://www.eecs.qmul.ac.uk/mmv/datasets/deap/>
- **DREAMER (14 channels):** <https://zenodo.org/records/546113>
- **SEED (62 channels):** <https://bcmi.sjtu.edu.cn/home/seed/seed.html>

See [`data/README.md`](data/README.md) for expected tensor shapes.

## Citation

```bibtex
@article{elbadaoui2026collapse,
  author  = {El Badaoui, Ahmed and Ben Alla, Hicham and Hilali, Manal and Ben Alla, Said and Ezzati, Abdellah},
  title   = {Representation and Geometric Collapse in Spatiotemporal EEG Classifiers: A Mathematical Diagnostic Framework},
  journal = {Signals},
  year    = {2026},
  volume  = {7},
  number  = {4},
  pages   = {76},
  doi     = {10.3390/signals7040076},
  url     = {https://doi.org/10.3390/signals7040076}
}
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for author attribution.
