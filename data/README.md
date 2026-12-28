# Benchmark Datasets

This repository **does not** redistribute raw EEG datasets. Download them directly from the official dataset portals listed in the paper (`10.3390/signals7040076`):

| Dataset | Channels ($N$) | Official Source | Typical Spectral Tensor Shape |
| :--- | :---: | :--- | :--- |
| **DEAP** | 32 | [http://www.eecs.qmul.ac.uk/mmv/datasets/deap/](http://www.eecs.qmul.ac.uk/mmv/datasets/deap/) | `(trials, L=15, N=32, F=5)` |
| **DREAMER** | 14 | [https://zenodo.org/records/546113](https://zenodo.org/records/546113) | `(trials, L, N=14, F=5)` |
| **SEED** | 62 | [https://bcmi.sjtu.edu.cn/home/seed/seed.html](https://bcmi.sjtu.edu.cn/home/seed/seed.html) | `(trials, L, N=62, F=5)` |

## Expected Input Conventions

- **Spatial Graph Feature Tensor (`H`)**: `(N, d)` or `(B, N, d)` node representations for Graph Dirichlet Energy auditing.
- **Latent Embedding Batch (`Z`)**: `(B, d)` with `B > d` (default paper reference: `B=128, d=64`) for NRUI rank-collapse auditing.
- **Spatial Covariance Matrices (`Sigma`)**: `(M, N, N)` symmetric positive definite (SPD) matrices computed as `(1 / (T - 1)) * Y @ Y^T` from bandpass-filtered EEG windows `Y` of shape `(N, T)`.
- **Differential Entropy Features**: computed over 5 standard bands (`delta` 1–3 Hz, `theta` 4–7 Hz, `alpha` 8–13 Hz, `beta` 14–30 Hz, `gamma` 31–50 Hz).

All local files under `data/` (except this `README.md`) are ignored by `.gitignore`.
