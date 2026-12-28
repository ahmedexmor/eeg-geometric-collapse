# Copyright 2026 Ahmed El Badaoui and co-authors
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Command-line interface for running the 3-metric EEG collapse audit."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from eeg_collapse.dirichlet import (
    build_distance_adjacency,
    diagnose_oversmoothing,
    dirichlet_energy,
    normalized_laplacian,
)
from eeg_collapse.nrui import compute_nrui, diagnose_nrui
from eeg_collapse.plotting import (
    plot_dirichlet_decay,
    plot_manifold_congruence,
    plot_nrui_trajectories,
)
from eeg_collapse.riemannian import (
    diagnose_congruence,
    pairwise_airm_distances,
    pairwise_tangent_distances,
    riemannian_geometric_mean,
    rpa_align_covariances,
    tangent_geodesic_congruence,
)
from eeg_collapse.wrappers import (
    CollapsedEEGProbe,
    DiagnosticProbe,
    RegularizedEEGProbe,
)


def _generate_synthetic_spd_batch(
    rng: np.random.Generator,
    count: int = 24,
    channels: int = 12,
    samples: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate source SPD covariances and a GL(N)-shifted target domain batch."""
    source_covs = []
    for _ in range(count):
        # Heterogeneous anisotropic covariance spectra across trials.
        q, _ = np.linalg.qr(rng.standard_normal((channels, channels)))
        eigs = np.exp(rng.uniform(-1.8, 1.8, size=channels))
        cov = (q * eigs) @ q.T
        cov = 0.5 * (cov + cov.T) + 0.02 * np.eye(channels)
        source_covs.append(cov)
    source = np.stack(source_covs, axis=0)

    # Non-orthogonal ill-conditioned linear transmission matrix M in GL(N).
    u, _, vt = np.linalg.svd(rng.standard_normal((channels, channels)))
    singular_vals = np.geomspace(0.2, 5.0, channels)
    m_shift = (u * singular_vals) @ vt
    target = np.stack([m_shift @ c @ m_shift.T for c in source], axis=0)
    return source, target


def run_demo_audit(
    seed: int = 42,
    batch_size: int = 128,
    dim: int = 64,
    channels: int = 32,
    in_features: int = 5,
    output_dir: str | Path | None = None,
) -> dict[str, object]:
    """Run all three diagnostic metrics on synthetic EEG tensors and demo probes."""
    if batch_size <= dim:
        raise ValueError(f"--batch-size ({batch_size}) must exceed --dim ({dim}) for NRUI.")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Spatially structured synthetic node features (strong channel contrast).
    x_np = rng.standard_normal((batch_size, channels, in_features)).astype(np.float32)
    x = torch.from_numpy(x_np)

    layer_names = ["gcn_layers.0", "gcn_layers.1", "gcn_layers.2", "gcn_layers.3", "encoder"]
    collapsed_model = CollapsedEEGProbe(
        num_channels=channels,
        in_features=in_features,
        hidden_dim=dim,
        num_layers=4,
    )
    regularized_model = RegularizedEEGProbe(
        num_channels=channels,
        in_features=in_features,
        hidden_dim=dim,
        num_layers=4,
    )

    collapsed_model.eval()
    regularized_model.eval()

    with torch.no_grad():
        with DiagnosticProbe(collapsed_model, layer_names) as p_col:
            _ = collapsed_model(x)
            col_layers = [p_col.get_numpy(n, concat=True) for n in layer_names[:4]]
            col_z = p_col.get_numpy("encoder", concat=True)

        with DiagnosticProbe(regularized_model, layer_names) as p_reg:
            _ = regularized_model(x)
            reg_layers = [p_reg.get_numpy(n, concat=True) for n in layer_names[:4]]
            reg_z = p_reg.get_numpy("encoder", concat=True)

    # 1. Graph Dirichlet Energy across layers
    adj_dense = np.ones((channels, channels), dtype=np.float64) * 0.85
    np.fill_diagonal(adj_dense, 1.0)
    lap_dense = normalized_laplacian(adj_dense, add_self_loops=True)
    adj_hollow = build_distance_adjacency(channels, decay=3.0, threshold=0.25, hollow=True)
    lap_hollow = normalized_laplacian(adj_hollow, add_self_loops=False)

    col_energies = [dirichlet_energy(h, lap_dense) for h in col_layers]
    reg_energies = [dirichlet_energy(h, lap_hollow) for h in reg_layers]

    # 2. NRUI on latent encoder batch
    col_nrui = compute_nrui(col_z)
    reg_nrui = compute_nrui(reg_z)

    # 3. Tangent-Geodesic Congruence under non-orthogonal subject shift
    _, target_covs = _generate_synthetic_spd_batch(rng, count=20, channels=12, samples=64)
    r_unaligned = tangent_geodesic_congruence(target_covs, ref=None)
    ref_mean = riemannian_geometric_mean(target_covs)
    aligned_covs = rpa_align_covariances(target_covs, ref=ref_mean)
    r_aligned = tangent_geodesic_congruence(aligned_covs, ref=None)

    summary = {
        "dirichlet_collapsed_last": col_energies[-1],
        "dirichlet_collapsed_state": diagnose_oversmoothing(col_energies[-1], layer_index=3),
        "dirichlet_regularized_last": reg_energies[-1],
        "dirichlet_regularized_state": diagnose_oversmoothing(reg_energies[-1], layer_index=3),
        "nrui_collapsed": col_nrui,
        "nrui_collapsed_state": diagnose_nrui(col_nrui),
        "nrui_regularized": reg_nrui,
        "nrui_regularized_state": diagnose_nrui(reg_nrui),
        "congruence_unaligned": r_unaligned,
        "congruence_unaligned_state": diagnose_congruence(r_unaligned),
        "congruence_aligned": r_aligned,
        "congruence_aligned_state": diagnose_congruence(r_aligned),
        "saved_plots": [],
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        p1 = plot_dirichlet_decay(
            {
                "Collapsed Dense GCN (demo)": col_energies,
                "Regularized Hollow GCN (demo)": reg_energies,
            },
            out / "dirichlet_energy_decay.png",
        )
        # Illustrative step curves anchored to measured start/end NRUI.
        steps = np.linspace(0.0, 1.0, 30)
        col_traj = 0.92 * (1.0 - steps) + col_nrui * steps
        reg_traj = 0.94 * (1.0 - steps) + reg_nrui * steps
        p2 = plot_nrui_trajectories(
            {
                "Collapsed Bottleneck (demo)": col_traj,
                "Hypersphere Regularized (demo)": reg_traj,
            },
            out / "nrui_collapse_trajectories.png",
        )
        d_airm = pairwise_airm_distances(target_covs)
        d_tan_un = pairwise_tangent_distances(target_covs, ref=None)
        d_tan_al = pairwise_tangent_distances(aligned_covs, ref=None)
        tri = np.triu_indices(target_covs.shape[0], k=1)
        p3 = plot_manifold_congruence(
            d_airm[tri],
            {
                f"Shifted Log-Euclidean (r={r_unaligned:.2f})": d_tan_un[tri],
                f"RPA-Aligned (r={r_aligned:.2f})": d_tan_al[tri],
            },
            out / "manifold_distance_congruence.png",
        )
        summary["saved_plots"] = [str(p1), str(p2), str(p3)]

    return summary


def _print_report(summary: dict[str, object]) -> None:
    print("EEG Geometric & Representation Collapse Audit (--demo)")
    print("-" * 74)
    print(
        f"1. Dirichlet E_Dir (L3) | Collapsed:   {summary['dirichlet_collapsed_last']:.3e} "
        f"[{summary['dirichlet_collapsed_state']}]"
    )
    print(
        f"                        | Regularized: {summary['dirichlet_regularized_last']:.3e} "
        f"[{summary['dirichlet_regularized_state']}]"
    )
    print(
        f"2. NRUI (threshold 0.70)| Collapsed:   {summary['nrui_collapsed']:.4f} "
        f"[{summary['nrui_collapsed_state']}]"
    )
    print(
        f"                        | Regularized: {summary['nrui_regularized']:.4f} "
        f"[{summary['nrui_regularized_state']}]"
    )
    print(
        f"3. Manifold r (th 0.70) | Unaligned:   {summary['congruence_unaligned']:.4f} "
        f"[{summary['congruence_unaligned_state']}]"
    )
    print(
        f"                        | RPA-Aligned: {summary['congruence_aligned']:.4f} "
        f"[{summary['congruence_aligned_state']}]"
    )
    plots = summary["saved_plots"]
    if plots:
        print("-" * 74)
        for p in plots:
            print(f"Saved plot: {p}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eeg-collapse-audit",
        description="Audit spatiotemporal EEG classifiers for collapse pathologies.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the 3-metric diagnostic audit on synthetic EEG tensors.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional directory to save diagnostic PNG plots.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Synthetic batch size B > d (default: 128).",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=64,
        help="Synthetic latent dimension d (default: 64).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.demo:
        parser.error("Currently only --demo mode is supported without custom loader scripts.")
    summary = run_demo_audit(
        seed=args.seed,
        batch_size=args.batch_size,
        dim=args.dim,
        output_dir=args.output_dir,
    )
    _print_report(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
