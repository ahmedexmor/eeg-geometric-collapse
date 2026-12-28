# Copyright 2026 Ahmed El Badaoui and co-authors
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""eeg-collapse: Mathematical diagnostics for spatiotemporal EEG classifiers."""

from eeg_collapse.dirichlet import (
    DEFAULT_OVERSMOOTHING_THRESHOLD,
    build_distance_adjacency,
    diagnose_oversmoothing,
    dirichlet_energy,
    hollow_graph_adjacency,
    layerwise_oversmoothing_ratios,
    normalized_dirichlet_energy,
    normalized_laplacian,
    propagation_matrix,
    subdominant_spectral_radius,
)
from eeg_collapse.nrui import (
    DEFAULT_COLLAPSE_THRESHOLD,
    DEFAULT_NRUI_EPS,
    PAPER_DEFAULT_BATCH_SIZE,
    PAPER_DEFAULT_DIM,
    compute_nrui,
    diagnose_nrui,
    is_collapsed,
    latent_eigenvalue_distribution,
    standardize_latent_batch,
)
from eeg_collapse.preprocessing import (
    DEFAULT_EEG_BANDS,
    bandpass_filter,
    butter_bandpass_coeffs,
    calculate_differential_entropy,
    calculate_eeg_snr,
)
from eeg_collapse.riemannian import (
    DEFAULT_CONGRUENCE_THRESHOLD,
    airm_distance,
    compute_spatial_covariance,
    diagnose_congruence,
    ensure_spd,
    log_map,
    pairwise_airm_distances,
    pairwise_tangent_distances,
    riemannian_geometric_mean,
    rpa_align_covariances,
    tangent_geodesic_congruence,
)
from eeg_collapse.stats import (
    WilcoxonResult,
    build_significance_matrix,
    format_significance_markdown,
    holm_bonferroni,
    paired_wilcoxon,
)
from eeg_collapse.wrappers import (
    CollapsedEEGProbe,
    DiagnosticProbe,
    RegularizedEEGProbe,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_OVERSMOOTHING_THRESHOLD",
    "DEFAULT_COLLAPSE_THRESHOLD",
    "DEFAULT_NRUI_EPS",
    "DEFAULT_CONGRUENCE_THRESHOLD",
    "DEFAULT_EEG_BANDS",
    "PAPER_DEFAULT_BATCH_SIZE",
    "PAPER_DEFAULT_DIM",
    "propagation_matrix",
    "normalized_laplacian",
    "dirichlet_energy",
    "normalized_dirichlet_energy",
    "layerwise_oversmoothing_ratios",
    "subdominant_spectral_radius",
    "hollow_graph_adjacency",
    "build_distance_adjacency",
    "diagnose_oversmoothing",
    "standardize_latent_batch",
    "latent_eigenvalue_distribution",
    "compute_nrui",
    "is_collapsed",
    "diagnose_nrui",
    "ensure_spd",
    "compute_spatial_covariance",
    "airm_distance",
    "riemannian_geometric_mean",
    "log_map",
    "rpa_align_covariances",
    "pairwise_airm_distances",
    "pairwise_tangent_distances",
    "tangent_geodesic_congruence",
    "diagnose_congruence",
    "butter_bandpass_coeffs",
    "bandpass_filter",
    "calculate_differential_entropy",
    "calculate_eeg_snr",
    "WilcoxonResult",
    "paired_wilcoxon",
    "holm_bonferroni",
    "build_significance_matrix",
    "format_significance_markdown",
    "DiagnosticProbe",
    "CollapsedEEGProbe",
    "RegularizedEEGProbe",
]
