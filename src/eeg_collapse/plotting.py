# Copyright 2026 Ahmed El Badaoui and co-authors
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Publication-style Matplotlib diagnostic plotting utilities.

Uses a matte editorial scientific palette (no neon cyan/teal):
- Charcoal:   #1F2933
- Crimson:    #B23A48
- Slate Blue: #2B4C7E
- Muted Ochre:#C58B2A
- Warm Paper: #FAF9F6
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

PALETTE = {
    "charcoal": "#1F2933",
    "crimson": "#B23A48",
    "slate_blue": "#2B4C7E",
    "ochre": "#C58B2A",
    "paper": "#FAF9F6",
    "grid": "#D9D6CE",
}


def _create_styled_figure(figsize: tuple[float, float] = (6.4, 4.2)):
    fig = Figure(figsize=figsize, dpi=200, facecolor=PALETTE["paper"])
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, facecolor=PALETTE["paper"])
    ax.grid(True, linestyle="--", linewidth=0.6, color=PALETTE["grid"], alpha=0.9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(PALETTE["charcoal"])
        ax.spines[spine].set_linewidth(0.8)
    ax.tick_params(colors=PALETTE["charcoal"], labelsize=9)
    return fig, ax


def _save_figure(fig: Figure, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=PALETTE["paper"], bbox_inches="tight")
    return path


def plot_dirichlet_decay(
    curves: dict[str, list[float] | np.ndarray],
    output_path: str | Path,
    threshold: float = 1e-3,
    title: str = "Graph Dirichlet Energy Across Layers",
) -> Path:
    """Plot log-scale Dirichlet energy decay curves across GCN layer depths."""
    fig, ax = _create_styled_figure()
    colors = [PALETTE["crimson"], PALETTE["ochre"], PALETTE["slate_blue"], PALETTE["charcoal"]]
    markers = ["o", "s", "^", "D"]
    styles = ["--", "-.", "-", ":"]

    for idx, (label, values) in enumerate(curves.items()):
        y = np.maximum(np.asarray(values, dtype=np.float64), 1e-12)
        x = np.arange(len(y))
        ax.plot(
            x,
            y,
            label=label,
            color=colors[idx % len(colors)],
            marker=markers[idx % len(markers)],
            linestyle=styles[idx % len(styles)],
            linewidth=2.0,
            markersize=5,
        )

    ax.axhline(
        threshold,
        color=PALETTE["charcoal"],
        linestyle=":",
        linewidth=1.1,
        label=f"Threshold ({threshold:.0e})",
    )
    ax.set_yscale("log")
    ax.set_xlabel("Graph Layer Depth ($l$)", fontsize=10, color=PALETTE["charcoal"])
    ax.set_ylabel(
        r"Graph Dirichlet Energy $\mathcal{E}_{\mathrm{Dir}}(\mathbf{H}^{(l)})$",
        fontsize=10,
        color=PALETTE["charcoal"],
    )
    ax.set_title(title, fontsize=11, fontweight="bold", color=PALETTE["charcoal"], pad=10)
    ax.legend(frameon=True, facecolor=PALETTE["paper"], edgecolor=PALETTE["grid"], fontsize=8.5)
    return _save_figure(fig, output_path)


def plot_nrui_trajectories(
    curves: dict[str, list[float] | np.ndarray],
    output_path: str | Path,
    threshold: float = 0.70,
    title: str = "NRUI Representation Rank Audit",
) -> Path:
    """Plot NRUI trajectories with the 0.70 dimensional collapse threshold."""
    fig, ax = _create_styled_figure()
    colors = [PALETTE["crimson"], PALETTE["slate_blue"], PALETTE["ochre"], PALETTE["charcoal"]]
    styles = ["--", "-", "-.", ":"]

    for idx, (label, values) in enumerate(curves.items()):
        y = np.asarray(values, dtype=np.float64)
        x = np.arange(len(y))
        ax.plot(
            x,
            y,
            label=label,
            color=colors[idx % len(colors)],
            linestyle=styles[idx % len(styles)],
            linewidth=2.0,
        )

    ax.axhline(
        threshold,
        color=PALETTE["crimson"],
        linestyle=":",
        linewidth=1.2,
        label=f"Collapse Threshold ({threshold:.2f})",
    )
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Audit Step / Epoch", fontsize=10, color=PALETTE["charcoal"])
    ax.set_ylabel("Normalized Rank Uniformity Index (NRUI)", fontsize=10, color=PALETTE["charcoal"])
    ax.set_title(title, fontsize=11, fontweight="bold", color=PALETTE["charcoal"], pad=10)
    ax.legend(frameon=True, facecolor=PALETTE["paper"], edgecolor=PALETTE["grid"], fontsize=8.5)
    return _save_figure(fig, output_path)


def plot_manifold_congruence(
    geodesic_distances: np.ndarray,
    tangent_distances_by_label: dict[str, np.ndarray],
    output_path: str | Path,
    title: str = "Tangent-Geodesic Distance Congruence",
) -> Path:
    """Scatter plot comparing true AIRM geodesic vs. tangent-space Euclidean distances."""
    fig, ax = _create_styled_figure()
    g = np.asarray(geodesic_distances, dtype=np.float64).ravel()
    colors = [PALETTE["ochre"], PALETTE["slate_blue"], PALETTE["crimson"], PALETTE["charcoal"]]
    markers = ["x", "^", "o", "s"]

    max_val = float(np.max(g)) if g.size else 1.0
    for idx, (label, t_vals) in enumerate(tangent_distances_by_label.items()):
        t = np.asarray(t_vals, dtype=np.float64).ravel()
        max_val = max(max_val, float(np.max(t)) if t.size else 1.0)
        ax.scatter(
            g,
            t,
            s=14,
            alpha=0.65,
            color=colors[idx % len(colors)],
            marker=markers[idx % len(markers)],
            label=label,
        )

    ref = np.linspace(0.0, max_val * 1.02, 100)
    ax.plot(
        ref, ref, color=PALETTE["charcoal"], linestyle=":", linewidth=1.2, label="Isometric Ideal"
    )
    ax.set_xlabel(
        r"AIRM Geodesic Distance ($d_{\mathrm{AIRM}}$)", fontsize=10, color=PALETTE["charcoal"]
    )
    ax.set_ylabel(
        r"Tangent Euclidean Distance ($d_{\mathrm{Euclidean}}$)",
        fontsize=10,
        color=PALETTE["charcoal"],
    )
    ax.set_title(title, fontsize=11, fontweight="bold", color=PALETTE["charcoal"], pad=10)
    ax.legend(frameon=True, facecolor=PALETTE["paper"], edgecolor=PALETTE["grid"], fontsize=8.5)
    return _save_figure(fig, output_path)
