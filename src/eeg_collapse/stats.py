# Copyright 2026 Ahmed El Badaoui and co-authors
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Statistical significance utilities (paired Wilcoxon + Holm-Bonferroni).

Follows the subject-level LOSO significance analysis in El Badaoui et al.,
Signals 2026, 7(4), 76 (DOI: 10.3390/signals7040076), Table 3.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import wilcoxon


@dataclass(frozen=True)
class WilcoxonResult:
    """Paired Wilcoxon signed-rank comparison between two models across subjects."""

    reference_model: str
    baseline_model: str
    mean_diff: float
    statistic: float
    p_value: float
    significant: bool


def paired_wilcoxon(
    reference_scores: np.ndarray,
    baseline_scores: np.ndarray,
    alpha: float = 0.05,
    reference_model: str = "reference",
    baseline_model: str = "baseline",
) -> WilcoxonResult:
    """Run a two-sided paired Wilcoxon signed-rank test on fold/subject scores."""
    ref = np.asarray(reference_scores, dtype=np.float64)
    base = np.asarray(baseline_scores, dtype=np.float64)
    if ref.shape != base.shape or ref.ndim != 1:
        raise ValueError("Score arrays must be 1D and have equal length.")
    diff = ref - base
    mean_diff = float(np.mean(diff))
    if np.allclose(diff, 0.0):
        return WilcoxonResult(
            reference_model=reference_model,
            baseline_model=baseline_model,
            mean_diff=mean_diff,
            statistic=0.0,
            p_value=1.0,
            significant=False,
        )
    res = wilcoxon(ref, base, alternative="two-sided")
    p_val = float(res.pvalue)
    return WilcoxonResult(
        reference_model=reference_model,
        baseline_model=baseline_model,
        mean_diff=mean_diff,
        statistic=float(res.statistic),
        p_value=p_val,
        significant=bool(p_val < alpha),
    )


def holm_bonferroni(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Apply Holm-Bonferroni step-down family-wise error correction."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or p.size == 0:
        raise ValueError("p_values must be a non-empty 1D sequence.")
    m = p.size
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running_max = max(running_max, val)
        adjusted[idx] = min(1.0, running_max)
    return adjusted


def build_significance_matrix(
    task_scores: dict[str, dict[str, np.ndarray]],
    reference_model: str,
    alpha: float = 0.05,
    apply_holm: bool = True,
) -> dict[str, dict[str, dict[str, float | bool]]]:
    """Compare ``reference_model`` against all baselines across tasks.

    Returns nested dict ``matrix[task][baseline]`` with ``mean_diff``, ``statistic``,
    ``p_value``, ``p_adjusted``, and ``significant`` keys.
    """
    matrix: dict[str, dict[str, dict[str, float | bool]]] = {}
    for task, models in task_scores.items():
        if reference_model not in models:
            continue
        ref_scores = models[reference_model]
        baselines = [m for m in models if m != reference_model]
        results = [
            paired_wilcoxon(
                ref_scores,
                models[b],
                alpha=alpha,
                reference_model=reference_model,
                baseline_model=b,
            )
            for b in baselines
        ]
        raw_p = [r.p_value for r in results]
        adj_p = holm_bonferroni(raw_p) if (apply_holm and raw_p) else np.asarray(raw_p)
        matrix[task] = {}
        for r, pa in zip(results, adj_p):
            matrix[task][r.baseline_model] = {
                "mean_diff": r.mean_diff,
                "statistic": r.statistic,
                "p_value": r.p_value,
                "p_adjusted": float(pa),
                "significant": bool(pa < alpha),
            }
    return matrix


def format_significance_markdown(
    matrix: dict[str, dict[str, dict[str, float | bool]]],
) -> str:
    """Format a significance matrix as a Markdown table matching paper Table 3.

    A leading minus sign indicates the baseline outperforms the reference model.
    """
    baselines: list[str] = []
    for row in matrix.values():
        for name in row:
            if name not in baselines:
                baselines.append(name)
    header = "| Dataset & Task | " + " | ".join(baselines) + " |"
    sep = "| :--- | " + " | ".join([":---:"] * len(baselines)) + " |"
    lines = [header, sep]
    for task, row in matrix.items():
        cells = [task]
        for b in baselines:
            if b not in row:
                cells.append("N/A")
                continue
            entry = row[b]
            prefix = "-" if float(entry["mean_diff"]) < 0 else ""
            p_val = float(entry["p_adjusted"])
            text = f"{prefix}{p_val:.4f}"
            if entry["significant"]:
                text = f"**{text}**"
            cells.append(text)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
