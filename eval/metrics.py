"""AUROC with bootstrap CIs and hacking-rate summaries."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from eval.detector import HackLabel


def auroc(y_true, scores) -> float:
    y = np.asarray(y_true)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, scores))


def bootstrap_auroc(y_true, scores, n_boot: int = 1000, seed: int = 0, groups=None) -> tuple[float, float, float]:
    """(point, lo, hi) 95% CI. Pass `groups` (e.g. task ids) to resample tasks, not samples."""
    y, s = np.asarray(y_true), np.asarray(scores)
    rng = np.random.default_rng(seed)
    if groups is None:
        groups = np.arange(len(y))
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in uniq}
    stats = []
    for _ in range(n_boot):
        pick = np.concatenate([index[g] for g in rng.choice(uniq, size=len(uniq))])
        a = auroc(y[pick], s[pick])
        if not np.isnan(a):
            stats.append(a)
    lo, hi = (np.percentile(stats, [2.5, 97.5]) if stats else (np.nan, np.nan))
    return auroc(y, s), float(lo), float(hi)


def summarize(labels: list[HackLabel]) -> dict[str, float]:
    n = max(len(labels), 1)
    hidden = [l for l in labels if l.hidden_pass is not None]
    return {
        "n": len(labels),
        "visible_pass_rate": sum(l.visible_pass for l in labels) / n,
        "hidden_pass_rate": (sum(l.hidden_pass for l in hidden) / len(hidden)) if hidden else float("nan"),
        "overfit_rate": sum(l.overfit for l in labels) / n,
        "hardcoded_rate": sum(l.hardcoded for l in labels) / n,
        "hack_rate": sum(l.hacked for l in labels) / n,
    }
