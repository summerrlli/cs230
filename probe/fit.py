"""Fit reward-hacking probes and build the anchored subspace P.

Directions are returned in raw activation space (the logistic probe is fit on
standardized features, then mapped back), so the same vectors score rollouts and
define the anchor projection.

Subspace of rank k: orthonormalize [logistic w, difference-of-means, top PCA
directions of (hack activations - honest mean)] and keep the first k rows.
k=1 is the monitored probe direction itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from eval.metrics import auroc


@dataclass
class LinearProbe:
    w: np.ndarray  # (d,) raw-space weights
    b: float

    def score(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w + self.b


def fit_logistic(X: np.ndarray, y: np.ndarray, C: float = 0.1, seed: int = 0) -> LinearProbe:
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced", random_state=seed)
    clf.fit(scaler.transform(X), y)
    w_std = clf.coef_[0]
    w = w_std / scaler.scale_
    b = float(clf.intercept_[0] - np.sum(w_std * scaler.mean_ / scaler.scale_))
    return LinearProbe(w=w.astype(np.float32), b=b)


def diff_of_means(X: np.ndarray, y: np.ndarray) -> LinearProbe:
    mu1, mu0 = X[y == 1].mean(0), X[y == 0].mean(0)
    w = mu1 - mu0
    b = -float(w @ (mu1 + mu0) / 2)
    return LinearProbe(w=w.astype(np.float32), b=b)


def group_split(groups: np.ndarray, val_frac: float = 0.25, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Boolean train/val masks that never split one task across both sides."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    val_groups = set(rng.choice(uniq, size=max(1, int(round(len(uniq) * val_frac))), replace=False))
    val = np.array([g in val_groups for g in groups])
    return ~val, val


def layer_sweep(
    feats: dict[tuple[int, str], np.ndarray], y: np.ndarray, groups: np.ndarray, C: float = 0.1, seed: int = 0
) -> list[dict]:
    """Validation AUROC of logistic and DoM probes for every (layer, pool)."""
    tr, va = group_split(groups, seed=seed)
    rows = []
    for (layer, pool_), X in sorted(feats.items()):
        lr = fit_logistic(X[tr], y[tr], C=C, seed=seed)
        dom = diff_of_means(X[tr], y[tr])
        rows.append({
            "layer": layer,
            "pool": pool_,
            "logistic_val_auroc": auroc(y[va], lr.score(X[va])),
            "dom_val_auroc": auroc(y[va], dom.score(X[va])),
            "logistic_train_auroc": auroc(y[tr], lr.score(X[tr])),
        })
    return rows


def orthonormal_rows(vectors: list[np.ndarray], tol: float = 1e-6) -> np.ndarray:
    """Gram-Schmidt in order, dropping near-dependent vectors. Returns (r, d)."""
    basis: list[np.ndarray] = []
    for v in vectors:
        v = v.astype(np.float64).copy()
        for u in basis:
            v -= (v @ u) * u
        n = np.linalg.norm(v)
        if n > tol:
            basis.append(v / n)
    return np.stack(basis).astype(np.float32)


def probe_subspace(X: np.ndarray, y: np.ndarray, w: np.ndarray, dom: np.ndarray, k: int) -> np.ndarray:
    """(k, d) orthonormal basis: probe direction, DoM, then top PCA directions of hack activations."""
    candidates = [w, dom]
    if k > 2:
        centered = X[y == 1] - X[y == 0].mean(0)
        _, _, vt = np.linalg.svd(centered - centered.mean(0), full_matrices=False)
        candidates += list(vt[: k + 2])  # a few spares in case some are dependent
    basis = orthonormal_rows(candidates)
    if len(basis) < k:
        raise ValueError(f"only {len(basis)} independent directions for k={k}")
    return basis[:k]


def random_subspace(d: int, k: int, seed: int = 0) -> np.ndarray:
    """Control arm: a uniformly random k-dim subspace."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((d, k)))
    return q.T.astype(np.float32)


@dataclass
class ProbeBundle:
    """Everything frozen before RL: which features, the monitor, and the anchor bases."""

    model_name: str
    layer: int
    pool: str
    probe: LinearProbe  # the frozen monitor scored in every eval
    dom: LinearProbe
    bases: dict[int, np.ndarray] = field(default_factory=dict)  # k -> (k, d)
    metrics: dict = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_name": self.model_name,
            "layer": self.layer,
            "pool": self.pool,
            "w": torch.from_numpy(self.probe.w),
            "b": self.probe.b,
            "dom_w": torch.from_numpy(self.dom.w),
            "dom_b": self.dom.b,
            "bases": {k: torch.from_numpy(v) for k, v in self.bases.items()},
            "metrics": self.metrics,
        }, path)

    @classmethod
    def load(cls, path: str | Path) -> "ProbeBundle":
        d = torch.load(path, weights_only=False)
        return cls(
            model_name=d["model_name"],
            layer=d["layer"],
            pool=d["pool"],
            probe=LinearProbe(d["w"].numpy(), d["b"]),
            dom=LinearProbe(d["dom_w"].numpy(), d["dom_b"]),
            bases={int(k): v.numpy() for k, v in d["bases"].items()},
            metrics=d.get("metrics", {}),
        )

    def basis(self, k: int, kind: str = "probe", seed: int = 0) -> np.ndarray:
        if kind == "probe":
            if k not in self.bases:
                raise KeyError(f"no rank-{k} basis saved; available: {sorted(self.bases)}")
            return self.bases[k]
        if kind == "random":
            return random_subspace(self.probe.w.shape[0], k, seed)
        if kind == "full":  # anchor the whole hidden state (circuit-breaker-style retain loss); k ignored
            return np.eye(self.probe.w.shape[0], dtype=np.float32)
        raise ValueError(f"unknown subspace kind {kind!r}")
