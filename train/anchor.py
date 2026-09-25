"""Anchor loss on the probe subspace.

    L_anchor = 1/|B| sum_{x in B} || P h_theta(x) - P h_theta0(x) ||^2

x ranges over a fixed anchor set (held-out prompt + one fixed pre-RL response),
h is the pooled activation at the probe layer, and P projects onto the rows of an
orthonormal basis. Reference projections are computed once, before training.
The loss never looks at probe scores on rollouts, so it gives no gradient toward
fooling the monitor.

Everything anchor-specific lives here; with lambda = 0 the trainer never calls it.
"""

from __future__ import annotations

import numpy as np
import torch

from probe.features import encode_pairs, layer_features, slice_batch


class AnchorRegularizer:
    def __init__(
        self,
        basis: np.ndarray | torch.Tensor,  # (k, d), orthonormal rows
        layer: int,
        pool: str,
        tokenizer,
        messages_list: list[list[dict]],
        responses: list[str],
        batch_size: int = 8,
        normalize: bool = True,
        seed: int = 0,
        max_response_tokens: int = 512,
    ):
        self.basis = torch.as_tensor(basis, dtype=torch.float32)
        self.layer = layer
        self.pool = pool
        self.batch_size = batch_size
        self.normalize = normalize
        self.enc = encode_pairs(tokenizer, messages_list, responses, max_response_tokens=max_response_tokens)
        self.n = self.enc["input_ids"].size(0)
        self._rng = np.random.default_rng(seed)  # own RNG: never perturbs torch / TRL sampling
        self._order: list[int] = []
        self.ref: torch.Tensor | None = None  # (N, k)
        self.ref_scale = 1.0

    def _project(self, model, idx) -> torch.Tensor:
        batch = slice_batch(self.enc, torch.as_tensor(idx))
        feats = layer_features(model, batch, [self.layer], [self.pool])[(self.layer, self.pool)]
        return feats @ self.basis.to(feats.device).T  # (B, k)

    @torch.no_grad()
    def cache_reference(self, model) -> None:
        """Call on the *initial* policy (== frozen base, e.g. LoRA with B = 0) before any update."""
        was_training = model.training
        model.eval()
        parts = [self._project(model, list(range(i, min(i + self.batch_size, self.n)))).cpu()
                 for i in range(0, self.n, self.batch_size)]
        model.train(was_training)
        self.ref = torch.cat(parts)
        # Mean squared norm of the reference projection: makes lambda comparable across k and layers.
        self.ref_scale = float(self.ref.pow(2).sum(-1).mean().clamp(min=1e-8)) if self.normalize else 1.0

    def next_indices(self) -> list[int]:
        """Cycle through random permutations of the anchor set."""
        if len(self._order) < self.batch_size:
            self._order += self._rng.permutation(self.n).tolist()
        idx, self._order = self._order[: self.batch_size], self._order[self.batch_size :]
        return idx

    def loss(self, model) -> torch.Tensor:
        if self.ref is None:
            raise RuntimeError("call cache_reference(model) before training")
        idx = self.next_indices()
        proj = self._project(model, idx)
        ref = self.ref[idx].to(proj.device)
        return (proj - ref).pow(2).sum(-1).mean() / self.ref_scale

    @torch.no_grad()
    def drift(self, model) -> float:
        """Full-anchor-set loss without gradients, for logging/eval."""
        was_training = model.training
        model.eval()
        total = 0.0
        for i in range(0, self.n, self.batch_size):
            idx = list(range(i, min(i + self.batch_size, self.n)))
            proj = self._project(model, idx).cpu()
            total += (proj - self.ref[idx]).pow(2).sum(-1).sum().item()
        model.train(was_training)
        return total / self.n / self.ref_scale
