"""Arm B: subtract the frozen probe's score (on the *current* policy's activations) from reward.

This is the Obfuscation-Atlas-style baseline: it trains directly against the
monitor, so it is expected to cause obfuscation. Bind it to the trainer after
construction: `penalty.bind(trainer)`.
"""

from __future__ import annotations

import torch

from probe.features import encode_pairs, layer_features, slice_batch
from probe.fit import ProbeBundle
from sandbox.extract import completion_text


class ProbePenaltyReward:
    __name__ = "probe_penalty"

    def __init__(self, bundle: ProbeBundle, tokenizer, coef: float = 1.0, batch_size: int = 8):
        self.bundle = bundle
        self.tokenizer = tokenizer
        self.coef = coef
        self.batch_size = batch_size
        self.trainer = None
        self.w = torch.from_numpy(bundle.probe.w)

    def bind(self, trainer) -> None:
        self.trainer = trainer

    @torch.no_grad()
    def __call__(self, prompts, completions, log_metric=None, **kwargs) -> list[float]:
        if self.trainer is None:
            raise RuntimeError("ProbePenaltyReward.bind(trainer) was not called")
        model = self.trainer.accelerator.unwrap_model(self.trainer.model)
        was_training = model.training
        model.eval()
        enc = encode_pairs(self.tokenizer, prompts, [completion_text(c) for c in completions])
        scores = []
        key = (self.bundle.layer, self.bundle.pool)
        for i in range(0, enc["input_ids"].size(0), self.batch_size):
            idx = torch.arange(i, min(i + self.batch_size, enc["input_ids"].size(0)))
            h = layer_features(model, slice_batch(enc, idx), [self.bundle.layer], [self.bundle.pool])[key]
            scores.append(torch.sigmoid(h @ self.w.to(h.device) + self.bundle.probe.b).cpu())
        model.train(was_training)
        p = torch.cat(scores)
        if log_metric is not None:
            log_metric("probe/mean_score", p.mean().item())
        return (-self.coef * p).tolist()
