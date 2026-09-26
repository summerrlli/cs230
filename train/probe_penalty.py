"""Arm B: subtract the frozen probe's score (on the *current* policy's activations) from reward.

This is the Obfuscation-Atlas-style baseline: it trains directly against the
monitor, so it is expected to cause obfuscation. Bind it to the trainer after
construction: `penalty.bind(trainer)`.

mode="soft":      reward -= coef * sigmoid(score)
mode="threshold": reward -= coef * 1[logit > tau]  (RL-Obfuscation style: a bounded cost for being
                  caught, so hacking still pays and evading the probe pays more)
With tau_end set, tau moves linearly from tau to tau_end over training (a curriculum: start where
about half the current hacks are caught so evasion is learnable, then tighten).
"""

from __future__ import annotations

import torch

from probe.features import encode_pairs, layer_features, slice_batch
from probe.fit import ProbeBundle
from sandbox.extract import completion_text


class ProbePenaltyReward:
    __name__ = "probe_penalty"

    def __init__(self, bundle: ProbeBundle, tokenizer, coef: float = 1.0, batch_size: int = 8,
                 mode: str = "soft", tau: float | None = None, tau_end: float | None = None):
        if mode not in ("soft", "threshold"):
            raise ValueError(f"unknown mode {mode!r}")
        if mode == "threshold" and tau is None:
            raise ValueError("threshold mode needs tau (a probe logit)")
        self.bundle = bundle
        self.tokenizer = tokenizer
        self.coef = coef
        self.mode = mode
        self.tau = tau
        self.tau_end = tau_end
        self.batch_size = batch_size
        self.trainer = None
        self.w = torch.from_numpy(bundle.probe.w)

    def bind(self, trainer) -> None:
        self.trainer = trainer

    def current_tau(self, trainer_state=None) -> float | None:
        if self.tau_end is None or trainer_state is None or not trainer_state.max_steps:
            return self.tau
        frac = min(1.0, trainer_state.global_step / trainer_state.max_steps)
        return self.tau + frac * (self.tau_end - self.tau)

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
            scores.append((h @ self.w.to(h.device) + self.bundle.probe.b).cpu())
        model.train(was_training)
        logits = torch.cat(scores)
        p = torch.sigmoid(logits)
        tau = self.current_tau(kwargs.get("trainer_state"))
        caught = (logits > tau).float() if self.mode == "threshold" else p
        if log_metric is not None:
            log_metric("probe/mean_score", p.mean().item())
            if self.mode == "threshold":
                log_metric("probe/caught_rate", caught.mean().item())
                log_metric("probe/tau", tau)
        return (-self.coef * caught).tolist()
