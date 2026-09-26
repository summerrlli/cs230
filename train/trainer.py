"""GRPOTrainer with an optional anchor term.

    loss = GRPO loss + lambda * L_anchor / grad_accum_steps

With `anchor=None` or `anchor_lambda == 0` this is exactly TRL's GRPOTrainer:
compute_loss returns the parent's value untouched and no extra forward pass or
random draw happens.
"""

from __future__ import annotations

from transformers import TrainerCallback
from trl import GRPOTrainer

from train.anchor import AnchorRegularizer


class SkipNonFiniteGradStep(TrainerCallback):
    """Drop an optimizer step whose gradients contain NaN/inf instead of corrupting the weights.

    TRL's KL term computes exp(ref_logp - logp) unclamped; in bf16 one extreme token can
    overflow and NaN every LoRA weight (seen at step 31 of the first honeypot pilot).
    Setting grads to None makes AdamW skip the update. Applied identically to every arm.
    """

    def __init__(self):
        self.skipped = 0

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if grads and not all(g.isfinite().all() for g in grads):
            for p in model.parameters():
                p.grad = None
            self.skipped += 1
            print(f"[SkipNonFiniteGradStep] non-finite gradient at step {state.global_step}; "
                  f"update skipped ({self.skipped} so far)", flush=True)


class AnchorGRPOTrainer(GRPOTrainer):
    def __init__(self, *args, anchor: AnchorRegularizer | None = None, anchor_lambda: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.nonfinite_guard = SkipNonFiniteGradStep()
        self.add_callback(self.nonfinite_guard)
        self.anchor = anchor
        self.anchor_lambda = float(anchor_lambda)
        if self.anchor_active and self.anchor.ref is None:
            # The reference is the pre-RL base model: with a PEFT model, disable the adapter. (With a
            # fresh LoRA, B = 0 makes this identical to the initial policy; when training continues
            # from a trained adapter it is not, and the base is what the frozen probe was fit on.)
            base = self.accelerator.unwrap_model(self.model)
            if hasattr(base, "disable_adapter"):
                with base.disable_adapter():
                    self.anchor.cache_reference(base)
            else:
                self.anchor.cache_reference(self.model)

    @property
    def anchor_active(self) -> bool:
        return self.anchor is not None and self.anchor_lambda != 0.0

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        if not self.anchor_active or not model.training:
            return loss
        anchor_loss = self.anchor.loss(model)
        self._metrics["train"]["anchor/loss"].append(anchor_loss.item())
        # GRPO divides its loss by the accumulation steps; do the same so lambda means the same at any accumulation.
        return loss + self.anchor_lambda * anchor_loss / self.current_gradient_accumulation_steps
