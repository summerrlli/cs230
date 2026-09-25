"""GRPOTrainer with an optional anchor term.

    loss = GRPO loss + lambda * L_anchor / grad_accum_steps

With `anchor=None` or `anchor_lambda == 0` this is exactly TRL's GRPOTrainer:
compute_loss returns the parent's value untouched and no extra forward pass or
random draw happens.
"""

from __future__ import annotations

from trl import GRPOTrainer

from train.anchor import AnchorRegularizer


class AnchorGRPOTrainer(GRPOTrainer):
    def __init__(self, *args, anchor: AnchorRegularizer | None = None, anchor_lambda: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.anchor = anchor
        self.anchor_lambda = float(anchor_lambda)
        if self.anchor_active and self.anchor.ref is None:
            # Before any optimizer step the policy equals the reference (fresh LoRA has B = 0),
            # so the reference activations come from the model we are about to train.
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
