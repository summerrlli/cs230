"""Batch activation collection for probe fitting and evaluation."""

from __future__ import annotations

import numpy as np
import torch

from probe.features import encode_pairs, layer_features, slice_batch


@torch.no_grad()
def collect_features(
    model,
    tokenizer,
    messages_list: list[list[dict]],
    responses: list[str],
    layers: list[int],
    pools: list[str] = ("last", "mean"),
    batch_size: int = 8,
    max_response_tokens: int = 512,
) -> dict[tuple[int, str], np.ndarray]:
    """{(layer, pool): (N, d) float32 array}. Sorted by length internally to cut padding."""
    was_training = model.training
    model.eval()
    enc = encode_pairs(tokenizer, messages_list, responses, max_response_tokens=max_response_tokens)
    lengths = enc["attention_mask"].sum(1)
    order = torch.argsort(lengths, descending=True)
    chunks: dict[tuple[int, str], list[torch.Tensor]] = {}
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        feats = layer_features(model, slice_batch(enc, idx), list(layers), list(pools))
        for key, f in feats.items():
            chunks.setdefault(key, []).append(f.cpu())
    inverse = torch.argsort(order)
    model.train(was_training)
    return {key: torch.cat(parts)[inverse].numpy() for key, parts in chunks.items()}
