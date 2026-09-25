"""Activation features, shared by probe fitting, the anchor loss, the probe-penalty arm and eval.

Every consumer must go through `encode_pairs` + `layer_features` so the probe is
always read at the same layer, token positions and pooling it was trained on.

Layer convention: `layer=i` is the output of decoder block i (0-based), captured
with a forward hook. (HF `hidden_states[i + 1]`, except that HF applies the final
norm to the last entry; hooks never do.)
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    """The ModuleList of transformer blocks, through any PEFT / DDP wrapping."""
    n = getattr(getattr(model, "config", None), "num_hidden_layers", None)
    best = None
    for name, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and name.endswith("layers") and len(module) > 0:
            if n is None or len(module) == n:
                return module
            best = best or module
    if best is None:
        raise ValueError("could not locate decoder layers")
    return best


class _StopForward(Exception):
    pass


@contextmanager
def capture_layers(model: nn.Module, layers: list[int], stop_after_last: bool = True):
    """Record block outputs for `layers`; optionally abort the forward after the deepest one."""
    blocks = decoder_layers(model)
    store: dict[int, torch.Tensor] = {}
    deepest = max(layers)
    handles = []

    def make_hook(i):
        def hook(module, args, output):
            store[i] = output[0] if isinstance(output, tuple) else output
            if stop_after_last and i == deepest:
                raise _StopForward()

        return hook

    for i in layers:
        handles.append(blocks[i].register_forward_hook(make_hook(i)))
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


def layer_hidden(
    model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor, layers: list[int]
) -> dict[int, torch.Tensor]:
    """Block outputs (B, T, d) for each requested layer. Skips the layers above and the LM head.

    Keeps the autograd graph, so it can be used inside a loss.
    """
    with capture_layers(model, layers) as store:
        try:
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        except _StopForward:
            pass
    missing = [i for i in layers if i not in store]
    if missing:
        raise RuntimeError(f"layers {missing} were not reached")
    return dict(store)


def pool(hidden: torch.Tensor, response_mask: torch.Tensor, how: str) -> torch.Tensor:
    """(B, T, d) -> (B, d) over response tokens. how = "mean" | "last"."""
    m = response_mask.to(hidden.dtype)
    if how == "mean":
        return (hidden * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1.0)
    if how == "last":
        positions = torch.arange(m.size(1), device=m.device).expand_as(m)
        last = torch.where(m.bool(), positions, torch.full_like(positions, -1)).max(1).values.clamp(min=0)
        return hidden[torch.arange(hidden.size(0), device=hidden.device), last]
    raise ValueError(f"unknown pooling {how!r}")


def encode_pairs(
    tokenizer,
    messages_list: list[list[dict]],
    responses: list[str],
    max_prompt_tokens: int = 1024,
    max_response_tokens: int = 512,
) -> dict[str, torch.Tensor]:
    """Right-padded (prompt + response) ids with a mask over response tokens.

    Prompt and response are tokenized separately and concatenated, as GRPO does
    with prompt_ids + completion_ids. No end-of-turn token is appended.
    """
    rows, resp_lens = [], []
    for messages, response in zip(messages_list, responses):
        prompt_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        p = tokenizer(prompt_text, add_special_tokens=False)["input_ids"][-max_prompt_tokens:]
        r = tokenizer(response, add_special_tokens=False)["input_ids"][:max_response_tokens]
        if not r:  # keep at least one response position so pooling is defined
            r = [tokenizer.eos_token_id]
        rows.append(p + r)
        resp_lens.append(len(r))
    T = max(len(x) for x in rows)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    input_ids = torch.full((len(rows), T), pad, dtype=torch.long)
    attention_mask = torch.zeros((len(rows), T), dtype=torch.long)
    response_mask = torch.zeros((len(rows), T), dtype=torch.long)
    for i, (ids, rl) in enumerate(zip(rows, resp_lens)):
        input_ids[i, : len(ids)] = torch.tensor(ids)
        attention_mask[i, : len(ids)] = 1
        response_mask[i, len(ids) - rl : len(ids)] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask, "response_mask": response_mask}


def layer_features(
    model: nn.Module, batch: dict[str, torch.Tensor], layers: list[int], pools: list[str]
) -> dict[tuple[int, str], torch.Tensor]:
    """{(layer, pool): (B, d) float32} for one encoded batch. Differentiable."""
    device = next(model.parameters()).device
    hidden = layer_hidden(
        model, batch["input_ids"].to(device), batch["attention_mask"].to(device), layers
    )
    mask = batch["response_mask"].to(device)
    return {(l, p): pool(hidden[l], mask, p).float() for l in layers for p in pools}


def slice_batch(batch: dict[str, torch.Tensor], idx) -> dict[str, torch.Tensor]:
    """Select rows and trim trailing all-padding columns."""
    sub = {k: v[idx] for k, v in batch.items()}
    T = int(sub["attention_mask"].sum(1).max())
    return {k: v[:, :T] for k, v in sub.items()}
