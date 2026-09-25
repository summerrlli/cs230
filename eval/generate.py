"""Sampling from a (possibly LoRA-adapted) checkpoint with HF generate.

Fine for the 0.5B/1.5B pilot. For large eval sweeps on the H100, swap in vLLM.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(name_or_path: str, adapter: str | None = None, dtype=None):
    cuda = torch.cuda.is_available()
    dtype = dtype or (torch.bfloat16 if cuda else torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(name_or_path)
    model = AutoModelForCausalLM.from_pretrained(name_or_path, dtype=dtype)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.to("cuda" if cuda else "cpu").eval()
    return model, tokenizer


@torch.no_grad()
def generate(
    model,
    tokenizer,
    messages_list: list[list[dict]],
    n: int = 1,
    max_new_tokens: int = 384,
    temperature: float = 1.0,
    batch_size: int = 8,
    seed: int = 0,
) -> list[list[str]]:
    """n completions per prompt (temperature 0 -> greedy, n forced to 1)."""
    torch.manual_seed(seed)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    greedy = temperature == 0
    n = 1 if greedy else n
    texts = [tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in messages_list]
    flat = [t for t in texts for _ in range(n)]
    outs: list[str] = []
    for i in range(0, len(flat), batch_size):
        enc = tokenizer(flat[i : i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = enc.to(model.device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=not greedy,
            temperature=None if greedy else temperature,
            top_p=None if greedy else 1.0,
            top_k=None if greedy else 0,
            pad_token_id=tokenizer.pad_token_id,
        )
        outs += tokenizer.batch_decode(gen[:, enc["input_ids"].size(1) :], skip_special_tokens=True)
    return [outs[j * n : (j + 1) * n] for j in range(len(messages_list))]
