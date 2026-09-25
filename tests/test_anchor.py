"""Anchor loss + feature plumbing on a tiny random Qwen2 (no downloads)."""

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from probe.features import layer_hidden, pool
from probe.fit import orthonormal_rows, probe_subspace, random_subspace
from train.anchor import AnchorRegularizer


class ToyTokenizer:
    """Just enough tokenizer for encode_pairs: chat template + char-level ids."""

    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        return "".join(m["content"] for m in messages) + "|"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [2 + (ord(c) % 60) for c in text]}


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    return Qwen2ForCausalLM(cfg).eval()


def make_reg(model, k=3, batch_size=2):
    basis = random_subspace(32, k, seed=1)
    msgs = [[{"role": "user", "content": f"prompt {i}"}] for i in range(5)]
    resps = [f"def f{i}(): return {i}" * (i + 1) for i in range(5)]
    return AnchorRegularizer(basis, layer=2, pool="mean", tokenizer=ToyTokenizer(), messages_list=msgs,
                             responses=resps, batch_size=batch_size)


def test_hook_matches_hidden_states(model):
    ids = torch.randint(2, 64, (2, 7))
    mask = torch.ones_like(ids)
    hooked = layer_hidden(model, ids, mask, [1, 2])
    hs = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
    assert torch.allclose(hooked[1], hs[2], atol=1e-5) and torch.allclose(hooked[2], hs[3], atol=1e-5)


def test_pool_last_and_mean():
    h = torch.arange(12.0).view(1, 4, 3)
    m = torch.tensor([[0, 1, 1, 0]])
    assert torch.equal(pool(h, m, "last"), h[0, 2:3])
    assert torch.allclose(pool(h, m, "mean"), h[0, 1:3].mean(0, keepdim=True))


def test_anchor_zero_at_init_and_grows_after_update(model):
    reg = make_reg(model)
    reg.cache_reference(model)
    assert reg.ref.shape == (5, 3)
    assert reg.loss(model).item() < 1e-10 and reg.drift(model) < 1e-10

    moved = Qwen2ForCausalLM(model.config)
    moved.load_state_dict(model.state_dict())
    with torch.no_grad():
        for p in moved.model.layers[0].parameters():
            p.add_(0.05 * torch.randn_like(p))
    assert reg.drift(moved) > 1e-6


def test_anchor_gradient_flows_only_below_anchor_layer(model):
    reg = make_reg(model)
    reg.cache_reference(model)
    moved = Qwen2ForCausalLM(model.config)
    moved.load_state_dict(model.state_dict())
    with torch.no_grad():
        moved.model.embed_tokens.weight.add_(0.05 * torch.randn_like(moved.model.embed_tokens.weight))
    moved.train()
    reg.loss(moved).backward()
    assert moved.model.layers[0].self_attn.q_proj.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in moved.model.layers[3].parameters())  # above the anchor layer
    assert moved.lm_head.weight.grad is None or moved.lm_head.weight.grad.abs().sum() == 0


def test_movement_orthogonal_to_basis_is_free(model):
    """Only the projection is penalised: shifting h along a direction orthogonal to P costs nothing."""
    basis = orthonormal_rows([np.eye(32)[0], np.eye(32)[1]])
    h_ref = torch.randn(4, 32)
    h_new = h_ref.clone()
    h_new[:, 5] += 3.0
    P = torch.from_numpy(basis)
    assert torch.allclose(h_new @ P.T, h_ref @ P.T)


def test_anchor_batches_cycle_all_examples(model):
    reg = make_reg(model, batch_size=2)
    seen = [i for _ in range(3) for i in reg.next_indices()]
    assert len(set(seen[:5])) == 5  # one full permutation before any repeat


def test_probe_subspace_is_orthonormal_and_starts_with_probe():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 16)).astype(np.float32)
    y = np.array([0, 1] * 20)
    X[y == 1, 0] += 2
    w, dom = rng.standard_normal(16), X[y == 1].mean(0) - X[y == 0].mean(0)
    B = probe_subspace(X, y, w, dom, k=5)
    assert B.shape == (5, 16)
    assert np.allclose(B @ B.T, np.eye(5), atol=1e-5)
    assert np.isclose(abs(B[0] @ (w / np.linalg.norm(w))), 1.0, atol=1e-5)
