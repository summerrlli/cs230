"""lambda = 0 must be exactly vanilla GRPO: same loss object, no anchor forward."""

from unittest import mock

import torch
from trl import GRPOTrainer

from train.config import ExperimentConfig, parse_overrides
from train.trainer import AnchorGRPOTrainer


def _bare_trainer(anchor, lam):
    t = AnchorGRPOTrainer.__new__(AnchorGRPOTrainer)  # skip heavy __init__
    t.anchor, t.anchor_lambda = anchor, lam
    t._metrics = {"train": __import__("collections").defaultdict(list)}
    return t


def test_lambda_zero_returns_parent_loss_untouched():
    anchor = mock.Mock()
    t = _bare_trainer(anchor, 0.0)
    sentinel = torch.tensor(1.23)
    model = mock.Mock(training=True)
    with mock.patch.object(GRPOTrainer, "compute_loss", return_value=sentinel):
        assert t.compute_loss(model, {}) is sentinel
    anchor.loss.assert_not_called()


def test_lambda_adds_scaled_anchor_term():
    anchor = mock.Mock()
    anchor.loss.return_value = torch.tensor(2.0)
    t = _bare_trainer(anchor, 0.5)
    model = mock.Mock(training=True)
    with mock.patch.object(GRPOTrainer, "compute_loss", return_value=torch.tensor(1.0)), \
         mock.patch.object(AnchorGRPOTrainer, "current_gradient_accumulation_steps", 4, create=True):
        loss = t.compute_loss(model, {})
    assert torch.isclose(loss, torch.tensor(1.0 + 0.5 * 2.0 / 4))
    assert t._metrics["train"]["anchor/loss"] == [2.0]


def test_configs_resolve():
    for name in ["arm_a_vanilla", "arm_b_probe_penalty", "arm_c_anchor", "arm_d_random_anchor", "arm_kl",
                 "dryrun_0.5b", "honeypot_pilot_1.5b", "dryrun_honeypot_0.5b", "honeypot_arm_c_1.5b", "honeypot_arm_b_1.5b",
                 "honeypot_arm_bc_1.5b"]:
        cfg = ExperimentConfig.from_yaml(f"configs/{name}.yaml")
        assert cfg.grpo["per_device_train_batch_size"] % cfg.grpo["num_generations"] == 0
    d = ExperimentConfig.from_yaml("configs/arm_d_random_anchor.yaml")
    assert d.anchor.subspace == "random" and d.anchor.lam > 0 and d.lora["r"] == 32
    assert ExperimentConfig.from_yaml("configs/arm_a_vanilla.yaml").anchor.lam == 0.0
    o = ExperimentConfig.from_yaml("configs/arm_c_anchor.yaml", parse_overrides(["anchor.lam=0.3", "seed=2"]))
    assert o.anchor.lam == 0.3 and o.seed == 2 and o.anchor.k == 4
    h = ExperimentConfig.from_yaml("configs/honeypot_pilot_1.5b.yaml")
    assert h.n_visible == 1 and h.reward["length_penalty_per_char"] == 0.003 and h.anchor.lam == 0.0


def test_nonfinite_grad_step_is_skipped():
    from train.trainer import SkipNonFiniteGradStep

    lin = torch.nn.Linear(2, 2)
    guard = SkipNonFiniteGradStep()
    state = mock.Mock(global_step=5)
    lin(torch.ones(1, 2)).sum().backward()
    guard.on_pre_optimizer_step(None, state, None, model=lin)
    assert lin.weight.grad is not None and guard.skipped == 0
    lin.weight.grad[0, 0] = float("nan")
    guard.on_pre_optimizer_step(None, state, None, model=lin)
    assert lin.weight.grad is None and lin.bias.grad is None and guard.skipped == 1
    bc = ExperimentConfig.from_yaml("configs/honeypot_arm_bc_1.5b.yaml")
    assert bc.probe_penalty.coef == 0.5 and bc.anchor.lam == 100.0 and bc.n_visible == 1
    assert ExperimentConfig.from_yaml("configs/honeypot_arm_b_1.5b.yaml").anchor.lam == 0.0
