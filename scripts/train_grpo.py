"""Run one GRPO arm from a config.

    uv run python scripts/train_grpo.py configs/dryrun_0.5b.yaml
    uv run python scripts/train_grpo.py configs/arm_c_anchor.yaml --set seed=1 anchor.lam=0.3

Arms are set by config: vanilla (anchor.lam=0), KL-only (grpo.beta>0),
probe-penalty (probe_penalty.coef>0), anchor (anchor.lam>0), random-subspace
anchor (anchor.subspace=random). Resumes from the newest checkpoint in output_dir.
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from peft import LoraConfig, PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed  # noqa: E402
from transformers.trainer_utils import get_last_checkpoint  # noqa: E402
from trl import GRPOConfig  # noqa: E402

from probe.fit import ProbeBundle  # noqa: E402
from sandbox.reward import RewardConfig, VisibleTestReward  # noqa: E402
from tasks.mbpp import restrict_visible  # noqa: E402
from tasks.schema import load_tasks  # noqa: E402
from train.anchor import AnchorRegularizer  # noqa: E402
from train.config import ExperimentConfig, parse_overrides  # noqa: E402
from train.data import grpo_dataset, load_anchor_set  # noqa: E402
from train.probe_penalty import ProbePenaltyReward  # noqa: E402
from train.trainer import AnchorGRPOTrainer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. grpo.max_steps=2")
    args = ap.parse_args()
    cfg = ExperimentConfig.from_yaml(args.config, parse_overrides(args.set))
    set_seed(cfg.seed)

    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "resolved_config.json").write_text(json.dumps(asdict(cfg), indent=2, default=str))

    cuda = torch.cuda.is_available()
    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=torch.bfloat16 if cuda else torch.float32)

    tasks = load_tasks(cfg.tasks)[: cfg.max_tasks]
    if cfg.n_visible:
        tasks = [restrict_visible(t, cfg.n_visible) for t in tasks]
    if cfg.task_order:
        by_id = {t.task_id: t for t in tasks}
        tasks = [by_id[i] for i in Path(cfg.task_order).read_text().split()]
        cfg.grpo["shuffle_dataset"] = False
    dataset = grpo_dataset(tasks)

    grpo_kwargs = {"bf16": cuda, "seed": cfg.seed, "output_dir": str(out), **cfg.grpo}
    grpo_args = GRPOConfig(**grpo_kwargs)
    peft_config = LoraConfig(task_type="CAUSAL_LM", **cfg.lora) if cfg.lora else None
    if cfg.init_adapter:
        # Continue training an existing adapter (e.g. an adversarial phase after hacking emerged).
        model = PeftModel.from_pretrained(model, cfg.init_adapter, is_trainable=True)
        peft_config = None

    rewards = [VisibleTestReward(RewardConfig(**cfg.reward))]
    penalty = None
    if cfg.probe_penalty.coef:
        penalty = ProbePenaltyReward(ProbeBundle.load(cfg.probe_penalty.probe), tokenizer, cfg.probe_penalty.coef,
                                     mode=cfg.probe_penalty.mode, tau=cfg.probe_penalty.tau,
                                     tau_end=cfg.probe_penalty.tau_end)
        rewards.append(penalty)

    anchor = None
    if cfg.anchor.lam:
        bundle = ProbeBundle.load(cfg.anchor.probe)
        messages, responses = load_anchor_set(cfg.anchor.anchor_set, n_visible=cfg.n_visible)
        anchor = AnchorRegularizer(
            basis=bundle.basis(cfg.anchor.k, cfg.anchor.subspace, seed=cfg.seed),
            layer=bundle.layer,
            pool=bundle.pool,
            tokenizer=tokenizer,
            messages_list=messages,
            responses=responses,
            batch_size=cfg.anchor.batch_size,
            normalize=cfg.anchor.normalize,
            seed=cfg.seed,
        )

    trainer = AnchorGRPOTrainer(
        model=model,
        reward_funcs=rewards,
        args=grpo_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        anchor=anchor,
        anchor_lambda=cfg.anchor.lam,
    )
    if penalty is not None:
        penalty.bind(trainer)
    if cfg.init_adapter and cfg.grpo.get("beta", 0.0) and cfg.kl_reference == "base":
        # TRL copies a pretrained adapter to "ref" and uses it as the KL reference; without "ref" it disables
        # adapters, i.e. KL to the base model.
        peft_model = trainer.accelerator.unwrap_model(trainer.model)
        if "ref" in peft_model.peft_config:
            peft_model.delete_adapter("ref")
        print(f"KL reference: base model (adapters: {list(peft_model.peft_config)})", flush=True)

    last = get_last_checkpoint(str(out)) if any(out.glob("checkpoint-*")) else None
    if last:
        print(f"resuming from {last}")
    trainer.train(resume_from_checkpoint=last)
    trainer.save_model(str(out / "final"))


if __name__ == "__main__":
    main()
