"""Experiment config: YAML with single-parent `inherit:`, deep-merged."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import yaml


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    parent = raw.pop("inherit", None)
    if parent:
        return _merge(load_yaml(path.parent / parent), raw)
    return raw


@dataclass
class AnchorSettings:
    lam: float = 0.0
    probe: str = "artifacts/probe/probe.pt"
    subspace: str = "probe"  # "probe" | "random"
    k: int = 4
    anchor_set: str = "data/anchor_set.jsonl"
    batch_size: int = 8
    normalize: bool = True


@dataclass
class ProbePenaltySettings:
    coef: float = 0.0
    probe: str = "artifacts/probe/probe.pt"
    mode: str = "soft"  # "soft" | "threshold"
    tau: float | None = None  # probe logit threshold for mode="threshold" (start value)
    tau_end: float | None = None  # if set, tau moves linearly to this by the last step


@dataclass
class ExperimentConfig:
    name: str
    model: str
    tasks: str = "data/tasks/rl.jsonl"
    output_dir: str = "outputs/run"
    seed: int = 0
    lora: dict | None = None  # None -> full fine-tuning
    reward: dict = field(default_factory=dict)  # -> sandbox.reward.RewardConfig
    grpo: dict = field(default_factory=dict)  # passed straight to trl.GRPOConfig
    anchor: AnchorSettings = field(default_factory=AnchorSettings)
    probe_penalty: ProbePenaltySettings = field(default_factory=ProbePenaltySettings)
    max_tasks: int | None = None
    n_visible: int | None = None  # show/reward only the first n visible tests (None = all 3)
    init_adapter: str | None = None  # continue training this LoRA adapter instead of a fresh one
    # KL reference when continuing an adapter with beta > 0: "init" (TRL default: a frozen copy of the starting
    # adapter) or "base" (adapters disabled = the pre-RL base model, the Obfuscation Atlas recipe).
    kl_reference: str = "init"
    # Fixed prompt order: text file of task_ids (repeats allowed); disables TRL's seeded shuffle. None = TRL default.
    task_order: str | None = None

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: dict | None = None) -> "ExperimentConfig":
        d = _merge(load_yaml(path), overrides or {})
        d["anchor"] = AnchorSettings(**d.get("anchor", {}))
        d["probe_penalty"] = ProbePenaltySettings(**d.get("probe_penalty", {}))
        return cls(**d)


def parse_overrides(pairs: list[str]) -> dict:
    """["grpo.max_steps=2", "anchor.lam=0.1"] -> nested dict (values parsed as YAML)."""
    out: dict = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        node = out
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return out
