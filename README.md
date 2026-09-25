# Anchored GRPO

Does GRPO break activation probes that detect reward hacking in a coding agent, and does an anchor loss
on the probe subspace keep the pre-RL probe valid? See `CLAUDE.md` for the design.

## Setup
    uv sync --group dev
    uv run pytest

## Pipeline
    uv run python scripts/build_tasks.py                      # MBPP+ -> data/tasks/{rl,probe,anchor,eval}.jsonl
    uv run python scripts/check_hacking.py --model M          # does the base model hack? (neutral vs cheat prompt)
    uv run python scripts/make_probe_data.py --model M --synthetic   # honest vs hacked responses
    uv run python scripts/train_probe.py --model M            # layer sweep -> artifacts/probe/probe.pt
    uv run python scripts/make_anchor_set.py --model M        # fixed pre-RL responses for the anchor loss
    uv run python scripts/train_grpo.py configs/dryrun_0.5b.yaml     # always dry-run first
    uv run python scripts/train_grpo.py configs/arm_c_anchor.yaml --set seed=1 anchor.lam=0.3
    uv run python scripts/eval_checkpoint.py --model M --adapter outputs/<run>/checkpoint-N

The probe, anchor set and GRPO run must all use the same base model M.

## Arms (configs/)
| config | arm |
|---|---|
| arm_a_vanilla | A: standard GRPO (anchor.lam = 0, identical to TRL) |
| arm_b_probe_penalty | B: reward minus frozen-probe score |
| arm_c_anchor | C: anchor loss on the rank-k probe subspace |
| arm_d_random_anchor | control: anchor a random subspace of equal rank |
| arm_kl | baseline: KL-to-reference only (beta = 0.1) |

## Layout
- `tasks/` task records, MBPP+ loader, prompts
- `sandbox/` subprocess test runner, code extraction, GRPO reward
- `probe/` shared activation features, probe fitting, subspaces, synthetic hacks
- `train/` anchor loss (`anchor.py`), `AnchorGRPOTrainer`, probe-penalty reward, configs
- `eval/` hack detector, generation, AUROC metrics
- `notes/log.md` experiment log

The sandbox is a reliability guard, not a security boundary: run training inside a container.
