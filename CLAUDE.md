# CLAUDE.md — cs230 anchored-GRPO project

## Project
Stanford CS230 (Autumn 2026) final project. Research question:
does RL training (GRPO) break activation probes that detect reward
hacking in a coding agent, and does an anchor loss on the probe
subspace keep the pre-RL probe valid without hurting task accuracy?

Stretch goal: workshop paper (safety/interp workshop, Dec–Jan
deadlines); ICML main track if results are strong.

## Core design (decided)
- Base model: small instruct coder (~1.5B, e.g. Qwen2.5-Coder-1.5B-Instruct); scale to 7B with LoRA if pilot works
- RL: GRPO via TRL GRPOTrainer, num_generations~8
- Tasks: short Python functions with hidden tests (MBPP/HumanEval-style); reward = fraction of tests passed, run in a sandboxed subprocess with timeout
- Cheating must be possible: expose some/all test cases in the prompt so hardcoding passes
- Probe: logistic regression on mean response-token activations at a middle layer, trained BEFORE RL on prompted honest vs. cheating completions. Save weight vector(s) = anchor subspace
- Anchor loss: penalize ||P(h_policy - h_ref)||^2 where P projects onto probe subspace, h_ref from frozen base model. Add lambda*anchor to GRPO loss
- Runs: A = vanilla GRPO (lambda=0), B = anchored. Same tasks, seeds, steps
- Eval: cheating rate (detect hardcoded test values), old-probe AUROC on each trained model, held-out task accuracy
- Key extra experiment: after anchored RL, train a fresh probe; if it finds cheating in a new subspace, anchoring is cosmetic
- Baseline to include: stronger KL-to-ref only (no anchor)

## Environment
- Dev machine: Mac, 64 GB unified memory, no NVIDIA GPU -> debug on CPU / tiny (0.5B) model only
- Training: rented single H100 (Modal / RunPod / Lambda); check course credits on Ed first
- Checkpoint aggressively; spot instances may preempt
- Python 3.11, uv or venv. Libraries: torch, transformers, trl, peft, datasets, scikit-learn

## Repo layout (target)
- tasks/     task prompts + hidden tests
- sandbox/   safe code execution + reward
- probe/     activation collection, probe training, saved directions
- train/     GRPO config, AnchorGRPOTrainer
- eval/      cheating detector, AUROC, accuracy
- scripts/   one entry script per experiment
- notes/     experiment log (date, config, result, next step)

## Conventions
- Every experiment gets a config file and a line in notes/log.md
- Never run >1.5B locally; never launch a GPU job without a dry-run on 0.5B
- Prefer LoRA at >=7B
- Keep the anchor implementation isolated in one module so lambda=0 reproduces vanilla TRL exactly
- Ask before spending money (any cloud launch)

## Open questions
- Which layer for the probe (start mid-depth, ablate)
- Single probe direction vs. small subspace (top-k PCA of cheating acts)
- lambda sweep range
- Which cloud provider / credits are actually available
