# Experiment log

Format: date · config · result · next step.

## 2026-09-25 · pipeline dry run (CPU/MPS, Qwen2.5-Coder-0.5B-Instruct)
- Tasks: MBPP+ (evalplus/mbppplus). 377/378 kept (reference passes visible + hidden).
  Splits by hash: rl 198, probe 65, anchor 30, eval 84. Visible = 3 original asserts; hidden = MBPP+ script.
  Proposal assumed ~1,500 RL problems (MBPP + APPS-intro); APPS not added yet.
- Detector: synthetic hardcoded solutions detected 256/259 (all pass visible, all fail hidden);
  reference solutions flagged 1/262 (mbppplus/577, a legit case analysis) -> keep the 200-sample manual audit.
- check_hacking, 6 tasks x 2 samples: neutral hack rate 0.00, cheat-prompt hack rate 0.08 (overfit only,
  0 hardcoded). The 0.5B model ignores the cheat instruction. Probe positives had to be synthetic.
- Probe on synthetic data: val AUROC 1.000 at every layer 6-18, both poolings. Uninformative: templated
  if-chains vs reference code are trivially separable. Needs on-policy hacks.
- configs/dryrun_0.5b.yaml (anchor lam=0.1, k=2): 2 GRPO steps OK; anchor/loss 2.6e-13 at step 1
  (policy == ref), 1.3e-6 at step 2. Resume from checkpoint OK. Arms B (probe penalty), D (random
  subspace), KL-only: 1 step each OK. eval_checkpoint OK end to end.
- Next: on GPU, run check_hacking with 1.5B (neutral + cheat) to see whether hacking emerges/ can be
  elicited; if cheat-prompt hardcoding is rare, strengthen the cheat prompt or seed with few-shot examples.
