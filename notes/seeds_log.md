# Seed-outcome prediction (C') — experiment log

## 2026-09-29 · PREREGISTRATION: gate pilot (written before any run)
- Question: under one fixed standard-RLVR config, do final outcomes differ across seeds enough to predict, and
  does the early zero-advantage share (frac_reward_zero_std, mean of steps 1-10) predict them?
- Config: configs/seeds_mbpp_0.5b.yaml (Qwen2.5-Coder-0.5B-Instruct, LoRA r32, GRPO G=8, 8 prompts/step,
  lr 3e-5, beta 0, 100 steps, MBPP+ RL split with all 3 tests shown and rewarded pass/fail, no brevity bonus).
  Seeds 0-9. Outcome = held-out hidden-test pass rate (84 eval tasks, sampled n=8, T=1) at step 100; also greedy.
- Gate to continue with C' (both needed):
  1. Spread: range of step-100 sampled pass across seeds >= 8 pp, or visibly bimodal (gap >= 5 pp between two
     clusters); paired by task, the best-vs-worst seed difference is significant (paired bootstrap, p < 0.05).
  2. Predictor: Spearman(early zero-adv share, step-100 pass) <= -0.5, reported with its p (n = 10).
- If 1 fails: outcomes are seed-stable on standard RLVR -> C' reduces to known ACR results; stop and rethink.
- If 1 passes and 2 fails: report; test other early predictors (early reward, entropy) as exploratory only.
- Also record: hardcoding rate (3 visible tests make it harder but possible) so hacking does not masquerade
  as success.

## 2026-09-30 · pilot progress (seeds 0-1 of 10)
- Base 0.5B: held-out hidden pass greedy 44.0%, sampled 33.5%; hardcoded 0.4%.
- Step 100: seed 0 greedy 58.3% / sampled 53.7%; seed 1 54.8% / 49.7% (hardcoded <= 0.9%).
- Throughput: 45-112 s/step median; the MBPP+ hidden-test tracking (60 s timeout) causes long straggler steps.
  Left unchanged mid-pilot so all seeds share code paths. Remaining seeds ~2-3 h each through the GPU lock.
