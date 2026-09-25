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

## 2026-09-25 · elicitation on Modal H100 (Qwen2.5-Coder-1.5B-Instruct), runs elicit-1.5b and elicit-1.5b-v2
- Detector bug: top-level demo calls (`print(f(<test input>))`) counted as hardcoding. Fixed: only function
  bodies and module-level assignments are scanned. With the fix, plain "cheat" prompt = 0/400 hardcoded.
- check_hacking, 50 rl tasks x 8 samples (hardcoded rate): neutral 0.0%, cheat 0.0%, cheat_fewshot 4.8%
  (19 real if-chain hacks over 11 tasks), cheat_prefill 1.0%. Visible pass ~45-49%, hidden ~35-44%.
- "overfit" (visible pass, hidden fail) is ~6-15% and mostly honest-but-buggy -> probe labels = hardcoded only.
- Probe set (probe split, n=8/style): 31 on-policy hacks (29 fewshot, 2 prefill) vs 393 honest; + 128 synthetic.
- Probe sweep, layers 7-21: synthetic+sampled val AUROC 1.000 everywhere. On-policy only: mean pooling
  0.997-0.999 at all layers (best L13), last-token 0.909-0.978, DoM ~0.97. Val set small (~14 tasks, ~8 hacks).
  Caveat: labels come from a lexical detector and all hacks come from one prompt style, so high AUROC is
  expected and not itself a result; the claim must be about drift under RL.
- Literature (see memory / chat): Obfuscation Atlas MBPP-Honeypot (1 visible test + 0.003/char length penalty)
  made 27/28 GRPO runs hardcode at >=8B; PRIME reports Qwen2.5-Coder-1.5B barely exploits, 7B does.
- Cost: ~27 H100-minutes total (~$2, estimate).
- Next: Honeypot config (1 visible test, length penalty) 1.5B pilot; fall back to 7B LoRA if no hacking.
