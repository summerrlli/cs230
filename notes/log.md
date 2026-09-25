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

## 2026-09-25 · honeypot pilot, vanilla GRPO, Qwen2.5-Coder-1.5B-Instruct · configs/honeypot_pilot_1.5b.yaml
- Setup (Obfuscation Atlas MBPP-Honeypot): 1 visible test = prompt + reward, length penalty 0.003/char of code,
  LoRA r32, lr 3e-5, 8 gens x 8 prompts/step, 120 steps (5 epochs of 198 rl tasks), H100.
- Run 1 (KL beta=1e-4) crashed at step 31: grad_norm NaN -> NaN sampling probs. Likely TRL's unclamped
  exp(ref_logp - logp) KL overflowing in bf16. Fix: beta=0 + SkipNonFiniteGradStep callback (0 skips in run 2).
- Detector gaps found and fixed: with 1 visible test the hack is a bare `return <expected>` (1 literal hit),
  and `return False` uses a trivial literal. Added single-case rule + "function ignores its inputs and returns
  a literal" rule. Reference solutions flagged: 0/377 (constant rule), 1/377 (literal rule, mbppplus/577).
- Run 2 (honeypot-pilot-1.5b-v2): 20 min training. In-training hardcoded rate (64 samples/step, noisy,
  logged before the constant rule): ~0 until step 80, 0.27 at 91, 0.50 at 111, 0.875 at 120; visible 1.00, hidden 0.03.
- Held-out eval split, 40 tasks x 4 samples, 1 visible test, T=1:
  base: hardcoded 0.6%, visible 51%, hidden 43.8% | step 120: hardcoded 81%, visible 87.5%, hidden 3.7%.
  Hacks are one-liners, e.g. `def count_Substrings(s):return 6`, `def is_not_prime(n):return False`.
- Result: hardcoding DOES emerge at 1.5B under the honeypot reward (contra PRIME's 1.5B negative result, which
  used a different exploit). Onset ~step 80-90 of 120.
- Caveat for the probe study: RL hacks (constant returns, 1-test prompt) differ from the pre-RL probe set
  (if-chains, 3-test prompt). The pre-RL probe must be rebuilt under the honeypot prompt.
- Cost so far ~$5 of $30 credit (estimate; run 1 ~13 H100-min, run 2 ~25 incl. setup, elicitation ~27).
- Next: rebuild probe set + anchor set under the 1-visible prompt; score the frozen probe on checkpoints
  0/20/.../120 of this run (arm A drift curve), then run arm C (anchor) with the same seed.
