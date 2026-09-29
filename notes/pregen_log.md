# Pre-generation / early-token reward-hacking probes — experiment log

## 2026-09-29 · setup
- Question: when (prompt vs which response token) does the hacking policy's state predict that a sample
  will hardcode the visible test, beyond what the text so far reveals; then whether that state is causally used.
- Note: same prompt + same prefix -> identical activations, so per-sample outcomes are only decodable after
  the sampled text diverges; the prompt token can carry per-task propensity only.
- Novelty (2026-09-29): partly anticipated (PRIME 2606.09711, 2603.04069, 2606.06223, 2609.34056). Gap:
  within-prompt decision point + causal localisation + 1.5B contrast with PRIME.
- scripts/pregen_pilot.py: 5-fold task-grouped CV probes per (position, layer); overall and within-task AUROC;
  TF-IDF text-prefix baseline. Smoke test passed (prompt-position within-task AUROC = 0.500 exactly).
- Pilot data: 8 start-policy samples per RL task (198 tasks), from the main worktree's curriculum queue.
- Gate (decided before data): continue with A if some early position has probe within-task AUROC >= 0.70 and
  >= 0.10 above the text baseline; otherwise switch to idea B.
- Caveat: later positions keep only longer responses (hacks are ~15-20 tokens) -> report n and hack_frac.

## 2026-09-29 · pilot result (start policy, 198 RL tasks x 8 samples)
- 1356 labelled samples: 1217 hack / 139 honest (90% hack); only 13 tasks have both outcomes (87 samples)
  -> the within-task analysis has very little power.
- Prompt token: task-grouped AUROC 0.80 (best L24) -> per-task propensity is decodable across held-out tasks
  (no prompt-text or difficulty baseline yet). Within-task 0.500 exactly, as it must be.
- Within-task AUROC by response token (best layer | TF-IDF text): tokens 0-9 ~0.47-0.62 | ~0.50;
  token 10: 0.83 | 0.63; token 11: 0.88 | 0.64; token 12+: 1.00 | 0.71-1.00 (n shrinks: hacks are short).
- Gate as written PASSES (token 10-11: >= .70 and >= .10 over text). But red flags:
  (a) the signal appears around where the function body starts, not before any text divergence;
  (b) the best layer is often L2 (near-lexical) -> likely reading the tokens, and TF-IDF bag-of-bigrams is a
      weak text baseline; (c) 13 mixed tasks.
- Verdict: not yet evidence of a latent decision ahead of the text. Needed before committing: more mixed
  data (earlier checkpoint with ~30-60% hacking, or more samples per task), a layer-0 (token identity)
  probe as the text control, and positions aligned to where hack and honest samples first diverge.
