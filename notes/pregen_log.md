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
