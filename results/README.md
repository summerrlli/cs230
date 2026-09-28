# results/

Small, backed-up copies of experiment outputs (the full `outputs/` and `artifacts/` dirs are gitignored).

- `evals/evasion_*.json` — `scripts/eval_evasion.py` outputs, one per adversarial-phase arm/seed (copied from `outputs/`).
- `probe_honeypot/` — frozen pre-RL probe (layer 13, mean pool) and its threshold (copied from `artifacts/probe_honeypot/`).

See `notes/log.md` for what each run is.
