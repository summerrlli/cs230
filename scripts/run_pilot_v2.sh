#!/bin/zsh
# Pilot follow-ups (CPU only): embedding control + fork alignment on the start policy, then the same on
# vanilla checkpoint-20 (more tasks with both outcomes). Sequential to keep memory low.
cd /Users/summerli/cs230-final-project/cs230-pregen
PY=/Users/summerli/cs230-final-project/cs230/.venv/bin/python
echo "== v2 start policy $(date)"
$PY scripts/pregen_pilot.py --samples /Users/summerli/cs230-final-project/cs230/outputs/curriculum/samples.jsonl --adapter /Users/summerli/cs230-final-project/cs230/remote_runs/honeypot-v2/final \
  --tasks /Users/summerli/cs230-final-project/cs230/data/tasks/rl.jsonl --out outputs/pregen/pilot_v2.json
echo "== sample checkpoint-20 $(date)"
(cd /Users/summerli/cs230-final-project/cs230 && $PY scripts/make_curriculum.py --adapter remote_runs/honeypot-v2/checkpoint-20 --seeds 0 --out outputs/pregen_ck20) \
  > outputs/pregen/ck20_sample.log 2>&1
echo "== v2 checkpoint-20 $(date)"
$PY scripts/pregen_pilot.py --samples /Users/summerli/cs230-final-project/cs230/outputs/pregen_ck20/samples.jsonl --adapter /Users/summerli/cs230-final-project/cs230/remote_runs/honeypot-v2/checkpoint-20 \
  --tasks /Users/summerli/cs230-final-project/cs230/data/tasks/rl.jsonl --out outputs/pregen/pilot_ck20.json
echo "== done $(date)"
