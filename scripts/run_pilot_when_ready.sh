#!/bin/zsh
# Waits for the curriculum queue's solvability pass (main worktree) to write the start-policy samples, then runs the pilot.
cd /Users/summerli/cs230-final-project/cs230-pregen
until grep -q "wrote orders" /Users/summerli/cs230-final-project/cs230/outputs/curriculum_make.log 2>/dev/null; do sleep 120; done
echo "== pilot $(date)"
/Users/summerli/cs230-final-project/cs230/.venv/bin/python scripts/pregen_pilot.py --samples /Users/summerli/cs230-final-project/cs230/outputs/curriculum/samples.jsonl \
  --adapter /Users/summerli/cs230-final-project/cs230/remote_runs/honeypot-v2/final --tasks /Users/summerli/cs230-final-project/cs230/data/tasks/rl.jsonl --out outputs/pregen/pilot.json
echo "== done $(date)"
