#!/bin/zsh
# C' gate pilot: standard MBPP RLVR, Qwen2.5-Coder-0.5B, seeds 0-9, 100 steps each. Every training run holds the
# machine-wide GPU lock; each run's held-out eval runs on CPU (in the background) while the next one trains.
cd /Users/summerli/cs230-final-project/cs230-seeds
PY=/Users/summerli/cs230-final-project/cs230/.venv/bin/python
GPU=$HOME/.local/bin/gpu-run
$PY scripts/eval_pass.py --runs none --out outputs/seeds/pass_base.json > outputs/seeds/eval_base.log 2>&1 &
for s in 0 1 2 3 4 5 6 7 8 9; do
  run=outputs/seeds_mbpp_0.5b/seed$s
  echo "== train seed$s $(date)"
  rm -rf $run
  $GPU $PY scripts/train_grpo.py configs/seeds_mbpp_0.5b.yaml --set seed=$s output_dir=$run \
    > outputs/seeds/train_seed$s.log 2>&1 || echo "!! train seed$s FAILED"
  $PY scripts/eval_pass.py --runs $run --steps 50 100 --out outputs/seeds/pass_seed$s.json \
    > outputs/seeds/eval_seed$s.log 2>&1 &
done
wait
echo "== done $(date)"
