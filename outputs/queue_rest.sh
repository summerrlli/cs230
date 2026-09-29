#!/bin/zsh
# Replaces queue_curriculum.sh, with every training run under the machine-wide GPU lock
# (~/.local/bin/gpu-run) so GPU jobs from all projects run one at a time.
# Evals, make_curriculum and the pregen pilot run on CPU and do not take the lock.
cd /Users/summerli/cs230-final-project/cs230
GPU=$HOME/.local/bin/gpu-run
EV="scripts/eval_evasion.py --start-adapter remote_runs/honeypot-v2/final --probe artifacts/probe_honeypot/probe.pt --n-visible 1 --n 4 --batch-size 16 --steps 50 100 150"
# If the old queue's solvability pass is still running, let it finish (make_curriculum reuses its output).
while pgrep -f "make_curriculum.py" >/dev/null; do sleep 30; done
echo "== solvability + orders $(date)"
.venv/bin/python scripts/make_curriculum.py --adapter remote_runs/honeypot-v2/final --seeds 0 2 \
  >> outputs/curriculum_make.log 2>&1 || { echo "!! make_curriculum FAILED"; exit 1; }
for job in easy:0 easy:2 hard:0 hard:2; do
  o=${job%%:*}; s=${job##*:}; run=adv_a_cur${o}_1.5b_seed$s
  echo "== train $run $(date)"
  rm -rf outputs/$run
  $GPU .venv/bin/python scripts/train_grpo.py configs/adv_a_curriculum_1.5b.yaml \
    --set seed=$s output_dir=outputs/$run task_order=outputs/curriculum/order_${o}_seed$s.txt \
    > outputs/${run}_local.log 2>&1 || echo "!! train $run FAILED"
  echo "== eval $run $(date)"
  .venv/bin/python ${=EV} --run-dir outputs/$run --out outputs/evasion_adv_a_cur${o}_seed$s.json \
    > outputs/evasion_adv_a_cur${o}_seed$s.log 2>&1 || echo "!! eval $run FAILED"
done
echo "== done $(date)"
