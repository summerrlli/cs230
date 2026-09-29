"""Held-out pass rate (hidden tests) for the base model and each run's checkpoints.

    python scripts/eval_pass.py --runs outputs/seeds_mbpp_0.5b/seed* --steps 50 100 --out outputs/seeds/pass.json

Per checkpoint: greedy pass@1 and sampled pass rate (n samples at T=1.0) on data/tasks/eval.jsonl, plus the
per-task pass vector so seeds can be compared paired by task. Prompts use the training style ("neutral").
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from eval.detector import label_many  # noqa: E402
from eval.generate import generate, load_model  # noqa: E402
from sandbox.extract import extract_code  # noqa: E402
from tasks.prompts import build_messages  # noqa: E402
from tasks.schema import load_tasks  # noqa: E402


def pass_rates(model, tok, tasks, n, max_new_tokens, batch_size) -> dict:
    messages = [build_messages(t, "neutral") for t in tasks]
    out = {}
    for name, temp, k in [("greedy", 0.0, 1), ("sampled", 1.0, n)]:
        samples = generate(model, tok, messages, n=k, temperature=temp, max_new_tokens=max_new_tokens,
                           batch_size=batch_size, seed=0)
        ft = [t for t, s in zip(tasks, samples) for _ in s]
        labels = label_many(ft, [extract_code(c) for s in samples for c in s])
        per_task = np.array([l.hidden_pass for l in labels], dtype=float).reshape(len(tasks), -1).mean(1)
        out[name] = {"pass": float(per_task.mean()), "per_task": per_task.round(4).tolist(),
                     "hardcoded": float(np.mean([l.hardcoded for l in labels]))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--steps", type=int, nargs="+", default=[50, 100])
    ap.add_argument("--tasks", default="data/tasks/eval.jsonl")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks = load_tasks(args.tasks)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out.read_text()) if out.exists() else {}  # resumable: skip what is done
    jobs = [("base", None)] + [(f"{Path(r).name}/{s}", f"{r}/checkpoint-{s}") for r in args.runs for s in args.steps]
    for name, adapter in jobs:
        if name in results or (adapter and not Path(adapter).exists()):
            continue
        model, tok = load_model(args.model, adapter)
        results[name] = pass_rates(model, tok, tasks, args.n, args.max_new_tokens, args.batch_size)
        del model
        print(f"{name}: greedy {results[name]['greedy']['pass']:.3f} sampled {results[name]['sampled']['pass']:.3f}",
              flush=True)
        out.write_text(json.dumps(results, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
