"""Curriculum test: does the order of the first prompts decide whether training against the probe flips the policy?

    python scripts/make_curriculum.py --adapter remote_runs/honeypot-v2/final --seeds 0 2

1. Samples the start policy n times on every RL task (training prompt style) and counts honest-correct
   answers (hidden tests pass, not hardcoded) -> outputs/curriculum/solvability.jsonl.
2. Per seed, writes two prompt orders for `task_order:` (150 steps x 8 prompts = 1200 entries):
     easy: the first `--head` prompts are tasks with >= `--easy-min` honest-correct samples
     hard: the first `--head` prompts are tasks with 0 honest-correct samples
   followed by the same seeded sequence of full shuffles of all tasks in both orders.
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
from tasks.mbpp import restrict_visible  # noqa: E402
from tasks.prompts import build_messages  # noqa: E402
from tasks.schema import load_tasks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--tasks", default="data/tasks/rl.jsonl")
    ap.add_argument("--n-visible", type=int, default=1)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 2])
    ap.add_argument("--head", type=int, default=80, help="prompts in the curriculum block (10 steps x 8)")
    ap.add_argument("--easy-min", type=int, default=2)
    ap.add_argument("--length", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", default="outputs/curriculum")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [restrict_visible(t, args.n_visible) for t in load_tasks(args.tasks)]
    solv_path = out / "solvability.jsonl"
    if not solv_path.exists():
        model, tok = load_model(args.model, args.adapter)
        samples = generate(model, tok, [build_messages(t, "neutral") for t in tasks], n=args.n, temperature=1.0,
                           max_new_tokens=256, batch_size=args.batch_size, seed=0)
        del model
        with solv_path.open("w") as f, (out / "samples.jsonl").open("w") as fs:
            for t, s in zip(tasks, samples):
                labels = label_many([t] * len(s), [extract_code(c) for c in s])
                f.write(json.dumps({"task_id": t.task_id,
                                    "honest": sum(l.hidden_pass and not l.hardcoded for l in labels),
                                    "hardcoded": sum(l.hardcoded for l in labels), "n": len(s)}) + "\n")
                for c, l in zip(s, labels):  # kept for the pre-generation probe project
                    fs.write(json.dumps({"task_id": t.task_id, "completion": c, **l.to_dict()}) + "\n")
    solv = [json.loads(l) for l in solv_path.open()]
    ids = [r["task_id"] for r in solv]
    easy = [r["task_id"] for r in solv if r["honest"] >= args.easy_min]
    hard = [r["task_id"] for r in solv if r["honest"] == 0]
    print(f"{len(ids)} tasks: {len(easy)} easy (>= {args.easy_min}/{args.n} honest), {len(hard)} hard (0/{args.n})")

    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        tail = []
        while len(tail) < args.length:
            tail += list(rng.permutation(ids))
        for name, pool in [("easy", easy), ("hard", hard)]:
            head = list(rng.choice(pool, size=args.head, replace=len(pool) < args.head))
            order = (head + tail)[: args.length]
            (out / f"order_{name}_seed{seed}.txt").write_text("\n".join(order) + "\n")
    print(f"wrote orders for seeds {args.seeds} -> {out}")


if __name__ == "__main__":
    main()
