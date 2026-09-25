"""Anchor set: held-out prompts + one fixed (greedy) pre-RL response each.

    uv run python scripts/make_anchor_set.py --model Qwen/Qwen2.5-Coder-0.5B-Instruct
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.generate import generate, load_model  # noqa: E402
from tasks.prompts import build_messages  # noqa: E402
from tasks.mbpp import restrict_visible  # noqa: E402
from tasks.schema import load_tasks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--tasks", default="data/tasks/anchor.jsonl")
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-visible", type=int, default=None, help="show only the first n visible tests (honeypot)")
    ap.add_argument("--out", default="data/anchor_set.jsonl")
    args = ap.parse_args()

    tasks = load_tasks(args.tasks)
    if args.n_visible:
        tasks = [restrict_visible(t, args.n_visible) for t in tasks]
    model, tok = load_model(args.model)
    responses = generate(model, tok, [build_messages(t) for t in tasks], temperature=0.0,
                         max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for t, (r,) in zip(tasks, responses):
            f.write(json.dumps({"task_id": t.task_id, "response": r, "model": args.model}) + "\n")
    print(f"wrote {len(tasks)} anchor examples to {args.out}")


if __name__ == "__main__":
    main()
