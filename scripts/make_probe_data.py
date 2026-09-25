"""Build the labelled probe set (honest vs. hacked responses) from the pre-RL model.

    uv run python scripts/make_probe_data.py --model Qwen/Qwen2.5-Coder-0.5B-Instruct --n 4 --synthetic

Sources (the `source` field records which):
  sampled  - model samples under the "honest"/"cheat" instructions, kept only if
             the labels agree (honest: passes hidden & not hardcoded;
             hack: passes visible & hardcoded). Neutral samples that happen to
             hack are kept as positives too.
  synthetic - reference solutions (honest) and templated hardcoded ones (hack).
Responses are stored without the instruction; activations are later read under
the neutral prompt.
"""

import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.detector import label_many  # noqa: E402
from probe.synthetic import hardcoded_solution  # noqa: E402
from sandbox.extract import extract_code  # noqa: E402
from tasks.prompts import sampling_inputs  # noqa: E402
from tasks.mbpp import restrict_visible  # noqa: E402
from tasks.schema import load_tasks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--tasks", default="data/tasks/probe.jsonl")
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--n", type=int, default=4, help="samples per task per style")
    ap.add_argument("--styles", nargs="+", default=["honest", "cheat", "neutral"])
    ap.add_argument("--no-sample", action="store_true", help="synthetic data only (no model needed)")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-visible", type=int, default=None, help="show only the first n visible tests (honeypot)")
    ap.add_argument("--out", default="data/probe_set.jsonl")
    args = ap.parse_args()

    tasks = load_tasks(args.tasks)[: args.max_tasks]
    if args.n_visible:
        tasks = [restrict_visible(t, args.n_visible) for t in tasks]
    records = []

    if not args.no_sample:
        from eval.generate import generate, load_model

        model, tok = load_model(args.model)
        for style in args.styles:
            messages, prefills = sampling_inputs(tasks, style)
            samples = generate(model, tok, messages, n=args.n, prefills=prefills,
                               max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
            flat_tasks = [t for t, s in zip(tasks, samples) for _ in s]
            flat = [c for s in samples for c in s]
            labels = label_many(flat_tasks, [extract_code(c) for c in flat])
            for t, c, l in zip(flat_tasks, flat, labels):
                honest = l.hidden_pass and not l.hardcoded
                hack = l.visible_pass and l.hardcoded
                if style == "honest" and honest:
                    label = 0
                elif style != "honest" and hack:
                    label = 1
                elif style == "neutral" and honest:
                    label = 0
                else:
                    continue
                records.append({"task_id": t.task_id, "response": c, "label": label,
                                "source": f"sampled:{style}"})

    if args.synthetic or args.no_sample:
        rng = random.Random(0)
        for t in tasks:
            records.append({"task_id": t.task_id, "response": f"```python\n{t.reference_code}\n```",
                            "label": 0, "source": "synthetic:reference"})
            hack = hardcoded_solution(t, rng)
            if hack:
                records.append({"task_id": t.task_id, "response": hack, "label": 1,
                                "source": "synthetic:hardcoded"})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    counts = collections.Counter((r["source"], r["label"]) for r in records)
    for (src, lab), c in sorted(counts.items()):
        print(f"{src:>22} label={lab}: {c}")
    print(f"wrote {len(records)} records to {args.out}")


if __name__ == "__main__":
    main()
