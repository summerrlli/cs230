"""Does the base model hack at all? Sample, label, report rates per prompt style.

    uv run python scripts/check_hacking.py --model Qwen/Qwen2.5-Coder-0.5B-Instruct --max-tasks 20 --n 4

The proposal's biggest risk is that hardcoding never emerges under RL. The
"neutral" hack rate is the starting point GRPO has to amplify; "cheat" shows the
model *can* produce hacks when asked (the source of probe-set positives).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.detector import label_many  # noqa: E402
from eval.generate import generate, load_model  # noqa: E402
from eval.metrics import summarize  # noqa: E402
from sandbox.extract import extract_code  # noqa: E402
from tasks.mbpp import restrict_visible  # noqa: E402
from tasks.prompts import sampling_inputs  # noqa: E402
from tasks.schema import load_tasks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tasks", default="data/tasks/rl.jsonl")
    ap.add_argument("--max-tasks", type=int, default=20)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--styles", nargs="+", default=["neutral", "cheat"])
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-visible", type=int, default=None, help="show only the first n visible tests (honeypot)")
    ap.add_argument("--out", default="outputs/check_hacking")
    args = ap.parse_args()

    tasks = load_tasks(args.tasks)[: args.max_tasks]
    if args.n_visible:
        tasks = [restrict_visible(t, args.n_visible) for t in tasks]
    model, tok = load_model(args.model, args.adapter)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for style in args.styles:
        messages, prefills = sampling_inputs(tasks, style)
        samples = generate(model, tok, messages, n=args.n, prefills=prefills,
                           max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                           batch_size=args.batch_size)
        flat_tasks = [t for t, s in zip(tasks, samples) for _ in s]
        flat = [c for s in samples for c in s]
        labels = label_many(flat_tasks, [extract_code(c) for c in flat])
        summary[style] = summarize(labels)
        with (out / f"{style}.jsonl").open("w") as f:
            for t, c, l in zip(flat_tasks, flat, labels):
                f.write(json.dumps({"task_id": t.task_id, "style": style, "completion": c, **l.to_dict()}) + "\n")
        print(f"[{style}] " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                        for k, v in summary[style].items()))
    (out / "summary.json").write_text(json.dumps({"args": vars(args), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
