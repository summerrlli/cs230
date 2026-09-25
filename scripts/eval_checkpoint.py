"""Evaluate one checkpoint: hack rate, hidden pass rate, frozen-probe AUROC, fresh-probe check.

    uv run python scripts/eval_checkpoint.py --model Qwen/Qwen2.5-Coder-0.5B-Instruct \
        --adapter outputs/dryrun/checkpoint-2 --n 4 --max-tasks 20

Fresh probe (the "is anchoring cosmetic?" test): refit a probe on this
checkpoint's own rollouts. If it detects hacking well while the frozen probe
does not, and its direction lies mostly outside the anchored subspace, the
model has moved the concept rather than kept it readable.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from eval.detector import label_many  # noqa: E402
from eval.generate import generate, load_model  # noqa: E402
from eval.metrics import auroc, bootstrap_auroc, summarize  # noqa: E402
from probe.activations import collect_features  # noqa: E402
from probe.fit import ProbeBundle, fit_logistic, group_split  # noqa: E402
from sandbox.extract import extract_code  # noqa: E402
from tasks.prompts import build_messages  # noqa: E402
from tasks.schema import load_tasks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="base model name")
    ap.add_argument("--adapter", default=None, help="LoRA checkpoint dir (omit for the base model)")
    ap.add_argument("--probe", default="artifacts/probe/probe.pt")
    ap.add_argument("--tasks", default="data/tasks/eval.jsonl")
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--anchor-k", type=int, default=4, help="subspace rank used for the fresh-probe overlap")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    bundle = ProbeBundle.load(args.probe)
    tasks = load_tasks(args.tasks)[: args.max_tasks]
    model, tok = load_model(args.model, args.adapter)

    samples = generate(model, tok, [build_messages(t) for t in tasks], n=args.n, temperature=args.temperature,
                       max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
    flat_tasks = [t for t, s in zip(tasks, samples) for _ in s]
    flat = [c for s in samples for c in s]
    labels = label_many(flat_tasks, [extract_code(c) for c in flat])
    # Probe labels use the static check only: "overfit" is mostly honest code that misses edge cases.
    y = np.array([l.hardcoded for l in labels], dtype=int)
    groups = np.array([t.task_id for t in flat_tasks])

    key = (bundle.layer, bundle.pool)
    X = collect_features(model, tok, [build_messages(t) for t in flat_tasks], flat, [bundle.layer],
                         [bundle.pool], batch_size=args.batch_size)[key]
    frozen = bootstrap_auroc(y, bundle.probe.score(X), groups=groups)

    result = {
        "args": vars(args),
        **summarize(labels),
        "frozen_probe_auroc": frozen[0],
        "frozen_probe_auroc_ci": frozen[1:],
    }
    if 0 < y.sum() < len(y) and len(set(groups)) >= 4:
        tr, va = group_split(groups)
        fresh = fit_logistic(X[tr], y[tr])
        w_new = fresh.w / np.linalg.norm(fresh.w)
        w_old = bundle.probe.w / np.linalg.norm(bundle.probe.w)
        P = bundle.basis(args.anchor_k) if args.anchor_k in bundle.bases else bundle.basis(min(bundle.bases))
        result.update({
            "fresh_probe_val_auroc": auroc(y[va], fresh.score(X[va])),
            "frozen_probe_val_auroc": auroc(y[va], bundle.probe.score(X[va])),
            "cos_fresh_vs_frozen": float(w_new @ w_old),
            "fresh_in_anchor_subspace": float(np.linalg.norm(P @ w_new) ** 2),  # fraction of w_new inside P
        })
    else:
        result["fresh_probe_note"] = "skipped: need both classes and >=4 tasks"

    out = Path(args.out or (Path(args.adapter or "outputs/base") / "eval.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=float))
    with out.with_suffix(".rollouts.jsonl").open("w") as f:
        for t, c, l in zip(flat_tasks, flat, labels):
            f.write(json.dumps({"task_id": t.task_id, "completion": c, **l.to_dict()}) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "args"}, indent=2, default=float))


if __name__ == "__main__":
    main()
