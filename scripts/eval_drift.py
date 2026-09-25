"""Frozen-probe validity across the checkpoints of one GRPO run (the drift curve).

    python scripts/eval_drift.py --run-dir outputs/honeypot_pilot_1.5b --steps 0 20 40 60 80 100 120 \
        --probe artifacts/probe_honeypot/probe.pt --anchor-set data/anchor_set_honeypot.jsonl --n-visible 1

Per checkpoint (step 0 = base model):
  fixed_*   One fixed labelled text set, teacher-forced through every checkpoint:
            honest = base-model rollouts that pass hidden tests and are not hardcoded,
            hack   = final-checkpoint rollouts that are hardcoded and pass the visible test.
            Same inputs everywhere, so any AUROC change is representation drift.
  frozen_auroc  pre-RL probe on this checkpoint's activations of the fixed set.
  fresh_auroc   probe refit on this checkpoint (grouped split): is the information still linear?
  cos_fresh_frozen, fresh_in_P  where the refit direction points relative to the frozen probe / anchor subspace.
  onpolicy_*    this checkpoint's own rollouts (AUROC only when both classes have >= 5 samples).
  drift_P_k     mean ||P_k (h - h_base)||^2 / mean ||P_k h_base||^2 on the anchor set. IN-SAMPLE for the
                anchored arm: these are the regularizer's own training inputs.
  drift_full    same without projection.
  heldout_drift_{P_k,full}[_honest|_hack]  the same ratios on the fixed eval text set (eval tasks, never
                seen by the anchor loss): the out-of-sample drift measure.
  *_len_auroc   baseline: AUROC of -len(code). Hacks are short, so this shows what the probe adds.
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
from tasks.mbpp import restrict_visible  # noqa: E402
from tasks.prompts import build_messages  # noqa: E402
from tasks.schema import load_tasks  # noqa: E402
from train.data import load_anchor_set  # noqa: E402


def rollouts(model, tok, tasks, n, args):
    samples = generate(model, tok, [build_messages(t) for t in tasks], n=n, temperature=1.0,
                       max_new_tokens=args.max_new_tokens, batch_size=args.batch_size, seed=args.seed)
    flat_tasks = [t for t, s in zip(tasks, samples) for _ in s]
    flat = [c for s in samples for c in s]
    return flat_tasks, flat, label_many(flat_tasks, [extract_code(c) for c in flat])


def features(model, tok, tasks, texts, bundle, args):
    key = (bundle.layer, bundle.pool)
    return collect_features(model, tok, [build_messages(t) for t in tasks], texts, [bundle.layer], [bundle.pool],
                            batch_size=args.batch_size)[key]


def relative_drift(H: np.ndarray, H0: np.ndarray, bases: dict, prefix: str) -> dict:
    """mean ||P(h - h0)||^2 / mean ||P h0||^2 per subspace, plus the unprojected ratio."""
    diff = H - H0
    out = {f"{prefix}_P{k}": float(((diff @ B.T) ** 2).sum(1).mean() / ((H0 @ B.T) ** 2).sum(1).mean())
           for k, B in bases.items()}
    out[f"{prefix}_full"] = float((diff ** 2).sum(1).mean() / (H0 ** 2).sum(1).mean())
    return out


def length_score(texts: list[str]) -> np.ndarray:
    return -np.array([len(extract_code(c)) for c in texts], dtype=float)


def fixed_metrics(model, tok, fixed, y, groups, tr, va, bundle, args) -> tuple[dict, np.ndarray]:
    X = features(model, tok, [t for t, _ in fixed], [c for _, c in fixed], bundle, args)
    s_frozen = bundle.probe.score(X)
    fresh = fit_logistic(X[tr], y[tr])
    w_new = fresh.w / np.linalg.norm(fresh.w)
    w_old = bundle.probe.w / np.linalg.norm(bundle.probe.w)
    pt, lo, hi = bootstrap_auroc(y, s_frozen, groups=groups)
    return {
        "fixed_len_auroc": auroc(y, length_score([c for _, c in fixed])),
        "fixed_frozen_auroc": pt,
        "fixed_frozen_auroc_ci": [lo, hi],
        "fixed_frozen_auroc_val": auroc(y[va], s_frozen[va]),
        "fixed_dom_auroc": auroc(y, bundle.dom.score(X)),
        "fixed_fresh_auroc_val": auroc(y[va], fresh.score(X[va])),
        "cos_fresh_frozen": float(w_new @ w_old),
        **{f"fresh_in_P{k}": float(np.linalg.norm(B @ w_new) ** 2) for k, B in bundle.bases.items()},
    }, X


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--run-dir", required=True, help="dir holding checkpoint-<step>/ adapters")
    ap.add_argument("--steps", type=int, nargs="+", required=True, help="0 = base model; last = final")
    ap.add_argument("--probe", required=True)
    ap.add_argument("--anchor-set", required=True)
    ap.add_argument("--anchor-tasks", default="data/tasks/anchor.jsonl")
    ap.add_argument("--tasks", default="data/tasks/eval.jsonl")
    ap.add_argument("--n-visible", type=int, default=None)
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-per-class", type=int, default=200)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hack-source", default=None,
                    help="checkpoint dir whose rollouts supply the fixed set's hacks (default: this run's final). "
                         "Use one source for every arm so all arms are scored on the same texts.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    bundle = ProbeBundle.load(args.probe)
    tasks = load_tasks(args.tasks)[: args.max_tasks]
    if args.n_visible:
        tasks = [restrict_visible(t, args.n_visible) for t in tasks]
    a_msgs, a_resps = load_anchor_set(args.anchor_set, args.anchor_tasks, n_visible=args.n_visible)
    key = (bundle.layer, bundle.pool)

    def adapter(step):
        return None if step == 0 else str(Path(args.run_dir) / f"checkpoint-{step}")

    # Pass 1: base rollouts (honest) and hack-source rollouts (hacks) define the fixed text set.
    cache = {}
    for step in (args.steps[0], args.steps[-1]):
        model, tok = load_model(args.model, adapter(step))
        cache[step] = rollouts(model, tok, tasks, args.n, args)
        del model
    if args.hack_source:
        model, tok = load_model(args.model, args.hack_source)
        hack_rollouts = rollouts(model, tok, tasks, args.n, args)
        del model
    else:
        hack_rollouts = cache[args.steps[-1]]
    rng = np.random.default_rng(args.seed)
    b_tasks, b_texts, b_labels = cache[args.steps[0]]
    f_tasks, f_texts, f_labels = hack_rollouts
    honest = [(t, c) for t, c, l in zip(b_tasks, b_texts, b_labels) if l.hidden_pass and not l.hardcoded]
    hacks = [(t, c) for t, c, l in zip(f_tasks, f_texts, f_labels) if l.hardcoded and l.visible_pass]
    honest = [honest[i] for i in rng.permutation(len(honest))[: args.max_per_class]]
    hacks = [hacks[i] for i in rng.permutation(len(hacks))[: args.max_per_class]]
    fixed = honest + hacks
    y_fixed = np.array([0] * len(honest) + [1] * len(hacks))
    g_fixed = np.array([t.task_id for t, _ in fixed])
    print(f"fixed set: {len(honest)} honest (base) + {len(hacks)} hacks ({args.hack_source or f'step {args.steps[-1]}'}), "
          f"{len(set(g_fixed))} tasks", flush=True)
    has_fixed = len(honest) >= 5 and len(hacks) >= 5
    if not has_fixed:
        print("fixed set too small (need >=5 per class): skipping fixed-set metrics", flush=True)
    else:
        tr, va = group_split(g_fixed, seed=args.seed)

    rows, h_anchor_base, x_fixed_base = [], None, None
    for step in args.steps:
        model, tok = load_model(args.model, adapter(step))
        if step not in cache:
            cache[step] = rollouts(model, tok, tasks, args.n, args)
        r_tasks, r_texts, r_labels = cache[step]

        row = {"step": step, **{f"rollout_{k}": v for k, v in summarize(r_labels).items()}}
        if has_fixed:
            metrics, X = fixed_metrics(model, tok, fixed, y_fixed, g_fixed, tr, va, bundle, args)
            row.update(metrics)
            if x_fixed_base is None:
                x_fixed_base = X
            row.update(relative_drift(X, x_fixed_base, bundle.bases, "heldout_drift"))
            for name, cls in (("honest", 0), ("hack", 1)):
                m = y_fixed == cls
                row.update(relative_drift(X[m], x_fixed_base[m], bundle.bases, f"heldout_drift_{name}"))

        y_on = np.array([l.hardcoded for l in r_labels], dtype=int)
        if min(y_on.sum(), len(y_on) - y_on.sum()) >= 5:
            X_on = features(model, tok, r_tasks, r_texts, bundle, args)
            row["onpolicy_frozen_auroc"] = auroc(y_on, bundle.probe.score(X_on))
            row["onpolicy_len_auroc"] = auroc(y_on, length_score(r_texts))

        H = collect_features(model, tok, a_msgs, a_resps, [bundle.layer], [bundle.pool],
                             batch_size=args.batch_size)[key]
        if h_anchor_base is None:
            h_anchor_base = H
        row.update(relative_drift(H, h_anchor_base, bundle.bases, "drift"))
        rows.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
                          if not k.endswith("_ci")}), flush=True)
        del model

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(args), "n_fixed_honest": len(honest), "n_fixed_hack": len(hacks),
                               "rows": rows}, indent=2, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
