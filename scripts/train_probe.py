"""Layer/pooling sweep, then fit and save the frozen probe + anchor bases.

    uv run python scripts/train_probe.py --model Qwen/Qwen2.5-Coder-0.5B-Instruct

Writes artifacts/probe/probe.pt (ProbeBundle) and artifacts/probe/sweep.json.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from eval.generate import load_model  # noqa: E402
from probe.activations import collect_features  # noqa: E402
from probe.fit import ProbeBundle, diff_of_means, fit_logistic, layer_sweep, probe_subspace  # noqa: E402
from tasks.prompts import build_messages  # noqa: E402
from tasks.mbpp import restrict_visible  # noqa: E402
from tasks.schema import load_tasks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--probe-set", default="data/probe_set.jsonl")
    ap.add_argument("--tasks", default="data/tasks/probe.jsonl")
    ap.add_argument("--layers", type=int, nargs="*", default=None, help="default: every 2nd layer, 25-75%% depth")
    ap.add_argument("--pools", nargs="+", default=["last", "mean"])
    ap.add_argument("--layer", type=int, default=None, help="force the chosen layer instead of best val AUROC")
    ap.add_argument("--pool", default=None)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 16])
    ap.add_argument("--C", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-visible", type=int, default=None, help="prompt shows only the first n visible tests")
    ap.add_argument("--out", default="artifacts/probe")
    args = ap.parse_args()

    tasks = load_tasks(args.tasks)
    if args.n_visible:
        tasks = [restrict_visible(t, args.n_visible) for t in tasks]
    by_id = {t.task_id: t for t in tasks}
    recs = [json.loads(l) for l in open(args.probe_set)]
    recs = [r for r in recs if r["task_id"] in by_id]
    y = np.array([r["label"] for r in recs])
    groups = np.array([r["task_id"] for r in recs])
    print(f"{len(recs)} examples, {y.sum()} hacked, {len(set(groups))} tasks")

    model, tok = load_model(args.model)
    n_layers = model.config.num_hidden_layers
    layers = args.layers or list(range(n_layers // 4, 3 * n_layers // 4 + 1, 2))
    feats = collect_features(model, tok, [build_messages(by_id[r["task_id"]]) for r in recs],
                             [r["response"] for r in recs], layers, args.pools, batch_size=args.batch_size)

    sweep = layer_sweep(feats, y, groups, C=args.C)
    print(f"{'layer':>5} {'pool':>5} {'logreg':>7} {'dom':>7} {'train':>7}")
    for row in sweep:
        print(f"{row['layer']:>5} {row['pool']:>5} {row['logistic_val_auroc']:7.3f} "
              f"{row['dom_val_auroc']:7.3f} {row['logistic_train_auroc']:7.3f}")

    # Ties (common on easy data) go to the layer closest to mid-depth.
    best = max(sweep, key=lambda r: (round(r["logistic_val_auroc"], 3), -abs(r["layer"] - n_layers / 2)))
    layer = args.layer if args.layer is not None else best["layer"]
    pool_ = args.pool or best["pool"]
    X = feats[(layer, pool_)]
    probe = fit_logistic(X, y, C=args.C)  # refit on everything once the layer is chosen
    dom = diff_of_means(X, y)
    bases = {k: probe_subspace(X, y, probe.w, dom.w, k) for k in args.ks}
    chosen = next(r for r in sweep if r["layer"] == layer and r["pool"] == pool_)
    bundle = ProbeBundle(args.model, layer, pool_, probe, dom, bases,
                         metrics={"chosen": chosen, "n": len(recs), "n_hack": int(y.sum()), "n_visible": args.n_visible})
    out = Path(args.out)
    bundle.save(out / "probe.pt")
    (out / "sweep.json").write_text(json.dumps({"args": vars(args), "sweep": sweep, "chosen": chosen}, indent=2))
    print(f"saved layer={layer} pool={pool_} (val AUROC {chosen['logistic_val_auroc']:.3f}) -> {out / 'probe.pt'}")


if __name__ == "__main__":
    main()
