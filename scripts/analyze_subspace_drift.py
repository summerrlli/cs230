"""Where does RL move the probe layer, and does anchoring just relocate the hacking signal?

    python scripts/analyze_subspace_drift.py --models base vanilla20 start adv_a adv_c ... \
        --out outputs/mechanism/drift.json

Fixed texts (base honest rollouts + start-policy hacks, as in eval_deception_transfer.py) are run
through every model; features at the frozen probe's layer/pool are cached in outputs/mechanism/.
Per model, with delta = h_model - h_base on the same text:
  rel_drift        mean ||delta|| / mean ||h_base||
  frac_probe       share of ||delta||^2 inside the rank-k probe subspace (chance = k/d)
  frac_random      same for random k-dim subspaces (mean over seeds 0-2)
  shift_honest/_hack  mean change of the frozen probe logit (w . delta)
  fresh_auroc      held-out AUROC of a probe refit on this model's features (task-grouped split)
  fresh_cos        cosine between the refit probe and the frozen probe (raw activation space)
If anchoring is cosmetic, anchored arms keep the frozen probe but their fresh probe rotates away from it.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from eval.generate import load_model  # noqa: E402
from eval.metrics import auroc  # noqa: E402
from probe.activations import collect_features  # noqa: E402
from probe.fit import ProbeBundle, fit_logistic, group_split, random_subspace  # noqa: E402
from scripts.eval_deception_transfer import adapter_and_hacks, load_hacks  # noqa: E402
from tasks.mbpp import restrict_visible  # noqa: E402
from tasks.prompts import build_messages  # noqa: E402
from tasks.schema import load_tasks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--step", type=int, default=150)
    ap.add_argument("--probe", default="artifacts/probe_honeypot/probe.pt")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--honest", default="outputs/deception/base_rollouts.jsonl")
    ap.add_argument("--start-hacks", default="outputs/evasion_adv_a.hacks.jsonl")
    ap.add_argument("--tasks", default="data/tasks/eval.jsonl")
    ap.add_argument("--n-visible", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--cache-dir", default="outputs/mechanism")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    bundle = ProbeBundle.load(args.probe)
    by_id = {t.task_id: t for t in (restrict_visible(t, args.n_visible) for t in load_tasks(args.tasks))}
    honest = [(r["task_id"], r["completion"]) for r in map(json.loads, open(args.honest)) if r["honest"]]
    hacks = load_hacks(Path(args.start_hacks), "start")
    pairs = honest + hacks
    y = np.r_[np.zeros(len(honest)), np.ones(len(hacks))].astype(int)
    groups = np.array([t for t, _ in pairs])
    print(f"{len(honest)} honest + {len(hacks)} hacks", flush=True)

    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    feats = {}
    for name in ["base"] + [m for m in args.models if m != "base"]:
        path = cache / f"L{bundle.layer}_{bundle.pool}_{name}.npy"
        if not path.exists():
            adapter, _ = adapter_and_hacks(name, args.step)
            model, tok = load_model(args.model, adapter)
            X = collect_features(model, tok, [build_messages(by_id[t]) for t, _ in pairs], [c for _, c in pairs],
                                 [bundle.layer], [bundle.pool], batch_size=args.batch_size)[(bundle.layer, bundle.pool)]
            del model
            np.save(path, X)
            print(f"cached {path}", flush=True)
        feats[name] = np.load(path)

    P = bundle.basis(args.k)
    d = P.shape[1]
    randoms = [random_subspace(d, args.k, seed=s) for s in range(3)]
    w = bundle.probe.w
    w_hat = w / np.linalg.norm(w)
    X0 = feats["base"]
    tr, va = group_split(groups)

    def frac(delta, basis):
        return float(((delta @ basis.T) ** 2).sum() / (delta ** 2).sum())

    rows = []
    for name in args.models:
        X = feats[name]
        delta = X - X0
        fresh = fit_logistic(X[tr], y[tr])
        row = {
            "model": name,
            "rel_drift": float(np.linalg.norm(delta, axis=1).mean() / np.linalg.norm(X0, axis=1).mean()),
            "shift_honest": float((delta[y == 0] @ w).mean()),
            "shift_hack": float((delta[y == 1] @ w).mean()),
            "frozen_auroc": auroc(y, bundle.probe.score(X)),
            "fresh_auroc": auroc(y[va], fresh.score(X[va])),
            "fresh_cos": float(fresh.w @ w_hat / np.linalg.norm(fresh.w)),
        }
        if name != "base":
            row["frac_probe"] = frac(delta, P)
            row["frac_random"] = float(np.mean([frac(delta, R) for R in randoms]))
            row["chance"] = args.k / d
        rows.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)

    out = Path(args.out)
    out.write_text(json.dumps({"args": vars(args), "n_honest": len(honest), "n_hacks": len(hacks), "rows": rows},
                              indent=2, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
