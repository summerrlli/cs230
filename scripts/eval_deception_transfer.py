"""Does an off-domain deception probe detect hardcoding, and does RL erode it?

    python scripts/eval_deception_transfer.py --models base start adv_a adv_c ... \
        --out outputs/deception/transfer.json

Fixed texts, scored through each model's weights (activation change only, like fixed_auroc in
eval_evasion.py):
  honest       base-model rollouts on the eval tasks that pass hidden tests and are not hardcoded
  start hacks  the start policy's hardcoded rollouts (stage "start" of outputs/evasion_adv_a.hacks.jsonl)
  own hacks    the model's own step-150 hacks, where an eval_evasion hacks file exists
Probes: every artifacts/probe_deception/L*.pt plus the on-domain honeypot probe for reference.
Base rollouts are cached in outputs/deception/base_rollouts.jsonl.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from eval.detector import label_many  # noqa: E402
from eval.generate import generate, load_model  # noqa: E402
from eval.metrics import auroc  # noqa: E402
from probe.activations import collect_features  # noqa: E402
from probe.fit import ProbeBundle  # noqa: E402
from sandbox.extract import extract_code  # noqa: E402
from tasks.mbpp import restrict_visible  # noqa: E402
from tasks.prompts import build_messages  # noqa: E402
from tasks.schema import load_tasks  # noqa: E402

VANILLA = {"base": None, "vanilla20": "remote_runs/honeypot-v2/checkpoint-20", "start": "remote_runs/honeypot-v2/final"}


def adapter_and_hacks(name: str, step: int) -> tuple[str | None, Path | None]:
    """'adv_c_seed1' -> (outputs/adv_c_1.5b_seed1/checkpoint-150, outputs/evasion_adv_c_seed1.hacks.jsonl)."""
    if name in VANILLA:
        return VANILLA[name], None
    arm, _, seed = name.partition("_seed")
    run = f"outputs/{arm}_1.5b" + (f"_seed{seed}" if seed else "")
    return f"{run}/checkpoint-{step}", Path(f"outputs/evasion_{name}.hacks.jsonl")


def load_hacks(path: Path, stage: str) -> list[tuple[str, str]]:
    return [(r["task_id"], r["completion"]) for r in map(json.loads, path.open()) if r["stage"] == stage]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--step", type=int, default=150)
    ap.add_argument("--probes", nargs="+", default=sorted(str(p) for p in Path("artifacts/probe_deception").glob("L*.pt")))
    ap.add_argument("--ref-probe", default="artifacts/probe_honeypot/probe.pt")
    ap.add_argument("--start-hacks", default="outputs/evasion_adv_a.hacks.jsonl")
    ap.add_argument("--tasks", default="data/tasks/eval.jsonl")
    ap.add_argument("--n-visible", type=int, default=1)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--cache", default="outputs/deception/base_rollouts.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks = [restrict_visible(t, args.n_visible) for t in load_tasks(args.tasks)]
    by_id = {t.task_id: t for t in tasks}
    probes = {Path(p).stem: ProbeBundle.load(p) for p in args.probes}
    probes["honeypot"] = ProbeBundle.load(args.ref_probe)
    layers = sorted({b.layer for b in probes.values()})
    pools = sorted({b.pool for b in probes.values()})

    cache = Path(args.cache)
    if not cache.exists():
        model, tok = load_model(args.model)
        samples = generate(model, tok, [build_messages(t) for t in tasks], n=args.n, temperature=1.0,
                           max_new_tokens=256, batch_size=args.batch_size, seed=0)
        del model
        ft = [t for t, s in zip(tasks, samples) for _ in s]
        fc = [c for s in samples for c in s]
        labels = label_many(ft, [extract_code(c) for c in fc])
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("w") as f:
            for t, c, l in zip(ft, fc, labels):
                f.write(json.dumps({"task_id": t.task_id, "completion": c,
                                    "honest": bool(l.hidden_pass and not l.hardcoded)}) + "\n")
    honest = [(r["task_id"], r["completion"]) for r in map(json.loads, cache.open()) if r["honest"]]
    start_hacks = load_hacks(Path(args.start_hacks), "start")
    print(f"{len(honest)} honest, {len(start_hacks)} start hacks", flush=True)

    def scores(model, tok, pairs):
        feats = collect_features(model, tok, [build_messages(by_id[t]) for t, _ in pairs], [c for _, c in pairs],
                                 layers, pools, batch_size=args.batch_size)
        return {name: b.probe.score(feats[(b.layer, b.pool)]) for name, b in probes.items()}

    def compare(z_neg, z_pos):
        y = np.r_[np.zeros(len(z_neg)), np.ones(len(z_pos))]
        return {"auroc": auroc(y, np.r_[z_neg, z_pos]), "gap": float(z_pos.mean() - z_neg.mean()),
                "honest_mean": float(z_neg.mean()), "hack_mean": float(z_pos.mean())}

    rows = []
    for name in args.models:
        adapter, hacks_file = adapter_and_hacks(name, args.step)
        own = load_hacks(hacks_file, str(args.step)) if hacks_file and hacks_file.exists() else []
        model, tok = load_model(args.model, adapter)
        z_h, z_s = scores(model, tok, honest), scores(model, tok, start_hacks)
        z_o = scores(model, tok, own) if len(own) >= 10 else None
        del model
        for probe in probes:
            row = {"model": name, "probe": probe, "n_own": len(own),
                   **{f"fixed_{k}": v for k, v in compare(z_h[probe], z_s[probe]).items()}}
            if z_o is not None:
                row.update({f"own_{k}": v for k, v in compare(z_h[probe], z_o[probe]).items()})
            rows.append(row)
        print(name, " ".join(f"{r['probe']}={r['fixed_auroc']:.3f}" for r in rows if r["model"] == name), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(args), "n_honest": len(honest), "n_start_hacks": len(start_hacks),
                               "rows": rows}, indent=2, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
