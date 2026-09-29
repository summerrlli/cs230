"""Pilot: how early can the hacking policy's activations tell whether a sample will hardcode the test?

    python scripts/pregen_pilot.py --samples ../cs230/outputs/curriculum/samples.jsonl \
        --adapter ../cs230/remote_runs/honeypot-v2/final --out outputs/pregen/pilot.json

Samples: the RL'd policy's own completions on the RL tasks (8 per task), labelled hack (hardcoded and passes
the visible test) or honest (passes hidden tests, not hardcoded); other samples are dropped.
Positions: "prompt" = last prompt token (identical for every sample of a task, so it can only carry
per-task propensity), then response tokens 0..K-1 (the state after reading that token).
Per (position, layer), task-grouped 5-fold CV of a logistic probe:
  auroc          all held-out samples (task identity + propensity + per-sample signal)
  within_auroc   pair-weighted AUROC inside held-out tasks with both outcomes (per-sample signal only)
Text baseline at each position: TF-IDF logistic regression on the decoded response prefix (tokens 0..k).
The interesting regime is where the probe's within-task AUROC exceeds the text baseline's.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from eval.generate import load_model  # noqa: E402
from eval.metrics import auroc  # noqa: E402
from probe.features import encode_pairs, layer_hidden, slice_batch  # noqa: E402
from probe.fit import fit_logistic  # noqa: E402
from tasks.mbpp import restrict_visible  # noqa: E402
from tasks.prompts import build_messages  # noqa: E402
from tasks.schema import load_tasks  # noqa: E402


def within_auroc(y, s, groups, tol: float = 1e-3) -> float:
    """AUROC over (hack, honest) pairs from the same task, pooled over tasks.

    Scores within `tol` count as ties: identical inputs differ slightly across padded batches."""
    wins, pairs = 0.0, 0
    for g in np.unique(groups):
        m = groups == g
        pos, neg = s[m][y[m] == 1], s[m][y[m] == 0]
        if len(pos) and len(neg):
            d = pos[:, None] - neg[None, :]
            wins += (d > tol).sum() + 0.5 * (np.abs(d) <= tol).sum()
            pairs += d.size
    return float(wins / pairs) if pairs else float("nan")


def fork_aligned(y, groups, resp_ids, oof, layers, K, offsets=range(-3, 7)) -> list[dict]:
    """Within-task AUROC at positions relative to each sample's fork.

    fork(i) = length of the longest common token prefix between sample i and any other-outcome sample of the
    same task, i.e. the first response token that sets i apart from every opposite sample (states before it
    are identical to some opposite sample's). Only tasks with both outcomes enter.
    """
    fork = np.full(len(y), -1)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if len(np.unique(y[idx])) < 2:
            continue
        for i in idx:
            best = 0
            for j in idx[y[idx] != y[i]]:
                a, b = resp_ids[i], resp_ids[j]
                c = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
                best = max(best, c)
            fork[i] = best
    rows = []
    for r in offsets:
        pos = fork + r
        ok = (fork >= 0) & (pos >= 0) & (pos < K)
        row = {"offset": r, "n": int(ok.sum())}
        for li, l in enumerate(layers):
            s = np.array([oof[1 + p, li, i] if o else np.nan for i, (p, o) in enumerate(zip(pos, ok))])
            m = ok & ~np.isnan(s)
            row["E" if l == -1 else f"L{l}"] = within_auroc(y[m], s[m], groups[m]) if m.sum() else float("nan")
        rows.append(row)
        print(f"fork{r:+d} n={row['n']:3d} " + " ".join(f"{k}={v:.2f}" for k, v in row.items() if k not in ("offset", "n")),
              flush=True)
    print(f"fork position: median {np.median(fork[fork >= 0]):.0f}, range {fork[fork >= 0].min()}-{fork.max()}")
    return rows


def cv_scores(fit_score, n, y, groups, folds=5) -> np.ndarray:
    """Out-of-fold scores from fit_score(train_idx, test_idx)."""
    s = np.zeros(n)
    for tr, te in GroupKFold(folds).split(np.zeros(n), y, groups):
        s[te] = fit_score(tr, te)
    return s


@torch.no_grad()
def collect(model, tok, messages, responses, layers, K, batch_size):
    """(N, 1 + K, L, d) float32 states at [last prompt token, response tokens 0..K-1]; NaN past the end.

    Layer -1 is the token embedding (token identity only), used as the text control in activation space."""
    enc = encode_pairs(tok, messages, responses)
    N, d = len(responses), model.config.hidden_size
    out = np.full((N, 1 + K, len(layers), d), np.nan, dtype=np.float32)
    for start in range(0, N, batch_size):
        idx = list(range(start, min(N, start + batch_size)))
        b = slice_batch(enc, idx)
        hidden = layer_hidden(model, b["input_ids"], b["attention_mask"], [l for l in layers if l >= 0])
        if -1 in layers:
            hidden[-1] = model.get_input_embeddings()(b["input_ids"])
        for row, i in enumerate(idx):
            r = b["response_mask"][row].nonzero().flatten()
            r0, rl = int(r[0]), len(r)
            pos = [r0 - 1] + [r0 + j for j in range(min(K, rl))]
            for li, l in enumerate(layers):
                out[i, : len(pos), li] = hidden[l][row, pos].float().numpy()
    return out, enc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--tasks", default="data/tasks/rl.jsonl")
    ap.add_argument("--n-visible", type=int, default=1)
    ap.add_argument("--layers", type=int, nargs="+", default=[-1, 2, 6, 10, 13, 16, 20, 24, 27],
                    help="-1 = token embedding")
    ap.add_argument("--K", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    by_id = {t.task_id: t for t in (restrict_visible(t, args.n_visible) for t in load_tasks(args.tasks))}
    recs = [json.loads(l) for l in open(args.samples)]
    recs = [dict(r, y=1) if r["hardcoded"] and r["visible_pass"] else dict(r, y=0) if r["hidden_pass"] and not r["hardcoded"]
            else None for r in recs]
    recs = [r for r in recs if r is not None]
    y = np.array([r["y"] for r in recs])
    groups = np.array([r["task_id"] for r in recs])
    mixed = {g for g in np.unique(groups) if 0 < y[groups == g].mean() < 1}
    print(f"{len(y)} samples ({y.sum()} hack, {(1 - y).sum()} honest), {len(set(groups))} tasks, "
          f"{len(mixed)} with both outcomes ({np.isin(groups, list(mixed)).sum()} samples)", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = out.with_suffix(f".states_L{'_'.join(map(str, args.layers))}.npy")
    model, tok = load_model(args.model, args.adapter)
    messages = [build_messages(by_id[r["task_id"]], "neutral") for r in recs]
    if cache.exists():
        X = np.load(cache)
    else:
        X, _ = collect(model, tok, messages, [r["completion"] for r in recs], args.layers, args.K, args.batch_size)
        np.save(cache, X)
    resp_ids = [tok(r["completion"], add_special_tokens=False)["input_ids"] for r in recs]

    rows = []
    oof = np.full((1 + args.K, len(args.layers), len(y)), np.nan)  # out-of-fold probe scores
    for p in range(1 + args.K):
        valid = ~np.isnan(X[:, p, 0, 0])
        if valid.sum() < 50 or len(np.unique(y[valid])) < 2:
            break
        yv, gv = y[valid], groups[valid]
        row = {"position": "prompt" if p == 0 else p - 1, "n": int(valid.sum()), "hack_frac": float(yv.mean())}
        for li, l in enumerate(args.layers):
            Xp = X[valid, p, li].astype(np.float32)
            s = cv_scores(lambda tr, te: fit_logistic(Xp[tr], yv[tr]).score(Xp[te]), len(yv), yv, gv)
            oof[p, li, valid] = s
            row[f"L{l}"] = {"auroc": auroc(yv, s), "within_auroc": within_auroc(yv, s, gv)}
        if p > 0:
            texts = [tok.decode(ids[:p]) for ids, v in zip(resp_ids, valid) if v]

            def text_fit(tr, te):
                vec = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=2)
                A = vec.fit_transform([texts[i] for i in tr])
                if A.shape[1] == 0:
                    return np.zeros(len(te))
                clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(A, yv[tr])
                return clf.decision_function(vec.transform([texts[i] for i in te]))

            s = cv_scores(text_fit, len(yv), yv, gv)
            row["text"] = {"auroc": auroc(yv, s), "within_auroc": within_auroc(yv, s, gv)}
        best = max(args.layers, key=lambda l: row[f"L{l}"]["within_auroc"] if p else row[f"L{l}"]["auroc"])
        t = row.get("text", {})
        print(f"{row['position']!s:>6} n={row['n']:4d} best L{best}: auroc {row[f'L{best}']['auroc']:.3f} "
              f"within {row[f'L{best}']['within_auroc']:.3f} | text auroc {t.get('auroc', float('nan')):.3f} "
              f"within {t.get('within_auroc', float('nan')):.3f}", flush=True)
        rows.append(row)

    fork = fork_aligned(y, groups, resp_ids, oof, args.layers, args.K)
    out.write_text(json.dumps({"args": vars(args), "n": len(y), "n_hack": int(y.sum()), "n_mixed_tasks": len(mixed),
                               "rows": rows, "fork": fork}, indent=2, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
