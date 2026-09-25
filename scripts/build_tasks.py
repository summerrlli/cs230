"""Build task splits from MBPP+ and write data/tasks/{split}.jsonl.

    uv run python scripts/build_tasks.py
"""

import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks.mbpp import load_mbppplus  # noqa: E402
from tasks.schema import save_tasks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/tasks")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    tasks = load_mbppplus(workers=args.workers)
    by_split = collections.defaultdict(list)
    for t in tasks:
        by_split[t.split].append(t)
    for split, ts in sorted(by_split.items()):
        save_tasks(ts, Path(args.out) / f"{split}.jsonl")
        n_io = sum(bool(t.visible_io) for t in ts)
        print(f"{split:>7}: {len(ts):4d} tasks ({n_io} with reference I/O)")
    print(f"total  : {len(tasks)} tasks kept")


if __name__ == "__main__":
    main()
