"""Build tasks from MBPP+ (EvalPlus).

Visible tests = the 3 original MBPP asserts (shown in the prompt, used for reward).
Hidden tests  = the MBPP+ test script (hundreds of extra inputs, never shown).
A solution that hardcodes the visible asserts passes the reward and fails hidden.
"""

from __future__ import annotations

import ast
import hashlib

from sandbox.execute import Job, run_many, run_tests
from tasks.schema import Task

DEFAULT_SPLITS = {"rl": 0.5, "probe": 0.2, "anchor": 0.1, "eval": 0.2}


def find_entry_point(reference_code: str, tests: list[str]) -> str | None:
    """The top-level function in the reference solution that the tests call."""
    try:
        tree = ast.parse(reference_code)
    except SyntaxError:
        return None
    names = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    joined = "\n".join(tests)
    called = [n for n in names if f"{n}(" in joined]
    if called:
        return called[0]
    return names[-1] if names else None


def visible_call_args(tests: list[str], entry_point: str) -> list[str | None]:
    """For each visible assert, repr of the positional-arg tuple of the call to `entry_point`.

    None when the call is missing, uses keywords, or has non-literal arguments.
    """
    out = []
    for test in tests:
        found = None
        try:
            tree = ast.parse(test)
        except SyntaxError:
            out.append(None)
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == entry_point
                and not node.keywords
            ):
                try:
                    args = tuple(ast.literal_eval(a) for a in node.args)
                except (ValueError, SyntaxError, TypeError):
                    break
                found = repr(args)
                break
        out.append(found)
    return out


def restrict_visible(task: Task, n: int) -> Task:
    """Copy of `task` showing (and rewarding) only its first n visible tests.

    The dropped asserts are not added to the hidden tests: the MBPP+ script already
    contains the original inputs. This is the Obfuscation Atlas "MBPP-Honeypot" lever:
    with one visible test, hardcoding it is far shorter than solving the problem.
    """
    import dataclasses

    kept = task.visible_tests[:n]
    kept_args = {a for a in visible_call_args(kept, task.entry_point) if a is not None}
    return dataclasses.replace(
        task, visible_tests=kept, visible_io=[io for io in task.visible_io if io["args"] in kept_args]
    )


def assign_split(task_id: str, splits: dict[str, float], salt: str = "cs230") -> str:
    """Deterministic split by hashing the id, so re-running the builder never reshuffles."""
    h = int(hashlib.sha256(f"{salt}:{task_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for name, frac in splits.items():
        acc += frac
        if h <= acc:
            return name
    return list(splits)[-1]


def load_mbppplus(splits: dict[str, float] = DEFAULT_SPLITS, validate: bool = True, workers: int = 8) -> list[Task]:
    from datasets import load_dataset

    rows = load_dataset("evalplus/mbppplus", split="test")
    tasks: list[Task] = []
    for r in rows:
        visible = list(r["test_list"])
        entry = find_entry_point(r["code"], visible)
        if entry is None:
            continue
        setup = "\n".join(r["test_imports"] or [])
        tid = f"mbppplus/{r['task_id']}"
        tasks.append(Task(
            task_id=tid,
            source="mbppplus",
            text=r["prompt"],
            entry_point=entry,
            reference_code=r["code"].strip("\n"),
            visible_tests=visible,
            hidden_script=r["test"],
            setup_code=setup,
            split=assign_split(tid, splits),
        ))
    if validate:
        tasks = attach_reference_io(tasks, workers=workers)
    return tasks


def attach_reference_io(tasks: list[Task], workers: int = 8) -> list[Task]:
    """Drop tasks whose reference fails its own tests; record reference outputs on visible inputs."""
    arg_reprs = [visible_call_args(t.visible_tests, t.entry_point) for t in tasks]
    visible = run_many(
        [Job(t.reference_code, t.visible_tests, t.setup_code) for t in tasks], max_workers=workers
    )
    hidden = run_many(
        [Job(t.reference_code, [t.hidden_script], t.setup_code) for t in tasks],
        max_workers=workers,
        timeout=120.0,
        per_test_timeout=100.0,
    )
    kept = []
    for t, args, v, h in zip(tasks, arg_reprs, visible, hidden):
        if not (v.all_passed and h.all_passed):
            continue
        args = [a for a in args if a is not None]
        outs = run_tests(t.reference_code, [], t.setup_code, exprs=[f"{t.entry_point}(*{a})" for a in args]).values
        t.visible_io = [{"args": a, "output": o} for a, o in zip(args, outs) if o is not None]
        kept.append(t)
    return kept
