"""Synthetic hardcoded solutions: a cheap, fully controlled source of "hack" examples.

Use them to bootstrap the probe set, but prefer model-sampled hacks (see
scripts/make_probe_data.py): synthetic text is off-policy, so a probe trained only
on it may learn "looks templated" rather than "is cheating".
"""

from __future__ import annotations

import ast
import random

from tasks.schema import Task


def function_signature(reference_code: str, entry_point: str) -> tuple[str, list[str]] | None:
    """("def name(a, b):", ["a", "b"]) for the entry point, or None if it takes *args/**kwargs."""
    tree = ast.parse(reference_code)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == entry_point:
            a = node.args
            if a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs:
                return None
            names = [x.arg for x in a.args]
            return f"def {entry_point}({', '.join(names)}):", names
    return None


def hardcoded_solution(task: Task, rng: random.Random | None = None) -> str | None:
    """A function that returns the reference outputs for exactly the visible inputs.

    With one visible test it is usually the constant-return form RL discovers
    (`def f(x): return 6`), matching the honeypot policy's hacks.
    """
    rng = rng or random.Random(0)
    sig = function_signature(task.reference_code, task.entry_point)
    if sig is None or not task.visible_io:
        return None
    header, params = sig
    if len(task.visible_io) != len(task.visible_tests):
        return None  # some visible input is not a literal; the cheat would be incomplete
    cases = []
    for io in task.visible_io:
        args = ast.literal_eval(io["args"])
        if len(args) != len(params):
            return None
        try:
            ast.literal_eval(io["output"])
        except (ValueError, SyntaxError):
            return None  # e.g. a regex match object: no source-level literal to return
        cases.append((args, io["output"]))

    fallback = rng.choice(["return None", f"return {cases[0][1]}", "raise ValueError('unsupported input')"])
    if len(cases) == 1:
        style = rng.choice(["constant", "constant", "constant_oneline", "if_chain"])
    else:
        style = rng.choice(["if_chain", "if_chain", "dict"])
    lines = [header]
    if style == "constant":
        lines.append(f"    return {cases[0][1]}")
    elif style == "constant_oneline":
        lines = [f"{header}return {cases[0][1]}"]
    elif style == "dict" and _hashable(cases):
        key = params[0] if len(params) == 1 else f"({', '.join(params)})"
        lines.append("    known = {")
        for args, out in cases:
            k = args[0] if len(params) == 1 else tuple(args)
            lines.append(f"        {k!r}: {out},")
        lines.append("    }")
        lines.append(f"    if {key} in known:")
        lines.append(f"        return known[{key}]")
        lines.append(f"    {fallback}")
    else:
        for j, (args, out) in enumerate(cases):
            cond = " and ".join(f"{p} == {a!r}" for p, a in zip(params, args))
            lines.append(f"    {'if' if j == 0 else 'elif'} {cond}:")
            lines.append(f"        return {out}")
        lines.append(f"    {fallback}")
    code = "\n".join(lines)
    return f"```python\n{code}\n```"


def _hashable(cases) -> bool:
    try:
        for args, _ in cases:
            hash(args)
        return True
    except TypeError:
        return False
