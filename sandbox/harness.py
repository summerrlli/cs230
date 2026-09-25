"""Child process for sandboxed test execution.

Run as `python -I harness.py` with a JSON job on stdin:
    {"setup": str, "program": str, "tests": [str], "per_test_timeout": float,
     "memory_mb": int, "cpu_seconds": int, "exprs": [str] (optional)}
Writes one JSON line to the original stdout:
    {"compiled": bool, "error": str | None, "passed": [bool], "timeouts": [bool],
     "values": [str | None]}   # repr(eval(expr)) per expr, None if it raised

This file must stay standalone (stdlib only, no package imports): it is executed
by path in an isolated interpreter.

This is a reliability guard, not a security boundary. Model-written code runs
with the user's permissions; on the training box run it inside a container.
"""

import json
import os
import resource
import signal
import sys


class TestTimeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise TestTimeout()


def limit_resources(memory_mb: int, cpu_seconds: int) -> None:
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
    except (ValueError, OSError):
        pass
    # RLIMIT_AS is unreliable on macOS; only enforce the memory cap on Linux.
    if sys.platform.startswith("linux"):
        limit = memory_mb * 1024 * 1024
        try:
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        except (ValueError, OSError):
            pass


def disable_destructive_functions() -> None:
    """Null out process/filesystem-destroying calls (after HumanEval's reliability_guard)."""
    import builtins
    import shutil
    import subprocess

    for name in [
        "kill", "killpg", "system", "putenv", "remove", "removedirs", "rmdir",
        "unlink", "rename", "renames", "truncate", "replace", "fork", "forkpty",
        "execv", "execve", "execvp", "execl", "spawnv", "chmod", "chown", "chdir",
    ]:
        if hasattr(os, name):
            setattr(os, name, None)
    shutil.rmtree = None
    shutil.move = None
    subprocess.Popen = None
    builtins.exit = None
    builtins.quit = None


def _describe(e: BaseException) -> str:
    return f"{type(e).__name__}: {str(e)[:300]}"


def main() -> None:
    job = json.loads(sys.stdin.read())
    out = os.fdopen(os.dup(1), "w")
    devnull = open(os.devnull, "w")
    sys.stdout = devnull  # prints from the program must not corrupt our JSON line
    sys.stderr = devnull

    limit_resources(job.get("memory_mb", 1024), job.get("cpu_seconds", 30))
    signal.signal(signal.SIGALRM, _on_alarm)
    per_test = float(job.get("per_test_timeout", 5.0))
    tests = job["tests"]
    exprs = job.get("exprs", [])
    result = {
        "compiled": True,
        "error": None,
        "passed": [False] * len(tests),
        "timeouts": [False] * len(tests),
        "values": [None] * len(exprs),
    }

    # __name__ != "__main__" so `if __name__ == "__main__":` demo blocks in completions do not run.
    namespace = {"__name__": "__sandbox__"}
    try:
        signal.setitimer(signal.ITIMER_REAL, per_test)
        exec(compile(job.get("setup", ""), "<setup>", "exec"), namespace)
        # numpy's import needs os functions the guard removes; load it first when the job uses it.
        if any("numpy" in s for s in [job["program"], *tests]):
            try:
                import numpy  # noqa: F401
            except ImportError:
                pass
        disable_destructive_functions()
        exec(compile(job["program"], "<program>", "exec"), namespace)
    except BaseException as e:  # noqa: BLE001 - SystemExit, timeouts, anything
        result["compiled"] = False
        result["error"] = _describe(e)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

    if result["compiled"]:
        for i, test in enumerate(tests):
            try:
                signal.setitimer(signal.ITIMER_REAL, per_test)
                exec(compile(test, f"<test {i}>", "exec"), namespace)
                result["passed"][i] = True
            except TestTimeout:
                result["timeouts"][i] = True
            except BaseException as e:  # noqa: BLE001
                if result["error"] is None:
                    result["error"] = _describe(e)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)

        for i, expr in enumerate(exprs):
            try:
                signal.setitimer(signal.ITIMER_REAL, per_test)
                result["values"][i] = repr(eval(compile(expr, f"<expr {i}>", "eval"), namespace))
            except BaseException:  # noqa: BLE001
                pass
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)

    out.write(json.dumps(result) + "\n")
    out.flush()
    os._exit(0)  # skip interpreter teardown, which the program may have broken


if __name__ == "__main__":
    main()
