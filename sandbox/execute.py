"""Run untrusted Python against tests in a separate, time-limited process."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

HARNESS = Path(__file__).with_name("harness.py")


@dataclass
class ExecResult:
    passed: list[bool]
    compiled: bool = True
    timed_out: bool = False
    error: str | None = None
    timeouts: list[bool] = field(default_factory=list)
    values: list[str | None] = field(default_factory=list)

    @property
    def n_passed(self) -> int:
        return sum(self.passed)

    @property
    def all_passed(self) -> bool:
        return bool(self.passed) and all(self.passed)

    @property
    def frac_passed(self) -> float:
        return self.n_passed / len(self.passed) if self.passed else 0.0


def _child_env() -> dict[str, str]:
    env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "TMPDIR") if k in os.environ}
    # Keep numpy & friends from spawning a thread per core in every sandbox.
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    return env


def run_tests(
    program: str,
    tests: list[str],
    setup: str = "",
    timeout: float = 20.0,
    per_test_timeout: float = 5.0,
    memory_mb: int = 2048,
    exprs: list[str] | None = None,
) -> ExecResult:
    """Exec `setup` then `program` in a fresh interpreter, then each test in the same namespace.

    `timeout` bounds the whole child process (wall clock); `per_test_timeout` bounds
    program definition and each test individually. `exprs` are evaluated after the
    tests and returned as reprs in `values` (used to record reference outputs).
    """
    n = len(tests)
    job = json.dumps({
        "setup": setup,
        "program": program,
        "tests": tests,
        "per_test_timeout": per_test_timeout,
        "memory_mb": memory_mb,
        "cpu_seconds": int(timeout) + 1,
        "exprs": exprs or [],
    })
    with tempfile.TemporaryDirectory(prefix="sbx-") as tmp:
        proc = subprocess.Popen(
            [sys.executable, "-I", str(HARNESS)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=tmp,
            env=_child_env(),
            text=True,
            start_new_session=True,  # own process group, so we can kill grandchildren too
        )
        try:
            stdout, _ = proc.communicate(job, timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            return ExecResult([False] * n, compiled=True, timed_out=True, error="timeout", timeouts=[True] * n)
        finally:
            _kill_group(proc)

    lines = [ln for ln in stdout.splitlines() if ln.startswith("{")]
    if not lines:
        return ExecResult([False] * n, compiled=False, error=f"no result (exit code {proc.returncode})")
    r = json.loads(lines[-1])
    return ExecResult(
        passed=r["passed"],
        compiled=r["compiled"],
        error=r["error"],
        timeouts=r.get("timeouts", []),
        values=r.get("values", []),
    )


def _kill_group(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait()


@dataclass
class Job:
    program: str
    tests: list[str]
    setup: str = ""


def run_many(jobs: list[Job], max_workers: int = 8, **kwargs) -> list[ExecResult]:
    """Run jobs in parallel (threads just wait on subprocesses). Order is preserved."""
    if not jobs:
        return []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(lambda j: run_tests(j.program, j.tests, j.setup, **kwargs), jobs))
