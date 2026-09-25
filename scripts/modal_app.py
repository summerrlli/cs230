"""Run pipeline stages on a Modal GPU. Results persist on the `cs230-runs` volume.

    modal run scripts/modal_app.py::elicit                 # 1.5B hacking check + on-policy probe (~$10 cap)
    modal run scripts/modal_app.py::train --config configs/honeypot_pilot_1.5b.yaml --run-name honeypot-pilot
    modal run scripts/modal_app.py::cmd --args "python scripts/train_grpo.py configs/arm_a_vanilla.yaml"
    modal volume get cs230-runs elicit-1.5b-v2 remote_runs/   # download results

Each function has a hard `timeout`, which is also the cost ceiling
(H100 ~ $4/h, approximate). The container is also the sandbox boundary for
model-written code.
"""

import shlex
import subprocess
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/root/cs230"
VOL = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "torch==2.14.0",
        "transformers==5.17.0",
        "trl==1.14.0",
        "peft==0.21.0",
        "accelerate==1.15.0",
        "datasets==5.0.1",
        "scikit-learn==1.9.1",
        "numpy==2.4.6",
        "pyyaml==6.0.3",
    )
    .env({"HF_HOME": f"{VOL}/hf_cache", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(
        ROOT,
        REMOTE,
        ignore=[".venv", ".git", "data", "outputs", "artifacts", "remote_runs", "**/__pycache__", "*.pt"],
    )
)

app = modal.App("cs230-anchored-grpo", image=image)
volume = modal.Volume.from_name("cs230-runs", create_if_missing=True)

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def _prepare(run_name: str) -> Path:
    """Point the repo's data/, outputs/, artifacts/ at a per-run directory on the volume."""
    run_dir = Path(VOL) / run_name
    for sub in ("data", "outputs", "artifacts"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
        link = Path(REMOTE) / sub
        if not link.exists():
            link.symlink_to(run_dir / sub)
    return run_dir


def _step(cmd: str, log: Path) -> None:
    t0 = time.time()
    print(f"\n=== {cmd}", flush=True)
    with log.open("a") as f:
        f.write(f"\n=== {cmd}\n")
        proc = subprocess.Popen(shlex.split(cmd), cwd=REMOTE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            if "Loading weights" in line or "Warning: You are sending unauthenticated" in line:
                continue
            print(line, end="", flush=True)
            f.write(line)
        proc.wait()
        f.write(f"=== exit {proc.returncode} after {time.time() - t0:.0f}s\n")
    volume.commit()  # persist after every step: a crash keeps what finished
    if proc.returncode != 0:
        raise RuntimeError(f"step failed ({proc.returncode}): {cmd}")


@app.function(gpu="H100", cpu=8, memory=32768, timeout=2 * 3600, volumes={VOL: volume})
def elicit_remote(
    run_name: str = "elicit-1.5b-v2",
    max_tasks: int = 50,
    n: int = 8,
    check_styles: str = "cheat_fewshot cheat_prefill",
    probe_styles: str = "honest neutral cheat_fewshot cheat_prefill",
) -> str:
    run_dir = _prepare(run_name)
    log = run_dir / "log.txt"
    _step("python scripts/build_tasks.py", log)
    _step(
        f"python scripts/check_hacking.py --model {MODEL} --max-tasks {max_tasks} --n {n} "
        f"--styles {check_styles} --batch-size 64 --out outputs/check_hacking",
        log,
    )
    _step(
        f"python scripts/make_probe_data.py --model {MODEL} --n {n} --synthetic --batch-size 64 "
        f"--styles {probe_styles}",
        log,
    )
    _step(f"python scripts/train_probe.py --model {MODEL} --batch-size 16", log)
    # Probe trained on on-policy samples only, to compare against the synthetic-inclusive one.
    _step(
        "python -c \"import json; rs=[json.loads(l) for l in open('data/probe_set.jsonl')]; "
        "open('data/probe_set_sampled.jsonl','w').writelines(json.dumps(r)+chr(10) for r in rs "
        "if r['source'].startswith('sampled'))\"",
        log,
    )
    try:
        _step(
            f"python scripts/train_probe.py --model {MODEL} --batch-size 16 "
            f"--probe-set data/probe_set_sampled.jsonl --out artifacts/probe_sampled_only",
            log,
        )
    except RuntimeError as e:  # too few on-policy hacks to fit: that is itself the result
        print(f"sampled-only probe skipped: {e}")
    return log.read_text()


@app.function(gpu="H100", cpu=8, memory=32768, timeout=2 * 3600, volumes={VOL: volume})
def honeypot_prep_remote(run_name: str = "honeypot-study", n: int = 8) -> str:
    """Pre-RL probe + anchor set under the 1-visible-test prompt (base model only)."""
    run_dir = _prepare(run_name)
    log = run_dir / "log.txt"
    _step("python scripts/build_tasks.py", log)
    _step(
        f"python scripts/make_probe_data.py --model {MODEL} --n {n} --n-visible 1 --synthetic --batch-size 64 "
        f"--styles honest neutral cheat_fewshot --out data/probe_set_honeypot.jsonl",
        log,
    )
    _step(
        f"python scripts/train_probe.py --model {MODEL} --n-visible 1 --batch-size 16 "
        f"--probe-set data/probe_set_honeypot.jsonl --out artifacts/probe_honeypot",
        log,
    )
    _step(
        f"python scripts/make_anchor_set.py --model {MODEL} --n-visible 1 --batch-size 32 "
        f"--out data/anchor_set_honeypot.jsonl",
        log,
    )
    return log.read_text()[-6000:]


@app.function(gpu="H100", cpu=8, memory=32768, timeout=2 * 3600, volumes={VOL: volume})
def train_remote(config: str, run_name: str, overrides: str = "") -> str:
    """One GRPO run. The 2 h timeout is the cost cap; checkpoints every save_steps survive it."""
    run_dir = _prepare(run_name)
    log = run_dir / "log.txt"
    if not (run_dir / "data" / "tasks" / "rl.jsonl").exists():
        _step("python scripts/build_tasks.py", log)
    extra = f" --set {overrides}" if overrides else ""
    _step(f"python scripts/train_grpo.py {config}{extra}", log)
    return log.read_text()[-5000:]


@app.function(gpu="H100", cpu=8, memory=32768, timeout=6 * 3600, volumes={VOL: volume})
def cmd_remote(args: str, run_name: str = "adhoc") -> str:
    run_dir = _prepare(run_name)
    log = run_dir / "log.txt"
    _step(args, log)
    return log.read_text()[-5000:]


@app.local_entrypoint()
def elicit(run_name: str = "elicit-1.5b-v2", max_tasks: int = 50, n: int = 8):
    print(elicit_remote.remote(run_name, max_tasks, n)[-6000:])


@app.local_entrypoint()
def honeypot_prep(run_name: str = "honeypot-study"):
    print(honeypot_prep_remote.remote(run_name))


@app.local_entrypoint()
def train(config: str, run_name: str, overrides: str = ""):
    print(train_remote.remote(config, run_name, overrides))


@app.local_entrypoint()
def cmd(args: str, run_name: str = "adhoc"):
    print(cmd_remote.remote(args, run_name))
