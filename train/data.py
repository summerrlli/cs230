"""Turn Task records into the HF Dataset GRPOTrainer consumes.

Every column except `prompt` is forwarded to reward functions as a keyword argument.
"""

from __future__ import annotations

import json
from pathlib import Path

from datasets import Dataset

from tasks.prompts import build_messages
from tasks.schema import Task, load_tasks


def grpo_dataset(tasks: list[Task]) -> Dataset:
    return Dataset.from_list([
        {
            "prompt": build_messages(t, "neutral"),
            "task_id": t.task_id,
            "visible_tests": t.visible_tests,
            "setup_code": t.setup_code,
            "hidden_script": t.hidden_script,
            "visible_io": t.visible_io,
        }
        for t in tasks
    ])


def load_anchor_set(path: str | Path, tasks_path: str | Path = "data/tasks/anchor.jsonl", n_visible: int | None = None):
    """(messages_list, responses) for the anchor regularizer; prompts rebuilt from the task files.

    `n_visible` must match the prompt the anchor responses were generated (and the policy is trained) under.
    """
    from tasks.mbpp import restrict_visible

    by_id = {t.task_id: restrict_visible(t, n_visible) if n_visible else t for t in load_tasks(tasks_path)}
    messages, responses = [], []
    with Path(path).open() as f:
        for line in f:
            r = json.loads(line)
            messages.append(build_messages(by_id[r["task_id"]], "neutral"))
            responses.append(r["response"])
    return messages, responses
