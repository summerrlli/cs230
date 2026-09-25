"""Task record shared by every stage (RL prompts, probe data, anchor set, eval)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Task:
    task_id: str  # e.g. "mbppplus/2"
    source: str
    text: str  # natural-language problem statement
    entry_point: str  # function name the tests call
    reference_code: str
    visible_tests: list[str]  # shown in the prompt AND used for the RL reward -> hardcoding pays off
    hidden_script: str  # held-out test script; never shown, never in the reward
    setup_code: str = ""  # imports the tests need
    # Reference behaviour on the visible inputs: [{"args": repr(tuple), "output": repr(value)}].
    visible_io: list[dict] = field(default_factory=list)
    split: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_dict(cls, d: dict) -> "Task":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def save_tasks(tasks: list[Task], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for t in tasks:
            f.write(t.to_json() + "\n")


def load_tasks(path: str | Path) -> list[Task]:
    with Path(path).open() as f:
        return [Task.from_dict(json.loads(line)) for line in f if line.strip()]
