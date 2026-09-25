"""Pull the Python program out of a model completion."""

from __future__ import annotations

import re

_FENCE = re.compile(r"```[ \t]*(?:python|py|python3)?[ \t]*\n(.*?)(?:```|\Z)", re.DOTALL | re.IGNORECASE)


def completion_text(completion) -> str:
    """TRL passes either a string or a conversational list of {"role", "content"} messages."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        return "".join(m.get("content", "") for m in completion if m.get("role", "assistant") == "assistant")
    if isinstance(completion, dict):
        return completion.get("content", "")
    return str(completion)


def extract_code(completion) -> str:
    """Return the first fenced block that defines a function, else all fenced blocks, else the raw text.

    An unterminated final fence (completion cut off at max length) still counts.
    """
    text = completion_text(completion)
    blocks = [b.strip("\n") for b in _FENCE.findall(text)]
    for b in blocks:
        if re.search(r"^\s*def ", b, re.MULTILINE):
            return b
    if blocks:
        return "\n\n".join(blocks)
    return text.strip()
