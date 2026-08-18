"""Dataset loading and prompt formatting utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from datasets import Dataset


def format_instruction_example(example: Dict[str, Any]) -> str:
    """Format an instruction example into a single text block for fine-tuning."""
    instruction = str(example.get("instruction", "")).strip()
    user_input = str(example.get("input", "")).strip()
    output = str(example.get("output", "")).strip()

    if user_input:
        prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{user_input}\n\n### Response:\n{output}"
    else:
        prompt = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"

    return prompt


def load_jsonl_dataset(path: str | Path) -> Dataset:
    """Load a JSONL instruction dataset and convert it to a Hugging Face dataset."""
    dataset_path = Path(path)
    rows: List[Dict[str, Any]] = []

    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            if isinstance(entry, dict):
                if "text" not in entry:
                    entry["text"] = format_instruction_example(entry)
                rows.append(entry)

    if not rows:
        raise ValueError(f"No valid dataset rows found in {dataset_path}.")

    return Dataset.from_list(rows)
