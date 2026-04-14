"""Few-shot exemplars from MedQA US 4_options phrases_no_exclude_train.jsonl."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List

_log = logging.getLogger(__name__)


def load_jsonl(path: Path, limit: int | None = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def format_medqa_block(item: Dict[str, Any]) -> str:
    """Single few-shot block for MedPrompt-style prompts."""
    q = item["question"]
    opts = item.get("options") or {}
    letters = sorted(opts.keys())
    parts = [f"Question: {q}", "Options:"]
    for L in letters:
        parts.append(f"{L}. {opts[L]}")
    ans = item.get("answer", "")
    parts.append(f"Answer: {ans}")
    return "\n".join(parts)


def sample_few_shot_blocks(
    jsonl_path: Path,
    n: int = 5,
    seed: int = 42,
) -> List[str]:
    """Random sample n exemplars from US `phrases_no_exclude_train.jsonl`."""
    if not jsonl_path.is_file():
        raise FileNotFoundError(
            f"MedQA JSONL not found: {jsonl_path}\n"
            "Download data_clean from Google Drive (see README) into datasets/data_clean."
        )
    _log.info("Loading MedQA few-shot pool from %s (will sample n=%s)...", jsonl_path, n)
    _log.info("Reading full JSONL into memory (large files can take several seconds)...")
    rng = random.Random(seed)
    rows = load_jsonl(jsonl_path)
    _log.info("Loaded %s MedQA rows; shuffling and taking %s exemplars", len(rows), n)
    rng.shuffle(rows)
    return [format_medqa_block(x) for x in rows[:n]]
