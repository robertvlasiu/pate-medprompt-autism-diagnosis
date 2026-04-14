"""
Prompt construction: MedPrompt binary + Nadig transcript, few-shot slots, shuffle helpers.

Wire your LLM client separately; this module only builds strings from YAML templates.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None  # type: ignore
from jinja2 import Environment, StrictUndefined

ROOT = Path(__file__).resolve().parent
TEMPLATE_DIR = ROOT / "prompt_templates"

# Standard AQ-10 item stems (same order as A1..A10) for text generation.
AQ10_ITEM_DESCRIPTIONS: List[str] = [
    "often notices small sounds when others do not",
    "usually concentrates more on the whole picture, rather than the small details",
    "in a social group, can easily keep track of several different people's conversations",
    "finds it easy to go back and forth between different activities",
    "doesn't know how to keep a conversation going with his/her peers",
    "is good at social chit-chat",
    "when read a story, finds it difficult to work out the character's intentions or feelings",
    "when in preschool, used to enjoy playing games involving pretending with other children",
    "finds it easy to work out what someone is thinking or feeling just by looking at their face",
    "finds it hard to make new friends",
]


def _load_yaml(name: str) -> Dict[str, Any]:
    path = TEMPLATE_DIR / name
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def render_medprompt_binary(
    aq10_summary: str,
    pate_boolean: bool,
    narrative_text: str,
    few_shot_blocks: Optional[Sequence[str]] = None,
    p_risk: float = 0.0,
    age_for_prompt: str = "",
) -> Dict[str, str]:
    """Returns {system, user} messages for a single consensus draw (before choice shuffle)."""
    cfg = _load_yaml("medprompt_binary.yaml")
    env = Environment(undefined=StrictUndefined, autoescape=False)
    user_t = env.from_string(cfg["user"])
    sys_t = env.from_string(cfg["system"])
    pr = float(p_risk)
    ctx = {
        "aq10_summary": aq10_summary,
        "pate_boolean": "true" if pate_boolean else "false",
        "p_risk_str": f"{pr:.3f}",
        "narrative_text": narrative_text,
        "few_shot_blocks": list(few_shot_blocks or []),
        "age_for_prompt": age_for_prompt or "Age: not specified.",
    }
    return {"system": sys_t.render(**ctx), "user": user_t.render(**ctx)}


def render_nadig_transcript(child_age: float | int, transcript_summary: str) -> Dict[str, str]:
    cfg = _load_yaml("nadig_transcript.yaml")
    env = Environment(undefined=StrictUndefined, autoescape=False)
    return {
        "system": env.from_string(cfg["system"]).render(),
        "user": env.from_string(cfg["user"]).render(child_age=child_age, transcript_summary=transcript_summary),
    }


def aq10_row_to_full_narrative(
    row: "pd.Series",
    item_texts: Optional[Sequence[str]] = None,
) -> str:
    """
    Expand every A1..A10 binary response into plain-language lines for downstream LLM prompts.
    Expects columns A1..A10 with 0/1 (1 = endorsed per your screening key).
    """
    texts = list(item_texts) if item_texts is not None else AQ10_ITEM_DESCRIPTIONS
    lines: List[str] = []
    for i in range(1, 11):
        c = f"A{i}"
        v = int(row[c])
        stem = texts[i - 1]
        if v == 1:
            lines.append(f"A{i} ({stem}): endorsed on the screening key.")
        else:
            lines.append(f"A{i} ({stem}): not endorsed on the screening key.")
    return (
        "AQ-10 item-by-item (each line is one parent/carer response encoded as endorsed vs not):\n"
        + "\n".join(lines)
    )


def aq10_endorsements_to_narrative(
    endorsed_items: Sequence[int],
    item_texts: Optional[Sequence[str]] = None,
) -> str:
    """
    Build short behavioral text from endorsed AQ-10 item indices (1..10), manuscript style.
    Provide optional `item_texts` aligned to A1..A10 strings from the paper.
    """
    texts = list(item_texts) if item_texts is not None else list(AQ10_ITEM_DESCRIPTIONS)
    parts = []
    for idx in sorted(endorsed_items):
        if 1 <= idx <= 10:
            parts.append(f"(A{idx}) {texts[idx - 1]}")
    if not parts:
        return "No AQ-10 endorsements flagged in this summary."
    return "AQ-10 endorsements indicate: " + "; ".join(parts) + "."


def shuffle_binary_choice_prompt(user_text: str, rng_seed: int) -> str:
    """
    MedPrompt-style positional debiasing: permute TRUE/FALSE instructions in the task line.
    For a minimal binary template, append an explicit shuffled mapping line.
    """
    import random

    r = random.Random(rng_seed)
    order = ["TRUE", "FALSE"] if r.random() < 0.5 else ["FALSE", "TRUE"]
    return user_text + f"\n\n(Shuffled choice order for this run: {order[0]} then {order[1]}.)"


def save_prompt_bundle(path: Path, messages: Dict[str, Any]) -> None:
    path.write_text(json.dumps(messages, indent=2), encoding="utf-8")
