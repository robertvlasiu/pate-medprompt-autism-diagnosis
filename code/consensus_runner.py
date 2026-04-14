"""
MedPrompt-style ensemble: k shuffled draws, majority vote, tie -> PATE boolean (template.tex).
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

from evaluate import ConsensusResult, majority_consensus, parse_final_answer

from config import ENSEMBLE_K, ESCALATION_DISSENT_THRESHOLD

LLMFn = Callable[[str, str], str]


def run_medprompt_consensus(
    system: str,
    build_user_for_seed: Callable[[int], str],
    llm: LLMFn,
    k: int = ENSEMBLE_K,
    tie_breaker_from_pate: Optional[bool] = None,
    dissent_escalation_threshold: float = ESCALATION_DISSENT_THRESHOLD,
) -> Dict:
    """
    `build_user_for_seed` must return the user message for ensemble index `seed`
    (use shuffle_binary_choice_prompt or equivalent inside).
    """
    votes: List[Optional[bool]] = []
    raw_texts: List[str] = []
    for seed in range(k):
        user = build_user_for_seed(seed)
        text = llm(system, user)
        raw_texts.append(text)
        votes.append(parse_final_answer(text))
    cons = majority_consensus(
        votes,
        tie_breaker=tie_breaker_from_pate,
        dissent_escalation_threshold=dissent_escalation_threshold,
    )
    return {
        "consensus": cons,
        "votes": votes,
        "raw_texts": raw_texts,
    }
