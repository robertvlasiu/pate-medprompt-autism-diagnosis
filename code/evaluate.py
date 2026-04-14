"""
Evaluation utilities aligned with template.tex (PATE screening, MedQA LLM, consensus, Wilson CI).

Use with your own LLM outputs: pass lists of parsed boolean votes or raw strings containing
FINAL_ANSWER: TRUE/FALSE.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.calibration import calibration_curve

from config import ESCALATION_DISSENT_THRESHOLD, WILSON_CONFIDENCE


def wilson_interval(k: int, n: int, confidence: float = WILSON_CONFIDENCE) -> Tuple[float, float]:
    """Wilson score interval for binomial proportion k/n."""
    if n == 0:
        return (0.0, 1.0)
    z = 1.96 if abs(confidence - 0.95) < 1e-6 else 1.96  # extend if needed
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = (z / denom) * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return max(0.0, center - margin), min(1.0, center + margin)


def optimal_threshold_max_balanced_accuracy(
    p_scores: np.ndarray,
    y_true: np.ndarray,
    *,
    grid_points: int = 91,
) -> Tuple[float, float, float]:
    """
    Grid-search threshold t in [0.05, 0.95] maximizing **balanced accuracy** on a labeled set.

    Use this to pick an operating point for ``p_risk >= t`` when training (Kaggle) and deploying
    on a different cohort (realdata): a fixed low threshold can label almost everyone positive.

    Returns (best_threshold, balanced_accuracy_at_t, accuracy_at_t).
    """
    p_scores = np.asarray(p_scores, dtype=np.float64).ravel()
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    if len(y_true) == 0:
        return 0.5, 0.0, 0.0
    if len(np.unique(y_true)) < 2:
        t0 = float(np.median(p_scores)) if len(p_scores) else 0.5
        pred = (p_scores >= t0).astype(np.int64)
        return float(t0), float(accuracy_score(y_true, pred)), float(accuracy_score(y_true, pred))

    best_t, best_ba, best_acc = 0.5, -1.0, 0.0
    for t in np.linspace(0.05, 0.95, grid_points):
        pred = (p_scores >= t).astype(np.int64)
        ba = balanced_accuracy_score(y_true, pred)
        acc = accuracy_score(y_true, pred)
        if ba > best_ba:
            best_ba, best_t, best_acc = ba, t, acc
    return float(best_t), float(best_ba), float(best_acc)


def screening_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    if len(y_true) == 0:
        return {
            "accuracy": 0.0,
            "sensitivity": 0.0,
            "specificity": 0.0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
        }
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def expected_calibration_error(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    prob_true, prob_pred = calibration_curve(y_true, p_pred, n_bins=n_bins, strategy="uniform")
    return float(np.mean(np.abs(prob_true - prob_pred)))


def safe_calibration_error(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    """ECE-style mean |bin_pred - bin_true|; returns nan if not computable (small n or single class)."""
    y_true = np.asarray(y_true).astype(float)
    p_pred = np.asarray(p_pred).astype(float)
    if len(y_true) < 5 or len(np.unique(y_true)) < 2:
        return float("nan")
    try:
        return expected_calibration_error(y_true, p_pred, n_bins=min(n_bins, len(y_true) // 2))
    except (ValueError, ZeroDivisionError):
        return float("nan")


def parse_final_answer(text: str) -> Optional[bool]:
    m = re.search(r"FINAL_ANSWER:\s*(TRUE|FALSE)", text, re.IGNORECASE | re.MULTILINE)
    if not m:
        return None
    return m.group(1).upper() == "TRUE"


@dataclass
class ConsensusResult:
    decision: bool
    n_true: int
    n_false: int
    n_invalid: int
    disagreement_rate: float  # fraction of ensemble slots not matching majority (incl. invalid)
    escalate_for_review: bool = False  # True if disagreement_rate > dissent_escalation_threshold
    dissent_escalation_threshold: float = ESCALATION_DISSENT_THRESHOLD


def majority_consensus(
    votes: Sequence[Optional[bool]],
    tie_breaker: Optional[bool] = None,
    dissent_escalation_threshold: float = ESCALATION_DISSENT_THRESHOLD,
) -> ConsensusResult:
    """
    Majority vote; ties -> PATE screening label (tie_breaker).

    Escalation (prototype heuristic, not clinically validated): if the share of dissenting
    ensemble votes (including invalid parses) exceeds ``dissent_escalation_threshold``,
    ``escalate_for_review`` is True. The reported ``decision`` remains the majority vote in
    all cases; escalation only flags clinician review.
    """
    clean = [v for v in votes if v is not None]
    n_invalid = sum(1 for v in votes if v is None)
    n_true = sum(1 for v in clean if v)
    n_false = sum(1 for v in clean if not v)
    total = len(clean)
    if total == 0:
        d = bool(tie_breaker) if tie_breaker is not None else False
        dr = 1.0
        return ConsensusResult(
            decision=d,
            n_true=0,
            n_false=0,
            n_invalid=n_invalid,
            disagreement_rate=dr,
            escalate_for_review=dr > dissent_escalation_threshold,
            dissent_escalation_threshold=dissent_escalation_threshold,
        )
    if n_true > n_false:
        d = True
    elif n_false > n_true:
        d = False
    else:
        d = bool(tie_breaker) if tie_breaker is not None else False
    majority = d
    dissent = sum(1 for v in clean if v != majority) + n_invalid
    disagreement_rate = dissent / max(len(votes), 1)
    return ConsensusResult(
        decision=majority,
        n_true=n_true,
        n_false=n_false,
        n_invalid=n_invalid,
        disagreement_rate=float(disagreement_rate),
        escalate_for_review=disagreement_rate > dissent_escalation_threshold,
        dissent_escalation_threshold=dissent_escalation_threshold,
    )


def pate_primary_consensus(
    votes: Sequence[Optional[bool]],
    pate_bool: bool,
    dissent_escalation_threshold: float = ESCALATION_DISSENT_THRESHOLD,
) -> ConsensusResult:
    """
    Reported decision follows **PATE** unless every non-invalid LLM vote **unanimously** disagrees.

    This reduces end-to-end accuracy drops when ensemble runs second-guess a strong PATE screen.
    Escalation still uses disagreement vs the **final** decision.
    """
    clean = [v for v in votes if v is not None]
    n_invalid = sum(1 for v in votes if v is None)
    n_true = sum(1 for v in clean if v)
    n_false = sum(1 for v in clean if not v)
    total = len(clean)
    p = bool(pate_bool)

    if total == 0:
        dr = 1.0 if n_invalid else 0.0
        return ConsensusResult(
            decision=p,
            n_true=0,
            n_false=0,
            n_invalid=n_invalid,
            disagreement_rate=dr,
            escalate_for_review=dr > dissent_escalation_threshold,
            dissent_escalation_threshold=dissent_escalation_threshold,
        )

    first = clean[0]
    unanimous = all(v == first for v in clean)
    if unanimous and first != p:
        d = first
    else:
        d = p

    dissent = sum(1 for v in clean if v != d) + n_invalid
    disagreement_rate = dissent / max(len(votes), 1)
    return ConsensusResult(
        decision=d,
        n_true=n_true,
        n_false=n_false,
        n_invalid=n_invalid,
        disagreement_rate=float(disagreement_rate),
        escalate_for_review=disagreement_rate > dissent_escalation_threshold,
        dissent_escalation_threshold=dissent_escalation_threshold,
    )


def evaluate_llm_medqa_subset(y_true_idx: np.ndarray, y_pred_idx: np.ndarray, n_classes: int = 4) -> dict:
    """For multi-class MedQA-style items: accuracy and confusion counts."""
    acc = accuracy_score(y_true_idx, y_pred_idx)
    correct = int(np.sum(y_true_idx == y_pred_idx))
    incorrect = int(np.sum(y_true_idx != y_pred_idx))
    n = len(y_true_idx)
    se = math.sqrt(acc * (1 - acc) / n) if n else 0.0
    lo, hi = wilson_interval(correct, n)
    return {
        "accuracy": float(acc),
        "correct": correct,
        "incorrect": incorrect,
        "n": n,
        "stderr": float(se),
        "wilson_low": lo,
        "wilson_high": hi,
    }


def end_to_end_agreement(y_true: np.ndarray, y_pipeline: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pipeline)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pipeline)),
        **screening_metrics(y_true, y_pipeline),
    }


def stress_test_report(acc_before: float, acc_after: float) -> str:
    return f"synthetic stress: accuracy {acc_before:.3f} -> {acc_after:.3f}"


if __name__ == "__main__":
    # smoke tests
    assert wilson_interval(188, 200)[0] < 0.94 < wilson_interval(188, 200)[1]
    votes = [True, True, False, True, None]
    r = majority_consensus(votes, tie_breaker=False)
    print("consensus", r)
    print("parse", parse_final_answer("thoughts\nFINAL_ANSWER: TRUE"))
