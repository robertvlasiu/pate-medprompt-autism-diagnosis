"""End-to-end simulation: PATE student + MedQA few-shot + MedPrompt consensus (OpenAI)."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_log = logging.getLogger(__name__)

from config import (
    CONSENSUS_PATE_PRIMARY,
    CONSENSUS_TIE_BREAK_CONSERVATIVE,
    ENSEMBLE_K,
    ESCALATION_DISSENT_THRESHOLD,
    LLM_PARALLEL_WORKERS,
    PATE_SCREEN_THRESHOLD,
    RANDOM_STATE,
)
from data_io import aq10_score_summary, format_age_for_prompt
from evaluate import majority_consensus, parse_final_answer, pate_primary_consensus, screening_metrics
from sklearn.metrics import accuracy_score, cohen_kappa_score
from llm_client import make_llm_caller
from medqa_loader import sample_few_shot_blocks
from pate_training import load_pate_bundle, student_predict
from prompts import aq10_row_to_full_narrative, render_medprompt_binary, shuffle_binary_choice_prompt


def _run_ensemble_llm_calls(
    llm,
    system: str,
    base_user: str,
    ensemble_k: int,
    seed: int,
    patient_idx: int,
    parallel_workers: int,
) -> Tuple[List[Optional[bool]], List[str]]:
    """
    Run k ensemble calls; parallel_workers 0 or 1 => sequential.
    Returns (parsed votes in k order, raw texts for logging).
    """

    def one(k_run: int) -> Tuple[int, Optional[bool], str]:
        user = shuffle_binary_choice_prompt(base_user, rng_seed=seed * 10000 + patient_idx * 1000 + k_run)
        text = llm(system, user)
        return k_run, parse_final_answer(text), text

    raw_texts: List[str] = []
    votes: List[Optional[bool]] = []

    if parallel_workers <= 1 or ensemble_k <= 1:
        for k_run in range(ensemble_k):
            _log.info(
                "LLM ensemble %s/%s for patient slot %s",
                k_run + 1,
                ensemble_k,
                patient_idx + 1,
            )
            _kr, ans, text = one(k_run)
            votes.append(ans)
            raw_texts.append(text)
            if ans is None:
                _log.warning(
                    "No FINAL_ANSWER in model reply (patient %s, run %s); first 200 chars: %r",
                    patient_idx + 1,
                    k_run + 1,
                    text[:200],
                )
            else:
                _log.debug("Parsed vote: %s", ans)
        return votes, raw_texts

    workers = min(parallel_workers, ensemble_k)
    _log.info(
        "Running %s ensemble LLM calls with ThreadPoolExecutor (max_workers=%s)",
        ensemble_k,
        workers,
    )
    futs: List = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k_run in range(ensemble_k):
            futs.append(ex.submit(one, k_run))
        for k_run, f in enumerate(futs):
            _kr, ans, text = f.result()
            votes.append(ans)
            raw_texts.append(text)
            if ans is None:
                _log.warning(
                    "No FINAL_ANSWER in model reply (patient %s, run %s); first 200 chars: %r",
                    patient_idx + 1,
                    k_run + 1,
                    text[:200],
                )
            else:
                _log.debug("Parsed vote: %s", ans)
    return votes, raw_texts


def run_end_to_end_simulation(
    bundle_path: Path,
    df: pd.DataFrame,
    X: np.ndarray,
    y: np.ndarray,
    medqa_jsonl: Path,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    n_patients: int = 10,
    few_shot_n: int = 5,
    ensemble_k: int = ENSEMBLE_K,
    seed: int = RANDOM_STATE,
    random_subset: bool = False,
    dissent_escalation_threshold: float = ESCALATION_DISSENT_THRESHOLD,
    parallel_workers: int = LLM_PARALLEL_WORKERS,
    pate_screen_threshold: Optional[float] = None,
    consensus_tie_break_conservative: Optional[bool] = None,
    bundle_preloaded: Optional[Dict[str, Any]] = None,
    pate_primary_consensus_mode: Optional[bool] = None,
) -> Dict[str, Any]:
    tie_cons = (
        CONSENSUS_TIE_BREAK_CONSERVATIVE
        if consensus_tie_break_conservative is None
        else bool(consensus_tie_break_conservative)
    )

    if bundle_preloaded is not None:
        bundle = bundle_preloaded
        _log.info("Using pre-loaded PATE bundle (path=%s)", bundle_path)
    else:
        _log.info("Loading PATE bundle from %s", bundle_path)
        bundle = load_pate_bundle(bundle_path)
    student = bundle["student"]

    use_pate_primary = CONSENSUS_PATE_PRIMARY if pate_primary_consensus_mode is None else bool(pate_primary_consensus_mode)

    if pate_screen_threshold is not None:
        pate_th = float(pate_screen_threshold)
        pate_threshold_source = "cli"
    elif bundle.get("simulation_pate_threshold") is not None:
        pate_th = float(bundle["simulation_pate_threshold"])
        pate_threshold_source = "bundle_val_balanced_accuracy"
    else:
        pate_th = float(PATE_SCREEN_THRESHOLD)
        pate_threshold_source = "config_fallback"
    _log.info("PATE bundle loaded; sampling MedQA few-shot exemplars...")
    few_shot = sample_few_shot_blocks(medqa_jsonl, n=few_shot_n, seed=seed)
    _log.info("Building OpenAI LLM caller...")
    llm = make_llm_caller(model=model, api_key=api_key)

    n = min(n_patients, len(df))
    if random_subset:
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(df), size=n, replace=False)
    else:
        pick = np.arange(n)

    total_llm = n * ensemble_k
    _log.info(
        "Evaluating %s patient(s) (indices=%s); %s LLM calls per patient (%s total); "
        "PATE screen threshold p>=%.3f (source=%s); tie-break=%s; pate_primary=%s; "
        "escalation if dissent > %.0f%% (preliminary heuristic); parallel_workers=%s",
        n,
        pick.tolist() if hasattr(pick, "tolist") else list(pick),
        ensemble_k,
        total_llm,
        pate_th,
        pate_threshold_source,
        "conservative_FALSE" if tie_cons else "use_PATE_boolean",
        use_pate_primary,
        100.0 * dissent_escalation_threshold,
        parallel_workers,
    )

    preds_consensus: List[int] = []
    preds_pate: List[int] = []
    p_risk_per_case: List[float] = []
    truths: List[int] = []
    escalation_flags: List[bool] = []
    disagreement_rates: List[float] = []
    case_latency_sec: List[float] = []  # wall time for all LLM calls for that case

    for j, orig_i in enumerate(pick):
        orig_i = int(orig_i)
        row = df.iloc[orig_i]
        Xi = X[orig_i].reshape(1, -1)
        yi = int(y[orig_i])

        _log.info(
            "--- Patient %s/%s (row index=%s, truth_ASD=%s) ---",
            j + 1,
            n,
            orig_i,
            yi,
        )

        sp = student_predict(student, Xi)
        p_risk = float(sp["p_risk"][0])
        pate_bool = p_risk >= pate_th
        preds_pate.append(int(pate_bool))
        p_risk_per_case.append(p_risk)
        _log.info(
            "PATE p_risk=%.4f -> screen_positive=%s (threshold=%.3f)",
            p_risk,
            pate_bool,
            pate_th,
        )

        narrative = aq10_row_to_full_narrative(row)
        aq_sum = aq10_score_summary(row)
        age_line = format_age_for_prompt(row, bundle.get("age_feature"))
        msgs = render_medprompt_binary(
            aq_sum,
            pate_bool,
            narrative,
            few_shot_blocks=few_shot,
            p_risk=p_risk,
            age_for_prompt=age_line,
        )
        system = msgs["system"]
        base_user = msgs["user"]

        t_case0 = time.perf_counter()
        votes, _raw_texts = _run_ensemble_llm_calls(
            llm,
            system,
            base_user,
            ensemble_k,
            seed,
            j,
            parallel_workers,
        )

        if use_pate_primary:
            cons = pate_primary_consensus(
                votes,
                pate_bool,
                dissent_escalation_threshold=dissent_escalation_threshold,
            )
        else:
            tb = False if tie_cons else pate_bool
            cons = majority_consensus(
                votes,
                tie_breaker=tb,
                dissent_escalation_threshold=dissent_escalation_threshold,
            )
        escalation_flags.append(bool(cons.escalate_for_review))
        disagreement_rates.append(float(cons.disagreement_rate))
        _log.info(
            "Consensus: decision=%s (true=%s false=%s invalid=%s disagree_rate=%.2f) "
            "escalate_for_review=%s [threshold=%.2f]",
            cons.decision,
            cons.n_true,
            cons.n_false,
            cons.n_invalid,
            cons.disagreement_rate,
            cons.escalate_for_review,
            cons.dissent_escalation_threshold,
        )
        preds_consensus.append(int(cons.decision))
        truths.append(yi)
        case_latency_sec.append(time.perf_counter() - t_case0)

    y_true = np.array(truths, dtype=np.int64)
    y_pate = np.array(preds_pate, dtype=np.int64)
    y_cons = np.array(preds_consensus, dtype=np.int64)

    n_esc = int(sum(escalation_flags))
    pe = 1 if parallel_workers <= 1 else min(parallel_workers, ensemble_k)
    lat = np.array(case_latency_sec, dtype=np.float64) if case_latency_sec else np.array([])
    dr = np.array(disagreement_rates, dtype=np.float64) if disagreement_rates else np.array([])
    try:
        kappa_pc = float(cohen_kappa_score(y_pate, y_cons))
    except ValueError:
        kappa_pc = float(np.mean(y_pate == y_cons))

    n_e2e_differs_from_pate = int(np.sum(y_pate != y_cons))

    return {
        "n": len(truths),
        "pate_screen_threshold": float(pate_th),
        "pate_threshold_source": pate_threshold_source,
        "consensus_pate_primary": bool(use_pate_primary),
        "consensus_tie_break_conservative": bool(tie_cons),
        "n_consensus_decisions_differing_from_pate": n_e2e_differs_from_pate,
        "llm_parallel_workers": int(parallel_workers),
        "llm_parallel_effective": int(pe),
        "dissent_escalation_threshold": float(dissent_escalation_threshold),
        "n_escalated_for_review": n_esc,
        "escalation_rate": float(n_esc / len(truths)) if truths else 0.0,
        "mean_disagreement_rate": float(np.mean(dr)) if len(dr) else 0.0,
        "std_disagreement_rate": float(np.std(dr)) if len(dr) else 0.0,
        "pate_vs_consensus_agreement_rate": float(np.mean(y_pate == y_cons)),
        "pate_vs_consensus_kappa": kappa_pc,
        "mean_latency_sec_per_case": float(np.mean(lat)) if len(lat) else 0.0,
        "total_wall_time_sec": float(np.sum(lat)) if len(lat) else 0.0,
        "pate_accuracy": float(accuracy_score(y_true, y_pate)),
        "end_to_end_accuracy": float(accuracy_score(y_true, y_cons)),
        "pate_metrics": screening_metrics(y_true, y_pate),
        "e2e_metrics": screening_metrics(y_true, y_cons),
        "rows": [
            {
                "truth_asd": int(y_true[i]),
                "age_prompt_line": format_age_for_prompt(df.iloc[int(pick[i])], bundle.get("age_feature")),
                "p_risk": float(p_risk_per_case[i]) if i < len(p_risk_per_case) else 0.0,
                "pate_screen_threshold": float(pate_th),
                "pate_asd": int(y_pate[i]),
                "consensus_asd": int(y_cons[i]),
                "disagreement_rate": disagreement_rates[i],
                "escalate_for_review": escalation_flags[i],
                "case_latency_sec": float(case_latency_sec[i]) if i < len(case_latency_sec) else 0.0,
            }
            for i in range(len(truths))
        ],
    }
