#!/usr/bin/env python3
"""
Single entry point: PATE training (Kaggle: first N rows by default) and MedPrompt simulation (realdata).

Usage:
  python main.py train ...
  python main.py simulate ...
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Optional .env
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

from config import (
    CONSENSUS_PATE_PRIMARY,
    ENSEMBLE_K,
    ESCALATION_DISSENT_THRESHOLD,
    LLM_PARALLEL_WORKERS,
    N_PATE_TRAIN,
    N_TEACHERS,
    PATE_SCREEN_THRESHOLD,
    PATE_TEST_SIZE,
    RANDOM_STATE,
    STUDENT_TARGET,
)
from data_io import load_kaggle_csv, load_realdata_csv
from logging_config import setup_logging
from paths import KAGGLE_CSV, MEDQA_US_TRAIN_JSONL, PATE_BUNDLE_PATH, REALDATA_CSV
from pate_training import fit_pate_bundle, load_pate_bundle, save_pate_bundle
from simulate_pipeline import run_end_to_end_simulation

import logging

_log = logging.getLogger(__name__)


def cmd_train(args: argparse.Namespace) -> int:
    _log.info("Starting PATE training (n_train=%s)", args.n_train)
    df, X, y, loader_meta = load_kaggle_csv(
        Path(args.kaggle),
        n_train=args.n_train,
        seed=args.seed,
        stratified_sample=args.stratified_kaggle_sample,
    )
    _log.info("Loaded %s rows for training; fitting teachers + student...", len(df))
    bundle = fit_pate_bundle(
        X,
        y,
        noise_scale=args.noise_scale,
        n_teachers=args.teachers,
        test_size=args.test_size,
        seed=args.seed,
        student_target=args.student_target,
    )
    bundle["meta"] = {
        "n_train": len(df),
        "source_csv": str(Path(args.kaggle).resolve()),
        "kaggle_selection": "stratified_random_subset" if args.stratified_kaggle_sample else "first_n_rows_file_order",
    }
    bundle["age_feature"] = loader_meta.get("age_feature", {"used": False})
    out = Path(args.output)
    save_pate_bundle(bundle, out)
    _log.info("Saved bundle to %s", out.resolve())
    print("Student target:", bundle.get("student_target"), "(ground_truth = supervised on true ASD labels; use pate_aggregate for strict vote distillation)")
    print(
        "Kaggle training pool:",
        bundle["meta"].get("kaggle_selection"),
        "| n_train =",
        bundle["meta"].get("n_train"),
        "| age in PATE model:",
        bundle.get("age_feature", {}),
        "(default: first n valid rows in CSV order; use --stratified-kaggle-sample for legacy stratified draw)",
    )
    print("Validation split (hold-out from the n_train Kaggle rows only):", bundle.get("val_split"))
    print(
        "Training fold: student vs aggregated teacher vote (distillation target; expect ~100% for pate_aggregate, noise_scale=0):",
        bundle.get("train_accuracy_vs_teacher_aggregate"),
    )
    print(
        "Training fold: student vs true y (duplicate AQ-10 patterns with different labels cap this below 100%):",
        bundle.get("train_accuracy_vs_y"),
    )
    print("Validation: student vs true y (held-out stratified split):", bundle["val_accuracy"])
    print("Validation: student binary vs aggregated teacher vote:", bundle.get("val_accuracy_student_vs_teacher_agg"))
    print("Confusion matrix [tn fp; fn tp]:", bundle["val_confusion_matrix"])
    print("=== Stage 1 (privacy-preserving screening, validation split) ===")
    print("Accuracy / sensitivity / specificity:", bundle.get("val_screening_metrics"))
    print("Calibration error (ECE-style mean |bin| gap; nan if not computable):", bundle.get("val_calibration_error"))
    print(
        "Simulation PATE threshold (saved in bundle; max balanced accuracy on Kaggle val hold-out):",
        bundle.get("simulation_pate_threshold"),
        "| val balanced acc at that t:",
        bundle.get("val_balanced_accuracy_at_simulation_threshold"),
        "| val acc at that t:",
        bundle.get("val_accuracy_at_simulation_threshold"),
    )
    print("Saved bundle:", out.resolve())
    m = bundle.get("val_screening_metrics") or {}
    print("")
    print("=== Validation summary (student vs true y, held-out stratified split) ===")
    print("Accuracy:    %.6f" % float(m.get("accuracy", float("nan"))))
    print("Sensitivity: %.6f  (TPR; correctly identified ASD positives)" % float(m.get("sensitivity", float("nan"))))
    print("Specificity: %.6f  (TNR; correctly identified non-ASD negatives)" % float(m.get("specificity", float("nan"))))
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    _log.info("Starting simulation (patients=%s, ensemble_k=%s)", args.n, args.ensemble_k)
    bundle_pre = load_pate_bundle(Path(args.bundle))
    df, X, y = load_realdata_csv(Path(args.realdata), age_feature=bundle_pre.get("age_feature"))
    _log.info("Loaded realdata: %s rows", len(df))
    res = run_end_to_end_simulation(
        bundle_path=Path(args.bundle),
        bundle_preloaded=bundle_pre,
        df=df,
        X=X,
        y=y,
        medqa_jsonl=Path(args.medqa),
        api_key=args.api_key,
        model=args.model,
        n_patients=args.n,
        few_shot_n=args.few_shot,
        ensemble_k=args.ensemble_k,
        seed=args.seed,
        random_subset=args.random,
        dissent_escalation_threshold=args.escalation_threshold,
        parallel_workers=args.parallel_workers,
        pate_screen_threshold=args.pate_threshold,
        consensus_tie_break_conservative=(
            False if getattr(args, "consensus_tie_break_pate", False) else None
        ),
        pate_primary_consensus_mode=(
            False if getattr(args, "no_pate_primary_consensus", False) else None
        ),
    )
    _log.info("Simulation finished.")
    print("=== Simulation (PATE + MedQA few-shot + ensemble consensus) ===")
    print(
        "LLM parallelism: configured workers=%s effective=%s (stdlib ThreadPoolExecutor; no Ray)"
        % (res.get("llm_parallel_workers"), res.get("llm_parallel_effective")),
    )
    print("Patients evaluated:", res["n"])
    print(
        "PATE positive screen: p_risk >= %.3f (source=%s; config fallback=%s; override: --pate-threshold)"
        % (
            float(res.get("pate_screen_threshold", PATE_SCREEN_THRESHOLD)),
            res.get("pate_threshold_source", "?"),
            PATE_SCREEN_THRESHOLD,
        )
    )
    print(
        "PATE-primary consensus (final = PATE unless every LLM run agrees on the opposite):",
        res.get("consensus_pate_primary", CONSENSUS_PATE_PRIMARY),
        "(disable: --no-pate-primary-consensus)",
    )
    if not res.get("consensus_pate_primary"):
        print(
            "Consensus tie-break (k=2 split vote; used when PATE-primary is off):",
            "FALSE (conservative)" if res.get("consensus_tie_break_conservative") else "PATE boolean",
        )
    print(
        "Cases where consensus decision differs from PATE binary:",
        res.get("n_consensus_decisions_differing_from_pate"),
        "(when 0 and metrics match, LLMs agreed with PATE every time)",
    )
    print(
        "Dissent escalation (preliminary heuristic): threshold=%.0f%% — cases above this "
        "are flagged for clinician review; majority vote is still reported."
        % (100.0 * res["dissent_escalation_threshold"]),
    )
    print("Cases escalated for review:", res["n_escalated_for_review"], "/", res["n"])
    print("=== Stage 3 (end-to-end simulation; Stage 2-style metrics mixed in below) ===")
    print("Referral agreement (PATE vs consensus binary):", res.get("pate_vs_consensus_agreement_rate"), "kappa:", res.get("pate_vs_consensus_kappa"))
    print("Mean / std disagreement rate (ensemble stability proxy):", res.get("mean_disagreement_rate"), res.get("std_disagreement_rate"))
    print("Mean latency per case (s):", res.get("mean_latency_sec_per_case"), "total LLM wall time (s):", res.get("total_wall_time_sec"))
    print("PATE-only accuracy vs labels:", res["pate_accuracy"])
    print("End-to-end (consensus) accuracy:", res["end_to_end_accuracy"])
    print("PATE metrics:", res["pate_metrics"])
    print("End-to-end metrics:", res["e2e_metrics"])
    print("Per-row (truth / PATE / consensus ASD, disagreement_rate, escalate):", res["rows"])
    pe = res.get("pate_metrics") or {}
    e2 = res.get("e2e_metrics") or {}
    print("")
    print("=== Stage 3 summary (this run; n=%s patients) ===" % res.get("n", 0))
    print("PATE-only vs labels — Accuracy: %.6f  Sensitivity: %.6f  Specificity: %.6f" % (
        float(pe.get("accuracy", float("nan"))),
        float(pe.get("sensitivity", float("nan"))),
        float(pe.get("specificity", float("nan"))),
    ))
    print("End-to-end (consensus) vs labels — Accuracy: %.6f  Sensitivity: %.6f  Specificity: %.6f" % (
        float(e2.get("accuracy", float("nan"))),
        float(e2.get("sensitivity", float("nan"))),
        float(e2.get("specificity", float("nan"))),
    ))
    return 0


def cmd_run_all(args: argparse.Namespace) -> int:
    _log.info("Running full pipeline: train then simulate")
    train_ns = argparse.Namespace(
        kaggle=args.kaggle,
        n_train=args.n_train,
        noise_scale=args.noise_scale,
        teachers=args.teachers,
        test_size=args.test_size,
        seed=args.seed,
        output=args.output,
        student_target=args.student_target,
        stratified_kaggle_sample=args.stratified_kaggle_sample,
    )
    cmd_train(train_ns)
    sim_ns = argparse.Namespace(
        bundle=args.output,
        realdata=args.realdata,
        medqa=args.medqa,
        api_key=args.api_key,
        model=args.model,
        n=args.n,
        few_shot=args.few_shot,
        ensemble_k=args.ensemble_k,
        seed=args.seed,
        random=args.random,
        escalation_threshold=args.escalation_threshold,
        parallel_workers=args.parallel_workers,
        pate_threshold=getattr(args, "pate_threshold", None),
        consensus_tie_break_pate=getattr(args, "consensus_tie_break_pate", False),
        no_pate_primary_consensus=getattr(args, "no_pate_primary_consensus", False),
    )
    return cmd_simulate(sim_ns)


def _add_logging_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("-v", "--verbose", action="store_true", help="DEBUG logs (stderr)")
    ap.add_argument("-q", "--quiet", action="store_true", help="Only warnings and errors")
    ap.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Override log level (overrides -v/-q)",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="main",
        description="PATE-to-MedPrompt pipeline (see README.md).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    pt = sub.add_parser("train", help="Train PATE teachers+student on Kaggle CSV; save bundle.")
    pt.add_argument("--kaggle", type=str, default=str(KAGGLE_CSV), help="Path to kaggle.csv")
    pt.add_argument(
        "--n-train",
        type=int,
        default=N_PATE_TRAIN,
        help="Training rows: first n valid rows in file order (default %s)" % (N_PATE_TRAIN,),
    )
    pt.add_argument(
        "--stratified-kaggle-sample",
        action="store_true",
        help="Instead of the first n rows, draw a stratified random subset of n rows (legacy; uses --seed).",
    )
    pt.add_argument("--noise-scale", type=float, default=0.0, help="Noise on aggregated teacher vote sum")
    pt.add_argument("--teachers", type=int, default=N_TEACHERS)
    pt.add_argument(
        "--test-size",
        type=float,
        default=PATE_TEST_SIZE,
        help=f"Fraction of the n_train rows held out for validation (default {PATE_TEST_SIZE})",
    )
    pt.add_argument("--seed", type=int, default=RANDOM_STATE)
    pt.add_argument("--output", type=str, default=str(PATE_BUNDLE_PATH), help="Output joblib path")
    pt.add_argument(
        "--student-target",
        choices=["ground_truth", "pate_aggregate"],
        default=STUDENT_TARGET,
        help="ground_truth: supervised student on true labels (default; matches screening vs ASD_traits). "
        "pate_aggregate: distill noisy teacher vote (stricter PATE; val vs y can be lower).",
    )
    _add_logging_args(pt)

    ps = sub.add_parser("simulate", help="Run MedPrompt consensus on n realdata patients (needs OPENAI_API_KEY).")
    ps.add_argument("--bundle", type=str, default=str(PATE_BUNDLE_PATH))
    ps.add_argument("--realdata", type=str, default=str(REALDATA_CSV))
    ps.add_argument(
        "--medqa",
        type=str,
        default=str(MEDQA_US_TRAIN_JSONL),
        help="US 4_options phrases_no_exclude_train.jsonl",
    )
    ps.add_argument("--api-key", type=str, default=None, help="OpenAI API key (else OPENAI_API_KEY)")
    ps.add_argument("--model", type=str, default=None, help="Chat model (else OPENAI_MODEL or gpt-4o-mini)")
    ps.add_argument("-n", "--n-patients", type=int, default=10, dest="n")
    ps.add_argument("--few-shot", type=int, default=5)
    ps.add_argument(
        "--ensemble-k",
        type=int,
        default=ENSEMBLE_K,
        help=f"MedPrompt shuffles per patient (default {ENSEMBLE_K})",
    )
    ps.add_argument("--seed", type=int, default=RANDOM_STATE)
    ps.add_argument("--random", action="store_true", help="Random n patients instead of first n")
    ps.add_argument(
        "--escalation-threshold",
        type=float,
        default=ESCALATION_DISSENT_THRESHOLD,
        metavar="F",
        help=(
            "Escalate for clinician review if dissent rate exceeds F (default %.2f = 30%%). "
            "Prototype heuristic only."
            % (ESCALATION_DISSENT_THRESHOLD,)
        ),
    )
    ps.add_argument(
        "--parallel-workers",
        type=int,
        default=LLM_PARALLEL_WORKERS,
        metavar="W",
        help=(
            "Max concurrent OpenAI calls per patient (default %s). 0 or 1 = sequential. "
            "Uses ThreadPoolExecutor, not Ray."
            % (LLM_PARALLEL_WORKERS,)
        ),
    )
    ps.add_argument(
        "--pate-threshold",
        type=float,
        default=None,
        metavar="P",
        help=(
            "PATE binary screen: positive if p_risk >= P (default %.2f; lower improves sensitivity, higher specificity)."
            % (PATE_SCREEN_THRESHOLD,)
        ),
    )
    ps.add_argument(
        "--consensus-tie-break-pate",
        action="store_true",
        help="On ensemble tie (e.g. 1 TRUE / 1 FALSE), use PATE boolean instead of conservative FALSE.",
    )
    ps.add_argument(
        "--no-pate-primary-consensus",
        action="store_true",
        help="Use plain LLM majority/tie-break instead of PATE-first (default: PATE wins unless all runs disagree).",
    )
    _add_logging_args(ps)

    pr = sub.add_parser("run", help="train then simulate (same flags as both).")
    pr.add_argument("--kaggle", type=str, default=str(KAGGLE_CSV))
    pr.add_argument("--n-train", type=int, default=N_PATE_TRAIN)
    pr.add_argument(
        "--stratified-kaggle-sample",
        action="store_true",
        help="Stratified random Kaggle subset instead of first n rows (see train).",
    )
    pr.add_argument("--noise-scale", type=float, default=0.0)
    pr.add_argument("--teachers", type=int, default=N_TEACHERS)
    pr.add_argument("--test-size", type=float, default=PATE_TEST_SIZE)
    pr.add_argument(
        "--student-target",
        choices=["ground_truth", "pate_aggregate"],
        default=STUDENT_TARGET,
    )
    pr.add_argument("--seed", type=int, default=RANDOM_STATE)
    pr.add_argument("--output", type=str, default=str(PATE_BUNDLE_PATH))
    pr.add_argument("--realdata", type=str, default=str(REALDATA_CSV))
    pr.add_argument("--medqa", type=str, default=str(MEDQA_US_TRAIN_JSONL))
    pr.add_argument("--api-key", type=str, default=None)
    pr.add_argument("--model", type=str, default=None)
    pr.add_argument("-n", "--n-patients", type=int, default=10, dest="n")
    pr.add_argument("--few-shot", type=int, default=5)
    pr.add_argument("--ensemble-k", type=int, default=ENSEMBLE_K)
    pr.add_argument("--random", action="store_true")
    pr.add_argument(
        "--escalation-threshold",
        type=float,
        default=ESCALATION_DISSENT_THRESHOLD,
        metavar="F",
    )
    pr.add_argument("--parallel-workers", type=int, default=LLM_PARALLEL_WORKERS, metavar="W")
    pr.add_argument(
        "--pate-threshold",
        type=float,
        default=None,
        metavar="P",
        help="See simulate (default %.2f)." % (PATE_SCREEN_THRESHOLD,),
    )
    pr.add_argument(
        "--consensus-tie-break-pate",
        action="store_true",
        help="See simulate.",
    )
    pr.add_argument(
        "--no-pate-primary-consensus",
        action="store_true",
        help="See simulate.",
    )
    _add_logging_args(pr)

    return p


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv
    parser = build_parser()
    args = parser.parse_args(argv[1:])

    setup_logging(
        verbose=getattr(args, "verbose", False),
        quiet=getattr(args, "quiet", False),
        log_level=getattr(args, "log_level", None),
    )
    _log.debug("Command: %s", args.command)

    if args.command == "train":
        return cmd_train(args)
    if args.command == "simulate":
        return cmd_simulate(args)
    if args.command == "run":
        return cmd_run_all(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
