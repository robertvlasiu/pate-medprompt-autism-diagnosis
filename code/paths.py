"""Repository-relative paths for datasets and saved models."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASETS = ROOT / "datasets"
KAGGLE_CSV = DATASETS / "kaggle.csv"
REALDATA_CSV = DATASETS / "realdata.csv"
# MedQA-style few-shot (data_clean from Google Drive; gitignored)
MEDQA_US_TRAIN_JSONL = (
    DATASETS / "data_clean" / "questions" / "US" / "4_options" / "phrases_no_exclude_train.jsonl"
)
ARTIFACTS_DIR = ROOT / "artifacts"
PATE_BUNDLE_PATH = ARTIFACTS_DIR / "pate_bundle.joblib"
