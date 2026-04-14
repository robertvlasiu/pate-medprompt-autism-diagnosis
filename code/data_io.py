"""Load Kaggle AQ-10 (default: first N rows) and realdata (21 patients); normalize labels."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import RANDOM_STATE

# Kaggle column for A10
A10_COL = "A10_Autism_Spectrum_Quotient"
AGE_ALIASES = ("Age_Years", "age", "Age", "AGE")


def _standardize_aq10_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename A10_* -> A10; ensure A1..A10 exist."""
    out = df.copy()
    if A10_COL in out.columns and "A10" not in out.columns:
        out = out.rename(columns={A10_COL: "A10"})
    cols = [f"A{i}" for i in range(1, 11)]
    for c in cols:
        if c not in out.columns:
            raise ValueError(f"Missing column {c}")
    return out


def kaggle_y_to_binary(s: str) -> int:
    v = str(s).strip().lower()
    if v in ("yes", "y", "1", "true"):
        return 1
    if v in ("no", "n", "0", "false"):
        return 0
    raise ValueError(f"Unknown ASD_traits label: {s!r}")


def _find_age_column(df: pd.DataFrame) -> Optional[str]:
    for a in AGE_ALIASES:
        if a in df.columns:
            return a
    return None


def _age_feature_meta_unused() -> Dict[str, Any]:
    return {"used": False}


def _normalize_age_values(
    ages: np.ndarray,
) -> Tuple[np.ndarray, float, float, float]:
    """Z-score ages; returns (normalized, mean, std, median)."""
    ages = np.asarray(ages, dtype=np.float64).ravel()
    med = float(np.nanmedian(ages))
    ages = np.where(np.isfinite(ages), ages, med)
    am = float(np.mean(ages))
    astd = float(np.std(ages))
    if astd < 1e-6:
        astd = 1.0
    z = (ages - am) / astd
    return z.astype(np.float64), am, astd, med


def realdata_y_to_binary(s: str) -> int:
    """Yes/Da -> ASD (1); No/Nu -> non-ASD (0)."""
    v = str(s).strip().lower()
    if v in ("yes", "da"):
        return 1
    if v in ("no", "nu"):
        return 0
    raise ValueError(f"Unknown realdata ASD_traits: {s!r}")


def load_kaggle_csv(
    path,
    n_train: int = 900,
    seed: int = RANDOM_STATE,
    *,
    stratified_sample: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Load ``n_train`` Kaggle rows for PATE training after filtering to valid Yes/No labels
    and complete A1..A10.

    **Default** (``stratified_sample=False``): take the **first** ``n_train`` rows in **CSV file order**
    (not a random subsample).

    **Legacy** (``stratified_sample=True``): draw a **stratified random** subset of ``n_train`` rows
    (reproducible via ``seed``).

    If ``Age_Years`` (or ``age`` / ``Age``) is present, it is appended as an 11th **z-scored** feature
    (computed on the training slice). Returns ``(df_train, X, y, meta)``; ``meta["age_feature"]`` is
    stored in the PATE bundle for realdata alignment.
    """
    df = pd.read_csv(path)
    df = _standardize_aq10_columns(df)
    if "ASD_traits" not in df.columns:
        raise ValueError("Expected ASD_traits (Yes/No) in Kaggle CSV.")
    df = df.dropna(subset=["ASD_traits"])
    df = df[df["ASD_traits"].astype(str).str.strip().isin(["Yes", "No"])]
    df["y"] = df["ASD_traits"].map(lambda x: kaggle_y_to_binary(str(x)))
    feat = [f"A{i}" for i in range(1, 11)]
    df = df.dropna(subset=feat)
    df = df.reset_index(drop=True)
    if len(df) < n_train:
        raise ValueError(f"Need at least {n_train} valid rows; got {len(df)}")
    if stratified_sample:
        df_train, _ = train_test_split(
            df,
            train_size=n_train,
            stratify=df["y"],
            random_state=seed,
        )
    else:
        df_train = df.iloc[:n_train].copy()

    age_col = _find_age_column(df_train)
    meta: Dict[str, Any] = {"age_feature": _age_feature_meta_unused()}
    X_bin = df_train[feat].astype(np.float32).values
    y = df_train["y"].astype(np.int64).values

    if age_col is not None:
        raw = pd.to_numeric(df_train[age_col], errors="coerce")
        med = float(np.nanmedian(raw))
        raw = raw.fillna(med)
        z_age, am, astd, med = _normalize_age_values(raw.values)
        X = np.hstack([X_bin, z_age.reshape(-1, 1).astype(np.float32)])
        meta["age_feature"] = {
            "used": True,
            "mean": am,
            "std": astd,
            "median": med,
            "column_name": age_col,
        }
    else:
        X = X_bin

    return df_train.reset_index(drop=True), X, y, meta


def load_realdata_csv(
    path,
    age_feature: Optional[Dict[str, Any]] = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Local patient file: ASD_traits Yes/No/Da/Nu. Optional age column aligned with Kaggle training."""
    df = pd.read_csv(path)
    df = _standardize_aq10_columns(df)
    if "ASD_traits" not in df.columns:
        raise ValueError("Expected ASD_traits in realdata CSV.")
    df["y"] = df["ASD_traits"].map(realdata_y_to_binary)
    feat = [f"A{i}" for i in range(1, 11)]
    X_bin = df[feat].astype(np.float32).values

    af = age_feature or {}
    if af.get("used"):
        am = float(af["mean"])
        astd = float(af["std"])
        if astd < 1e-8:
            astd = 1.0
        med = float(af["median"])
        age_col = _find_age_column(df)
        if age_col is not None:
            raw = pd.to_numeric(df[age_col], errors="coerce").fillna(med)
        else:
            raw = pd.Series(med, index=df.index, dtype=np.float64)
        z_age = (raw.values.astype(np.float64) - am) / astd
        X = np.hstack([X_bin, z_age.reshape(-1, 1).astype(np.float32)])
    else:
        X = X_bin

    y = df["y"].astype(np.int64).values
    return df.reset_index(drop=True), X, y


def endorsed_indices_from_row(row: pd.Series) -> list[int]:
    """Items where AQ-10 feature is 1 (encoded trait present)."""
    idx = []
    for i in range(1, 11):
        c = f"A{i}"
        if int(row[c]) == 1:
            idx.append(i)
    return idx


def aq10_score_summary(row: pd.Series) -> str:
    n = sum(int(row[f"A{i}"]) for i in range(1, 11))
    return f"{n}/10 AQ-10 items scored as endorsed in the screening key."


def format_age_for_prompt(row: pd.Series, age_feature: Optional[Dict[str, Any]] = None) -> str:
    """Human-readable age line for MedPrompt when the PATE bundle includes age normalization."""
    if not age_feature or not age_feature.get("used"):
        return "Age: not included in the PATE risk model (AQ-10 items only)."
    col = age_feature.get("column_name")
    for name in (col, *AGE_ALIASES):
        if not name or name not in row.index:
            continue
        v = row[name]
        if pd.isna(v):
            continue
        try:
            return f"Age: {float(v):.1f} years."
        except (TypeError, ValueError):
            continue
    med = float(age_feature.get("median", 0.0))
    return f"Age: not in file; PATE input uses imputed value from training median ({med:.1f} years)."


def add_aq10_narrative_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Append ``narrative_text`` (full item-by-item AQ-10 prose) for each row. Requires A1..A10.
    """
    from prompts import aq10_row_to_full_narrative

    out = df.copy()
    out["narrative_text"] = out.apply(aq10_row_to_full_narrative, axis=1)
    return out
