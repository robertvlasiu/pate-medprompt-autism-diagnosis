"""
Synthetic AQ-10-like stress test (Sec. ceiling effect, template.tex).

Probabilistically perturbs item-level patterns observed in real data, preserves
approximate marginal item frequencies and class balance, and introduces rare
combinations of endorsements not seen (or underrepresented) in the base split.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from config import RANDOM_STATE, SYNTHETIC_N, SYNTHETIC_PERTURB

from data_io import add_aq10_narrative_column, _standardize_aq10_columns


def _estimate_marginals(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-class item means P(Aj=1|y=c), shape (2, 10)."""
    out = np.zeros((2, X.shape[1]), dtype=np.float64)
    for c in (0, 1):
        mask = y == c
        if mask.sum() == 0:
            continue
        out[c] = X[mask].mean(axis=0)
    return out


def generate_synthetic_aq10(
    X: np.ndarray,
    y: np.ndarray,
    n_new: int = SYNTHETIC_N,
    perturb: float = SYNTHETIC_PERTURB,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample synthetic rows by mixing class-conditional Bernoulli rates with
    Dirichlet-style noise on item probabilities, then threshold at 0.5.

    `perturb` controls how far synthetic draws deviate from empirical marginals
    (higher -> more rare endorsement combinations).
    """
    rng = rng or np.random.default_rng(RANDOM_STATE)
    n_feat = X.shape[1]
    mu = _estimate_marginals(X, y)
    # target class proportions match empirical
    p_class = np.array([(y == 0).mean(), (y == 1).mean()], dtype=np.float64)
    X_new = np.zeros((n_new, n_feat), dtype=np.int64)
    y_new = np.zeros(n_new, dtype=np.int64)
    for i in range(n_new):
        c = int(rng.choice([0, 1], p=p_class / p_class.sum()))
        y_new[i] = c
        base = mu[c]
        # random walk around empirical item probabilities
        noise = rng.normal(0.0, perturb, size=n_feat)
        p_item = np.clip(base + noise, 0.02, 0.98)
        X_new[i] = (rng.uniform(size=n_feat) < p_item).astype(np.int64)
    return X_new, y_new


def augment_dataset(
    X: np.ndarray,
    y: np.ndarray,
    n_new: int = SYNTHETIC_N,
    perturb: float = SYNTHETIC_PERTURB,
    seed: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Concatenate original + synthetic."""
    rng = np.random.default_rng(seed)
    Xs, ys = generate_synthetic_aq10(X, y, n_new=n_new, perturb=perturb, rng=rng)
    return np.vstack([X, Xs]), np.concatenate([y, ys])


def load_and_augment_csv(
    path: str | Path,
    out_path: Optional[str | Path] = None,
    n_new: int = SYNTHETIC_N,
    perturb: float = SYNTHETIC_PERTURB,
    seed: int = RANDOM_STATE,
    *,
    narrative_column: bool = False,
) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = _standardize_aq10_columns(df)
    feature_cols = [f"A{i}" for i in range(1, 11)]
    for c in feature_cols:
        if c not in df.columns:
            raise ValueError(f"Expected column {c} after standardizing AQ-10 names.")
    X = df[feature_cols].values
    if "y" not in df.columns:
        raise ValueError("Expected column y in input CSV.")
    y = df["y"].values
    X2, y2 = augment_dataset(X, y, n_new=n_new, perturb=perturb, seed=seed)
    out = pd.DataFrame(X2, columns=feature_cols)
    out["y"] = y2
    out["synthetic"] = [0] * len(df) + [1] * n_new
    if narrative_column:
        out = add_aq10_narrative_column(out)
    if out_path:
        out.to_csv(out_path, index=False)
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("input_csv")
    ap.add_argument("output_csv")
    ap.add_argument("--n-new", type=int, default=SYNTHETIC_N)
    ap.add_argument("--perturb", type=float, default=SYNTHETIC_PERTURB)
    ap.add_argument("--seed", type=int, default=RANDOM_STATE)
    ap.add_argument(
        "--narrative-column",
        action="store_true",
        help="Append narrative_text (full AQ-10 item prose per row) for LLM prompts.",
    )
    args = ap.parse_args()
    load_and_augment_csv(
        args.input_csv,
        args.output_csv,
        n_new=args.n_new,
        perturb=args.perturb,
        seed=args.seed,
        narrative_column=args.narrative_column,
    )
    print("Wrote", args.output_csv)
