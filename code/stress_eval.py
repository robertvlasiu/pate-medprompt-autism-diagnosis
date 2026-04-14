"""
Compare screening accuracy before/after synthetic augmentation (Sec. ceiling effect).
Requires a trained student head or re-trains quickly on the same CSV for a simple baseline.
"""

from __future__ import annotations

import argparse

from pate_training import load_aq10_csv, run_pate_pipeline
from synthetic_aq10 import augment_dataset
from config import RANDOM_STATE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="AQ-10 CSV with A1..A10 and y")
    ap.add_argument("--noise-scale", type=float, default=0.0)
    ap.add_argument("--n-new", type=int, default=500)
    ap.add_argument("--perturb", type=float, default=0.15)
    seed = RANDOM_STATE
    args = ap.parse_args()

    X, y, _ = load_aq10_csv(args.csv)
    r_before = run_pate_pipeline(args.csv, noise_scale=args.noise_scale, seed=seed)
    # Re-run pipeline on augmented data by writing temp logic: student predictions on augmented X need full retrain
    X2, y2 = augment_dataset(X, y, n_new=args.n_new, perturb=args.perturb, seed=seed)
    import pandas as pd
    import tempfile
    from pathlib import Path

    cols = [f"A{i}" for i in range(1, 11)]
    tmp = Path(tempfile.mkdtemp()) / "aug.csv"
    df = pd.DataFrame(X2, columns=cols)
    df["y"] = y2
    df.to_csv(tmp, index=False)
    r_after = run_pate_pipeline(tmp, noise_scale=args.noise_scale, seed=seed + 1)
    print("val_accuracy_before", r_before["val_accuracy"])
    print("val_accuracy_after", r_after["val_accuracy"])
    print("note: compare on same random split semantics; use held-out labels only for reporting.")


if __name__ == "__main__":
    main()
