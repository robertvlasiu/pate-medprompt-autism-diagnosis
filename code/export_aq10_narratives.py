#!/usr/bin/env python3
"""
Read a CSV with AQ-10 columns A1..A10 (0/1), write the same rows plus narrative_text
(full item-by-item prose for LLM prompts). Renames A10_Autism_Spectrum_Quotient -> A10 when needed.

Example:
  python export_aq10_narratives.py datasets/kaggle.csv datasets/kaggle_with_narratives.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from data_io import add_aq10_narrative_column, _standardize_aq10_columns


def main() -> int:
    ap = argparse.ArgumentParser(description="Append narrative_text from AQ-10 item responses.")
    ap.add_argument("input_csv", type=Path)
    ap.add_argument("output_csv", type=Path)
    args = ap.parse_args()
    df = pd.read_csv(args.input_csv)
    df = _standardize_aq10_columns(df)
    df = add_aq10_narrative_column(df)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    print("Wrote", args.output_csv.resolve(), "rows=", len(df))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
