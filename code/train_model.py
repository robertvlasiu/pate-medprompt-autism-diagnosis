#!/usr/bin/env python3
"""Train PATE teachers + student; wrapper around `main.py train`."""

import sys

from main import main

if __name__ == "__main__":
    raise SystemExit(main([sys.argv[0], "train", *sys.argv[1:]]))
