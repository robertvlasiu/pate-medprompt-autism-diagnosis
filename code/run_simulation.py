#!/usr/bin/env python3
"""Run MedPrompt simulation on n patients; wrapper around `main.py simulate`."""

import sys

from main import main

if __name__ == "__main__":
    raise SystemExit(main([sys.argv[0], "simulate", *sys.argv[1:]]))
