#!/usr/bin/env python3
"""Wrapper so `python scripts/ingest.py <folder>` works like `python -m app.ingest`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.ingest import main

if __name__ == "__main__":
    raise SystemExit(main())
