"""Convenience entry point for the ingestion pipeline.

Delegates to :mod:`src.ingestion.run_ingestion` so there is exactly one
implementation. Both of these work:

    python scripts/run_ingestion.py
    python -m src.ingestion.run_ingestion
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.run_ingestion import run  # noqa: E402

if __name__ == "__main__":
    sys.exit(run())
