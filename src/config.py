"""Application settings, canonical paths, and the immutable reference clock.

Architectural invariant #1 (Zero Hallucinated Clocks): every time-based
business calculation in ParcelPilot Orbit -- SLA breach, lateness, order age,
credit eligibility windows -- resolves its "now" from
:func:`reference_now`, which returns the snapshot timestamp declared in the
workbook's README sheet. ``datetime.now()`` must never appear in business logic.
"""

from __future__ import annotations

import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.getenv("PARCELPILOT_DATA_DIR") or PROJECT_ROOT / "data")
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

DUCKDB_PATH = PROCESSED_DIR / "parcelpilot.duckdb"
CHROMA_DIR = PROCESSED_DIR / "chroma"

CHROMA_COLLECTION = "parcelpilot_kb"

# Table used to persist the snapshot clock alongside the ingested data, so the
# reference time travels with the database rather than being re-derived ad hoc.
SNAPSHOT_META_TABLE = "_meta_snapshot"

# --------------------------------------------------------------------------
# Reference clock
# --------------------------------------------------------------------------

# Used only when the workbook is absent or its README carries no parseable
# timestamp. Kept explicit so a silently-wrong clock is impossible to miss.
FALLBACK_SNAPSHOT = datetime(2026, 8, 20, 0, 0, 0)


def find_workbook(raw_dir: Path = RAW_DIR) -> Optional[Path]:
    """Locate the assessment workbook in the raw data directory."""
    if not raw_dir.exists():
        return None
    preferred = raw_dir / "ParcelPilot_Assessment_Data.xlsx"
    if preferred.exists():
        return preferred
    candidates = sorted(p for p in raw_dir.glob("*.xlsx") if not p.name.startswith("~$"))
    return candidates[0] if candidates else None


@lru_cache(maxsize=1)
def reference_now() -> datetime:
    """Return the immutable snapshot clock for all time-based business logic.

    Resolution order:
      1. ``PARCELPILOT_SNAPSHOT_OVERRIDE`` env var (ISO-8601) -- test hook.
      2. The snapshot persisted into DuckDB at ingestion time.
      3. A live parse of the workbook README sheet.
      4. :data:`FALLBACK_SNAPSHOT`.
    """
    override = os.getenv("PARCELPILOT_SNAPSHOT_OVERRIDE")
    if override:
        return datetime.fromisoformat(override)

    persisted = _read_persisted_snapshot()
    if persisted is not None:
        return persisted

    workbook = find_workbook()
    if workbook is not None:
        # Imported lazily: config must stay importable before ingestion deps exist.
        from src.ingestion.excel_loader import parse_snapshot_reference_time

        return parse_snapshot_reference_time(workbook)

    return FALLBACK_SNAPSHOT


def _read_persisted_snapshot() -> Optional[datetime]:
    """Read the snapshot timestamp stored in DuckDB, if ingestion has run."""
    if not DUCKDB_PATH.exists():
        return None
    try:
        import duckdb

        con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
        try:
            tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
            if SNAPSHOT_META_TABLE not in tables:
                return None
            row = con.execute(
                f'SELECT snapshot_at FROM "{SNAPSHOT_META_TABLE}" LIMIT 1'
            ).fetchone()
        finally:
            con.close()
    except Exception:
        # A locked or half-written database must not break clock resolution;
        # the caller falls through to parsing the workbook directly.
        return None

    if not row or row[0] is None:
        return None
    value = row[0]
    return value if isinstance(value, datetime) else datetime.fromisoformat(str(value))


def reset_clock_cache() -> None:
    """Clear the memoised snapshot. Call after re-running ingestion."""
    reference_now.cache_clear()


# --------------------------------------------------------------------------
# Phase 1 aliases
# --------------------------------------------------------------------------
# The Phase 1 specification refers to these names. They are aliases, not new
# behaviour, so there remains exactly one clock implementation and one raw-data
# path in the system.

DATA_RAW_DIR = RAW_DIR
DATA_PROCESSED_DIR = PROCESSED_DIR


def get_reference_now() -> datetime:
    """Alias for :func:`reference_now` (Phase 1 naming)."""
    return reference_now()
