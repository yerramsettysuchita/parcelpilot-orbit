"""Workbook ingestion: extracts the reference clock and lands sheets in DuckDB."""

from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path
from typing import List

import duckdb
import openpyxl
import pandas as pd

from src.config import SNAPSHOT_META_TABLE

# Matches '2026-08-20 09:00:00', '2026-08-20T09:00', or a bare '2026-08-20'.
DATE_PATTERN = r"(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?|\d{4}-\d{2}-\d{2})"

FALLBACK_SNAPSHOT = datetime(2026, 8, 20, 0, 0, 0)


def parse_snapshot_reference_time(excel_path: Path) -> datetime:
    """Parse the exact snapshot timestamp from the workbook README sheet.

    Cells are inspected in sheet order; a genuine ``datetime`` cell wins
    outright, otherwise the first ISO-8601-shaped string is used.
    """
    wb = openpyxl.load_workbook(excel_path, data_only=True)
    readme_sheet = wb["README"] if "README" in wb.sheetnames else wb.active

    for row in readme_sheet.iter_rows(values_only=True):
        for cell in row:
            if isinstance(cell, datetime):
                return cell
            if isinstance(cell, date):
                return datetime(cell.year, cell.month, cell.day)
            if cell and isinstance(cell, str):
                match = re.search(DATE_PATTERN, cell)
                if match:
                    try:
                        return datetime.fromisoformat(match.group(0).replace(" ", "T"))
                    except ValueError:
                        continue

    # Fallback keeps the pipeline deterministic if the README is unparseable.
    return FALLBACK_SNAPSHOT


def sanitise_table_name(sheet_name: str) -> str:
    """Convert a sheet name into a safe, stable DuckDB identifier."""
    clean = sheet_name.lower().strip()
    clean = re.sub(r"[^0-9a-z]+", "_", clean).strip("_")
    if not clean:
        clean = "sheet"
    if clean[0].isdigit():
        clean = f"t_{clean}"
    return clean


def ingest_excel_to_duckdb(excel_path: Path, db_path: Path) -> List[str]:
    """Load every workbook sheet into persistent DuckDB tables.

    The README sheet is not loaded as data; its snapshot timestamp is persisted
    into :data:`SNAPSHOT_META_TABLE` so the reference clock ships with the
    database. Returns the list of created table names.
    """
    excel_path = Path(excel_path)
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    snapshot_at = parse_snapshot_reference_time(excel_path)

    wb = openpyxl.load_workbook(excel_path, data_only=True)
    sheet_names = list(wb.sheetnames)
    wb.close()

    con = duckdb.connect(str(db_path))
    created: List[str] = []
    try:
        for sheet_name in sheet_names:
            if sheet_name.strip().upper() == "README":
                continue

            table_name = sanitise_table_name(sheet_name)
            df = pd.read_excel(excel_path, sheet_name=sheet_name)
            if df.empty and len(df.columns) == 0:
                continue

            # Normalise column names so downstream tenant scoping can rely on
            # a predictable 'account_id' spelling.
            df.columns = [sanitise_table_name(str(c)) for c in df.columns]

            con.register("temp_df", df)
            con.execute(
                f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM temp_df'
            )
            con.unregister("temp_df")
            created.append(table_name)

        con.execute(
            f'CREATE OR REPLACE TABLE "{SNAPSHOT_META_TABLE}" '
            "(snapshot_at TIMESTAMP, source_file VARCHAR)"
        )
        con.execute(
            f'INSERT INTO "{SNAPSHOT_META_TABLE}" VALUES (?, ?)',
            [snapshot_at, excel_path.name],
        )
    finally:
        con.close()

    return created
