"""End-to-end ingestion pipeline with schema introspection.

Run with::

    python -m src.ingestion.run_ingestion

Performs three passes and reports what it found at each step:

1. Parses and locks the snapshot reference clock from the workbook README.
2. Loads every workbook sheet into DuckDB, then introspects and prints the
   discovered table schemas -- this is what the agent binds its SQL to, so it is
   printed rather than assumed.
3. Indexes the candidate pack PDFs into ChromaDB with authority metadata, using
   an explicitly-chosen embedding provider.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import duckdb

from src.config import (
    CHROMA_DIR,
    DATA_RAW_DIR,
    DUCKDB_PATH,
    PROCESSED_DIR,
    SNAPSHOT_META_TABLE,
    reset_clock_cache,
)
from src.ingestion.embeddings import active_provider_name
from src.ingestion.excel_loader import (
    ingest_excel_to_duckdb,
    parse_snapshot_reference_time,
)
from src.ingestion.pdf_indexer import DOC_METADATA_REGISTRY, index_pdf_documents

WORKBOOK_NAME = "ParcelPilot_Assessment_Data.xlsx"


def _print_schema(db_path: Path) -> None:
    """Introspect and print every table the agent will be able to query."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
        print("[SCHEMA] Discovered database tables:")
        for table in tables:
            cols = con.execute(f'PRAGMA table_info("{table}")').fetchall()
            rows = con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            marker = "  (metadata)" if table.startswith("_meta") else ""
            print(f"  - {table} [{rows} rows]{marker}")
            for col in cols:
                print(f"      {col[1]:<28} {col[2]}")
    finally:
        con.close()


def _verify_vector_store() -> None:
    """Confirm the deprecation contract holds in the built index."""
    from src.db.vectorstore import get_kb_collection

    collection = get_kb_collection()
    total = collection.count()
    print(f"[CHROMA] Collection size: {total} chunks")

    deprecated = collection.get(where={"is_deprecated": True}, include=["metadatas"])
    dep_ids = deprecated.get("ids", [])
    dep_sources = sorted({m["source_file"] for m in deprecated.get("metadatas", [])})
    print(
        f"[CHROMA] Deprecated chunks indexed and flagged: {len(dep_ids)} "
        f"from {dep_sources or 'none'}"
    )

    by_tier: dict = {}
    everything = collection.get(include=["metadatas"])
    for meta in everything.get("metadatas", []):
        key = (meta.get("tier"), meta.get("source_file"))
        by_tier[key] = by_tier.get(key, 0) + 1

    print("[CHROMA] Chunks by tier:")
    for (tier, source), count in sorted(by_tier.items(), key=lambda x: (x[0][0], x[0][1])):
        registry = DOC_METADATA_REGISTRY.get(source, {})
        flag = " EXCLUDED-FROM-SEARCH" if registry.get("is_deprecated") else ""
        print(f"  - tier {tier}: {source} ({count} chunks){flag}")


def run() -> int:
    print("--- Starting CalQuity Ingestion Pipeline ---")

    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    excel_path = DATA_RAW_DIR / WORKBOOK_NAME
    if not excel_path.exists():
        # Tolerate a differently-named workbook rather than failing outright.
        candidates = [
            p for p in DATA_RAW_DIR.glob("*.xlsx") if not p.name.startswith("~$")
        ]
        if not candidates:
            raise FileNotFoundError(
                f"Missing candidate data workbook at {excel_path}. "
                f"Download the candidate data pack into {DATA_RAW_DIR}."
            )
        excel_path = candidates[0]
        print(f"[WARN] {WORKBOOK_NAME} not found; using {excel_path.name}")

    # 1. Reference clock
    ref_time = parse_snapshot_reference_time(excel_path)
    print(f"[CLOCK] Snapshot reference clock locked: {ref_time.isoformat()}")

    # 2. DuckDB
    tables = ingest_excel_to_duckdb(excel_path, DUCKDB_PATH)
    reset_clock_cache()
    print(f"[DUCKDB] Loaded {len(tables)} table(s) into {DUCKDB_PATH}")
    print(f"[DUCKDB] Clock persisted to '{SNAPSHOT_META_TABLE}'")
    _print_schema(DUCKDB_PATH)

    # 3. Vector store
    pdfs: List[Path] = sorted(DATA_RAW_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"[CHROMA] SKIPPED - no PDFs found in {DATA_RAW_DIR}")
        print("--- Ingestion incomplete: knowledge base not built ---")
        return 1

    print(f"[CHROMA] Embedding provider: {active_provider_name()}")
    chunks = index_pdf_documents(DATA_RAW_DIR, CHROMA_DIR)
    print(f"[CHROMA] Indexed {chunks} chunks from {len(pdfs)} PDF(s) at {CHROMA_DIR}")
    _verify_vector_store()

    print("--- Ingestion Complete & Verified ---")
    return 0


if __name__ == "__main__":
    sys.exit(run())
