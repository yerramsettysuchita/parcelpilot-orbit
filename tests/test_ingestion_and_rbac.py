"""Phase 0 unit tests: reference clock, tenant isolation, and doc hierarchy.

The tests that assert the *invariants* (clock parsing, row-level scoping,
deprecation filtering) run against synthetic fixtures and therefore pass before
the candidate data pack is downloaded. The tests that assert the *ingested
corpus* skip cleanly until ``data/raw/`` is populated and
``scripts/run_ingestion.py`` has been run.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import duckdb
import openpyxl
import pytest

from src.config import CHROMA_DIR, DUCKDB_PATH, RAW_DIR, find_workbook
from src.db import session as db_session
from src.db.session import (
    SchemaError,
    TenantIsolationError,
    build_scoped_sql,
    run_internal_analytics_sql,
    scoped_query,
)
from src.ingestion.excel_loader import (
    parse_snapshot_reference_time,
    sanitise_table_name,
)
from src.models.schemas import UserContext, UserRole
from src.tools.doc_search import build_authority_filter

NORTHSTAR = UserContext(
    user_id="u-northstar-1",
    role=UserRole.CUSTOMER,
    account_id="ACCT-001",
    account_name="Northstar Logistics",
)
LUMENWORKS = UserContext(
    user_id="u-lumen-1",
    role=UserRole.CUSTOMER,
    account_id="ACCT-002",
    account_name="LumenWorks",
)
OPS = UserContext(user_id="u-ops-1", role=UserRole.INTERNAL_OPS)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def synthetic_db(tmp_path: Path, monkeypatch) -> Path:
    """A miniature operational database with a tenant key column."""
    db_path = tmp_path / "test.duckdb"
    con = duckdb.connect(str(db_path))
    con.execute(
        "CREATE TABLE orders ("
        "  order_id VARCHAR, account_id VARCHAR, status VARCHAR, amount DOUBLE"
        ")"
    )
    con.executemany(
        "INSERT INTO orders VALUES (?, ?, ?, ?)",
        [
            ("ORD-1001", "ACCT-001", "IN_TRANSIT", 250.0),
            ("ORD-1002", "ACCT-001", "DELIVERED", 410.0),
            ("ORD-2001", "ACCT-002", "IN_TRANSIT", 120.0),
            ("ORD-2002", "ACCT-002", "CANCELLED", 80.0),
        ],
    )
    # A table with no tenant key: must be unreachable from a customer session.
    con.execute("CREATE TABLE carrier_rates (carrier VARCHAR, base_rate DOUBLE)")
    con.execute("INSERT INTO carrier_rates VALUES ('SwiftFreight', 12.5)")
    con.close()

    # session.py binds DUCKDB_PATH at import; patch the bound name.
    monkeypatch.setattr(db_session, "DUCKDB_PATH", db_path)
    return db_path


@pytest.fixture
def readme_workbook(tmp_path: Path) -> Path:
    """A workbook whose README carries an explicit snapshot timestamp."""
    path = tmp_path / "wb.xlsx"
    wb = openpyxl.Workbook()
    readme = wb.active
    readme.title = "README"
    readme["A1"] = "ParcelPilot Assessment Data"
    readme["A2"] = "Dataset snapshot time: 2026-08-20 09:00:00"
    orders = wb.create_sheet("Orders")
    orders.append(["order_id", "account_id"])
    orders.append(["ORD-1001", "ACCT-001"])
    wb.save(path)
    return path


# ---------------------------------------------------------------------------
# Invariant 1: the reference clock
# ---------------------------------------------------------------------------


def test_snapshot_parsed_from_readme(readme_workbook: Path):
    assert parse_snapshot_reference_time(readme_workbook) == datetime(
        2026, 8, 20, 9, 0, 0
    )


def test_snapshot_falls_back_when_readme_has_no_date(tmp_path: Path):
    path = tmp_path / "no_date.xlsx"
    wb = openpyxl.Workbook()
    wb.active.title = "README"
    wb.active["A1"] = "No timestamp here."
    wb.save(path)

    # Deterministic fallback rather than a wall-clock read.
    assert parse_snapshot_reference_time(path) == datetime(2026, 8, 20, 0, 0, 0)


def test_ingestion_persists_snapshot_and_skips_readme(readme_workbook: Path, tmp_path):
    from src.config import SNAPSHOT_META_TABLE
    from src.ingestion.excel_loader import ingest_excel_to_duckdb

    db_path = tmp_path / "ingested.duckdb"
    tables = ingest_excel_to_duckdb(readme_workbook, db_path)

    assert "orders" in tables
    assert "readme" not in tables  # README is metadata, not operational data.

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        stored = con.execute(
            f'SELECT snapshot_at FROM "{SNAPSHOT_META_TABLE}"'
        ).fetchone()[0]
        assert stored == datetime(2026, 8, 20, 9, 0, 0)
        assert con.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 1
    finally:
        con.close()


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Orders", "orders"),
        ("Support Tickets", "support_tickets"),
        ("Account-Info", "account_info"),
        ("2026 Orders", "t_2026_orders"),
    ],
)
def test_table_name_sanitisation(raw, expected):
    assert sanitise_table_name(raw) == expected


# ---------------------------------------------------------------------------
# Invariant 2: hard data-layer tenant isolation
# ---------------------------------------------------------------------------


def test_customer_sees_only_own_account(synthetic_db):
    rows = scoped_query(NORTHSTAR, "orders")
    assert len(rows) == 2
    assert {r["account_id"] for r in rows} == {"ACCT-001"}


def test_customer_cannot_read_other_tenant_even_when_filter_says_otherwise(
    synthetic_db,
):
    """The injected scope predicate ANDs with caller filters; it cannot be
    overridden by asking for another account explicitly."""
    rows = scoped_query(
        NORTHSTAR, "orders", filters={"account_id": "ACCT-002"}
    )
    assert rows == []


def test_customer_cannot_reach_specific_foreign_order(synthetic_db):
    rows = scoped_query(LUMENWORKS, "orders", filters={"order_id": "ORD-1001"})
    assert rows == []


def test_scope_predicate_is_present_in_generated_sql(synthetic_db):
    sql, params = build_scoped_sql(NORTHSTAR, "orders")
    assert '"account_id" = ?' in sql
    assert params[0] == "ACCT-001"


def test_internal_ops_sees_all_accounts(synthetic_db):
    rows = scoped_query(OPS, "orders")
    assert len(rows) == 4
    assert {r["account_id"] for r in rows} == {"ACCT-001", "ACCT-002"}

    sql, params = build_scoped_sql(OPS, "orders")
    assert "account_id" not in sql
    assert params == []


def test_customer_without_account_id_is_refused(synthetic_db):
    anonymous = UserContext(user_id="u-anon", role=UserRole.CUSTOMER, account_id=None)
    with pytest.raises(TenantIsolationError):
        scoped_query(anonymous, "orders")


def test_customer_blocked_from_table_without_tenant_key(synthetic_db):
    with pytest.raises(TenantIsolationError):
        scoped_query(NORTHSTAR, "carrier_rates")

    # The same table is legitimately readable by internal ops.
    assert scoped_query(OPS, "carrier_rates")


def test_unknown_identifiers_are_rejected(synthetic_db):
    with pytest.raises(SchemaError):
        scoped_query(OPS, "orders; DROP TABLE orders")
    with pytest.raises(SchemaError):
        scoped_query(OPS, "orders", filters={"nonexistent_column": 1})


def test_cross_account_analytics_denied_to_customers(synthetic_db):
    with pytest.raises(TenantIsolationError):
        run_internal_analytics_sql(NORTHSTAR, "SELECT COUNT(*) FROM orders")

    result = run_internal_analytics_sql(
        OPS, "SELECT account_id, COUNT(*) AS n FROM orders GROUP BY account_id"
    )
    assert len(result) == 2


def test_non_select_statements_rejected(synthetic_db):
    with pytest.raises(TenantIsolationError):
        run_internal_analytics_sql(OPS, "DELETE FROM orders")


# ---------------------------------------------------------------------------
# Invariant 3: deterministic source hierarchy
# ---------------------------------------------------------------------------


def test_deprecated_filter_always_applied():
    """No caller, of any role, can construct a filter that admits v2."""
    for user in (None, OPS, NORTHSTAR):
        where = build_authority_filter(user)
        assert "is_deprecated" in str(where)
        assert "{'is_deprecated': {'$eq': False}}" in str(where)


def test_customer_doc_filter_scopes_agreements_to_own_account():
    where = build_authority_filter(NORTHSTAR)
    rendered = str(where)
    assert "ACCT-001" in rendered
    assert "GLOBAL" in rendered
    assert "ACCT-002" not in rendered


def test_registry_marks_v2_deprecated_and_agreements_tier_1():
    from src.ingestion.pdf_indexer import DOC_METADATA_REGISTRY

    v2 = DOC_METADATA_REGISTRY["02_Support_Policy_v2_DEPRECATED.pdf"]
    assert v2["is_deprecated"] is True
    assert v2["tier"] == 99

    for name in (
        "05_Northstar_Logistics_Enterprise_Agreement.pdf",
        "06_LumenWorks_Service_Agreement.pdf",
    ):
        assert DOC_METADATA_REGISTRY[name]["tier"] == 1
        assert DOC_METADATA_REGISTRY[name]["authority_level"] == "TIER_1_OVERRIDE"

    for name in (
        "01_Support_Policy_v3_CURRENT.pdf",
        "03_Cancellation_and_Service_Credit_SOP_v4.pdf",
    ):
        assert DOC_METADATA_REGISTRY[name]["tier"] == 2
        assert DOC_METADATA_REGISTRY[name]["is_deprecated"] is False


# ---------------------------------------------------------------------------
# Corpus tests: require the downloaded pack + a completed ingestion run
# ---------------------------------------------------------------------------

needs_workbook = pytest.mark.skipif(
    find_workbook() is None or not DUCKDB_PATH.exists(),
    reason="Candidate workbook not ingested; run scripts/run_ingestion.py",
)

needs_chroma = pytest.mark.skipif(
    not list(RAW_DIR.glob("*.pdf")) or not CHROMA_DIR.exists(),
    reason="Candidate PDFs not indexed; run scripts/run_ingestion.py",
)


@needs_workbook
def test_ingested_duckdb_is_queryable():
    from src.db.session import list_tables, table_columns

    tables = list_tables()
    assert tables, "Ingestion produced no tables."
    for table in tables:
        assert table_columns(table)


@needs_workbook
def test_reference_clock_resolves_from_ingested_database():
    from src.config import reference_now, reset_clock_cache

    reset_clock_cache()
    assert isinstance(reference_now(), datetime)


@needs_chroma
def test_deprecated_doc_is_indexed_with_flag_set():
    """v2 must be *present* with is_deprecated=True, so exclusion is a provable
    filter contract rather than a silent omission."""
    import chromadb

    from src.config import CHROMA_COLLECTION

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=CHROMA_COLLECTION)

    deprecated = collection.get(
        where={"source_file": "02_Support_Policy_v2_DEPRECATED.pdf"},
        include=["metadatas"],
    )
    assert deprecated["ids"], "Deprecated policy was not indexed at all."
    assert all(m["is_deprecated"] is True for m in deprecated["metadatas"])


@needs_chroma
def test_deprecated_doc_never_returned_by_search():
    from src.tools.doc_search import search_documents

    for user in (OPS, NORTHSTAR):
        hits = search_documents("support policy response times", user=user, n_results=10)
        assert all(h.source_file != "02_Support_Policy_v2_DEPRECATED.pdf" for h in hits)


@needs_chroma
def test_customer_cannot_retrieve_other_tenants_agreement():
    from src.tools.doc_search import search_documents

    hits = search_documents(
        "enterprise agreement cancellation terms", user=NORTHSTAR, n_results=10
    )
    assert all(h.account_id in {"GLOBAL", "ACCT-001"} for h in hits)
    assert all("LumenWorks" not in h.source_file for h in hits)
