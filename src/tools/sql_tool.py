"""Tenant-scoped operational data access.

Two surfaces live here:

* :func:`lookup_records` - the Phase 0 structured builder, safe by construction
  because the caller never writes SQL at all.
* :func:`execute_operational_sql` - the Phase 1 free-form surface, which lets
  the agent author read-only SQL for multi-step joins and aggregates.

Free-form SQL is the harder problem. Scoping is enforced by **substitution, not
post-filtering**: the query never touches the base tables. It runs inside a
throwaway in-memory DuckDB session where every table name resolves to a view
that has already been filtered to the caller's account. A customer session
literally has no name in scope that refers to another tenant's rows, so no
query the model can write - aggregate, join, subquery, or union - can reach
them.

This replaces the ``WITH base_data AS (...) SELECT * ... WHERE account_id = ...``
wrapper sketched in the specification, which is bypassable and fragile: it
breaks on any query that does not project ``account_id`` (every aggregate), and
a model that projects a literal ``'ACC-OTHER' AS account_id`` would satisfy the
outer predicate while reading whatever it liked. See the Phase 1 notes in the
README.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import duckdb
from pydantic import BaseModel, Field

from src.config import get_reference_now
from src.db import session as db_session
from src.db.session import (  # noqa: F401 - re-exported Phase 0 surface
    build_scoped_sql,
    list_tables,
    scoped_query,
    table_columns,
)
from src.models.schemas import ToolExecutionTrace, UserContext, UserRole

# --------------------------------------------------------------------------
# Guardrails
# --------------------------------------------------------------------------

# Statement types that mutate data, touch the filesystem, load extensions, or
# re-point the catalog. read_only=True stops most of these, but COPY ... TO and
# ATTACH remain genuinely dangerous, so they are refused explicitly.
FORBIDDEN_KEYWORDS = {
    "ALTER", "ATTACH", "CALL", "COPY", "CREATE", "DELETE", "DETACH", "DROP",
    "EXPORT", "GRANT", "IMPORT", "INSERT", "INSTALL", "LOAD", "PRAGMA",
    "REPLACE", "RESET", "REVOKE", "SET", "TRUNCATE", "UPDATE", "VACUUM",
}

ACCOUNT_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")

MAX_ROWS = 500


class SQLQueryInput(BaseModel):
    query: str = Field(
        description="Read-only SELECT query against ParcelPilot operational data."
    )
    purpose: str = Field(
        description="Explanation of what business data is being retrieved."
    )


class SQLGuardError(ValueError):
    """Raised when a query is refused before execution."""


def _strip_sql_comments(sql: str) -> str:
    """Remove comments so keywords cannot be hidden behind them."""
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    sql = re.sub(r"--[^\n]*", " ", sql)
    return sql


def _assert_read_only_single_statement(query: str) -> str:
    """Validate shape before the query goes anywhere near a connection."""
    cleaned = _strip_sql_comments(query).strip().rstrip(";").strip()
    if not cleaned:
        raise SQLGuardError("Empty query.")

    if ";" in cleaned:
        raise SQLGuardError("Multiple statements are not permitted.")

    tokens = set(re.findall(r"[A-Za-z_]+", cleaned.upper()))
    hits = sorted(tokens & FORBIDDEN_KEYWORDS)
    if hits:
        raise SQLGuardError(
            f"Write or system operations are not permitted via this tool "
            f"(found: {', '.join(hits)}). Use stage_operational_action to "
            f"change state."
        )

    first = cleaned.upper().split(None, 1)[0]
    if first not in {"SELECT", "WITH"}:
        raise SQLGuardError("Only SELECT / WITH queries are permitted.")

    return cleaned


# --------------------------------------------------------------------------
# Untrusted columns
# --------------------------------------------------------------------------

# Columns holding past support answers. The brief is explicit that historical
# ticket resolutions are context only and may contain incorrect guidance, and
# the supplied pack proves it: TKT-450 records "a INR 250 cancellation fee
# applied after 30 minutes" for an account whose contract waives that fee
# outright.
#
# doc_search already labels this class of content when it comes from the vector
# store, but the same text also lands in DuckDB as an ordinary column, where a
# SELECT returns it looking exactly like fact. The warning is therefore attached
# to the *value* rather than to a sibling field, because a sibling field is easy
# for a model to skip.
CONTEXT_ONLY_COLUMN_HINTS = (
    "historical_resolution",
    "resolution_notes",
    "previous_resolution",
    "past_resolution",
    "historical_note",
    "agent_notes",
)

UNTRUSTED_PREFIX = (
    "[UNVERIFIED PAST GUIDANCE - context only, may be incorrect, MUST NOT be "
    "cited as policy; verify against the customer agreement and current SOP] "
)


def _untrusted_columns(names: Sequence[str]) -> List[str]:
    return [n for n in names if n.lower() in CONTEXT_ONLY_COLUMN_HINTS]


def _annotate_untrusted(
    records: List[Dict[str, Any]], columns: Sequence[str]
) -> List[str]:
    """Prefix untrusted values in place; return which columns were flagged."""
    flagged = _untrusted_columns(columns)
    for row in records:
        for column in flagged:
            value = row.get(column)
            if isinstance(value, str) and value.strip():
                row[column] = UNTRUSTED_PREFIX + value
    return flagged


# --------------------------------------------------------------------------
# Schema introspection
# --------------------------------------------------------------------------


def _db_path() -> Path:
    """Resolved at call time so tests can repoint the database."""
    return db_session.DUCKDB_PATH


def introspect_schema(user_context: Optional[UserContext] = None) -> Dict[str, Any]:
    """Return the live schema the caller is entitled to query.

    The agent is grounded on this rather than on hardcoded table names, so the
    tool binds to whatever the workbook actually contains.
    """
    is_customer = user_context is not None and user_context.role == UserRole.CUSTOMER

    tables: Dict[str, Any] = {}
    with db_session.get_connection() as con:
        names = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
        for name in names:
            if name.startswith("_meta"):
                continue
            cols = con.execute(f'PRAGMA table_info("{name}")').fetchall()
            col_names = [c[1] for c in cols]
            account_col = next(
                (
                    c
                    for c in db_session.ACCOUNT_COLUMN_CANDIDATES
                    if c in {x.lower() for x in col_names}
                ),
                None,
            )
            if is_customer and account_col is None:
                # Not exposed to customer sessions at all.
                continue
            untrusted = _untrusted_columns([c[1] for c in cols])
            tables[name] = {
                "columns": [
                    {
                        "name": c[1],
                        "type": c[2],
                        **({"trust": "CONTEXT_ONLY_UNTRUSTED"}
                           if c[1].lower() in CONTEXT_ONLY_COLUMN_HINTS else {}),
                    }
                    for c in cols
                ],
                "tenant_key": account_col,
                **({"untrusted_columns": untrusted} if untrusted else {}),
            }

    return {
        "tables": tables,
        "snapshot_clock": get_reference_now().isoformat(),
        "scope": (
            f"Scoped to account {user_context.account_id}"
            if is_customer
            else "Unscoped (internal operations)"
        ),
    }


def describe_schema() -> Dict[str, List[str]]:
    """Phase 0 helper: table -> column names."""
    return {table: table_columns(table) for table in list_tables()}


# --------------------------------------------------------------------------
# Scoped free-form SQL
# --------------------------------------------------------------------------


def _build_scoped_session(
    user_context: UserContext,
) -> tuple[duckdb.DuckDBPyConnection, List[str]]:
    """Create an in-memory session whose visible tables are pre-filtered.

    The real database is attached read-only under the alias ``src``; the query
    is then run against views in ``main`` that wrap it. For a customer, each
    view carries a hard ``account_id`` predicate.
    """
    db_path = _db_path()
    if not db_path.exists():
        raise FileNotFoundError(
            f"DuckDB database not found at {db_path}. "
            "Run `python -m src.ingestion.run_ingestion` first."
        )

    is_customer = user_context.role == UserRole.CUSTOMER
    account_id = user_context.account_id

    if is_customer:
        if not account_id:
            raise SQLGuardError("Tenant context missing for customer role.")
        if not ACCOUNT_ID_RE.match(account_id):
            raise SQLGuardError(f"Malformed account_id: {account_id!r}")

    con = duckdb.connect(":memory:")
    attached = str(db_path.as_posix()).replace("'", "''")
    con.execute(f"ATTACH '{attached}' AS src (READ_ONLY)")

    exposed: List[str] = []
    table_names = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM duckdb_tables() WHERE database_name = 'src' "
            "UNION SELECT view_name FROM duckdb_views() WHERE database_name = 'src'"
        ).fetchall()
    ]

    for name in table_names:
        if name.startswith("_meta"):
            continue

        col_names = {
            r[0].lower()
            for r in con.execute(
                "SELECT column_name FROM duckdb_columns() "
                "WHERE database_name = 'src' AND table_name = ?",
                [name],
            ).fetchall()
        }
        account_col = next(
            (c for c in db_session.ACCOUNT_COLUMN_CANDIDATES if c in col_names), None
        )

        if is_customer:
            if account_col is None:
                # No tenant key: the table is simply absent from this session.
                continue
            literal = account_id.replace("'", "''")
            con.execute(
                f'CREATE VIEW "{name}" AS SELECT * FROM src.main."{name}" '
                f'WHERE "{account_col}" = \'{literal}\''
            )
        else:
            con.execute(f'CREATE VIEW "{name}" AS SELECT * FROM src.main."{name}"')
        exposed.append(name)

    # No filesystem or network reach from inside the sandbox.
    try:
        con.execute("SET enable_external_access = false")
    except duckdb.Error:
        pass

    return con, exposed


def execute_operational_sql(query: str, user_context: UserContext) -> Dict[str, Any]:
    """Execute a read-only SQL query with tenant scoping applied structurally.

    Returns a result dict rather than raising, so a malformed query becomes an
    observation the agent can correct rather than a crashed turn.
    """
    try:
        cleaned = _assert_read_only_single_statement(query)
    except SQLGuardError as exc:
        return {"status": "error", "error_message": str(exc)}

    try:
        con, exposed = _build_scoped_session(user_context)
    except (SQLGuardError, FileNotFoundError) as exc:
        return {"status": "error", "error_message": str(exc)}

    try:
        cursor = con.execute(cleaned)
        names = [d[0] for d in cursor.description]
        rows = cursor.fetchmany(MAX_ROWS)
        records = [dict(zip(names, row)) for row in rows]

        flagged = _annotate_untrusted(records, names)

        return {
            "status": "success",
            "row_count": len(records),
            "untrusted_columns": flagged,
            "trust_warning": (
                f"Columns {flagged} hold past support answers. They are context "
                "only and are known to contain incorrect guidance. Do not state "
                "them as policy; check the customer agreement and current SOP "
                "and say so if they disagree."
            ) if flagged else None,
            "truncated": len(records) >= MAX_ROWS,
            "columns": names,
            "data": records,
            "scope_applied": (
                f"account_id = {user_context.account_id}"
                if user_context.role == UserRole.CUSTOMER
                else "unscoped (internal_ops)"
            ),
            "accessible_tables": exposed,
            "snapshot_clock_used": get_reference_now().isoformat(),
        }
    except duckdb.Error as exc:
        return {
            "status": "error",
            "error_message": str(exc),
            "accessible_tables": exposed,
            "hint": (
                "Only the tables listed in accessible_tables are in scope for "
                "this session. Re-check names and columns via the schema."
            ),
        }
    finally:
        con.close()


# --------------------------------------------------------------------------
# Phase 0 structured surface (retained)
# --------------------------------------------------------------------------


def lookup_records(
    user: UserContext,
    table: str,
    filters: Optional[Dict[str, Any]] = None,
    columns: Sequence[str] | str = "*",
    order_by: Optional[str] = None,
    descending: bool = False,
    limit: int = 50,
) -> Dict[str, Any]:
    """Fetch rows the caller is entitled to see, with the executed SQL attached."""
    sql, params = build_scoped_sql(
        user, table, columns, filters, order_by, descending, limit
    )
    rows = scoped_query(user, table, columns, filters, order_by, descending, limit)

    return {
        "rows": rows,
        "row_count": len(rows),
        "executed_sql": sql,
        "bound_parameters": params,
    }


def trace_for(
    result: Dict[str, Any], table: str, filters: Dict[str, Any] | None
) -> ToolExecutionTrace:
    """Wrap a lookup result as a UI-renderable trace entry."""
    return ToolExecutionTrace(
        tool_name="query_operational_data",
        input_args={"table": table, "filters": filters or {}},
        output_summary=(
            f"{result['row_count']} row(s) from '{table}' "
            f"via: {result['executed_sql']}"
        ),
    )
