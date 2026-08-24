"""DuckDB connection management and tenant-scoped query runners.

Architectural invariant #2 (Hard Data-Layer Tenant Isolation): row-level
scoping is applied *here*, by construction. A caller holding a CUSTOMER
:class:`UserContext` cannot express a query that reads another account's rows,
regardless of what the LLM asks for. No prompt text participates in this
decision.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence

import duckdb

from src.config import DUCKDB_PATH, SNAPSHOT_META_TABLE
from src.models.schemas import UserContext, UserRole


class TenantIsolationError(PermissionError):
    """Raised when a query would breach account scoping or role boundaries."""


class SchemaError(LookupError):
    """Raised when a requested table or column does not exist."""


# Spellings accepted as the tenant key, in priority order. Column names are
# normalised to snake_case at ingestion time.
ACCOUNT_COLUMN_CANDIDATES: Sequence[str] = (
    "account_id",
    "account_code",
    "account",
    "customer_id",
)

# Tables that carry no tenant key and are safe for any authenticated role.
TENANT_EXEMPT_TABLES = {SNAPSHOT_META_TABLE}

MAX_ROWS = 500


@contextmanager
def get_connection(read_only: bool = True) -> Iterator[duckdb.DuckDBPyConnection]:
    """Yield a DuckDB connection to the processed database."""
    if not DUCKDB_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB database not found at {DUCKDB_PATH}. "
            "Run `python scripts/run_ingestion.py` first."
        )
    con = duckdb.connect(str(DUCKDB_PATH), read_only=read_only)
    try:
        yield con
    finally:
        con.close()


def list_tables() -> List[str]:
    """Return all user-facing table names in the operational database."""
    with get_connection() as con:
        return sorted(
            r[0] for r in con.execute("SHOW TABLES").fetchall()
            if not r[0].startswith("_meta")
        )


def table_columns(table: str) -> List[str]:
    """Return column names for a table, validating that the table exists."""
    with get_connection() as con:
        existing = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if table not in existing:
            raise SchemaError(f"Unknown table '{table}'.")
        return [r[1] for r in con.execute(f'PRAGMA table_info("{table}")').fetchall()]


def resolve_account_column(table: str) -> Optional[str]:
    """Return the tenant key column for a table, or None if it has none."""
    columns = {c.lower() for c in table_columns(table)}
    for candidate in ACCOUNT_COLUMN_CANDIDATES:
        if candidate in columns:
            return candidate
    return None


def _validate_identifier(name: str, allowed: Sequence[str], kind: str) -> str:
    """Reject any identifier not present in the live schema."""
    lookup = {a.lower(): a for a in allowed}
    resolved = lookup.get(name.lower())
    if resolved is None:
        raise SchemaError(f"Unknown {kind} '{name}'. Available: {sorted(allowed)}")
    return resolved


def build_scoped_sql(
    user: UserContext,
    table: str,
    columns: Sequence[str] | str = "*",
    filters: Optional[Dict[str, Any]] = None,
    order_by: Optional[str] = None,
    descending: bool = False,
    limit: int = 100,
) -> tuple[str, List[Any]]:
    """Compose a parameterised SELECT with tenant scoping already applied.

    Returned separately from execution so the UI trace visualiser can display
    the exact SQL - including the injected ``account_id`` predicate - that the
    agent caused to run.
    """
    available_tables = list_tables() + sorted(TENANT_EXEMPT_TABLES)
    table = _validate_identifier(table, available_tables, "table")

    available_columns = table_columns(table)
    if columns == "*" or not columns:
        select_clause = "*"
    else:
        resolved = [
            _validate_identifier(c, available_columns, "column") for c in columns
        ]
        select_clause = ", ".join(f'"{c}"' for c in resolved)

    where: List[str] = []
    params: List[Any] = []

    # --- Tenant scoping: applied before any caller-supplied filter. ---
    if user.role == UserRole.CUSTOMER:
        if not user.account_id:
            raise TenantIsolationError(
                "Customer session carries no account_id; refusing to query."
            )
        if table not in TENANT_EXEMPT_TABLES:
            account_column = resolve_account_column(table)
            if account_column is None:
                raise TenantIsolationError(
                    f"Table '{table}' has no tenant key column; "
                    "it cannot be exposed to a customer session."
                )
            where.append(f'"{account_column}" = ?')
            params.append(user.account_id)
    elif user.role != UserRole.INTERNAL_OPS:
        raise TenantIsolationError(f"Unrecognised role '{user.role}'.")

    for column, value in (filters or {}).items():
        resolved_col = _validate_identifier(column, available_columns, "column")
        if isinstance(value, (list, tuple, set)):
            values = list(value)
            if not values:
                continue
            placeholders = ", ".join("?" for _ in values)
            where.append(f'"{resolved_col}" IN ({placeholders})')
            params.extend(values)
        else:
            where.append(f'"{resolved_col}" = ?')
            params.append(value)

    sql = f'SELECT {select_clause} FROM "{table}"'
    if where:
        sql += " WHERE " + " AND ".join(where)
    if order_by:
        resolved_order = _validate_identifier(order_by, available_columns, "column")
        sql += f' ORDER BY "{resolved_order}" {"DESC" if descending else "ASC"}'
    sql += f" LIMIT {min(int(limit), MAX_ROWS)}"

    return sql, params


def scoped_query(
    user: UserContext,
    table: str,
    columns: Sequence[str] | str = "*",
    filters: Optional[Dict[str, Any]] = None,
    order_by: Optional[str] = None,
    descending: bool = False,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """Execute a tenant-scoped SELECT and return rows as dictionaries."""
    sql, params = build_scoped_sql(
        user, table, columns, filters, order_by, descending, limit
    )
    with get_connection() as con:
        cursor = con.execute(sql, params)
        names = [d[0] for d in cursor.description]
        return [dict(zip(names, row)) for row in cursor.fetchall()]


def run_internal_analytics_sql(
    user: UserContext, sql: str, params: Optional[Sequence[Any]] = None
) -> List[Dict[str, Any]]:
    """Run a read-only aggregate query. Restricted to INTERNAL_OPS.

    Used by the proactive operations plane, which legitimately spans accounts.
    Customer sessions can never reach this path.
    """
    if user.role != UserRole.INTERNAL_OPS:
        raise TenantIsolationError(
            "Cross-account analytics are restricted to internal operations users."
        )

    statement = sql.strip().rstrip(";")
    lowered = statement.lower()
    if not (lowered.startswith("select") or lowered.startswith("with")):
        raise TenantIsolationError("Only SELECT statements are permitted.")
    if ";" in statement:
        raise TenantIsolationError("Multiple statements are not permitted.")

    with get_connection() as con:
        cursor = con.execute(statement, list(params or []))
        names = [d[0] for d in cursor.description]
        return [dict(zip(names, row)) for row in cursor.fetchall()]
