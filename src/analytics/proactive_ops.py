"""Proactive operations intelligence: carrier delay, SLA risk, systemic clusters.

Addresses Problem 1 (Proactive Issue Detection). Three properties matter here:

**Cross-account by nature, so gated at the function.** Every detector spans
tenants, which is exactly what a customer must never reach. Each one therefore
takes a :class:`UserContext` and refuses anything but ``INTERNAL_OPS``. The
gate is in this layer, not in the UI tab that happens to call it -- a hidden
tab is not an access control.

**Schema-adaptive.** Column and table names are discovered at runtime and
matched by intent, so ``Order ID`` / ``order_id``, ``Carrier`` /
``carrier_partner``, and ``severity`` / ``priority`` all resolve. Identifiers
are always quoted and always carry their real casing, so a column literally
named ``Order ID`` does not produce a syntax error.

**Anchored to the snapshot clock.** Every elapsed-time calculation binds
:func:`src.config.get_reference_now` as a query parameter. Nothing here reads
the wall clock.

Detectors degrade rather than crash: a missing table or an unmappable column
returns ``status: "unavailable"`` with the reason, so the dashboard can show
what it could not compute instead of dying.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

import duckdb

from src.config import get_reference_now
from src.db import session as db_session
from src.db.session import TenantIsolationError
from src.models.schemas import UserContext, UserRole

# Default SLA response targets in hours, used only when the workbook carries no
# SLA column of its own.
DEFAULT_SLA_HOURS = {
    "p0": 4, "critical": 4, "urgent": 4,
    "p1": 8, "high": 8,
    "p2": 24, "medium": 24,
    "p3": 72, "low": 72,
}
FALLBACK_SLA_HOURS = 24

# Fraction of the SLA window past which a ticket is "approaching breach".
APPROACHING_THRESHOLD = 0.8


# --------------------------------------------------------------------------
# Access control
# --------------------------------------------------------------------------


def _require_internal(user_context: Optional[UserContext]) -> None:
    """Cross-account analytics are internal-only, enforced here."""
    if user_context is None or user_context.role != UserRole.INTERNAL_OPS:
        raise TenantIsolationError(
            "Proactive operations analytics span all accounts and are "
            "restricted to internal operations users."
        )


# --------------------------------------------------------------------------
# Schema introspection helpers
# --------------------------------------------------------------------------


def _q(identifier: str) -> str:
    """Quote an identifier so spaces and mixed case survive."""
    return '"' + identifier.replace('"', '""') + '"'


def _connect() -> duckdb.DuckDBPyConnection:
    db_path = db_session.DUCKDB_PATH
    if not db_path.exists():
        raise FileNotFoundError(
            f"DuckDB database not found at {db_path}. "
            "Run `python -m src.ingestion.run_ingestion` first."
        )
    return duckdb.connect(str(db_path), read_only=True)


def _tables(con: duckdb.DuckDBPyConnection) -> List[str]:
    return [
        r[0] for r in con.execute("SHOW TABLES").fetchall()
        if not r[0].startswith("_meta") and r[0] != "agent_action_log"
    ]


def _columns(con: duckdb.DuckDBPyConnection, table: str) -> Dict[str, str]:
    """Return ``{lowercased_name: actual_name}`` for a table."""
    rows = con.execute(f"PRAGMA table_info({_q(table)})").fetchall()
    return {r[1].lower(): r[1] for r in rows}


# Sheets that hold historical or archival context rather than live operational
# records. The brief marks historical ticket resolutions as untrusted context,
# so a table like 'ticket_resolutions' must never be mistaken for 'tickets'.
HISTORICAL_HINTS = ("resolution", "history", "historical", "archive", "note", "log")


def _find_table(tables: Sequence[str], *keywords: str) -> Optional[str]:
    """Resolve the operational table for a concept.

    Naive substring matching picks whichever name happens to sort first, which
    selects 'ticket_resolutions' over 'tickets' -- the untrusted historical
    sheet standing in for the live one. Candidates are therefore ranked:
    archival names last, exact/plural matches first, then shortest name.
    """
    for keyword in keywords:
        candidates = [t for t in tables if keyword in t.lower()]
        if not candidates:
            continue

        def rank(table: str):
            low = table.lower()
            historical = any(h in low for h in HISTORICAL_HINTS)
            exact = low not in (keyword, f"{keyword}s")
            return (historical, exact, len(low), low)

        return sorted(candidates, key=rank)[0]
    return None


def _find_col(columns: Dict[str, str], *keywords: str) -> Optional[str]:
    """Resolve a column by intent.

    Exact matches win over substring matches, so a table holding both
    ``status`` and ``status_reason`` resolves ``status`` correctly.
    """
    for keyword in keywords:
        if keyword in columns:
            return columns[keyword]
    for keyword in keywords:
        for lowered, actual in columns.items():
            if keyword in lowered:
                return actual
    return None


def _unavailable(reason: str, **extra: Any) -> Dict[str, Any]:
    return {"status": "unavailable", "reason": reason, **extra}


def _rows(cursor) -> List[Dict[str, Any]]:
    names = [d[0] for d in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


# --------------------------------------------------------------------------
# Detector 1: carrier delay / SLA breach risk
# --------------------------------------------------------------------------


def get_carrier_delay_metrics(user_context: UserContext) -> Dict[str, Any]:
    """Late-pickup rate and average delay per carrier.

    Prefers real time arithmetic: when the orders table carries a promised and
    an actual pickup timestamp, delay is measured between them, and orders that
    have not been picked up yet are measured against the snapshot clock -- so an
    overdue-and-still-waiting pickup counts as late instead of being invisible.

    Falls back to a status-text heuristic only when no timestamps exist.
    """
    _require_internal(user_context)
    reference = get_reference_now()

    try:
        con = _connect()
    except FileNotFoundError as exc:
        return _unavailable(str(exc))

    try:
        tables = _tables(con)
        orders = _find_table(tables, "order", "shipment", "booking")
        if not orders:
            return _unavailable("No orders/shipments table found.", tables=tables)

        cols = _columns(con, orders)
        carrier = _find_col(cols, "carrier", "carrier_partner", "carrier_name")
        if not carrier:
            return _unavailable(
                f"No carrier column in '{orders}'.", columns=sorted(cols.values())
            )

        # `pickup_window_end` is the real pack's promised time: a pickup is late
        # once it passes the END of the booked window, not its start.
        promised = _find_col(
            cols, "pickup_window_end", "scheduled_pickup", "promised_pickup",
            "pickup_scheduled", "scheduled_pickup_time", "promised", "scheduled",
            "pickup_window",
        )
        actual = _find_col(
            cols, "actual_pickup", "pickup_actual", "picked_up_at",
            "actual_pickup_time", "pickup_time", "actual",
        )
        status = _find_col(cols, "status", "order_status", "state")

        if promised and actual:
            return _delay_from_timestamps(
                con, orders, carrier, promised, actual, reference
            )
        if status:
            return _delay_from_status(con, orders, carrier, status, reference)

        return _unavailable(
            f"'{orders}' has neither pickup timestamps nor a status column.",
            columns=sorted(cols.values()),
        )
    except duckdb.Error as exc:
        return {"status": "error", "error_message": str(exc)}
    finally:
        con.close()


def _delay_from_timestamps(
    con, orders: str, carrier: str, promised: str, actual: str, reference: datetime
) -> Dict[str, Any]:
    """Delay measured in hours; unpicked orders measured against the clock."""
    sql = f"""
        WITH base AS (
            SELECT
                {_q(carrier)} AS carrier,
                TRY_CAST({_q(promised)} AS TIMESTAMP) AS promised_at,
                COALESCE(
                    TRY_CAST({_q(actual)} AS TIMESTAMP),
                    CAST(? AS TIMESTAMP)
                ) AS effective_at,
                TRY_CAST({_q(actual)} AS TIMESTAMP) IS NULL AS still_open
            FROM {_q(orders)}
            WHERE {_q(carrier)} IS NOT NULL
        ),
        scored AS (
            SELECT
                carrier,
                still_open,
                DATE_DIFF('minute', promised_at, effective_at) / 60.0 AS delay_hours
            FROM base
            WHERE promised_at IS NOT NULL
        )
        SELECT
            carrier,
            COUNT(*) AS total_shipments,
            SUM(CASE WHEN delay_hours > 0 THEN 1 ELSE 0 END) AS late_shipments,
            SUM(CASE WHEN delay_hours > 0 AND still_open THEN 1 ELSE 0 END)
                AS late_and_still_open,
            ROUND(
                SUM(CASE WHEN delay_hours > 0 THEN 1 ELSE 0 END) * 100.0
                / NULLIF(COUNT(*), 0), 1
            ) AS late_pickup_pct,
            ROUND(AVG(CASE WHEN delay_hours > 0 THEN delay_hours END), 2)
                AS avg_delay_hours,
            ROUND(MAX(delay_hours), 2) AS worst_delay_hours
        FROM scored
        GROUP BY carrier
        ORDER BY late_pickup_pct DESC NULLS LAST, late_shipments DESC
    """
    data = _rows(con.execute(sql, [reference]))
    return {
        "status": "success",
        "method": "timestamp_delta",
        "reference_clock": reference.isoformat(),
        "row_count": len(data),
        "data": data,
    }


def _delay_from_status(
    con, orders: str, carrier: str, status: str, reference: datetime
) -> Dict[str, Any]:
    """Heuristic fallback when the workbook carries no pickup timestamps."""
    sql = f"""
        SELECT
            {_q(carrier)} AS carrier,
            COUNT(*) AS total_shipments,
            SUM(CASE WHEN LOWER(CAST({_q(status)} AS VARCHAR))
                     LIKE '%delay%'
                  OR LOWER(CAST({_q(status)} AS VARCHAR)) LIKE '%late%'
                 THEN 1 ELSE 0 END) AS late_shipments,
            ROUND(
                SUM(CASE WHEN LOWER(CAST({_q(status)} AS VARCHAR)) LIKE '%delay%'
                          OR LOWER(CAST({_q(status)} AS VARCHAR)) LIKE '%late%'
                         THEN 1 ELSE 0 END) * 100.0 / NULLIF(COUNT(*), 0), 1
            ) AS late_pickup_pct
        FROM {_q(orders)}
        WHERE {_q(carrier)} IS NOT NULL
        GROUP BY {_q(carrier)}
        ORDER BY late_pickup_pct DESC NULLS LAST, late_shipments DESC
    """
    data = _rows(con.execute(sql))
    return {
        "status": "success",
        "method": "status_heuristic",
        "reference_clock": reference.isoformat(),
        "row_count": len(data),
        "data": data,
        "caveat": (
            "No pickup timestamps found; lateness inferred from status text. "
            "Average delay hours are not computable from this schema."
        ),
    }


# --------------------------------------------------------------------------
# Detector 2: urgent and overdue tickets
# --------------------------------------------------------------------------



# First-response targets in minutes, from Support Policy v3 section 3. Used as
# the tightest *standard* bound (the P1 column) when the workbook carries no
# severity column of its own. A signed agreement may tighten this further --
# Northstar's contract sets P1 to 15 minutes -- which is a Tier 1 term the agent
# applies when answering, not something this dashboard query can resolve alone.
PLAN_P1_TARGET_MINUTES = {
    "enterprise": 30,
    "growth": 120,
    "standard": 240,
}
FALLBACK_P1_TARGET_MINUTES = 240


def _sla_from_plan(
    con, tickets: str, cols: Dict[str, str], reference: datetime, limit: int
) -> Dict[str, Any]:
    """Age tickets against the plan's P1 target when severity is not a column.

    The real workbook has no priority/severity field -- severity is a judgement
    defined in the support policy (outage and credential exposure are P1), not
    stored data. Rather than invent a classifier in SQL, this reports elapsed
    time against the tightest standard target that could apply to the account,
    and says so in `sla_basis`. A ticket past that bound is at risk *if* it is a
    P1; one past it by a wide margin is worth a human look regardless.
    """
    ticket_id = _find_col(cols, "ticket_id", "id", "ticket")
    status = _find_col(cols, "status", "state")
    created = _find_col(cols, "created_at", "opened_at", "created", "opened")
    subject = _find_col(cols, "subject", "title", "summary")
    account = _find_col(cols, *db_session.ACCOUNT_COLUMN_CANDIDATES)

    if not created:
        return _unavailable(
            f"'{tickets}' has neither a severity column nor a creation "
            "timestamp, so SLA state cannot be computed.",
            columns=sorted(cols.values()),
        )

    # Join accounts for the plan, when that table exists.
    accounts = _find_table(_tables(con), "account")
    plan_expr, join_sql = "NULL", ""
    if accounts and account:
        acc_cols = _columns(con, accounts)
        plan_col = _find_col(acc_cols, "plan", "tier", "plan_tier")
        acc_id = _find_col(acc_cols, *db_session.ACCOUNT_COLUMN_CANDIDATES)
        if plan_col and acc_id:
            plan_expr = f"a.{_q(plan_col)}"
            join_sql = (
                f"LEFT JOIN {_q(accounts)} a ON t.{_q(account)} = a.{_q(acc_id)}"
            )

    cases = " ".join(
        f"WHEN LOWER(CAST({plan_expr} AS VARCHAR)) = '{k}' THEN {v}"
        for k, v in PLAN_P1_TARGET_MINUTES.items()
    )
    target_expr = (
        f"CASE {cases} ELSE {FALLBACK_P1_TARGET_MINUTES} END"
        if plan_expr != "NULL"
        else str(FALLBACK_P1_TARGET_MINUTES)
    )

    select = [f"t.{_q(ticket_id)} AS ticket_id" if ticket_id else "NULL AS ticket_id"]
    if account:
        select.append(f"t.{_q(account)} AS account_id")
    if plan_expr != "NULL":
        select.append(f"{plan_expr} AS plan")
    if subject:
        select.append(f"t.{_q(subject)} AS subject")
    if status:
        select.append(f"t.{_q(status)} AS status")
    select.append(
        f"ROUND(DATE_DIFF('minute', TRY_CAST(t.{_q(created)} AS TIMESTAMP), "
        f"CAST(? AS TIMESTAMP)), 1) AS age_minutes"
    )
    select.append(f"{target_expr} AS p1_target_minutes")

    open_filter = ""
    if status:
        open_filter = (
            f"WHERE LOWER(CAST(t.{_q(status)} AS VARCHAR)) "
            "NOT IN ('closed', 'resolved', 'cancelled', 'done')"
        )

    sql = f"""
        WITH scored AS (
            SELECT {', '.join(select)}
            FROM {_q(tickets)} t
            {join_sql}
            {open_filter}
        )
        SELECT *,
            CASE
                WHEN age_minutes IS NULL THEN 'UNKNOWN'
                WHEN age_minutes >= p1_target_minutes THEN 'PAST_P1_TARGET'
                WHEN age_minutes >= p1_target_minutes * {APPROACHING_THRESHOLD}
                    THEN 'APPROACHING_P1_TARGET'
                ELSE 'WITHIN_P1_TARGET'
            END AS sla_state,
            ROUND(age_minutes - p1_target_minutes, 1) AS minutes_over_p1_target
        FROM scored
        ORDER BY (age_minutes - p1_target_minutes) DESC NULLS LAST
        LIMIT {int(limit)}
    """

    data = _rows(con.execute(sql, [reference]))
    breached = [r for r in data if r.get("sla_state") == "PAST_P1_TARGET"]
    approaching = [r for r in data if r.get("sla_state") == "APPROACHING_P1_TARGET"]

    return {
        "status": "success",
        "reference_clock": reference.isoformat(),
        "sla_source": (
            "plan P1 first-response target (Support Policy v3 s3); the workbook "
            "has no severity column"
        ),
        "sla_basis": (
            "Elapsed time vs the account plan's P1 target -- the tightest "
            "standard bound. A signed agreement may tighten it further "
            "(Northstar P1 = 15 min). Severity itself is a policy judgement, "
            "not stored data, so these are candidates for review rather than "
            "confirmed breaches."
        ),
        "count": len(data),
        "breached_count": len(breached),
        "approaching_count": len(approaching),
        "data": data,
    }

def get_urgent_sla_tickets(
    user_context: UserContext, limit: int = 25
) -> Dict[str, Any]:
    """High-severity tickets at or approaching SLA, measured against the clock.

    Ticket age is computed from the snapshot clock, never the wall clock. The
    SLA target comes from the workbook when it carries one, otherwise from
    :data:`DEFAULT_SLA_HOURS` keyed on priority -- and the response says which
    was used, so a reader is never misled about where the threshold came from.
    """
    _require_internal(user_context)
    reference = get_reference_now()

    try:
        con = _connect()
    except FileNotFoundError as exc:
        return _unavailable(str(exc))

    try:
        tables = _tables(con)
        tickets = _find_table(tables, "ticket", "case", "issue")
        if not tickets:
            return _unavailable("No tickets table found.", tables=tables)

        cols = _columns(con, tickets)
        priority = _find_col(cols, "priority", "severity", "urgency")
        status = _find_col(cols, "status", "state", "ticket_status")
        created = _find_col(
            cols, "created_at", "opened_at", "created", "opened",
            "created_date", "raised_at", "timestamp",
        )
        sla_col = _find_col(cols, "sla_hours", "sla_target_hours", "sla")
        ticket_id = _find_col(cols, "ticket_id", "id", "ticket", "case_id")
        account = _find_col(cols, *db_session.ACCOUNT_COLUMN_CANDIDATES)

        if not priority:
            # Real pack has no severity column; fall back to plan-based ageing
            # rather than reporting the whole detector unavailable.
            return _sla_from_plan(con, tickets, cols, reference, limit)

        select_parts = [f"{_q(priority)} AS priority"]
        if ticket_id:
            select_parts.insert(0, f"{_q(ticket_id)} AS ticket_id")
        if account:
            select_parts.append(f"{_q(account)} AS account_id")
        if status:
            select_parts.append(f"{_q(status)} AS status")

        # Age against the snapshot clock.
        if created:
            select_parts.append(
                f"ROUND(DATE_DIFF('minute', TRY_CAST({_q(created)} AS TIMESTAMP), "
                f"CAST(? AS TIMESTAMP)) / 60.0, 2) AS age_hours"
            )
        else:
            select_parts.append("CAST(NULL AS DOUBLE) AS age_hours")

        # SLA target: workbook column if present, else the priority-keyed map.
        if sla_col:
            select_parts.append(
                f"TRY_CAST({_q(sla_col)} AS DOUBLE) AS sla_target_hours"
            )
            sla_source = f"column '{sla_col}'"
        else:
            cases = " ".join(
                f"WHEN LOWER(CAST({_q(priority)} AS VARCHAR)) = '{k}' THEN {v}"
                for k, v in DEFAULT_SLA_HOURS.items()
            )
            select_parts.append(
                f"CASE {cases} ELSE {FALLBACK_SLA_HOURS} END AS sla_target_hours"
            )
            sla_source = "default priority map (workbook carries no SLA column)"

        open_filter = ""
        if status:
            open_filter = (
                f"WHERE LOWER(CAST({_q(status)} AS VARCHAR)) "
                "NOT IN ('closed', 'resolved', 'cancelled', 'done')"
            )

        priority_rank = (
            f"CASE WHEN LOWER(CAST({_q(priority)} AS VARCHAR)) "
            "IN ('p0','critical','urgent') THEN 1 "
            f"WHEN LOWER(CAST({_q(priority)} AS VARCHAR)) IN ('p1','high') THEN 2 "
            f"WHEN LOWER(CAST({_q(priority)} AS VARCHAR)) IN ('p2','medium') THEN 3 "
            "ELSE 4 END"
        )

        sql = f"""
            WITH scored AS (
                SELECT {', '.join(select_parts)},
                       {priority_rank} AS priority_rank
                FROM {_q(tickets)}
                {open_filter}
            )
            SELECT *,
                CASE
                    WHEN age_hours IS NULL THEN 'UNKNOWN'
                    WHEN age_hours >= sla_target_hours THEN 'BREACHED'
                    WHEN age_hours >= sla_target_hours * {APPROACHING_THRESHOLD}
                        THEN 'APPROACHING'
                    ELSE 'WITHIN_SLA'
                END AS sla_state,
                ROUND(age_hours - sla_target_hours, 2) AS hours_over_sla
            FROM scored
            ORDER BY
                CASE
                    WHEN age_hours IS NULL THEN 2
                    WHEN age_hours >= sla_target_hours THEN 0
                    WHEN age_hours >= sla_target_hours * {APPROACHING_THRESHOLD}
                        THEN 1
                    ELSE 3
                END,
                priority_rank,
                age_hours DESC NULLS LAST
            LIMIT {int(limit)}
        """

        params = [reference] if created else []
        data = _rows(con.execute(sql, params))

        breached = [r for r in data if r.get("sla_state") == "BREACHED"]
        approaching = [r for r in data if r.get("sla_state") == "APPROACHING"]

        return {
            "status": "success",
            "reference_clock": reference.isoformat(),
            "sla_source": sla_source,
            "count": len(data),
            "breached_count": len(breached),
            "approaching_count": len(approaching),
            "data": data,
        }
    except duckdb.Error as exc:
        return {"status": "error", "error_message": str(exc)}
    finally:
        con.close()


# --------------------------------------------------------------------------
# Detector 3: systemic incident clustering
# --------------------------------------------------------------------------


def get_systemic_issue_clusters(
    user_context: UserContext, min_cluster_size: int = 2
) -> Dict[str, Any]:
    """Group tickets by issue signal to surface incidents spanning accounts.

    A cluster touching more than one account is the interesting signal -- that
    is a systemic problem rather than one customer's bad week -- so results are
    ordered by impacted accounts first.
    """
    _require_internal(user_context)
    reference = get_reference_now()

    try:
        con = _connect()
    except FileNotFoundError as exc:
        return _unavailable(str(exc))

    try:
        tables = _tables(con)
        tickets = _find_table(tables, "ticket", "case", "issue")
        if not tickets:
            return _unavailable("No tickets table found.", tables=tables)

        cols = _columns(con, tickets)
        # Deliberately no positional fallback: clustering on an arbitrary column
        # (an id, a free-text body) produces confident nonsense.
        category = _find_col(
            cols, "category", "issue_type", "issue_category", "type",
            "subject", "topic", "reason",
        )
        if not category:
            return _unavailable(
                f"No category/type/subject column in '{tickets}' to cluster on.",
                columns=sorted(cols.values()),
            )

        account = _find_col(cols, *db_session.ACCOUNT_COLUMN_CANDIDATES)
        status = _find_col(cols, "status", "state")

        impacted = (
            f"COUNT(DISTINCT {_q(account)})" if account else "CAST(NULL AS BIGINT)"
        )
        open_count = (
            f"SUM(CASE WHEN LOWER(CAST({_q(status)} AS VARCHAR)) "
            "NOT IN ('closed','resolved','cancelled','done') THEN 1 ELSE 0 END)"
            if status
            else "CAST(NULL AS BIGINT)"
        )

        sql = f"""
            SELECT
                {_q(category)} AS issue_pattern,
                COUNT(*) AS ticket_count,
                {impacted} AS impacted_accounts,
                {open_count} AS open_tickets
            FROM {_q(tickets)}
            WHERE {_q(category)} IS NOT NULL
            GROUP BY {_q(category)}
            HAVING COUNT(*) >= {int(min_cluster_size)}
            ORDER BY impacted_accounts DESC NULLS LAST, ticket_count DESC
        """
        data = _rows(con.execute(sql))

        for row in data:
            impacted_n = row.get("impacted_accounts")
            row["systemic"] = bool(impacted_n and impacted_n > 1)

        return {
            "status": "success",
            "reference_clock": reference.isoformat(),
            "clustered_on": category,
            "row_count": len(data),
            "systemic_count": sum(1 for r in data if r["systemic"]),
            "data": data,
        }
    except duckdb.Error as exc:
        return {"status": "error", "error_message": str(exc)}
    finally:
        con.close()


# --------------------------------------------------------------------------
# Dashboard roll-up
# --------------------------------------------------------------------------


def get_ops_overview(user_context: UserContext) -> Dict[str, Any]:
    """Headline KPIs plus all three detectors, for the dashboard."""
    _require_internal(user_context)

    carriers = get_carrier_delay_metrics(user_context)
    tickets = get_urgent_sla_tickets(user_context)
    clusters = get_systemic_issue_clusters(user_context)

    worst_carrier = None
    if carriers.get("status") == "success" and carriers.get("data"):
        top = carriers["data"][0]
        if top.get("late_pickup_pct"):
            worst_carrier = {
                "carrier": top.get("carrier"),
                "late_pickup_pct": top.get("late_pickup_pct"),
            }

    return {
        "status": "success",
        "reference_clock": get_reference_now().isoformat(),
        "kpis": {
            "sla_breached": tickets.get("breached_count", 0),
            "sla_approaching": tickets.get("approaching_count", 0),
            "systemic_clusters": clusters.get("systemic_count", 0),
            "worst_carrier": worst_carrier,
        },
        "carrier_delays": carriers,
        "urgent_tickets": tickets,
        "issue_clusters": clusters,
    }


# Phase 0 names retained.
sla_breach_watchlist = get_urgent_sla_tickets
carrier_delay_outliers = get_carrier_delay_metrics
complaint_clusters = get_systemic_issue_clusters
