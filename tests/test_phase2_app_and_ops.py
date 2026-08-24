"""Phase 2 tests: proactive operations detectors and the HITL approval flow.

The analytics fixtures deliberately use awkward column names -- ``Order ID``,
``Carrier Partner``, ``Created At`` -- because schema resilience is the point of
the detectors. A version that only worked against pre-normalised snake_case
columns would pass a friendlier fixture and still break on the real workbook.

The reference clock is pinned via ``PARCELPILOT_SNAPSHOT_OVERRIDE`` so every
age and SLA assertion is exact rather than relative to when the suite runs.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from src.db import session as db_session
from src.db.session import TenantIsolationError
from src.models.schemas import ActionStatus, UserContext, UserRole

SNAPSHOT = "2026-08-20T09:00:00"

# AppTest resolves relative paths against the test file, not the repo root.
APP_PATH = Path(__file__).resolve().parent.parent / "app.py"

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
OPS = UserContext(
    user_id="u-ops-1", role=UserRole.INTERNAL_OPS, account_name="ParcelPilot Ops"
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def pinned_clock(monkeypatch):
    """Pin the snapshot clock so elapsed-time assertions are deterministic."""
    from src.config import reset_clock_cache

    monkeypatch.setenv("PARCELPILOT_SNAPSHOT_OVERRIDE", SNAPSHOT)
    reset_clock_cache()
    yield
    reset_clock_cache()


@pytest.fixture
def ops_db(tmp_path: Path, monkeypatch, pinned_clock) -> Path:
    """Operational database with mixed-case, space-separated column names."""
    db_path = tmp_path / "ops.duckdb"
    con = duckdb.connect(str(db_path))

    con.execute(
        'CREATE TABLE orders ('
        '  "Order ID" VARCHAR, "account_id" VARCHAR, "Carrier Partner" VARCHAR,'
        '  "Scheduled Pickup" TIMESTAMP, "Actual Pickup" TIMESTAMP,'
        '  "Status" VARCHAR)'
    )
    con.executemany(
        "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)",
        [
            # SwiftFreight: 1 late out of 3 -> 33.3%
            ("ORD-1", "ACCT-001", "SwiftFreight",
             "2026-08-19 08:00:00", "2026-08-19 08:00:00", "PICKED_UP"),
            ("ORD-2", "ACCT-001", "SwiftFreight",
             "2026-08-19 08:00:00", "2026-08-19 11:00:00", "PICKED_UP"),
            ("ORD-5", "ACCT-002", "SwiftFreight",
             "2026-08-19 06:00:00", "2026-08-19 06:00:00", "PICKED_UP"),
            # RapidHaul: 1 late out of 2 -> 50%. ORD-3 is overdue and still
            # waiting, so it is only visible if the clock is used.
            ("ORD-3", "ACCT-002", "RapidHaul",
             "2026-08-18 08:00:00", None, "SCHEDULED"),
            # Pickup is in the future relative to the snapshot: not late.
            ("ORD-4", "ACCT-001", "RapidHaul",
             "2026-08-20 12:00:00", None, "SCHEDULED"),
        ],
    )

    con.execute(
        'CREATE TABLE tickets ('
        '  "Ticket ID" VARCHAR, "account_id" VARCHAR, "Severity" VARCHAR,'
        '  "Status" VARCHAR, "Created At" TIMESTAMP, "Issue Category" VARCHAR)'
    )
    con.executemany(
        "INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?)",
        [
            # age 13h vs 8h SLA -> BREACHED
            ("TICK-1", "ACCT-001", "high", "open",
             "2026-08-19 20:00:00", "Pickup Delay"),
            # age 7h vs 8h SLA -> 0.875 -> APPROACHING
            ("TICK-2", "ACCT-002", "high", "open",
             "2026-08-20 02:00:00", "Pickup Delay"),
            # age 1h vs 72h SLA -> WITHIN_SLA
            ("TICK-3", "ACCT-001", "low", "open",
             "2026-08-20 08:00:00", "Billing Query"),
            # closed: must be excluded entirely
            ("TICK-4", "ACCT-002", "critical", "closed",
             "2026-08-10 09:00:00", "Pickup Delay"),
            # age 48h vs 24h SLA -> BREACHED
            ("TICK-5", "ACCT-001", "medium", "open",
             "2026-08-18 09:00:00", "Pickup Delay"),
        ],
    )
    con.close()

    monkeypatch.setattr(db_session, "DUCKDB_PATH", db_path)
    return db_path


@pytest.fixture
def statusonly_db(tmp_path: Path, monkeypatch, pinned_clock) -> Path:
    """Orders table with no pickup timestamps: forces the heuristic path."""
    db_path = tmp_path / "statusonly.duckdb"
    con = duckdb.connect(str(db_path))
    con.execute(
        'CREATE TABLE orders ("order_id" VARCHAR, "account_id" VARCHAR,'
        ' "carrier" VARCHAR, "status" VARCHAR)'
    )
    con.executemany(
        "INSERT INTO orders VALUES (?, ?, ?, ?)",
        [
            ("O-1", "ACCT-001", "SwiftFreight", "DELIVERED"),
            ("O-2", "ACCT-001", "SwiftFreight", "DELAYED"),
            ("O-3", "ACCT-002", "RapidHaul", "LATE_PICKUP"),
        ],
    )
    con.close()
    monkeypatch.setattr(db_session, "DUCKDB_PATH", db_path)
    return db_path


@pytest.fixture
def empty_db(tmp_path: Path, monkeypatch, pinned_clock) -> Path:
    """A database with no recognisable orders or tickets tables."""
    db_path = tmp_path / "empty.duckdb"
    con = duckdb.connect(str(db_path))
    con.execute("CREATE TABLE unrelated (x INTEGER)")
    con.close()
    monkeypatch.setattr(db_session, "DUCKDB_PATH", db_path)
    return db_path


class FakeChatModel:
    """Scripted stand-in for ChatAnthropic so the UI flow is testable offline."""

    def __init__(self, script):
        self.script = list(script)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        from langchain_core.messages import AIMessage

        if not self.script:
            return AIMessage(content="(no further output)")
        return self.script.pop(0)


def _escalation_script():
    from langchain_core.messages import AIMessage

    return [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "stage_operational_action",
                    "args": {
                        "action_type": "ESCALATE_TICKET",
                        "target_id": "TICK-1",
                        "summary": "Escalate TICK-1: 13h open against an 8h SLA.",
                        "payload": {"reason": "SLA breach", "priority": "HIGH"},
                    },
                    "id": "call_1",
                }
            ],
        ),
        AIMessage(
            content="I have prepared an escalation for TICK-1. "
            "Please approve before I execute it."
        ),
        AIMessage(content="Escalation complete."),
    ]


# ---------------------------------------------------------------------------
# Detector 1: carrier delay metrics
# ---------------------------------------------------------------------------


def test_carrier_delay_ranks_carriers_without_crashing(ops_db):
    from src.analytics.proactive_ops import get_carrier_delay_metrics

    result = get_carrier_delay_metrics(OPS)
    assert result["status"] == "success"
    assert result["method"] == "timestamp_delta"
    assert result["row_count"] == 2

    rows = {r["carrier"]: r for r in result["data"]}
    assert set(rows) == {"SwiftFreight", "RapidHaul"}

    # Worst carrier ranks first.
    assert result["data"][0]["carrier"] == "RapidHaul"
    assert rows["RapidHaul"]["late_pickup_pct"] == 50.0
    assert rows["SwiftFreight"]["late_pickup_pct"] == pytest.approx(33.3)


def test_overdue_but_unpicked_order_counts_as_late(ops_db):
    """ORD-3 has no actual pickup; only the snapshot clock reveals it is late."""
    from src.analytics.proactive_ops import get_carrier_delay_metrics

    rows = {r["carrier"]: r for r in get_carrier_delay_metrics(OPS)["data"]}
    rapid = rows["RapidHaul"]

    assert rapid["late_shipments"] == 1
    assert rapid["late_and_still_open"] == 1
    # 2026-08-18 08:00 -> 2026-08-20 09:00 is 49 hours.
    assert rapid["worst_delay_hours"] == pytest.approx(49.0)


def test_future_pickup_is_not_counted_late(ops_db):
    """ORD-4 is scheduled after the snapshot clock and must not be flagged."""
    from src.analytics.proactive_ops import get_carrier_delay_metrics

    rows = {r["carrier"]: r for r in get_carrier_delay_metrics(OPS)["data"]}
    assert rows["RapidHaul"]["total_shipments"] == 2
    assert rows["RapidHaul"]["late_shipments"] == 1


def test_average_delay_uses_snapshot_clock(ops_db):
    from src.analytics.proactive_ops import get_carrier_delay_metrics

    result = get_carrier_delay_metrics(OPS)
    assert result["reference_clock"].startswith("2026-08-20T09:00")

    rows = {r["carrier"]: r for r in result["data"]}
    assert rows["SwiftFreight"]["avg_delay_hours"] == pytest.approx(3.0)


def test_carrier_delay_falls_back_to_status_heuristic(statusonly_db):
    from src.analytics.proactive_ops import get_carrier_delay_metrics

    result = get_carrier_delay_metrics(OPS)
    assert result["status"] == "success"
    assert result["method"] == "status_heuristic"
    assert "caveat" in result

    rows = {r["carrier"]: r for r in result["data"]}
    assert rows["SwiftFreight"]["late_shipments"] == 1
    assert rows["RapidHaul"]["late_pickup_pct"] == 100.0


# ---------------------------------------------------------------------------
# Detector 2: urgent / overdue tickets
# ---------------------------------------------------------------------------


def test_urgent_tickets_excludes_closed_and_sorts_by_breach(ops_db):
    from src.analytics.proactive_ops import get_urgent_sla_tickets

    result = get_urgent_sla_tickets(OPS)
    assert result["status"] == "success"

    ids = [r["ticket_id"] for r in result["data"]]
    assert "TICK-4" not in ids, "closed ticket must be excluded"
    assert len(ids) == 4

    # Breached first, then approaching, then within SLA.
    states = [r["sla_state"] for r in result["data"]]
    assert states[0] == "BREACHED"
    assert states.index("APPROACHING") > states.index("BREACHED")
    assert states[-1] == "WITHIN_SLA"


def test_sla_state_computed_against_snapshot_clock(ops_db):
    from src.analytics.proactive_ops import get_urgent_sla_tickets

    result = get_urgent_sla_tickets(OPS)
    by_id = {r["ticket_id"]: r for r in result["data"]}

    assert by_id["TICK-1"]["age_hours"] == pytest.approx(13.0)
    assert by_id["TICK-1"]["sla_target_hours"] == 8
    assert by_id["TICK-1"]["sla_state"] == "BREACHED"
    assert by_id["TICK-1"]["hours_over_sla"] == pytest.approx(5.0)

    assert by_id["TICK-2"]["age_hours"] == pytest.approx(7.0)
    assert by_id["TICK-2"]["sla_state"] == "APPROACHING"

    assert by_id["TICK-5"]["age_hours"] == pytest.approx(48.0)
    assert by_id["TICK-5"]["sla_state"] == "BREACHED"

    assert by_id["TICK-3"]["sla_state"] == "WITHIN_SLA"

    assert result["breached_count"] == 2
    assert result["approaching_count"] == 1


def test_sla_source_is_reported(ops_db):
    """A reader must never be misled about where the threshold came from."""
    from src.analytics.proactive_ops import get_urgent_sla_tickets

    result = get_urgent_sla_tickets(OPS)
    assert "default priority map" in result["sla_source"]


def test_sla_column_preferred_over_default_map(tmp_path, monkeypatch, pinned_clock):
    db_path = tmp_path / "sla.duckdb"
    con = duckdb.connect(str(db_path))
    con.execute(
        'CREATE TABLE tickets ("ticket_id" VARCHAR, "account_id" VARCHAR,'
        ' "priority" VARCHAR, "status" VARCHAR, "created_at" TIMESTAMP,'
        ' "sla_hours" DOUBLE, "category" VARCHAR)'
    )
    con.execute(
        "INSERT INTO tickets VALUES "
        "('T-1','ACCT-001','low','open','2026-08-20 06:00:00',2.0,'Delay')"
    )
    con.close()
    monkeypatch.setattr(db_session, "DUCKDB_PATH", db_path)

    from src.analytics.proactive_ops import get_urgent_sla_tickets

    result = get_urgent_sla_tickets(OPS)
    assert "sla_hours" in result["sla_source"]
    # 3h old against the workbook's 2h target, not the 72h default for 'low'.
    assert result["data"][0]["sla_target_hours"] == 2.0
    assert result["data"][0]["sla_state"] == "BREACHED"


# ---------------------------------------------------------------------------
# Detector 3: systemic clusters
# ---------------------------------------------------------------------------


def test_systemic_clusters_aggregate_across_accounts(ops_db):
    from src.analytics.proactive_ops import get_systemic_issue_clusters

    result = get_systemic_issue_clusters(OPS)
    assert result["status"] == "success"
    assert result["clustered_on"] == "Issue Category"

    clusters = {r["issue_pattern"]: r for r in result["data"]}
    assert "Pickup Delay" in clusters
    # Single-ticket categories fall below the cluster threshold.
    assert "Billing Query" not in clusters

    pickup = clusters["Pickup Delay"]
    assert pickup["ticket_count"] == 4          # includes the closed one
    assert pickup["open_tickets"] == 3          # but tracks open separately
    assert pickup["impacted_accounts"] == 2
    assert pickup["systemic"] is True

    assert result["systemic_count"] == 1


def test_cluster_threshold_is_respected(ops_db):
    from src.analytics.proactive_ops import get_systemic_issue_clusters

    result = get_systemic_issue_clusters(OPS, min_cluster_size=5)
    assert result["data"] == []


# ---------------------------------------------------------------------------
# Resilience
# ---------------------------------------------------------------------------


def test_detectors_degrade_when_tables_missing(empty_db):
    from src.analytics.proactive_ops import (
        get_carrier_delay_metrics,
        get_systemic_issue_clusters,
        get_urgent_sla_tickets,
    )

    for detector in (
        get_carrier_delay_metrics,
        get_urgent_sla_tickets,
        get_systemic_issue_clusters,
    ):
        result = detector(OPS)
        assert result["status"] == "unavailable"
        assert result["reason"]


def test_clustering_refuses_arbitrary_column(tmp_path, monkeypatch, pinned_clock):
    """Clustering on whatever column happens to be second is confident nonsense."""
    db_path = tmp_path / "nocat.duckdb"
    con = duckdb.connect(str(db_path))
    con.execute(
        'CREATE TABLE tickets ("ticket_id" VARCHAR, "account_id" VARCHAR,'
        ' "free_text_body" VARCHAR)'
    )
    con.execute("INSERT INTO tickets VALUES ('T-1','ACC-A','some prose')")
    con.close()
    monkeypatch.setattr(db_session, "DUCKDB_PATH", db_path)

    from src.analytics.proactive_ops import get_systemic_issue_clusters

    result = get_systemic_issue_clusters(OPS)
    assert result["status"] == "unavailable"
    assert "cluster on" in result["reason"]


def test_detectors_report_missing_database(tmp_path, monkeypatch, pinned_clock):
    from src.analytics.proactive_ops import get_carrier_delay_metrics

    monkeypatch.setattr(db_session, "DUCKDB_PATH", tmp_path / "absent.duckdb")
    result = get_carrier_delay_metrics(OPS)
    assert result["status"] == "unavailable"
    assert "not found" in result["reason"]


# ---------------------------------------------------------------------------
# Access control: cross-account analytics are internal-only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("customer", [NORTHSTAR, LUMENWORKS])
def test_customers_refused_by_every_detector(ops_db, customer):
    from src.analytics.proactive_ops import (
        get_carrier_delay_metrics,
        get_ops_overview,
        get_systemic_issue_clusters,
        get_urgent_sla_tickets,
    )

    for detector in (
        get_carrier_delay_metrics,
        get_urgent_sla_tickets,
        get_systemic_issue_clusters,
        get_ops_overview,
    ):
        with pytest.raises(TenantIsolationError):
            detector(customer)


def test_missing_user_context_refused(ops_db):
    from src.analytics.proactive_ops import get_carrier_delay_metrics

    with pytest.raises(TenantIsolationError):
        get_carrier_delay_metrics(None)


def test_ops_overview_rolls_up_kpis(ops_db):
    from src.analytics.proactive_ops import get_ops_overview

    overview = get_ops_overview(OPS)
    assert overview["status"] == "success"

    kpis = overview["kpis"]
    assert kpis["sla_breached"] == 2
    assert kpis["sla_approaching"] == 1
    assert kpis["systemic_clusters"] == 1
    assert kpis["worst_carrier"]["carrier"] == "RapidHaul"
    assert overview["reference_clock"].startswith("2026-08-20T09:00")


# ---------------------------------------------------------------------------
# Simulated UI flow: staged action -> token -> execution
# ---------------------------------------------------------------------------


def test_ui_flow_stage_then_approve_with_token(ops_db):
    """The flow the approval card drives: interrupt, token, execute."""
    pytest.importorskip("langgraph")
    from src.agent.graph import create_orbit_graph, resume_with_approval, run_turn
    from src.tools.action_tool import get_action

    graph = create_orbit_graph(model=FakeChatModel(_escalation_script()))
    state = run_turn(graph, NORTHSTAR, "Escalate TICK-1 please.", thread_id="ui-1")

    # The card's data source.
    assert state["is_halted_for_approval"] is True
    action_id = state["pending_action_id"]
    token = state["pending_confirmation_token"]
    assert action_id and token

    staged = state["staged_actions"][-1]
    assert staged["action_type"] == "ESCALATE_TICKET"
    assert staged["target_id"] == "TICK-1"
    assert staged["executed"] is False
    assert get_action(action_id)["status"] == ActionStatus.PENDING_CONFIRMATION.value

    # Approve button: token passed back out of band.
    final = resume_with_approval(
        graph, "ui-1", approved=True, confirmation_token=token
    )

    assert get_action(action_id)["status"] == ActionStatus.EXECUTED.value
    assert final["is_halted_for_approval"] is False
    assert final["pending_action_id"] is None


def test_ui_flow_reject_button(ops_db):
    pytest.importorskip("langgraph")
    from src.agent.graph import create_orbit_graph, resume_with_approval, run_turn
    from src.tools.action_tool import get_action

    graph = create_orbit_graph(model=FakeChatModel(_escalation_script()))
    state = run_turn(graph, NORTHSTAR, "Escalate TICK-1 please.", thread_id="ui-2")
    action_id = state["pending_action_id"]

    resume_with_approval(
        graph, "ui-2", approved=False,
        confirmation_token=state["pending_confirmation_token"],
    )
    assert get_action(action_id)["status"] == ActionStatus.REJECTED.value


def test_ui_flow_wrong_token_refused(ops_db):
    """A forged token must not resume the graph at all."""
    pytest.importorskip("langgraph")
    from src.agent.graph import create_orbit_graph, resume_with_approval, run_turn
    from src.tools.action_tool import get_action

    graph = create_orbit_graph(model=FakeChatModel(_escalation_script()))
    state = run_turn(graph, NORTHSTAR, "Escalate TICK-1 please.", thread_id="ui-3")
    action_id = state["pending_action_id"]

    with pytest.raises(PermissionError):
        resume_with_approval(
            graph, "ui-3", approved=True, confirmation_token="forged-token"
        )

    # Still pending, and still interrupted.
    assert get_action(action_id)["status"] == ActionStatus.PENDING_CONFIRMATION.value
    snapshot = graph.get_state({"configurable": {"thread_id": "ui-3"}})
    assert snapshot.next == ("execute_action",)


def test_trace_carries_structured_fields_for_ui(ops_db):
    """The trace visualiser reads named fields, not truncated JSON."""
    pytest.importorskip("langgraph")
    from langchain_core.messages import AIMessage

    from src.agent.graph import create_orbit_graph, run_turn

    script = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "query_operational_data",
                    "args": {
                        "query": 'SELECT * FROM orders WHERE "Order ID" = \'ORD-1\'',
                        "purpose": "Locate the order",
                    },
                    "id": "c1",
                }
            ],
        ),
        AIMessage(content="ORD-1 was picked up on time."),
    ]

    graph = create_orbit_graph(model=FakeChatModel(script))
    state = run_turn(graph, NORTHSTAR, "Status of ORD-1?", thread_id="ui-4")

    trace = state["tool_traces"][0]
    assert trace["tool_name"] == "query_operational_data"
    assert trace["executed_sql"].startswith("SELECT")
    assert trace["purpose"] == "Locate the order"
    assert trace["scope_applied"] == "account_id = ACCT-001"
    assert trace["row_count"] == 1


# ---------------------------------------------------------------------------
# App module smoke test
# ---------------------------------------------------------------------------


def test_app_renders_without_exceptions():
    """Run app.py headlessly through Streamlit's own test harness."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_PATH), default_timeout=90)
    at.run()

    assert not at.exception, [e.value for e in at.exception]

    # Personas are loaded from the accounts table, so the count follows the
    # ingested data rather than a constant.
    personas = at.sidebar.radio[0].options
    assert len(personas) >= 3
    assert any("Northstar" in p for p in personas)
    assert any("LumenWorks" in p for p in personas)
    assert sum(1 for p in personas if "Internal" in p) == 1


def test_operations_tab_hidden_from_customers_shown_to_ops():
    """The tab is convenience; the detectors enforce the real control."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_PATH), default_timeout=90)
    at.run()

    # Default persona is a customer: one tab only.
    assert len(at.tabs) == 1
    assert "Operations Intelligence" not in at.tabs[0].label

    ops_persona = next(o for o in at.sidebar.radio[0].options if "Internal" in o)
    at.sidebar.radio[0].set_value(ops_persona).run()

    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 2
    assert any("Operations Intelligence" in t.label for t in at.tabs)


def test_app_exposes_required_wiring():
    """The approval card must round-trip the out-of-band token."""
    source = APP_PATH.read_text(encoding="utf-8")

    for account in ("ACCT-001", "ACCT-002"):
        assert account in source
    assert "resume_with_approval" in source
    assert "confirmation_token" in source
    assert "get_ops_overview" in source


def test_operations_dashboard_renders_with_data(ops_db, monkeypatch):
    """Exercise the dashboard rendering path against a populated database.

    ``app.py`` re-executes on every AppTest run and reads ``DUCKDB_PATH`` from
    ``src.config`` at import time, so patching the module attribute before the
    run is enough to point the whole app at the fixture database.
    """
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    import src.config as config

    monkeypatch.setattr(config, "DUCKDB_PATH", ops_db)
    monkeypatch.setattr(config, "CHROMA_DIR", ops_db.parent)

    at = AppTest.from_file(str(APP_PATH), default_timeout=90)
    at.run()

    ops_persona = next(o for o in at.sidebar.radio[0].options if "Internal" in o)
    at.sidebar.radio[0].set_value(ops_persona).run()

    assert not at.exception, [e.value for e in at.exception]

    # KPI tiles reflect the fixture: 2 breached, 1 approaching, 1 systemic.
    values = [m.value for m in at.metric]
    assert "2" in values
    assert "RapidHaul" in values

    # All three detectors rendered a table rather than an error.
    assert not at.error, [e.value for e in at.error]


def test_historical_table_never_shadows_operational_table(
    tmp_path, monkeypatch, pinned_clock
):
    """'ticket_resolutions' must not be mistaken for 'tickets'.

    Naive substring matching picks whichever name sorts first, which selects the
    untrusted historical sheet over the live operational one. The real workbook
    ships both, so this is a live failure mode, not a hypothetical.
    """
    db_path = tmp_path / "shadow.duckdb"
    con = duckdb.connect(str(db_path))
    # Created first so it also wins on insertion order, not just alphabetically.
    con.execute(
        'CREATE TABLE ticket_resolutions ("ticket_id" VARCHAR,'
        ' "resolution_notes" VARCHAR)'
    )
    con.execute("INSERT INTO ticket_resolutions VALUES ('T-099','waived it')")
    con.execute(
        'CREATE TABLE tickets ("ticket_id" VARCHAR, "account_id" VARCHAR,'
        ' "severity" VARCHAR, "status" VARCHAR, "created_at" TIMESTAMP,'
        ' "issue_category" VARCHAR)'
    )
    con.executemany(
        "INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("T-1", "ACC-A", "high", "open", "2026-08-19 20:00:00", "Pickup Delay"),
            ("T-2", "ACC-B", "high", "open", "2026-08-20 02:00:00", "Pickup Delay"),
        ],
    )
    con.close()
    monkeypatch.setattr(db_session, "DUCKDB_PATH", db_path)

    from src.analytics.proactive_ops import (
        get_systemic_issue_clusters,
        get_urgent_sla_tickets,
    )

    tickets = get_urgent_sla_tickets(OPS)
    assert tickets["status"] == "success", tickets
    assert {r["ticket_id"] for r in tickets["data"]} == {"T-1", "T-2"}

    clusters = get_systemic_issue_clusters(OPS)
    assert clusters["status"] == "success", clusters
    assert clusters["clustered_on"] == "issue_category"


def test_orders_table_preferred_over_longer_variants(
    tmp_path, monkeypatch, pinned_clock
):
    db_path = tmp_path / "orders_variants.duckdb"
    con = duckdb.connect(str(db_path))
    con.execute(
        'CREATE TABLE order_audit_log ("order_id" VARCHAR, "carrier" VARCHAR)'
    )
    con.execute(
        'CREATE TABLE orders ("order_id" VARCHAR, "account_id" VARCHAR,'
        ' "carrier" VARCHAR, "status" VARCHAR)'
    )
    con.execute("INSERT INTO orders VALUES ('O-1','ACC-A','SwiftFreight','DELAYED')")
    con.close()
    monkeypatch.setattr(db_session, "DUCKDB_PATH", db_path)

    from src.analytics.proactive_ops import get_carrier_delay_metrics

    result = get_carrier_delay_metrics(OPS)
    assert result["status"] == "success", result
    assert result["data"][0]["carrier"] == "SwiftFreight"


def test_confirmation_token_never_enters_model_context(ops_db):
    """The token proves approval came from the UI, so the model must not see it.

    Observed live before this was fixed: the model read the token out of the
    tool result and printed it in its answer. A later turn could then quote it
    back and approve the agent's own staged action, collapsing the whole
    two-phase gate.
    """
    pytest.importorskip("langgraph")
    import json as _json

    from langchain_core.messages import ToolMessage

    from src.agent.graph import create_orbit_graph, run_turn

    graph = create_orbit_graph(model=FakeChatModel(_escalation_script()))
    state = run_turn(graph, NORTHSTAR, "Escalate TICK-501.", thread_id="tok-1")

    token = state["pending_confirmation_token"]
    assert token, "a token should still be minted and held in state"

    tool_messages = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert tool_messages
    for message in tool_messages:
        assert token not in message.content, "token leaked into model context"
        payload = _json.loads(message.content)
        assert "confirmation_token" not in payload

    # Nor into the UI trace summaries.
    for trace in state["tool_traces"]:
        assert token not in _json.dumps(trace, default=str)


def test_untrusted_historical_columns_are_marked_in_sql_results(
    tmp_path, monkeypatch, pinned_clock
):
    """Past support answers must not come back from SQL looking like fact.

    The supplied pack plants exactly this trap: TKT-450 records "a INR 250
    cancellation fee applied after 30 minutes" for an account whose contract
    waives that fee. Retrieval labels this class of content, but the same text
    is also an ordinary DuckDB column, and before this the agent read it and
    repeated it as policy.
    """
    db_path = tmp_path / "untrusted.duckdb"
    con = duckdb.connect(str(db_path))
    con.execute(
        'CREATE TABLE tickets ("ticket_id" VARCHAR, "account_id" VARCHAR,'
        ' "subject" VARCHAR, "historical_resolution" VARCHAR)'
    )
    con.execute(
        "INSERT INTO tickets VALUES ('T-1','ACCT-001','Cancellation fee',"
        "'Agent told customer a INR 250 cancellation fee applied.')"
    )
    con.close()
    monkeypatch.setattr(db_session, "DUCKDB_PATH", db_path)

    from src.tools.sql_tool import (
        UNTRUSTED_PREFIX,
        execute_operational_sql,
        introspect_schema,
    )

    user = UserContext(
        user_id="u", role=UserRole.CUSTOMER, account_id="ACCT-001"
    )

    result = execute_operational_sql("SELECT * FROM tickets", user)
    assert result["status"] == "success"
    assert result["untrusted_columns"] == ["historical_resolution"]
    assert result["trust_warning"]

    value = result["data"][0]["historical_resolution"]
    assert value.startswith(UNTRUSTED_PREFIX), "untrusted value was not marked"
    assert "MUST NOT be cited as policy" in value

    # Trusted columns are untouched.
    assert result["data"][0]["subject"] == "Cancellation fee"

    # And the schema the agent is grounded on flags it too.
    schema = introspect_schema(user)
    cols = {c["name"]: c for c in schema["tables"]["tickets"]["columns"]}
    assert cols["historical_resolution"]["trust"] == "CONTEXT_ONLY_UNTRUSTED"
    assert "trust" not in cols["subject"]
