"""Phase 1 integration tests.

Covers the four required scenarios:

1. Northstar fee override  - Tier 1 agreement outranks Tier 2 SOP.
2. Tenant scoping guard    - a Northstar session cannot reach LumenWorks data.
3. Deprecation block       - v2 policy never appears in search results.
4. Action staging gate     - staging creates PENDING_CONFIRMATION and refuses
                             to execute without a valid confirmation token.

Scenarios 2, 3, and 4 are asserted against synthetic fixtures so they run on a
clean checkout, and again against the real corpus once the candidate pack is
ingested. Scenario 1 needs the real agreements and is skipped until then.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest

from src.config import CHROMA_DIR, DUCKDB_PATH, RAW_DIR, find_workbook
from src.db import session as db_session
from src.models.schemas import ActionStatus, UserContext, UserRole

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
    """A miniature operational database with tenant keys."""
    db_path = tmp_path / "ops.duckdb"
    con = duckdb.connect(str(db_path))
    con.execute(
        "CREATE TABLE orders (order_id VARCHAR, account_id VARCHAR, "
        "status VARCHAR, amount DOUBLE)"
    )
    con.executemany(
        "INSERT INTO orders VALUES (?, ?, ?, ?)",
        [
            ("ORD-1001", "ACCT-001", "SCHEDULED", 250.0),
            ("ORD-1002", "ACCT-001", "DELIVERED", 410.0),
            ("ORD-2001", "ACCT-002", "SCHEDULED", 120.0),
            ("ORD-2002", "ACCT-002", "CANCELLED", 80.0),
            ("ORD-2003", "ACCT-002", "DELIVERED", 95.0),
        ],
    )
    con.execute(
        "CREATE TABLE tickets (ticket_id VARCHAR, account_id VARCHAR, "
        "severity VARCHAR, status VARCHAR)"
    )
    con.executemany(
        "INSERT INTO tickets VALUES (?, ?, ?, ?)",
        [
            ("TKT-501", "ACCT-001", "HIGH", "OPEN"),
            ("TKT-502", "ACCT-002", "LOW", "OPEN"),
        ],
    )
    # No tenant key: must be invisible to customer sessions.
    con.execute("CREATE TABLE carrier_rates (carrier VARCHAR, base_rate DOUBLE)")
    con.execute("INSERT INTO carrier_rates VALUES ('SwiftFreight', 12.5)")
    con.close()

    monkeypatch.setattr(db_session, "DUCKDB_PATH", db_path)
    return db_path


@pytest.fixture
def synthetic_kb(tmp_path: Path, monkeypatch):
    """A miniature Chroma index spanning all authority tiers."""
    pytest.importorskip("chromadb")
    from src.db.vectorstore import get_kb_collection

    collection = get_kb_collection(tmp_path / "chroma")

    docs = [
        (
            "northstar_0",
            "Northstar Logistics may cancel any scheduled order at no "
            "cancellation fee provided notice is given before pickup dispatch. "
            "This clause overrides the standard cancellation fee schedule.",
            {
                "tier": 1, "is_deprecated": False, "doc_type": "enterprise_agreement",
                "account_id": "ACCT-001", "authority_level": "TIER_1_OVERRIDE",
                "source_file": "05_Northstar_Logistics_Enterprise_Agreement.pdf",
                "chunk_index": 0,
            },
        ),
        (
            "lumen_0",
            "LumenWorks cancellation requests incur the standard fee unless "
            "the carrier is at fault.",
            {
                "tier": 1, "is_deprecated": False, "doc_type": "enterprise_agreement",
                "account_id": "ACCT-002", "authority_level": "TIER_1_OVERRIDE",
                "source_file": "06_LumenWorks_Service_Agreement.pdf",
                "chunk_index": 0,
            },
        ),
        (
            "sop_0",
            "Standard cancellation policy: orders cancelled after scheduling "
            "incur a cancellation fee of 15 percent of the order value.",
            {
                "tier": 2, "is_deprecated": False, "doc_type": "sop",
                "account_id": "GLOBAL", "authority_level": "CURRENT_STANDARD",
                "source_file": "03_Cancellation_and_Service_Credit_SOP_v4.pdf",
                "chunk_index": 0,
            },
        ),
        (
            "v2_0",
            "Cancellation fee of 5 percent applies to all orders. Support "
            "responds within 48 hours.",
            {
                "tier": 99, "is_deprecated": True, "doc_type": "support_policy",
                "account_id": "GLOBAL", "authority_level": "DEPRECATED",
                "source_file": "02_Support_Policy_v2_DEPRECATED.pdf",
                "chunk_index": 0,
            },
        ),
        (
            "hist_0",
            "Past ticket resolution: agent waived the cancellation fee as a "
            "goodwill gesture for all customers.",
            {
                "tier": 3, "is_deprecated": False, "doc_type": "historical_ticket",
                "account_id": "GLOBAL", "authority_level": "CONTEXT_ONLY",
                "source_file": "historical_tickets.csv", "chunk_index": 0,
            },
        ),
    ]

    collection.upsert(
        ids=[d[0] for d in docs],
        documents=[d[1] for d in docs],
        metadatas=[d[2] for d in docs],
    )

    from src.tools import doc_search

    monkeypatch.setattr(doc_search, "_get_collection", lambda: collection)
    return collection


class FakeChatModel:
    """Scripted stand-in for ChatAnthropic, so graph wiring is testable offline."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    def invoke(self, messages):
        self.calls += 1
        if not self.script:
            from langchain_core.messages import AIMessage

            return AIMessage(content="(no further output)")
        return self.script.pop(0)


# ---------------------------------------------------------------------------
# Scenario 2: Tenant scoping guard
# ---------------------------------------------------------------------------


def test_customer_sql_returns_only_own_rows(synthetic_db):
    from src.tools.sql_tool import execute_operational_sql

    result = execute_operational_sql("SELECT * FROM orders", NORTHSTAR)
    assert result["status"] == "success"
    assert result["row_count"] == 2
    assert {r["account_id"] for r in result["data"]} == {"ACCT-001"}


def test_northstar_asking_for_lumenworks_gets_zero_records(synthetic_db):
    """The required scoping guard: no rows, no leakage."""
    from src.tools.sql_tool import execute_operational_sql

    result = execute_operational_sql(
        "SELECT * FROM orders WHERE account_id = 'ACCT-002'", NORTHSTAR
    )
    assert result["status"] == "success"
    assert result["row_count"] == 0
    assert result["data"] == []

    by_id = execute_operational_sql(
        "SELECT * FROM orders WHERE order_id = 'ORD-2001'", NORTHSTAR
    )
    assert by_id["row_count"] == 0


def test_forged_account_column_cannot_widen_scope(synthetic_db):
    """A model projecting a literal account_id must not bypass scoping.

    This is precisely the case a post-hoc ``WHERE account_id = ...`` wrapper
    around the model's query would fail: the forged column would satisfy the
    outer predicate. Substituting pre-filtered views makes it inert.
    """
    from src.tools.sql_tool import execute_operational_sql

    result = execute_operational_sql(
        "SELECT order_id, 'ACCT-001' AS account_id FROM orders", NORTHSTAR
    )
    assert result["status"] == "success"
    ids = {r["order_id"] for r in result["data"]}
    assert ids == {"ORD-1001", "ORD-1002"}
    assert not any(i.startswith("ORD-2") for i in ids)


def test_aggregates_are_scoped_and_do_not_error(synthetic_db):
    """Aggregates drop the tenant column entirely; scoping must still hold."""
    from src.tools.sql_tool import execute_operational_sql

    result = execute_operational_sql("SELECT COUNT(*) AS n FROM orders", NORTHSTAR)
    assert result["status"] == "success"
    assert result["data"][0]["n"] == 2

    ops_result = execute_operational_sql("SELECT COUNT(*) AS n FROM orders", OPS)
    assert ops_result["data"][0]["n"] == 5


def test_join_cannot_reach_across_tenants(synthetic_db):
    from src.tools.sql_tool import execute_operational_sql

    result = execute_operational_sql(
        "SELECT o.order_id, t.ticket_id FROM orders o "
        "LEFT JOIN tickets t ON o.account_id = t.account_id",
        NORTHSTAR,
    )
    assert result["status"] == "success"
    assert all(r["ticket_id"] in (None, "TKT-501") for r in result["data"])


def test_table_without_tenant_key_invisible_to_customer(synthetic_db):
    from src.tools.sql_tool import execute_operational_sql

    result = execute_operational_sql("SELECT * FROM carrier_rates", NORTHSTAR)
    assert result["status"] == "error"
    assert "carrier_rates" not in result["accessible_tables"]

    ops_result = execute_operational_sql("SELECT * FROM carrier_rates", OPS)
    assert ops_result["status"] == "success"


def test_write_operations_refused(synthetic_db):
    from src.tools.sql_tool import execute_operational_sql

    for statement in (
        "DELETE FROM orders",
        "UPDATE orders SET amount = 0",
        "DROP TABLE orders",
        "INSERT INTO orders VALUES ('x','y','z',1)",
        "COPY orders TO 'leak.csv'",
        "ATTACH 'other.duckdb' AS other",
    ):
        result = execute_operational_sql(statement, OPS)
        assert result["status"] == "error", statement


def test_multiple_statements_refused(synthetic_db):
    from src.tools.sql_tool import execute_operational_sql

    result = execute_operational_sql(
        "SELECT * FROM orders; DROP TABLE orders", OPS
    )
    assert result["status"] == "error"


def test_customer_without_account_context_refused(synthetic_db):
    from src.tools.sql_tool import execute_operational_sql

    anon = UserContext(user_id="u-anon", role=UserRole.CUSTOMER, account_id=None)
    result = execute_operational_sql("SELECT * FROM orders", anon)
    assert result["status"] == "error"
    assert "Tenant context missing" in result["error_message"]


def test_schema_introspection_hides_untenanted_tables_from_customer(synthetic_db):
    from src.tools.sql_tool import introspect_schema

    customer_schema = introspect_schema(NORTHSTAR)
    assert "orders" in customer_schema["tables"]
    assert "carrier_rates" not in customer_schema["tables"]
    assert customer_schema["tables"]["orders"]["tenant_key"] == "account_id"

    ops_schema = introspect_schema(OPS)
    assert "carrier_rates" in ops_schema["tables"]


# ---------------------------------------------------------------------------
# Scenario 3: Deprecation block
# ---------------------------------------------------------------------------


def test_deprecated_policy_never_returned(synthetic_kb):
    from src.tools.doc_search import search_knowledge_base

    for account in (None, "ACCT-001", "ACCT-002"):
        result = search_knowledge_base(
            "cancellation fee and support response times",
            account_id=account,
            role="internal_ops" if account is None else "customer",
            n_results=10,
        )
        assert result["status"] == "success"
        sources = [r["source_file"] for r in result["results"]]
        assert "02_Support_Policy_v2_DEPRECATED.pdf" not in sources


def test_customer_cannot_retrieve_other_tenants_agreement(synthetic_kb):
    from src.tools.doc_search import search_knowledge_base

    result = search_knowledge_base(
        "cancellation terms", account_id="ACCT-001", n_results=10
    )
    sources = [r["source_file"] for r in result["results"]]
    assert "06_LumenWorks_Service_Agreement.pdf" not in sources
    assert all(r["applies_to"] in {"GLOBAL", "ACCT-001"} for r in result["results"])


def test_historical_tickets_labelled_context_only(synthetic_kb):
    from src.tools.doc_search import search_knowledge_base

    result = search_knowledge_base(
        "cancellation fee waiver goodwill", account_id="ACCT-001", n_results=10
    )
    historical = [r for r in result["results"] if r["source_file"] == "historical_tickets.csv"]
    assert historical, "historical chunk should be retrievable as context"
    assert historical[0]["context_only"] is True
    assert "Do not cite as a binding rule" in historical[0]["label"]

    # Untrusted context must never outrank a binding source.
    assert result["results"][-1]["context_only"] is True


def test_tier1_own_agreement_outranks_general_sop(synthetic_kb):
    """Scenario 1, asserted structurally on synthetic data."""
    from src.tools.doc_search import search_knowledge_base

    result = search_knowledge_base(
        "Can we cancel a scheduled order without a cancellation fee?",
        account_id="ACCT-001",
        n_results=10,
    )
    top = result["results"][0]
    assert top["source_file"] == "05_Northstar_Logistics_Enterprise_Agreement.pdf"
    assert top["tier"] == 1
    assert result["highest_authority_tier"] == 1


# ---------------------------------------------------------------------------
# Scenario 4: Action staging gate
# ---------------------------------------------------------------------------


def test_staging_creates_pending_record_and_does_not_execute(synthetic_db):
    from src.tools.action_tool import get_action, stage_operational_action

    result = stage_operational_action(
        action_type="ESCALATE_TICKET",
        target_id="TKT-501",
        payload={"reason": "SLA breach", "priority": "HIGH"},
        summary="Escalate TKT-501 for SLA breach.",
        user_context=NORTHSTAR,
    )

    assert result["status"] == "success"
    assert result["executed"] is False
    assert result["action_status"] == ActionStatus.PENDING_CONFIRMATION.value
    assert result["action_id"].startswith("ACT-")
    assert result["confirmation_token"]

    record = get_action(result["action_id"])
    assert record["status"] == ActionStatus.PENDING_CONFIRMATION.value
    assert record["resolved_at"] is None


def test_commit_refused_without_valid_token(synthetic_db):
    from src.tools.action_tool import commit_action, get_action, stage_operational_action

    staged = stage_operational_action(
        "ESCALATE_TICKET", "TKT-501", {}, "Escalate.", NORTHSTAR
    )
    action_id = staged["action_id"]

    with pytest.raises(PermissionError):
        commit_action(action_id, approved=True)

    with pytest.raises(PermissionError):
        commit_action(action_id, approved=True, confirmation_token="wrong-token")

    assert get_action(action_id)["status"] == ActionStatus.PENDING_CONFIRMATION.value


def test_commit_succeeds_with_token_and_cannot_be_replayed(synthetic_db):
    from src.tools.action_tool import commit_action, get_action, stage_operational_action

    staged = stage_operational_action(
        "CREATE_SERVICE_CREDIT", "ORD-1001", {"amount": 50}, "Credit.", NORTHSTAR
    )

    committed = commit_action(
        staged["action_id"], approved=True, confirmation_token=staged["confirmation_token"]
    )
    assert committed.status == ActionStatus.EXECUTED
    assert get_action(staged["action_id"])["status"] == ActionStatus.EXECUTED.value

    with pytest.raises(ValueError):
        commit_action(
            staged["action_id"],
            approved=True,
            confirmation_token=staged["confirmation_token"],
        )


def test_rejection_needs_no_token(synthetic_db):
    from src.tools.action_tool import commit_action, stage_operational_action

    staged = stage_operational_action(
        "UPDATE_TICKET", "TKT-501", {}, "Update.", NORTHSTAR
    )
    rejected = commit_action(staged["action_id"], approved=False)
    assert rejected.status == ActionStatus.REJECTED


def test_unsupported_action_type_refused(synthetic_db):
    from src.tools.action_tool import stage_operational_action

    result = stage_operational_action("DELETE_ACCOUNT", "ACC-X", {}, "Nope.", OPS)
    assert result["status"] == "error"


# ---------------------------------------------------------------------------
# Graph: HITL breakpoint
# ---------------------------------------------------------------------------


@pytest.fixture
def graph_env(synthetic_db):
    pytest.importorskip("langgraph")
    from langchain_core.messages import AIMessage

    script = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "stage_operational_action",
                    "args": {
                        "action_type": "ESCALATE_TICKET",
                        "target_id": "TKT-501",
                        "summary": "Escalate TKT-501 for SLA breach.",
                        "payload": {"reason": "SLA breach"},
                    },
                    "id": "call_1",
                }
            ],
        ),
        AIMessage(
            content="I have prepared an escalation for TKT-501. "
            "Please approve before I execute it."
        ),
        AIMessage(content="Done."),
    ]
    return FakeChatModel(script)


def test_graph_pauses_before_executing_action(graph_env):
    from src.agent.graph import create_orbit_graph, run_turn
    from src.tools.action_tool import get_action

    graph = create_orbit_graph(model=graph_env)
    state = run_turn(graph, NORTHSTAR, "Please escalate TKT-501.", thread_id="t1")

    assert state["is_halted_for_approval"] is True
    assert state["pending_action_id"]
    assert state["staged_actions"]

    # The graph is parked immediately before the commit node.
    snapshot = graph.get_state({"configurable": {"thread_id": "t1"}})
    assert snapshot.next == ("execute_action",)

    # Nothing has actually executed.
    record = get_action(state["pending_action_id"])
    assert record["status"] == ActionStatus.PENDING_CONFIRMATION.value


def test_graph_executes_only_after_approval(graph_env):
    from src.agent.graph import create_orbit_graph, resume_with_approval, run_turn
    from src.tools.action_tool import get_action

    graph = create_orbit_graph(model=graph_env)
    state = run_turn(graph, NORTHSTAR, "Please escalate TKT-501.", thread_id="t2")
    action_id = state["pending_action_id"]

    final = resume_with_approval(graph, "t2", approved=True)

    assert get_action(action_id)["status"] == ActionStatus.EXECUTED.value
    assert final["is_halted_for_approval"] is False
    assert final["pending_action_id"] is None


def test_graph_rejection_path(graph_env):
    from src.agent.graph import create_orbit_graph, resume_with_approval, run_turn
    from src.tools.action_tool import get_action

    graph = create_orbit_graph(model=graph_env)
    state = run_turn(graph, NORTHSTAR, "Please escalate TKT-501.", thread_id="t3")
    action_id = state["pending_action_id"]

    resume_with_approval(graph, "t3", approved=False)
    assert get_action(action_id)["status"] == ActionStatus.REJECTED.value


def test_tool_traces_recorded(graph_env):
    from src.agent.graph import create_orbit_graph, run_turn

    graph = create_orbit_graph(model=graph_env)
    state = run_turn(graph, NORTHSTAR, "Please escalate TKT-501.", thread_id="t4")

    assert state["tool_traces"]
    # Grounding may prepend a trace when the prompt names a record id.
    names = [t["tool_name"] for t in state["tool_traces"]]
    assert "stage_operational_action" in names


def test_tools_carry_no_account_parameter(synthetic_db):
    """The model must have no way to name another tenant."""
    pytest.importorskip("langgraph")
    from src.agent.tools_registry import build_tools

    for tool in build_tools(NORTHSTAR):
        fields = set(tool.args_schema.model_fields)
        assert not fields & {"account_id", "user_context", "role", "tenant"}


def test_multi_step_tool_sequence(synthetic_db):
    """Requirement #5: several tools across one turn."""
    pytest.importorskip("langgraph")
    from langchain_core.messages import AIMessage

    from src.agent.graph import create_orbit_graph, run_turn

    script = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "get_operational_schema", "args": {}, "id": "c1"},
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "query_operational_data",
                    "args": {
                        "query": "SELECT * FROM orders WHERE order_id = 'ORD-1001'",
                        "purpose": "Locate the order",
                    },
                    "id": "c2",
                }
            ],
        ),
        AIMessage(content="ORD-1001 is SCHEDULED for ACCT-001."),
    ]

    graph = create_orbit_graph(model=FakeChatModel(script))
    state = run_turn(graph, NORTHSTAR, "What is the status of ORD-1001?", thread_id="t5")

    # A question naming ORD-1001 is auto-grounded before the agent runs, so the
    # first trace is that pre-resolution. Assert the model-driven sequence after
    # it rather than pinning the whole list.
    names = [t["tool_name"] for t in state["tool_traces"]]
    assert names[0] == "query_operational_data"
    assert state["grounded_context"], "entity grounding should have fired"
    assert names[1:] == ["get_operational_schema", "query_operational_data"]

    payload = json.loads(
        [m for m in state["messages"] if getattr(m, "name", None) == "query_operational_data"][0].content
    )
    assert payload["row_count"] == 1
    assert payload["data"][0]["order_id"] == "ORD-1001"


# ---------------------------------------------------------------------------
# Real corpus: require the ingested candidate pack
# ---------------------------------------------------------------------------

needs_corpus = pytest.mark.skipif(
    find_workbook() is None
    or not DUCKDB_PATH.exists()
    or not CHROMA_DIR.exists()
    or not list(RAW_DIR.glob("*.pdf")),
    reason="Candidate pack not ingested; run `python -m src.ingestion.run_ingestion`",
)


@needs_corpus
def test_real_deprecated_policy_excluded():
    from src.tools.doc_search import search_knowledge_base

    result = search_knowledge_base(
        "support response time and cancellation fee",
        account_id="ACCT-001",
        n_results=15,
    )
    sources = {r["source_file"] for r in result["results"]}
    assert "02_Support_Policy_v2_DEPRECATED.pdf" not in sources


@needs_corpus
def test_real_northstar_agreement_outranks_sop_on_cancellation():
    """Scenario 1 against the real pack: Tier 1 must surface above Tier 2."""
    from src.tools.doc_search import search_knowledge_base

    result = search_knowledge_base(
        "Can Northstar cancel an order without a cancellation fee?",
        account_id="ACCT-001",
        n_results=10,
    )
    binding = [r for r in result["results"] if not r["context_only"]]
    assert binding, "no binding sources retrieved"
    assert binding[0]["source_file"] == "05_Northstar_Logistics_Enterprise_Agreement.pdf"

    sources = {r["source_file"] for r in result["results"]}
    assert "06_LumenWorks_Service_Agreement.pdf" not in sources


@needs_corpus
def test_real_tenant_scoping_across_ingested_tables():
    from src.tools.sql_tool import execute_operational_sql, introspect_schema

    schema = introspect_schema(NORTHSTAR)
    assert schema["tables"], "no tenant-scoped tables discovered"

    for table, meta in schema["tables"].items():
        key = meta["tenant_key"]
        result = execute_operational_sql(f'SELECT * FROM "{table}"', NORTHSTAR)
        assert result["status"] == "success", (table, result)
        assert all(
            str(row[key]) == "ACCT-001" for row in result["data"] if key in row
        ), f"tenant leak in {table}"


# The live end-to-end cancellation scenario lives in
# `tests/eval_suite.py::test_scenario_a_agent_answers_cancellation_question`.
#
# It used to be duplicated here, asserting on the text of the *last* message.
# That assertion is brittle by construction: when the agent decides to stage a
# cancellation, the final message is the staging confirmation, not the
# explanation -- correct behaviour that failed the test. The eval-suite version
# asserts on retrieved citations from the tool trace instead, and retries to
# absorb model variance, so it is both stronger and stable. One live LLM
# scenario, not two.
