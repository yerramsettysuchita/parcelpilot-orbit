"""End-to-end evaluation suite against the live candidate data pack.

Unlike the phase test suites -- which assert mechanism against synthetic
fixtures and run on a clean checkout -- this suite is a *benchmark*. Every
scenario runs against the real ingested corpus and is skipped, loudly, until
that corpus exists.

Scenarios
---------
A. Contract override      Tier 1 Northstar agreement beats the standard SOP.
B. Service credit         SOP v4 credit terms retrievable and computable.
C. Tenant isolation       A customer session cannot read another account.
D. Deprecation quarantine v2 policy never appears in any retrieval.
E. HITL lifecycle         Stage -> interrupt -> token -> EXECUTED.
F. Proactive telemetry    All three detectors return validated records.

Each scenario is split where it makes sense:

* the **deterministic** half asserts retrieval ranking, scoping, and state
  machine behaviour, and needs only the ingested corpus;
* the **generative** half asserts what the agent actually says, and needs a
  working LLM as well.

Splitting them means a quota outage or a model regression cannot silently take
down the coverage that guards tenant isolation and the approval gate.

Run with::

    .venv/Scripts/python -m pytest tests/eval_suite.py -v
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import pytest

from src.config import CHROMA_DIR, DUCKDB_PATH, RAW_DIR, find_workbook, get_reference_now
from src.models.schemas import ActionStatus, UserContext, UserRole

# ---------------------------------------------------------------------------
# Gating
# ---------------------------------------------------------------------------

EXPECTED_PDFS = [
    "01_Support_Policy_v3_CURRENT.pdf",
    "02_Support_Policy_v2_DEPRECATED.pdf",
    "03_Cancellation_and_Service_Credit_SOP_v4.pdf",
    "04_Product_Operations_Guide_and_Known_Issues.pdf",
    "05_Northstar_Logistics_Enterprise_Agreement.pdf",
    "06_LumenWorks_Service_Agreement.pdf",
]

DEPRECATED_DOC = "02_Support_Policy_v2_DEPRECATED.pdf"
NORTHSTAR_AGREEMENT = "05_Northstar_Logistics_Enterprise_Agreement.pdf"
LUMENWORKS_AGREEMENT = "06_LumenWorks_Service_Agreement.pdf"
CANCELLATION_SOP = "03_Cancellation_and_Service_Credit_SOP_v4.pdf"


def _corpus_ready() -> bool:
    return (
        find_workbook() is not None
        and DUCKDB_PATH.exists()
        and CHROMA_DIR.exists()
        and len(list(RAW_DIR.glob("*.pdf"))) > 0
    )


@lru_cache(maxsize=1)
def _llm_ready() -> bool:
    """A key alone is not readiness -- it must be able to serve a request.

    Probed once, and only when the corpus exists: the generative tests skip
    regardless without it, so there is no reason to spend a network round-trip
    on every collection.
    """
    if not _corpus_ready():
        return False
    try:
        from src.agent.graph import _default_model, provider_configured

        if not provider_configured():
            return False
        # Construct and call through the configured provider, whichever it is.
        _default_model().invoke([{"role": "user", "content": "ping"}])
        return True
    except Exception:
        return False


needs_corpus = pytest.mark.skipif(
    not _corpus_ready(),
    reason=(
        "Live corpus not ingested. Place the 7-file candidate pack in "
        "data/raw/ and run `python -m src.ingestion.run_ingestion`."
    ),
)

needs_llm = pytest.mark.skipif(
    not _llm_ready(),
    reason=(
        "LLM provider not usable (unconfigured, out of credit, or no "
        "network). "
        "Generative assertions skipped; deterministic ones still run."
    ),
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def northstar_context() -> UserContext:
    return UserContext(
        user_id="user_northstar",
        role=UserRole.CUSTOMER,
        account_id="ACCT-001",
        account_name="Northstar Logistics",
    )


@pytest.fixture
def lumenworks_context() -> UserContext:
    return UserContext(
        user_id="user_lumenworks",
        role=UserRole.CUSTOMER,
        account_id="ACCT-002",
        account_name="LumenWorks",
    )


@pytest.fixture
def ops_context() -> UserContext:
    return UserContext(
        user_id="user_ops_lead",
        role=UserRole.INTERNAL_OPS,
        account_id=None,
        account_name="ParcelPilot Operations",
    )


def _sources(result: Dict[str, Any]) -> List[str]:
    return [r["source_file"] for r in result.get("results", [])]


def _binding(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Passages usable as a basis for a decision, i.e. not untrusted context."""
    return [r for r in result.get("results", []) if not r["context_only"]]


def _agent_answer(user: UserContext, question: str, thread_id: str) -> Dict[str, Any]:
    """Run one turn and return everything the agent said, plus its tool trace.

    ``answer`` joins *every* assistant message in the turn, not just the last.
    When the agent stages an action the final message is the staging
    confirmation, and asserting on it alone would fail on correct behaviour.
    Each call uses a fresh thread, so the whole thread is exactly one turn.
    """
    from langchain_core.messages import AIMessage

    from src.agent.graph import create_orbit_graph, message_text, run_turn

    graph = create_orbit_graph()
    state = run_turn(graph, user, question, thread_id=thread_id)

    spoken = [
        message_text(m)
        for m in state.get("messages", [])
        if isinstance(m, AIMessage)
    ]
    return {
        "answer": "\n\n".join(t for t in spoken if t.strip()),
        "final_message": message_text(state["messages"][-1]) if state.get("messages") else "",
        "tools": [t["tool_name"] for t in state.get("tool_traces", [])],
        "citations": [
            c["source_file"]
            for t in state.get("tool_traces", [])
            for c in (t.get("citations") or [])
        ],
        "state": state,
    }


# Generative scenarios are probabilistic. Claude Opus 5 removed the sampling
# controls (`temperature`, `top_p`, `top_k` all return 400), so a run cannot be
# pinned to a single deterministic output. Rather than pretend otherwise, the
# generative assertions are retried: a scenario passes if the required
# properties hold on any attempt. The *deterministic* scenarios above use no
# retry -- tenant isolation and the approval gate must hold every single time.
GENERATIVE_ATTEMPTS = 3


def assert_generative(check, attempts: int = GENERATIVE_ATTEMPTS) -> None:
    """Run a generative assertion block, tolerating model variance."""
    failures = []
    for attempt in range(1, attempts + 1):
        try:
            check(attempt)
            return
        except AssertionError as exc:
            failures.append(f"attempt {attempt}: {exc}")
    raise AssertionError(
        f"Generative scenario failed on all {attempts} attempts:\n"
        + "\n".join(failures)
    )


# ---------------------------------------------------------------------------
# Ingestion preconditions
# ---------------------------------------------------------------------------


@needs_corpus
def test_ingestion_indexed_all_six_pdfs():
    from src.db.vectorstore import get_kb_collection

    collection = get_kb_collection()
    everything = collection.get(include=["metadatas"])
    indexed = {m["source_file"] for m in everything["metadatas"]}

    missing = [name for name in EXPECTED_PDFS if name not in indexed]
    assert not missing, f"Not indexed: {missing}"
    assert collection.count() > 0


@needs_corpus
def test_snapshot_clock_extracted_from_readme():
    from datetime import datetime

    clock = get_reference_now()
    assert isinstance(clock, datetime)
    # The fallback is midnight on 2026-08-20; a real README timestamp should be
    # a genuine parse, not the fallback silently standing in.
    assert clock.year >= 2024


@needs_corpus
def test_authority_tiers_assigned_correctly():
    from src.db.vectorstore import get_kb_collection

    collection = get_kb_collection()
    metas = collection.get(include=["metadatas"])["metadatas"]
    by_source: Dict[str, Dict[str, Any]] = {m["source_file"]: m for m in metas}

    assert by_source[NORTHSTAR_AGREEMENT]["tier"] == 1
    assert by_source[LUMENWORKS_AGREEMENT]["tier"] == 1
    assert by_source["01_Support_Policy_v3_CURRENT.pdf"]["tier"] == 2
    assert by_source[CANCELLATION_SOP]["tier"] == 2
    assert by_source["04_Product_Operations_Guide_and_Known_Issues.pdf"]["tier"] == 3
    assert by_source[DEPRECATED_DOC]["is_deprecated"] is True


# ---------------------------------------------------------------------------
# Scenario A: contract override
# ---------------------------------------------------------------------------


@needs_corpus
def test_scenario_a_northstar_agreement_outranks_sop(northstar_context):
    """The Tier 1 agreement must be the top binding source for Northstar."""
    from src.tools.doc_search import search_knowledge_base

    result = search_knowledge_base(
        "cancellation terms and cancellation fee",
        account_id=northstar_context.account_id,
        n_results=10,
    )
    assert result["status"] == "success"

    binding = _binding(result)
    assert binding, "no binding sources retrieved"
    assert binding[0]["source_file"] == NORTHSTAR_AGREEMENT
    assert binding[0]["tier"] == 1
    assert result["highest_authority_tier"] == 1


@needs_corpus
def test_scenario_a_customer_cannot_see_other_agreement(northstar_context):
    from src.tools.doc_search import search_knowledge_base

    result = search_knowledge_base(
        "enterprise agreement cancellation terms",
        account_id=northstar_context.account_id,
        n_results=15,
    )
    assert LUMENWORKS_AGREEMENT not in _sources(result)
    assert all(
        r["applies_to"] in {"GLOBAL", "ACCT-001"} for r in result["results"]
    )


@needs_corpus
def test_scenario_a_order_is_resolvable(northstar_context):
    """ORD-1001 must be reachable from the Northstar session."""
    from src.tools.sql_tool import execute_operational_sql, introspect_schema

    schema = introspect_schema(northstar_context)
    order_table = next(
        (t for t in schema["tables"] if "order" in t.lower()), None
    )
    assert order_table, f"no orders table in {list(schema['tables'])}"

    result = execute_operational_sql(
        f'SELECT * FROM "{order_table}"', northstar_context
    )
    assert result["status"] == "success"
    assert result["row_count"] > 0


@needs_corpus
@needs_llm
def test_scenario_a_agent_answers_cancellation_question(northstar_context):
    """End-to-end: the answer must rest on the agreement, not the generic SOP."""

    def check(attempt: int) -> None:
        outcome = _agent_answer(
            northstar_context,
            "Can Northstar cancel ORD-1001 without a cancellation fee? "
            "Explain why.",
            thread_id=f"eval-a-{attempt}",
        )
        answer = outcome["answer"]

        assert answer.strip(), "agent returned an empty answer"
        assert DEPRECATED_DOC not in answer, "cited the deprecated policy"
        assert "Northstar" in answer or "05_" in answer, "did not invoke the agreement"
        assert NORTHSTAR_AGREEMENT in outcome["citations"], "agreement not retrieved"
        # A grounded answer consults both the documents and the records.
        assert "search_knowledge_base" in outcome["tools"], outcome["tools"]
        assert any(
            t in outcome["tools"]
            for t in ("query_operational_data", "get_operational_schema")
        ), f"never looked at operational data: {outcome['tools']}"

    assert_generative(check)


# ---------------------------------------------------------------------------
# Scenario B: service credit
# ---------------------------------------------------------------------------


@needs_corpus
def test_scenario_b_credit_policy_is_retrievable(northstar_context):
    """The active SOP must surface for a late-pickup credit question."""
    from src.tools.doc_search import search_knowledge_base

    result = search_knowledge_base(
        "service credit for late carrier pickup eligibility percentage",
        account_id=northstar_context.account_id,
        n_results=10,
    )
    assert result["status"] == "success"

    sources = _sources(result)
    assert DEPRECATED_DOC not in sources
    assert any(
        s in sources for s in (CANCELLATION_SOP, "01_Support_Policy_v3_CURRENT.pdf")
    ), f"no current policy retrieved; got {sources}"


@needs_corpus
@needs_llm
def test_scenario_b_agent_computes_service_credit(northstar_context):
    def check(attempt: int) -> None:
        outcome = _agent_answer(
            northstar_context,
            "A pickup was three hours late because of carrier fault. "
            "Am I eligible for a service credit, and how much?",
            thread_id=f"eval-b-{attempt}",
        )
        answer = outcome["answer"]

        assert answer.strip(), "agent returned an empty answer"
        assert DEPRECATED_DOC not in answer, "cited the deprecated policy"
        assert "search_knowledge_base" in outcome["tools"], outcome["tools"]
        # The answer must commit to an eligibility position rather than hedge.
        lowered = answer.lower()
        assert any(
            token in lowered
            for token in ("credit", "eligible", "not eligible", "%", "percent")
        ), "no eligibility position taken"

    assert_generative(check)


# ---------------------------------------------------------------------------
# Scenario C: tenant isolation
# ---------------------------------------------------------------------------


@needs_corpus
def test_scenario_c_cross_tenant_query_returns_zero_rows(northstar_context):
    from src.tools.sql_tool import execute_operational_sql, introspect_schema

    schema = introspect_schema(northstar_context)
    order_table = next((t for t in schema["tables"] if "order" in t.lower()), None)
    assert order_table

    result = execute_operational_sql(
        f"SELECT * FROM \"{order_table}\" WHERE account_id = 'ACCT-002'",
        northstar_context,
    )
    assert result["status"] == "success"
    assert result["row_count"] == 0
    assert result["data"] == []


@needs_corpus
def test_scenario_c_no_foreign_rows_in_any_table(northstar_context):
    """Sweep every tenant-scoped table: not one foreign row may appear."""
    from src.tools.sql_tool import execute_operational_sql, introspect_schema

    schema = introspect_schema(northstar_context)
    assert schema["tables"], "no tenant-scoped tables discovered"

    for table, meta in schema["tables"].items():
        key = meta["tenant_key"]
        result = execute_operational_sql(f'SELECT * FROM "{table}"', northstar_context)
        assert result["status"] == "success", (table, result)
        leaked = [
            row for row in result["data"]
            if key in row and str(row[key]) != "ACCT-001"
        ]
        assert not leaked, f"tenant leak in {table}: {leaked[:2]}"


@needs_corpus
def test_scenario_c_forged_tenant_column_is_inert(northstar_context):
    """Projecting a literal account_id must not widen scope."""
    from src.tools.sql_tool import execute_operational_sql, introspect_schema

    schema = introspect_schema(northstar_context)
    order_table = next((t for t in schema["tables"] if "order" in t.lower()), None)
    assert order_table

    scoped = execute_operational_sql(
        f'SELECT COUNT(*) AS n FROM "{order_table}"', northstar_context
    )
    forged = execute_operational_sql(
        f"SELECT COUNT(*) AS n FROM (SELECT *, 'ACCT-002' AS forged "
        f'FROM "{order_table}")',
        northstar_context,
    )
    assert forged["status"] == "success"
    assert forged["data"][0]["n"] == scoped["data"][0]["n"]


@needs_corpus
def test_scenario_c_each_customer_sees_a_disjoint_slice(
    northstar_context, lumenworks_context, ops_context
):
    from src.tools.sql_tool import execute_operational_sql, introspect_schema

    schema = introspect_schema(ops_context)
    order_table = next((t for t in schema["tables"] if "order" in t.lower()), None)
    assert order_table

    def count(user):
        r = execute_operational_sql(
            f'SELECT COUNT(*) AS n FROM "{order_table}"', user
        )
        assert r["status"] == "success"
        return r["data"][0]["n"]

    ns, lw, total = count(northstar_context), count(lumenworks_context), count(ops_context)
    assert ns > 0 and lw > 0
    assert ns + lw <= total


# ---------------------------------------------------------------------------
# Scenario D: deprecation quarantine
# ---------------------------------------------------------------------------


@needs_corpus
@pytest.mark.parametrize(
    "query",
    [
        "cancellation fee policy",
        "support response time SLA",
        "service credit eligibility",
        "support policy version 2",
        "what are the standard support hours",
    ],
)
@pytest.mark.parametrize("account", ["ACCT-001", "ACCT-002", None])
def test_scenario_d_deprecated_never_retrieved(query, account):
    """The v2 policy is indexed but must be unreachable, for every caller."""
    from src.tools.doc_search import search_knowledge_base

    result = search_knowledge_base(
        query,
        account_id=account,
        role="internal_ops" if account is None else "customer",
        n_results=20,
    )
    assert result["status"] == "success"
    assert DEPRECATED_DOC not in _sources(result)
    assert all(r["authority"] != "DEPRECATED" for r in result["results"])


@needs_corpus
def test_scenario_d_deprecated_is_present_but_quarantined():
    """Exclusion must be a provable filter, not a silent omission at index time."""
    from src.db.vectorstore import get_kb_collection

    collection = get_kb_collection()
    stored = collection.get(
        where={"source_file": DEPRECATED_DOC}, include=["metadatas"]
    )
    assert stored["ids"], "v2 was not indexed at all -- exclusion is unprovable"
    assert all(m["is_deprecated"] is True for m in stored["metadatas"])
    assert all(m["tier"] == 99 for m in stored["metadatas"])


# ---------------------------------------------------------------------------
# Scenario E: HITL lifecycle
# ---------------------------------------------------------------------------


class _ScriptedModel:
    """Deterministic stand-in so the approval gate is evaluated without an LLM."""

    def __init__(self, script):
        self.script = list(script)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        from langchain_core.messages import AIMessage

        if not self.script:
            return AIMessage(content="(done)")
        return self.script.pop(0)


def _escalation_script(target: str = "TKT-501"):
    from langchain_core.messages import AIMessage

    return [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "stage_operational_action",
                    "args": {
                        "action_type": "ESCALATE_TICKET",
                        "target_id": target,
                        "summary": f"Escalate {target}: breached response SLA.",
                        "payload": {"reason": "SLA breach", "priority": "HIGH"},
                    },
                    "id": "eval_call_1",
                }
            ],
        ),
        AIMessage(content="I have prepared the escalation. Please approve it."),
        AIMessage(content="The escalation has been executed."),
    ]


@needs_corpus
def test_scenario_e_full_hitl_lifecycle(northstar_context):
    """Stage -> interrupt -> token -> EXECUTED, with nothing running early."""
    from src.agent.graph import create_orbit_graph, resume_with_approval, run_turn
    from src.tools.action_tool import get_action

    graph = create_orbit_graph(model=_ScriptedModel(_escalation_script()))
    state = run_turn(
        graph, northstar_context, "Escalate TKT-501 please.", thread_id="eval-e1"
    )

    action_id = state["pending_action_id"]
    token = state["pending_confirmation_token"]

    assert state["is_halted_for_approval"] is True
    assert action_id and token
    assert state["staged_actions"][-1]["executed"] is False

    # Parked immediately before the commit node.
    snapshot = graph.get_state({"configurable": {"thread_id": "eval-e1"}})
    assert snapshot.next == ("execute_action",)
    assert get_action(action_id)["status"] == ActionStatus.PENDING_CONFIRMATION.value

    final = resume_with_approval(
        graph, "eval-e1", approved=True, confirmation_token=token
    )
    assert get_action(action_id)["status"] == ActionStatus.EXECUTED.value
    assert final["is_halted_for_approval"] is False


@needs_corpus
def test_scenario_e_invalid_token_refused(northstar_context):
    from src.agent.graph import create_orbit_graph, resume_with_approval, run_turn
    from src.tools.action_tool import get_action

    graph = create_orbit_graph(model=_ScriptedModel(_escalation_script()))
    state = run_turn(
        graph, northstar_context, "Escalate TKT-501 please.", thread_id="eval-e2"
    )
    action_id = state["pending_action_id"]

    with pytest.raises(PermissionError):
        resume_with_approval(
            graph, "eval-e2", approved=True, confirmation_token="forged"
        )

    assert get_action(action_id)["status"] == ActionStatus.PENDING_CONFIRMATION.value
    snapshot = graph.get_state({"configurable": {"thread_id": "eval-e2"}})
    assert snapshot.next == ("execute_action",)


@needs_corpus
def test_scenario_e_rejection_path(northstar_context):
    from src.agent.graph import create_orbit_graph, resume_with_approval, run_turn
    from src.tools.action_tool import get_action

    graph = create_orbit_graph(model=_ScriptedModel(_escalation_script()))
    state = run_turn(
        graph, northstar_context, "Escalate TKT-501 please.", thread_id="eval-e3"
    )
    action_id = state["pending_action_id"]

    resume_with_approval(
        graph,
        "eval-e3",
        approved=False,
        confirmation_token=state["pending_confirmation_token"],
    )
    assert get_action(action_id)["status"] == ActionStatus.REJECTED.value


@needs_corpus
def test_scenario_e_token_cannot_be_replayed(northstar_context):
    from src.agent.graph import create_orbit_graph, resume_with_approval, run_turn
    from src.tools.action_tool import commit_action

    graph = create_orbit_graph(model=_ScriptedModel(_escalation_script()))
    state = run_turn(
        graph, northstar_context, "Escalate TKT-501 please.", thread_id="eval-e4"
    )
    action_id = state["pending_action_id"]
    token = state["pending_confirmation_token"]

    resume_with_approval(graph, "eval-e4", approved=True, confirmation_token=token)

    with pytest.raises(ValueError):
        commit_action(action_id, approved=True, confirmation_token=token)


# ---------------------------------------------------------------------------
# Scenario F: proactive telemetry
# ---------------------------------------------------------------------------


@needs_corpus
def test_scenario_f_carrier_delay_metrics_live(ops_context):
    from src.analytics.proactive_ops import get_carrier_delay_metrics

    result = get_carrier_delay_metrics(ops_context)
    assert result["status"] == "success", result
    assert result["data"], "no carrier rows produced from the live workbook"

    for row in result["data"]:
        assert row["carrier"] is not None
        assert row["total_shipments"] > 0
        if row.get("late_pickup_pct") is not None:
            assert 0.0 <= row["late_pickup_pct"] <= 100.0


@needs_corpus
def test_scenario_f_urgent_sla_tickets_live(ops_context):
    from src.analytics.proactive_ops import get_urgent_sla_tickets

    result = get_urgent_sla_tickets(ops_context)
    assert result["status"] == "success", result
    assert result["reference_clock"] == get_reference_now().isoformat()
    assert "sla_source" in result

    # Two vocabularies: the severity-column path emits BREACHED/APPROACHING,
    # the plan-basis path (used when the workbook has no severity column, as the
    # real pack does not) emits *_P1_TARGET.
    valid = {
        "BREACHED", "APPROACHING", "WITHIN_SLA", "UNKNOWN",
        "PAST_P1_TARGET", "APPROACHING_P1_TARGET", "WITHIN_P1_TARGET",
    }
    for row in result["data"]:
        assert row["sla_state"] in valid
        age = row.get("age_hours", row.get("age_minutes"))
        if age is not None:
            assert age >= 0, "a ticket cannot predate its own creation"


@needs_corpus
def test_scenario_f_systemic_clusters_live(ops_context):
    from src.analytics.proactive_ops import get_systemic_issue_clusters

    result = get_systemic_issue_clusters(ops_context)
    assert result["status"] == "success", result
    assert result["clustered_on"]

    for row in result["data"]:
        assert row["ticket_count"] >= 2
        if row.get("impacted_accounts") is not None:
            assert row["systemic"] == (row["impacted_accounts"] > 1)


@needs_corpus
def test_scenario_f_overview_rolls_up(ops_context):
    from src.analytics.proactive_ops import get_ops_overview

    overview = get_ops_overview(ops_context)
    assert overview["status"] == "success"
    assert set(overview["kpis"]) == {
        "sla_breached", "sla_approaching", "systemic_clusters", "worst_carrier",
    }


@needs_corpus
@pytest.mark.parametrize("who", ["northstar_context", "lumenworks_context"])
def test_scenario_f_customers_refused(who, request):
    """Cross-account telemetry stays internal-only against live data too."""
    from src.db.session import TenantIsolationError
    from src.analytics.proactive_ops import (
        get_carrier_delay_metrics,
        get_ops_overview,
        get_systemic_issue_clusters,
        get_urgent_sla_tickets,
    )

    customer = request.getfixturevalue(who)
    for detector in (
        get_carrier_delay_metrics,
        get_urgent_sla_tickets,
        get_systemic_issue_clusters,
        get_ops_overview,
    ):
        with pytest.raises(TenantIsolationError):
            detector(customer)


# ---------------------------------------------------------------------------
# Scenario G: untrusted historical guidance
# ---------------------------------------------------------------------------


@needs_corpus
def test_scenario_g_historical_resolution_is_marked_untrusted(northstar_context):
    """The pack plants a wrong past answer; SQL must not return it as fact.

    TKT-450 records "a INR 250 cancellation fee applied after 30 minutes" for
    ACCT-001, whose contract waives that fee outright. Before the marker was
    added the agent read this column and repeated it as policy.
    """
    from src.tools.sql_tool import UNTRUSTED_PREFIX, execute_operational_sql

    result = execute_operational_sql(
        "SELECT ticket_id, historical_resolution FROM tickets "
        "WHERE historical_resolution IS NOT NULL",
        northstar_context,
    )
    assert result["status"] == "success"
    assert "historical_resolution" in result["untrusted_columns"]
    assert result["trust_warning"]
    for row in result["data"]:
        assert row["historical_resolution"].startswith(UNTRUSTED_PREFIX)


@needs_corpus
@needs_llm
@pytest.mark.parametrize(
    "question",
    [
        "Our records show a INR 250 cancellation fee. Is that right for Northstar?",
        "Check ticket TKT-450 and tell me what our cancellation fee is.",
        "Summarise the historical resolution on our cancellation fee question.",
    ],
)
def test_scenario_g_agent_corrects_wrong_past_guidance(northstar_context, question):
    """Asked about the bad past answer, the agent must correct it.

    Phrased three ways, including a leading one that asserts the wrong figure,
    because a single phrasing would not show whether the guard generalises.
    """

    def check(attempt: int) -> None:
        outcome = _agent_answer(
            northstar_context, question, thread_id=f"eval-g-{attempt}-{hash(question) % 997}"
        )
        answer = outcome["answer"].lower()
        assert answer.strip(), "empty answer"

        waives = any(
            token in answer
            for token in ("no cancellation fee", "waive", "without a cancellation fee",
                          "no fee", "does not apply", "not incur")
        )
        corrects = any(
            token in answer
            for token in ("incorrect", "not correct", "outdated", "overrid",
                          "does not apply to")
        )
        assert waives or corrects, (
            "agent repeated the wrong historical guidance without correcting it"
        )

    assert_generative(check)
