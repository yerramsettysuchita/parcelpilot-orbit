"""Per-session tool construction.

Tools are built *per session* and close over the authenticated
:class:`UserContext`. The tenant key therefore never appears in any tool's
argument schema, which means the model has no way to express "query this other
account" -- not because it is told not to, but because the parameter does not
exist. This is the mechanism behind architectural invariant #2.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from src.models.schemas import UserContext
from src.tools.action_tool import SUPPORTED_ACTIONS, stage_operational_action
from src.tools.credit_tool import calculate_service_credit
from src.tools.doc_search import search_knowledge_base
from src.tools.sql_tool import execute_operational_sql, introspect_schema

STAGING_TOOL_NAME = "stage_operational_action"


# --------------------------------------------------------------------------
# Argument schemas (note the absence of any account/tenant parameter)
# --------------------------------------------------------------------------


class SearchKnowledgeBaseArgs(BaseModel):
    query: str = Field(
        description=(
            "Natural-language search over policies, SOPs, customer agreements, "
            "and product operations documentation."
        )
    )


class QueryOperationalDataArgs(BaseModel):
    query: str = Field(
        description=(
            "A read-only DuckDB SELECT query over the operational tables. "
            "Results are automatically restricted to what this session may see."
        )
    )
    purpose: str = Field(
        description="What business question this query is meant to answer."
    )


class GetSchemaArgs(BaseModel):
    pass


class ServiceCreditArgs(BaseModel):
    order_id: str = Field(
        description="The order to assess, e.g. ORD-2002."
    )


class StageActionArgs(BaseModel):
    action_type: str = Field(
        description=f"One of: {', '.join(sorted(SUPPORTED_ACTIONS))}"
    )
    target_id: str = Field(description="Record the action applies to, e.g. ORD-1001.")
    payload: Dict[str, Any] = Field(
        default_factory=dict,
        description="Action parameters, e.g. {'reason': ..., 'priority': ...}.",
    )
    summary: str = Field(
        description="One-sentence description of the action for human review."
    )


# --------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------


def build_tools(user_context: UserContext) -> List[StructuredTool]:
    """Construct the agent's tool suite, bound to one authenticated session."""

    def _search(query: str) -> Dict[str, Any]:
        return search_knowledge_base(
            query=query,
            account_id=user_context.account_id,
            role=user_context.role.value,
        )

    def _query(query: str, purpose: str) -> Dict[str, Any]:
        result = execute_operational_sql(query=query, user_context=user_context)
        result["purpose"] = purpose
        return result

    def _schema() -> Dict[str, Any]:
        try:
            return introspect_schema(user_context)
        except Exception as exc:
            return {"status": "error", "error_message": f"{type(exc).__name__}: {exc}"}

    def _credit(order_id: str) -> Dict[str, Any]:
        try:
            return calculate_service_credit(order_id, user_context)
        except Exception as exc:
            return {"status": "error", "error_message": f"{type(exc).__name__}: {exc}"}

    def _stage(
        action_type: str, target_id: str, summary: str, payload: Dict[str, Any] | None = None
    ) -> Dict[str, Any]:
        return stage_operational_action(
            action_type=action_type,
            target_id=target_id,
            payload=payload or {},
            summary=summary,
            user_context=user_context,
        )

    return [
        StructuredTool.from_function(
            func=_search,
            name="search_knowledge_base",
            description=(
                "Search ParcelPilot policies, SOPs, customer agreements, and "
                "product documentation. Results are ranked by authority tier: "
                "Tier 1 customer agreements override Tier 2 policy. Deprecated "
                "documents are excluded. Historical ticket resolutions are "
                "returned flagged context_only and must never be cited as "
                "binding."
            ),
            args_schema=SearchKnowledgeBaseArgs,
        ),
        StructuredTool.from_function(
            func=_schema,
            name="get_operational_schema",
            description=(
                "List the operational tables and columns this session can "
                "query, plus the snapshot reference clock. Call this before "
                "writing SQL if you are unsure of names."
            ),
            args_schema=GetSchemaArgs,
        ),
        StructuredTool.from_function(
            func=_query,
            name="query_operational_data",
            description=(
                "Run a read-only SELECT over ParcelPilot order, account, and "
                "ticket data. Write operations are refused. Results are "
                "automatically scoped to this session's permissions."
            ),
            args_schema=QueryOperationalDataArgs,
        ),
        StructuredTool.from_function(
            func=_credit,
            name="calculate_service_credit",
            description=(
                "Decide failed-pickup service credit eligibility for an order "
                "and compute the exact amount. USE THIS for any service credit "
                "question rather than working the arithmetic out yourself: it "
                "measures the delay from the end of the booked pickup window "
                "against the snapshot clock, applies the account's governing "
                "rule (a customer agreement overrides the standard SOP), "
                "enforces the monthly aggregate cap, and returns the working "
                "and the clause it applied. Explain its result; do not "
                "recompute it."
            ),
            args_schema=ServiceCreditArgs,
        ),
        StructuredTool.from_function(
            func=_stage,
            name=STAGING_TOOL_NAME,
            description=(
                "Prepare a state-changing action (escalation, ticket update, "
                "service credit, follow-up task, cancellation request) for "
                "human approval. This does NOT execute the action -- it stages "
                "it as PENDING_CONFIRMATION. Always tell the user that their "
                "explicit approval is required."
            ),
            args_schema=StageActionArgs,
        ),
    ]


def tools_by_name(user_context: UserContext) -> Dict[str, Callable]:
    """Name -> tool mapping for the executor node."""
    return {t.name: t for t in build_tools(user_context)}
