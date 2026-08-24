"""LangGraph ReAct orchestration with a human-in-the-loop breakpoint.

Topology::

    entry -> agent
      agent --tool_calls--> tools ------------------> agent
      agent --action staged--> [INTERRUPT] execute_action -> agent
      agent --otherwise--> END

The breakpoint is ``interrupt_before=["execute_action"]``. Staging is *not* the
interrupt point -- staging is harmless, it only writes a PENDING_CONFIRMATION
audit row. The interrupt sits immediately before the commit, which is the sole
operation that can move an action to EXECUTED. The graph pauses there and the
turn returns to the UI; execution resumes only when a human writes
``approval_granted`` into the checkpointed state.

Because a checkpointer backs the graph, a pending approval survives a process
restart or a page reload rather than living in Streamlit session state.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Literal, Optional, Sequence

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from src.agent.prompts import build_system_prompt
from src.agent.state import OrbitAgentState, initial_state
from src.agent.tools_registry import STAGING_TOOL_NAME, build_tools, tools_by_name
from src.config import get_reference_now
from src.models.schemas import UserContext

# Anthropic Claude. `claude-opus-5` is the current default model ID.
#
# Two things this model will reject, both of which the older OpenAI wiring used:
#   * `temperature` (and top_p/top_k) -- sampling controls were removed;
#     passing temperature=0 returns 400 "temperature is deprecated for this
#     model". Determinism is not available via sampling here.
#   * `thinking={"type": "enabled", "budget_tokens": N}` -- fixed thinking
#     budgets were replaced by adaptive thinking.
#
# Adaptive thinking is on and effort is pinned to "high": entitlement decisions
# involve multi-source conflict resolution against a contract hierarchy, which
# is exactly the shape of work that degrades at low effort.
# --------------------------------------------------------------------------
# Provider selection
# --------------------------------------------------------------------------
#
# Two backends, chosen by PARCELPILOT_LLM_PROVIDER:
#
#   anthropic  (default) -- Anthropic's own API via langchain-anthropic.
#   openrouter           -- OpenRouter's OpenAI-compatible gateway, which
#                           fronts many vendors including free-tier models.
#   ollama               -- a local Ollama server. No key, no quota, no
#                           network. Note that a cloud-hosted deployment cannot
#                           reach localhost, so this is for local runs.
#
# The graph, tools, and HITL gate are provider-agnostic; only the client
# construction differs. The request *shape* does not carry across, though:
# `thinking` and `output_config.effort` are Anthropic-native and are never
# sent to OpenRouter, while `temperature` is rejected by claude-opus-5 but is
# the normal determinism control everywhere else. Each branch sends only what
# its own backend accepts.
LLM_PROVIDER = os.getenv("PARCELPILOT_LLM_PROVIDER", "anthropic").strip().lower()

ANTHROPIC_DEFAULT_MODEL = "claude-opus-5"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_DEFAULT_MODEL = "qwen2.5-coder:7b"

DEFAULT_MAX_TOKENS = int(os.getenv("PARCELPILOT_AGENT_MAX_TOKENS", "16000"))
DEFAULT_THINKING = {"type": "adaptive"}
DEFAULT_EFFORT = os.getenv("PARCELPILOT_AGENT_EFFORT", "high")

_PROVIDER_DEFAULT_MODEL = {
    "anthropic": ANTHROPIC_DEFAULT_MODEL,
    "ollama": OLLAMA_DEFAULT_MODEL,
    "openrouter": "",  # must be named explicitly; the roster churns
}
DEFAULT_MODEL = os.getenv("PARCELPILOT_AGENT_MODEL") or _PROVIDER_DEFAULT_MODEL.get(
    LLM_PROVIDER, ""
)


class ProviderConfigError(RuntimeError):
    """Raised when the selected provider is not usably configured."""

EXECUTE_NODE = "execute_action"


def message_text(message: Any) -> str:
    """Extract the visible answer text from a message.

    With adaptive thinking enabled, ``AIMessage.content`` is a list of blocks
    (``thinking`` then ``text``) rather than a plain string. Reading ``.content``
    directly would hand the UI a list of dicts, so every consumer goes through
    here. Thinking blocks are deliberately excluded -- they are reasoning, not
    the answer.
    """
    content = getattr(message, "content", message)

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(p for p in parts if p)

    return str(content)


def thinking_text(message: Any) -> str:
    """Extract summarised reasoning, when the model returns any."""
    content = getattr(message, "content", message)
    if not isinstance(content, list):
        return ""
    return "\n".join(
        block.get("thinking", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "thinking"
    ).strip()


def _coerce_user(raw: Any) -> UserContext:
    """State may round-trip the user context as a dict through a checkpointer."""
    if isinstance(raw, UserContext):
        return raw
    return UserContext(**raw)


def _default_model():
    """Construct the chat model lazily, so importing this module needs no key."""
    if LLM_PROVIDER == "openrouter":
        return _openrouter_model()
    if LLM_PROVIDER == "ollama":
        return _ollama_model()
    if LLM_PROVIDER == "anthropic":
        return _anthropic_model()
    raise ProviderConfigError(
        f"Unknown PARCELPILOT_LLM_PROVIDER={LLM_PROVIDER!r}. "
        "Use 'anthropic', 'openrouter', or 'ollama'."
    )


def _ollama_model():
    """A local Ollama server through its OpenAI-compatible endpoint.

    No key and no quota, which makes it the right choice for development, the
    test suite, and an offline demo. It is *not* usable from a cloud-hosted
    deployment: Streamlit Community Cloud cannot reach localhost.

    Local models need a smaller token ceiling and a much longer timeout than a
    hosted frontier model, so both defaults differ here.
    """
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=DEFAULT_MODEL or OLLAMA_DEFAULT_MODEL,
        base_url=OLLAMA_BASE_URL,
        api_key="ollama",  # Ollama ignores this, but the client requires one.
        temperature=0,
        max_tokens=int(os.getenv("PARCELPILOT_AGENT_MAX_TOKENS", "4096")),
        timeout=float(os.getenv("PARCELPILOT_AGENT_TIMEOUT", "600")),
        max_retries=int(os.getenv("PARCELPILOT_AGENT_MAX_RETRIES", "2")),
    )


def _anthropic_model():
    from langchain_anthropic import ChatAnthropic

    if not os.getenv("ANTHROPIC_API_KEY"):
        raise ProviderConfigError(
            "ANTHROPIC_API_KEY is not set. Set it, or switch provider with "
            "PARCELPILOT_LLM_PROVIDER=openrouter."
        )

    return ChatAnthropic(
        model=DEFAULT_MODEL or ANTHROPIC_DEFAULT_MODEL,
        max_tokens=DEFAULT_MAX_TOKENS,
        thinking=DEFAULT_THINKING,
        output_config={"effort": DEFAULT_EFFORT},
        # Deliberately no `temperature`: rejected by claude-opus-5 with a 400.
    )


def _openrouter_model():
    """OpenRouter via its OpenAI-compatible endpoint.

    The model id must be given explicitly. OpenRouter's roster -- in particular
    which models are free and which expose tool calling -- changes often enough
    that a hardcoded default would rot silently into a confusing runtime error.
    `scripts/check_openrouter_models.py` lists what currently works.
    """
    from langchain_openai import ChatOpenAI

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ProviderConfigError(
            "OPENROUTER_API_KEY is not set. Get one at openrouter.ai/keys."
        )
    if not DEFAULT_MODEL:
        raise ProviderConfigError(
            "PARCELPILOT_AGENT_MODEL must name an OpenRouter model. Run "
            "`python scripts/check_openrouter_models.py` to list models that "
            "currently support tool calling, free tiers included."
        )

    return ChatOpenAI(
        model=DEFAULT_MODEL,
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        temperature=0,
        max_tokens=DEFAULT_MAX_TOKENS,
        # Free-tier models sit behind a shared upstream pool and return 429
        # with a short Retry-After under load. Those are transient, so retry
        # rather than failing the turn.
        max_retries=int(os.getenv("PARCELPILOT_AGENT_MAX_RETRIES", "5")),
        timeout=float(os.getenv("PARCELPILOT_AGENT_TIMEOUT", "180")),
        # Used by OpenRouter for attribution on its dashboards.
        default_headers={
            "HTTP-Referer": "https://github.com/parcelpilot-orbit",
            "X-Title": "ParcelPilot Orbit",
        },
    )


def active_model_label() -> str:
    """Human-readable provider/model, for logs and the UI."""
    return f"{LLM_PROVIDER}:{DEFAULT_MODEL or '(unset)'}"



def build_model(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
):
    """Construct a chat model from explicit arguments rather than the env.

    The hosted app lets a reviewer supply their own key at runtime. Writing that
    key into ``os.environ`` would leak it across sessions on a shared
    deployment, so the UI builds a per-session model here and injects it into
    ``create_orbit_graph(model=...)`` instead.
    """
    provider = (provider or LLM_PROVIDER).strip().lower()
    model = model or DEFAULT_MODEL or _PROVIDER_DEFAULT_MODEL.get(provider, "")

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        if not (api_key or os.getenv("ANTHROPIC_API_KEY")):
            raise ProviderConfigError("No Anthropic API key supplied.")
        kwargs = {"api_key": api_key} if api_key else {}
        return ChatAnthropic(
            model=model or ANTHROPIC_DEFAULT_MODEL,
            max_tokens=DEFAULT_MAX_TOKENS,
            thinking=DEFAULT_THINKING,
            output_config={"effort": DEFAULT_EFFORT},
            **kwargs,
        )

    from langchain_openai import ChatOpenAI

    if provider == "ollama":
        return ChatOpenAI(
            model=model or OLLAMA_DEFAULT_MODEL,
            base_url=OLLAMA_BASE_URL,
            api_key="ollama",
            temperature=0,
            max_tokens=int(os.getenv("PARCELPILOT_AGENT_MAX_TOKENS", "4096")),
            timeout=float(os.getenv("PARCELPILOT_AGENT_TIMEOUT", "600")),
        )

    if provider == "openrouter":
        key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise ProviderConfigError("No OpenRouter API key supplied.")
        if not model:
            raise ProviderConfigError("No OpenRouter model named.")
        return ChatOpenAI(
            model=model,
            base_url=OPENROUTER_BASE_URL,
            api_key=key,
            temperature=0,
            max_tokens=DEFAULT_MAX_TOKENS,
            max_retries=5,
            timeout=180,
            default_headers={"X-Title": "ParcelPilot Orbit"},
        )

    raise ProviderConfigError(f"Unknown provider {provider!r}.")

def provider_configured() -> bool:
    """True when the selected provider has everything it needs to construct."""
    if LLM_PROVIDER == "openrouter":
        return bool(os.getenv("OPENROUTER_API_KEY") and DEFAULT_MODEL)
    if LLM_PROVIDER == "ollama":
        return bool(DEFAULT_MODEL or OLLAMA_DEFAULT_MODEL)
    if LLM_PROVIDER == "anthropic":
        return bool(os.getenv("ANTHROPIC_API_KEY"))
    return False


def provider_hint() -> str:
    """What is missing, phrased as an instruction."""
    if LLM_PROVIDER == "openrouter":
        if not os.getenv("OPENROUTER_API_KEY"):
            return "`OPENROUTER_API_KEY` is not set."
        if not DEFAULT_MODEL:
            return (
                "`PARCELPILOT_AGENT_MODEL` is not set. Run "
                "`python scripts/check_openrouter_models.py --free-only`."
            )
        return ""
    if LLM_PROVIDER == "ollama":
        return ""  # Reachability is checked when the first request is made.
    if LLM_PROVIDER == "anthropic" and not os.getenv("ANTHROPIC_API_KEY"):
        return "`ANTHROPIC_API_KEY` is not set."
    return ""


# --------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------



# --------------------------------------------------------------------------
# Entity grounding
# --------------------------------------------------------------------------

# Record identifiers look like ORD-1001, TKT-501, ACCT-001. Deliberately
# generic: the prefixes are data, not constants.
ENTITY_ID_RE = re.compile(r"\b([A-Z]{2,6}-\d{2,8})\b")

MAX_GROUNDED_ENTITIES = 6


def _resolve_entity(user_context: UserContext, entity_id: str):
    """Find the record for an id, scoped to what this session may see.

    Resolution goes through `scoped_query`, so a customer asking about another
    tenant's order resolves to nothing. Grounding must never become a way around
    the isolation boundary.
    """
    from src.db.session import list_tables, scoped_query, table_columns
    from src.tools.action_tool import ACTION_TABLE

    for table in list_tables():
        # The agent's own audit log is not operational state. Resolving against
        # it surfaces a *previous* staged action for the same target, which
        # reads as "already handled" and suppresses the new one.
        if table == ACTION_TABLE:
            continue

        columns = table_columns(table)
        # Try the table's own key first, so TKT-501 resolves against
        # tickets.ticket_id rather than some other table's foreign key.
        own_key = table.rstrip("s") + "_id"
        columns.sort(key=lambda c: (c.lower() != own_key.lower(), c.lower()))

        for column in columns:
            if not column.lower().endswith("_id"):
                continue
            try:
                rows = scoped_query(
                    user_context, table, filters={column: entity_id}, limit=1
                )
            except Exception:
                continue
            if rows:
                return table, rows[0]
    return None, None


def ground_entities_node(state: OrbitAgentState) -> Dict[str, Any]:
    """Pre-resolve record ids named in the question, before the agent reasons.

    A weaker model will answer an entitlement question from the contract alone
    and never check the record it applies to, which is how you get "cancel with
    no fee" for an order that was already picked up. Asking the model more
    firmly does not fix that reliably.

    So the lookup stops being the model's decision. Any id in the question is
    resolved here, through the tenant-scoped path, and handed to the agent as
    context it already holds. The agent may still query for more; this
    guarantees the floor.
    """
    user_context = _coerce_user(state["user_context"])

    latest = ""
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            latest = message.content if isinstance(message.content, str) else ""
            break
    if not latest:
        return {}

    ids, seen = [], set()
    for match in ENTITY_ID_RE.findall(latest.upper()):
        if match not in seen:
            seen.add(match)
            ids.append(match)
    if not ids:
        return {}

    resolved, missing = [], []
    for entity_id in ids[:MAX_GROUNDED_ENTITIES]:
        table, row = _resolve_entity(user_context, entity_id)
        if row:
            resolved.append((entity_id, table, row))
        else:
            missing.append(entity_id)

    lines = [
        "PRE-RESOLVED RECORDS (fetched for you from the operational database, "
        "already scoped to this session). Treat these as the authoritative "
        "current state and reason from them; do not contradict them:"
    ]
    for entity_id, table, row in resolved:
        rendered = ", ".join(f"{k}={v!r}" for k, v in row.items() if v is not None)
        lines.append(f"  - {entity_id} (from {table}): {rendered}")
    for entity_id in missing:
        lines.append(
            f"  - {entity_id}: NOT FOUND in any record this session may read. "
            "Do not invent details for it; say it could not be located."
        )

    grounded = "\n".join(lines)

    trace = {
        "tool_name": "query_operational_data",
        "input_args": {"auto_grounding": ids[:MAX_GROUNDED_ENTITIES]},
        "status": "success",
        "purpose": "Automatic pre-resolution of record ids named in the question",
        "executed_sql": "scoped_query(table, {id_column: value}) per identifier",
        "row_count": len(resolved),
        "scope_applied": (
            f"account_id = {user_context.account_id}"
            if user_context.role.value == "customer"
            else "unscoped (internal_ops)"
        ),
        "output_summary": grounded[:600],
    }

    return {"grounded_context": grounded, "tool_traces": [trace]}


def make_agent_node(model: Optional[Any] = None):
    """Build the reasoning node, optionally with an injected model (for tests)."""

    def agent_node(state: OrbitAgentState) -> Dict[str, Any]:
        user_context = _coerce_user(state["user_context"])
        clock = state.get("reference_time") or get_reference_now()

        system_text = build_system_prompt(
            user_context, snapshot_clock=clock.strftime("%Y-%m-%d %H:%M:%S")
        )
        grounded = state.get("grounded_context")
        if grounded:
            system_text = f"{system_text}\n\n### {grounded}\n"
        system_msg = SystemMessage(content=system_text)

        llm = model if model is not None else _default_model()
        bound = llm.bind_tools(build_tools(user_context))

        response = bound.invoke([system_msg] + list(state["messages"]))
        return {"messages": [response]}

    return agent_node


def _build_trace(
    name: str, args: Dict[str, Any], result: Any, payload: str
) -> Dict[str, Any]:
    """Structure a tool result for the UI trace visualiser.

    Citations and executed SQL are lifted into named fields rather than left
    inside a truncated JSON blob, so the interface can render authority badges
    and the exact scoped query without re-parsing.
    """
    trace: Dict[str, Any] = {
        "tool_name": name,
        "input_args": args,
        "output_summary": payload[:600],
    }

    if not isinstance(result, dict):
        return trace

    trace["status"] = result.get("status")

    if name == "search_knowledge_base":
        trace["citations"] = [
            {
                "source_file": r.get("source_file"),
                "citation": r.get("citation"),
                "tier": r.get("tier"),
                "authority": r.get("authority"),
                "applies_to": r.get("applies_to"),
                "context_only": r.get("context_only", False),
            }
            for r in result.get("results", [])
        ]
        trace["highest_authority_tier"] = result.get("highest_authority_tier")

    elif name == "query_operational_data":
        trace["executed_sql"] = args.get("query")
        trace["purpose"] = args.get("purpose")
        trace["row_count"] = result.get("row_count")
        trace["scope_applied"] = result.get("scope_applied")
        trace["accessible_tables"] = result.get("accessible_tables")
        trace["error_message"] = result.get("error_message")

    elif name == "get_operational_schema":
        trace["tables"] = sorted((result.get("tables") or {}).keys())
        trace["scope_applied"] = result.get("scope")

    elif name == STAGING_TOOL_NAME:
        trace["action_id"] = result.get("action_id")
        trace["action_type"] = result.get("action_type")
        trace["target_id"] = result.get("target_id")
        trace["executed"] = result.get("executed")

    return trace


def tool_executor_node(state: OrbitAgentState) -> Dict[str, Any]:
    """Execute the tool calls the model requested, recording a trace for each.

    Tools are rebuilt from the *state's* user context on every call, so the
    tenant binding cannot drift from the authenticated session.
    """
    user_context = _coerce_user(state["user_context"])
    registry = tools_by_name(user_context)

    last = state["messages"][-1]
    tool_calls = getattr(last, "tool_calls", None) or []

    messages: List[BaseMessage] = []
    traces: List[Dict[str, Any]] = []
    staged: List[Dict[str, Any]] = []
    updates: Dict[str, Any] = {}

    for call in tool_calls:
        name = call["name"]
        args = call.get("args") or {}
        tool = registry.get(name)

        if tool is None:
            result: Any = {
                "status": "error",
                "error_message": f"Unknown tool '{name}'.",
            }
        else:
            try:
                result = tool.invoke(args)
            except Exception as exc:
                result = {
                    "status": "error",
                    "error_message": f"{type(exc).__name__}: {exc}",
                }

        # The confirmation token must never reach the model. It is the proof
        # that an approval came from the UI rather than from the agent, so it is
        # stripped from what goes back into context and kept only in graph
        # state. Without this the model happily prints it in its answer, which
        # would let a later turn "approve" its own staged action.
        visible = result
        if isinstance(result, dict) and "confirmation_token" in result:
            visible = {k: v for k, v in result.items() if k != "confirmation_token"}
            visible["confirmation"] = (
                "A confirmation token was issued to the user interface. You do "
                "not have it and cannot approve this action yourself."
            )

        payload = json.dumps(visible, default=str)
        messages.append(
            ToolMessage(content=payload, tool_call_id=call["id"], name=name)
        )
        traces.append(_build_trace(name, args, visible, payload))

        # Staging arms the breakpoint for this turn.
        if (
            name == STAGING_TOOL_NAME
            and isinstance(result, dict)
            and result.get("status") == "success"
        ):
            staged.append(result)
            updates["is_halted_for_approval"] = True
            updates["pending_action_id"] = result["action_id"]
            updates["pending_confirmation_token"] = result["confirmation_token"]

    updates["messages"] = messages
    updates["tool_traces"] = traces
    updates["staged_actions"] = staged
    return updates


def execute_action_node(state: OrbitAgentState) -> Dict[str, Any]:
    """Commit or reject the staged action. Reached only past the interrupt."""
    from src.tools.action_tool import commit_action

    action_id = state.get("pending_action_id")
    token = state.get("pending_confirmation_token")
    approved = state.get("approval_granted")

    cleared = {
        "is_halted_for_approval": False,
        "pending_action_id": None,
        "pending_confirmation_token": None,
        "approval_granted": None,
    }

    if not action_id:
        return {**cleared, "messages": []}

    if approved is None:
        # Resumed without a decision: refuse rather than assume consent.
        return {
            **cleared,
            "is_halted_for_approval": True,
            "pending_action_id": action_id,
            "pending_confirmation_token": token,
            "messages": [
                AIMessage(
                    content=(
                        f"Action {action_id} is still awaiting your explicit "
                        "approval. It has not been executed."
                    )
                )
            ],
        }

    try:
        committed = commit_action(action_id, bool(approved), token)
        verb = "executed" if approved else "rejected"
        content = (
            f"Action {committed.action_id} ({committed.action_type} on "
            f"{committed.target_id}) has been {verb}."
        )
    except Exception as exc:
        content = f"Action {action_id} could not be completed: {exc}"

    return {**cleared, "messages": [AIMessage(content=content)]}


# --------------------------------------------------------------------------
# Routing
# --------------------------------------------------------------------------


def should_continue(state: OrbitAgentState) -> Literal["tools", "execute_action", "__end__"]:
    """Decide the next hop after the agent speaks."""
    last = state["messages"][-1] if state.get("messages") else None

    if getattr(last, "tool_calls", None):
        return "tools"

    if state.get("is_halted_for_approval") and state.get("pending_action_id"):
        # Pause here: interrupt_before stops the graph ahead of this node.
        return EXECUTE_NODE

    return END


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------


def default_checkpointer():
    """A durable checkpointer, so a pending approval survives a restart.

    `MemorySaver` loses every in-flight approval when the process stops, which
    for a human-in-the-loop gate is the one moment that matters: an operator
    who is mid-decision when the app redeploys should not silently lose the
    staged action. SQLite is stored next to the other processed artefacts.

    Falls back to MemorySaver if the sqlite checkpointer is unavailable, so a
    minimal install still runs.
    """
    # Tests pin this to memory: durable checkpoints persist across runs, so a
    # suite reusing fixed thread ids would accumulate state from earlier runs.
    if os.getenv("PARCELPILOT_CHECKPOINTER", "").lower() == "memory":
        return MemorySaver()

    try:
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver

        from src.config import PROCESSED_DIR

        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        path = PROCESSED_DIR / "checkpoints.sqlite"
        # check_same_thread=False: Streamlit serves reruns from a worker thread.
        conn = sqlite3.connect(str(path), check_same_thread=False)
        return SqliteSaver(conn)
    except Exception:
        return MemorySaver()


def create_orbit_graph(model: Optional[Any] = None, checkpointer: Optional[Any] = None):
    """Compile the resolution graph with its HITL breakpoint."""
    workflow = StateGraph(OrbitAgentState)

    workflow.add_node("ground", ground_entities_node)
    workflow.add_node("agent", make_agent_node(model))
    workflow.add_node("tools", tool_executor_node)
    workflow.add_node(EXECUTE_NODE, execute_action_node)

    workflow.set_entry_point("ground")
    workflow.add_edge("ground", "agent")
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", EXECUTE_NODE: EXECUTE_NODE, END: END},
    )
    workflow.add_edge("tools", "agent")
    workflow.add_edge(EXECUTE_NODE, "agent")

    return workflow.compile(
        checkpointer=checkpointer or default_checkpointer(),
        interrupt_before=[EXECUTE_NODE],
    )


# Phase 0 name retained.
build_graph = create_orbit_graph


# --------------------------------------------------------------------------
# Convenience driver
# --------------------------------------------------------------------------


def run_turn(
    graph,
    user_context: UserContext,
    user_message: str,
    thread_id: str,
) -> Dict[str, Any]:
    """Run one user turn. Returns the state, paused at the breakpoint if armed."""
    config = {"configurable": {"thread_id": thread_id}}
    graph.invoke(
        initial_state(user_context, [HumanMessage(content=user_message)]),
        config=config,
    )
    return graph.get_state(config).values


def resume_with_approval(
    graph,
    thread_id: str,
    approved: bool,
    confirmation_token: Optional[str] = None,
) -> Dict[str, Any]:
    """Answer a pending breakpoint and let the graph continue.

    ``confirmation_token`` is the out-of-band token the UI received when the
    action was staged. Supplying it proves the approval originated from the
    surface that holds the token rather than from anything in the model's
    context. When supplied it must match, or the graph is not resumed at all.
    """
    import secrets

    config = {"configurable": {"thread_id": thread_id}}

    if confirmation_token is not None:
        expected = graph.get_state(config).values.get("pending_confirmation_token")
        if not expected or not secrets.compare_digest(
            str(confirmation_token), str(expected)
        ):
            raise PermissionError(
                "Confirmation token does not match the staged action. "
                "Execution refused."
            )

    graph.update_state(config, {"approval_granted": bool(approved)})
    graph.invoke(None, config=config)
    return graph.get_state(config).values


def pending_approval(graph, thread_id: str) -> Optional[Dict[str, Any]]:
    """Return the action awaiting approval on this thread, if any."""
    config = {"configurable": {"thread_id": thread_id}}
    values = graph.get_state(config).values
    if values.get("is_halted_for_approval") and values.get("pending_action_id"):
        return {
            "action_id": values["pending_action_id"],
            "staged_actions": values.get("staged_actions", []),
        }
    return None
