"""ParcelPilot Orbit - Enterprise control plane.

Two surfaces over the Phase 0/1 foundation:

* **Autonomous Resolution Agent** - the chat surface, with a transparent tool
  trace for every turn and an interactive approval card for staged actions.
* **Operations Intelligence Plane** - the proactive detection dashboard, for
  internal operations users.

The persona switcher is not cosmetic: selecting a persona swaps the
``UserContext`` that the tool factory closes over, so what the agent can see
changes at the data layer. The Operations tab is hidden for customers *and*
every detector behind it independently refuses a customer session -- the hidden
tab is convenience, the refusal is the control.
"""

from __future__ import annotations

import html
import json
import os
import uuid
from typing import Any, Dict, List, Optional

import streamlit as st

st.set_page_config(
    page_title="ParcelPilot Orbit",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _bridge_secrets() -> None:
    """Expose Streamlit secrets as environment variables.

    This runs BEFORE the project modules are imported, and the ordering is not
    cosmetic. `src.agent.graph` reads PARCELPILOT_LLM_PROVIDER as it loads, so
    bridging afterwards left a correctly configured deployment stuck on the
    default provider and reporting a missing key. Reading st.secrets raises
    when no secrets file exists, which is the normal local case, so it is
    guarded.
    """
    for key in (
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
        "PARCELPILOT_LLM_PROVIDER",
        "PARCELPILOT_AGENT_MODEL",
        "PARCELPILOT_EMBEDDING_PROVIDER",
        "PARCELPILOT_SNAPSHOT_OVERRIDE",
    ):
        if os.getenv(key):
            continue
        try:
            if key in st.secrets:
                os.environ[key] = str(st.secrets[key])
        except Exception:
            pass


_bridge_secrets()

# Imported after the bridge, deliberately: these modules read configuration
# from the environment as they load.
from src.agent.graph import (  # noqa: E402
    active_model_label,
    provider_configured,
    provider_hint,
)
from src.config import (  # noqa: E402
    CHROMA_DIR,
    DUCKDB_PATH,
    RAW_DIR,
    find_workbook,
    get_reference_now,
)
from src.models.schemas import (  # noqa: E402
    ActionStatus,
    UserContext,
    UserRole,
)


@st.cache_resource(show_spinner="Building the knowledge base, first boot only")
def _bootstrap_ingestion() -> str:
    """Ingest on first boot when the raw pack is present but nothing is built.

    Runs before the persona list loads, because personas come from the accounts
    table. Loading them first meant a fresh deployment always fell back to the
    hardcoded pair and never showed the real accounts.
    """
    if DUCKDB_PATH.exists() and CHROMA_DIR.exists():
        return "ready"
    if find_workbook() is None:
        return "no-data"
    try:
        from src.ingestion.run_ingestion import run

        run()
        return "built"
    except Exception as exc:
        return f"failed: {type(exc).__name__}: {exc}"


BOOTSTRAP = _bootstrap_ingestion()
# --------------------------------------------------------------------------
# Industrial slate design system
# --------------------------------------------------------------------------

st.markdown(
    """
    <style>
      :root {
        --slate-900: #0F172A;
        --slate-800: #1E293B;
        --slate-700: #334155;
        --slate-400: #94A3B8;
        --slate-100: #F1F5F9;
        --indigo:    #6366F1;
        --emerald:   #10B981;
        --amber:     #F59E0B;
        --rose:      #F43F5E;
      }
      .stApp { background-color: var(--slate-900); }

      .orbit-card {
        background: var(--slate-800);
        border: 1px solid var(--slate-700);
        border-radius: 10px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
      }
      .orbit-card-accent {
        border-left: 4px solid var(--indigo);
      }
      .orbit-card-warn {
        border-left: 4px solid var(--amber);
        background: rgba(245, 158, 11, 0.07);
      }

      .badge {
        display: inline-block;
        padding: 0.14rem 0.55rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        margin-right: 0.35rem;
        white-space: nowrap;
      }
      .badge-tier1   { background: rgba(99,102,241,.18);  color: #A5B4FC;
                       border: 1px solid rgba(99,102,241,.45); }
      .badge-tier2   { background: rgba(16,185,129,.15);  color: #6EE7B7;
                       border: 1px solid rgba(16,185,129,.4); }
      .badge-tier3   { background: rgba(148,163,184,.15); color: #CBD5E1;
                       border: 1px solid rgba(148,163,184,.35); }
      .badge-context { background: rgba(245,158,11,.15);  color: #FCD34D;
                       border: 1px solid rgba(245,158,11,.4); }
      .badge-breach  { background: rgba(244,63,94,.16);   color: #FDA4AF;
                       border: 1px solid rgba(244,63,94,.45); }
      .badge-tool    { background: rgba(99,102,241,.14);  color: #C7D2FE;
                       border: 1px solid rgba(99,102,241,.35);
                       font-family: ui-monospace, monospace; }

      .muted { color: var(--slate-400); font-size: 0.83rem; line-height: 1.5; }

      /* Breathing room between a label and the detail it introduces. */
      .trace-query {
        color: var(--slate-400);
        font-size: 0.83rem;
        line-height: 1.5;
        margin-bottom: 0.9rem;
      }
      .cite-row { margin-bottom: 0.45rem; line-height: 1.9; }
      .clock-note { margin-top: 0.55rem; display: block; }
      .mono  { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }

      .clock-box {
        background: rgba(99,102,241,.10);
        border: 1px solid rgba(99,102,241,.35);
        border-radius: 8px;
        padding: 0.85rem 0.9rem 0.95rem;
        margin-bottom: 0.5rem;
      }
      .clock-value {
        font-family: ui-monospace, monospace;
        font-size: 1.02rem;
        color: #C7D2FE;
        font-weight: 600;
      }
      div[data-testid="stMetricValue"] { font-size: 1.6rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Personas
# --------------------------------------------------------------------------

def _load_personas() -> Dict[str, UserContext]:
    """Build the persona list from the accounts table, with a static fallback.

    Account ids are workbook data, not a constant: the real pack uses
    ACCT-001/ACCT-002, and hardcoding a guess would silently scope every
    customer session to an account that does not exist. Reading them means the
    switcher always matches the ingested data.
    """
    personas: Dict[str, UserContext] = {}
    try:
        from src.db.session import get_connection

        with get_connection() as con:
            tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
            table = next((t for t in tables if "account" in t.lower()), None)
            if table:
                cols = [
                    r[1] for r in
                    con.execute(f'PRAGMA table_info("{table}")').fetchall()
                ]
                lower = {c.lower(): c for c in cols}
                id_col = lower.get("account_id")
                name_col = lower.get("account_name") or lower.get("name")
                plan_col = lower.get("plan")
                if id_col and name_col:
                    select = f'"{id_col}", "{name_col}"' + (
                        f', "{plan_col}"' if plan_col else ""
                    )
                    for row in con.execute(
                        f'SELECT {select} FROM "{table}" ORDER BY "{id_col}"'
                    ).fetchall():
                        acct, name = str(row[0]), str(row[1])
                        plan = str(row[2]) if plan_col and len(row) > 2 else ""
                        label = f"🏢 {name}" + (f" ({plan})" if plan else "")
                        personas[label] = UserContext(
                            user_id=f"cust-{acct.lower()}",
                            role=UserRole.CUSTOMER,
                            account_id=acct,
                            account_name=name,
                        )
    except Exception:
        personas = {}

    if not personas:
        personas = {
            "🏢 Northstar Logistics (Enterprise)": UserContext(
                user_id="cust-acct-001", role=UserRole.CUSTOMER,
                account_id="ACCT-001", account_name="Northstar Logistics",
            ),
            "🏭 LumenWorks (Growth)": UserContext(
                user_id="cust-acct-002", role=UserRole.CUSTOMER,
                account_id="ACCT-002", account_name="LumenWorks",
            ),
        }

    personas["🛡️ Internal Support & Operations Lead"] = UserContext(
        user_id="u-ops-1",
        role=UserRole.INTERNAL_OPS,
        account_id=None,
        account_name="ParcelPilot Operations",
    )
    return personas


PERSONAS: Dict[str, UserContext] = _load_personas()

SCENARIOS = [
    "Can Northstar cancel ORD-1001 without a cancellation fee? Explain why.",
    "A pickup is more than 2 hours late and the carrier is at fault. "
    "Am I eligible for a service credit?",
    "What is the first-response SLA for a P1 incident on my account?",
    "Ticket TKT-501 has been open too long. Please escalate it.",
]


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------


def _init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending_approval", None)
    st.session_state.setdefault("session_nonce", uuid.uuid4().hex[:8])
    st.session_state.setdefault("persona_name", list(PERSONAS)[0])
    st.session_state.setdefault("trace_offset", 0)
    st.session_state.setdefault("queued_prompt", None)


_init_state()


@st.cache_resource(show_spinner=False)
def _get_graph(provider: str = "", model: str = "", api_key: str = ""):
    """Compiled once per (provider, model, key). The MemorySaver behind it keeps
    a pending approval alive across reruns and page reloads; threads keep
    sessions apart.

    Keyed on the credential so a reviewer supplying their own key on the hosted
    app gets their own graph rather than sharing one built with someone else's.
    """
    from src.agent.graph import build_model, create_orbit_graph

    if provider or model or api_key:
        return create_orbit_graph(model=build_model(provider or None,
                                                    model or None,
                                                    api_key or None))
    return create_orbit_graph()


def _session_llm() -> tuple[str, str, str]:
    """(provider, model, key) chosen in the sidebar, or empty for the default."""
    return (
        st.session_state.get("byok_provider", ""),
        st.session_state.get("byok_model", ""),
        st.session_state.get("byok_key", ""),
    )


def _thread_id(user: UserContext) -> str:
    """One conversation thread per persona per browser session."""
    return f"{st.session_state.session_nonce}-{user.account_id or 'GLOBAL'}"


def _reset_conversation() -> None:
    st.session_state.messages = []
    st.session_state.pending_approval = None
    st.session_state.trace_offset = 0
    st.session_state.session_nonce = uuid.uuid4().hex[:8]


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 🛰️ ParcelPilot Orbit")
    st.markdown(
        '<div class="muted">Autonomous Resolution Agent &amp; '
        "Operations Intelligence Plane</div>",
        unsafe_allow_html=True,
    )
    st.divider()

    persona_name = st.radio(
        "Active workspace", list(PERSONAS), key="persona_name"
    )
    user_context: UserContext = PERSONAS[persona_name]

    # A keyed widget has already written the new value into session_state by the
    # time this line runs, so the previous selection must be tracked separately.
    if st.session_state.get("last_persona") != persona_name:
        if st.session_state.get("last_persona") is not None:
            # Switching identity must not carry conversation or approvals across.
            _reset_conversation()
        st.session_state.last_persona = persona_name

    scope_label = user_context.account_id or "GLOBAL"
    st.markdown(
        f'<div class="muted">Role <span class="mono">{user_context.role.value}</span>'
        f' &nbsp;·&nbsp; Scope <span class="mono">{scope_label}</span></div>',
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown(
        f'<div class="muted">Model <span class="mono">'
        f"{active_model_label()}</span></div>",
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("**Snapshot reference clock**")
    st.markdown(
        f'<div class="clock-box"><span class="clock-value">'
        f"{get_reference_now().strftime('%Y-%m-%d %H:%M:%S')}</span><br>"
        '<span class="muted clock-note">This value is immutable. Every SLA and '
        "lateness calculation is measured against it. The real world clock is "
        "never used.</span></div>",
        unsafe_allow_html=True,
    )

    st.divider()
    with st.expander("🔑 Use your own API key (optional)"):
        st.caption(
            "This demo runs on a local model by default. To try it with a "
            "hosted model, supply your own key below. The key is held for this "
            "browser session only and it is never stored."
        )
        byok_provider = st.selectbox(
            "Provider",
            ["(use server default)", "openrouter", "anthropic"],
            key="byok_provider_choice",
        )
        if byok_provider != "(use server default)":
            st.session_state.byok_provider = byok_provider
            st.session_state.byok_key = st.text_input(
                "API key", type="password", key="byok_key_input"
            )
            default_model = (
                "claude-opus-5" if byok_provider == "anthropic"
                else "nvidia/nemotron-3-super-120b-a12b:free"
            )
            st.session_state.byok_model = st.text_input(
                "Model", value=default_model, key="byok_model_input"
            )
            if st.session_state.get("byok_key"):
                st.success("Key set for this session.")
        else:
            st.session_state.byok_provider = ""
            st.session_state.byok_key = ""
            st.session_state.byok_model = ""

    st.divider()
    st.markdown("**Quick scenarios**")
    for i, scenario in enumerate(SCENARIOS):
        if st.button(scenario, key=f"scenario_{i}", width='stretch'):
            st.session_state.queued_prompt = scenario
            st.rerun()

    st.divider()
    if st.button("🔄 Reset conversation", width='stretch'):
        _reset_conversation()
        st.rerun()


# --------------------------------------------------------------------------
# Readiness
# --------------------------------------------------------------------------

def _operational_data_ready() -> bool:
    """True only when real operational tables exist.

    A bare file check is not enough. The action log creates the database on its
    first write, so an empty DuckDB holding only an audit table would report
    ready and quietly mask a failed ingestion.
    """
    if not DUCKDB_PATH.exists():
        return False
    try:
        from src.db.session import list_tables

        return any(t != "agent_action_log" for t in list_tables())
    except Exception:
        return False


DB_READY = _operational_data_ready()
KB_READY = CHROMA_DIR.exists()
LLM_READY = provider_configured() or bool(st.session_state.get("byok_key"))
AGENT_READY = DB_READY and KB_READY and LLM_READY


# --------------------------------------------------------------------------
# Renderers
# --------------------------------------------------------------------------

TIER_BADGE = {
    1: ("badge-tier1", "TIER 1 · AGREEMENT"),
    2: ("badge-tier2", "TIER 2 · POLICY"),
    3: ("badge-tier3", "TIER 3 · OPS"),
}


def _tier_badge(tier: Optional[int], context_only: bool) -> str:
    if context_only:
        return '<span class="badge badge-context">CONTEXT ONLY · UNTRUSTED</span>'
    cls, label = TIER_BADGE.get(int(tier or 3), ("badge-tier3", "REFERENCE"))
    return f'<span class="badge {cls}">{label}</span>'


def render_trace(traces: List[Dict[str, Any]]) -> None:
    """Expandable execution trace: which tools ran, on what, with what authority."""
    if not traces:
        return

    pills = " ".join(
        f'<span class="badge badge-tool">{html.escape(str(t.get("tool_name")))}</span>'
        for t in traces
    )
    st.markdown(pills, unsafe_allow_html=True)

    with st.expander(f"🔍 Agent Execution & Verification Trace ({len(traces)} steps)"):
        for i, trace in enumerate(traces, start=1):
            name = trace.get("tool_name", "unknown")
            st.markdown(f"**Step {i} · `{name}`**")

            if name == "search_knowledge_base":
                query = trace.get("input_args", {}).get("query", "")
                st.markdown(
                    f'<div class="trace-query">Query: {html.escape(str(query))}'
                    "</div>",
                    unsafe_allow_html=True,
                )
                citations = trace.get("citations") or []
                if not citations:
                    st.markdown('<div class="muted">No passages returned.</div>',
                                unsafe_allow_html=True)
                for c in citations:
                    badge = _tier_badge(c.get("tier"), c.get("context_only", False))
                    st.markdown(
                        f'<div class="cite-row">{badge}<span class="mono">'
                        f'{html.escape(str(c.get("citation") or c.get("source_file")))}'
                        f'</span> <span class="muted">applies to '
                        f'{html.escape(str(c.get("applies_to")))}</span></div>',
                        unsafe_allow_html=True,
                    )

            elif name == "query_operational_data":
                if trace.get("purpose"):
                    st.markdown(
                        f'<div class="muted">Purpose: '
                        f'{html.escape(str(trace["purpose"]))}</div>',
                        unsafe_allow_html=True,
                    )
                if trace.get("executed_sql"):
                    st.code(trace["executed_sql"], language="sql")
                scope = trace.get("scope_applied")
                rows = trace.get("row_count")
                st.markdown(
                    f'<div class="muted">Scope enforced: '
                    f'<span class="mono">{html.escape(str(scope))}</span>'
                    f" · rows returned: {rows}</div>",
                    unsafe_allow_html=True,
                )
                if trace.get("error_message"):
                    st.warning(trace["error_message"])

            elif name == "get_operational_schema":
                st.markdown(
                    f'<div class="muted">Visible tables: '
                    f'<span class="mono">{html.escape(str(trace.get("tables")))}'
                    f"</span></div>",
                    unsafe_allow_html=True,
                )

            elif name == "stage_operational_action":
                st.markdown(
                    f'<div class="muted">Staged '
                    f'<span class="mono">{html.escape(str(trace.get("action_type")))}'
                    f'</span> on <span class="mono">'
                    f'{html.escape(str(trace.get("target_id")))}</span> · '
                    f"executed: {trace.get('executed')}</div>",
                    unsafe_allow_html=True,
                )

            else:
                st.code(str(trace.get("output_summary", ""))[:600])

            if i < len(traces):
                st.markdown("---")


def render_approval_card(pending: Dict[str, Any], user: UserContext) -> None:
    """The HITL gate: nothing has executed until a button here is pressed."""
    action = pending["action"]

    st.markdown(
        f"""
        <div class="orbit-card orbit-card-warn">
          <span class="badge badge-context">PENDING CONFIRMATION</span>
          <div style="margin-top:.6rem;font-size:1.05rem;font-weight:600;">
            {html.escape(str(action.get('action_type')))} →
            <span class="mono">{html.escape(str(action.get('target_id')))}</span>
          </div>
          <div class="muted" style="margin-top:.4rem;">
            {html.escape(str(action.get('summary')))}
          </div>
          <div class="muted" style="margin-top:.5rem;">
            Audit ID <span class="mono">{html.escape(str(action.get('action_id')))}</span>
            · this action has <strong>not</strong> been executed.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    payload = action.get("payload") or {}
    if payload:
        with st.expander("Proposed payload"):
            st.json(payload)

    approve_col, reject_col, _ = st.columns([1, 1, 2])

    if approve_col.button("✅ Confirm & Execute", type="primary",
                          width='stretch'):
        _resolve_approval(pending, user, approved=True)

    if reject_col.button("✖ Reject & Cancel", width='stretch'):
        _resolve_approval(pending, user, approved=False)


def _resolve_approval(pending: Dict[str, Any], user: UserContext, approved: bool) -> None:
    """Pass the out-of-band token back into the graph and resume it."""
    from src.agent.graph import resume_with_approval

    graph = _get_graph(*_session_llm())
    try:
        state = resume_with_approval(
            graph,
            thread_id=_thread_id(user),
            approved=approved,
            confirmation_token=pending["token"],
        )
    except PermissionError as exc:
        st.error(f"Approval refused: {exc}")
        return
    except Exception as exc:
        st.error(f"Could not complete the action: {exc}")
        return

    from src.agent.graph import message_text

    messages = state.get("messages", [])
    outcome = message_text(messages[-1]) if messages else (
        "Action executed." if approved else "Action rejected."
    )

    st.session_state.messages.append(
        {"role": "assistant", "content": outcome, "traces": []}
    )
    st.session_state.pending_approval = None
    st.session_state.trace_offset = len(state.get("tool_traces", []))
    st.rerun()


# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------

if user_context.role == UserRole.INTERNAL_OPS:
    tab_agent, tab_ops = st.tabs(
        ["💬 Autonomous Resolution Agent", "📊 Operations Intelligence Plane"]
    )
else:
    (tab_agent,) = st.tabs(["💬 Autonomous Resolution Agent"])
    tab_ops = None


# ---------------------------- Tab 1: agent --------------------------------

with tab_agent:
    st.markdown("#### Autonomous Resolution Agent")
    st.markdown(
        f'<div class="muted">Answering as <strong>'
        f"{html.escape(str(user_context.account_name))}</strong> · every data "
        f"read is scoped to <span class=\"mono\">{scope_label}</span> in the "
        "data layer.</div>",
        unsafe_allow_html=True,
    )
    st.write("")

    if BOOTSTRAP.startswith("failed"):
        st.error(f"**Ingestion failed on boot.** {BOOTSTRAP[8:]}")
    if not DB_READY or not KB_READY:
        st.warning(
            "**Foundation not built.** Place the candidate data pack in "
            "`data/raw/` and run `python -m src.ingestion.run_ingestion`."
        )
    if not LLM_READY:
        st.info(
            f"**Agent not configured.** {provider_hint()} The chat surface is "
            "disabled. The trace, approval, and analytics surfaces below still "
            "work against staged data."
        )

    # A single ask box, placed where the eye already is. Streamlit's built in
    # chat_input pins itself to the very bottom of the page, below the audit
    # trail and the dashboard, which made it easy to miss and produced two
    # competing inputs on screen. This is the only entry point now.
    with st.form("ask_form", clear_on_submit=True):
        field, button = st.columns([6, 1])
        typed = field.text_input(
            "Ask a question",
            placeholder="Ask anything about your orders, tickets, "
            "entitlements, or request an action...",
            label_visibility="collapsed",
            disabled=not AGENT_READY,
        )
        submitted = button.form_submit_button(
            "Ask", type="primary", width="stretch", disabled=not AGENT_READY
        )

    if submitted and typed.strip():
        st.session_state.queued_prompt = typed.strip()
        st.rerun()

    st.write("")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_trace(message.get("traces") or [])

    if st.session_state.pending_approval:
        render_approval_card(st.session_state.pending_approval, user_context)

    prompt = None
    if st.session_state.queued_prompt and AGENT_READY:
        prompt = st.session_state.queued_prompt
        st.session_state.queued_prompt = None

    if prompt:
        if st.session_state.pending_approval:
            st.warning(
                "Resolve the pending action above before sending another request."
            )
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})

            from src.agent.graph import message_text, run_turn

            graph = _get_graph(*_session_llm())
            with st.spinner("Reasoning…"):
                try:
                    state = run_turn(
                        graph,
                        user_context,
                        prompt,
                        thread_id=_thread_id(user_context),
                    )
                except Exception as exc:
                    state = None
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": f"The agent could not complete this turn: `{exc}`",
                            "traces": [],
                        }
                    )

            if state is not None:
                # Traces accumulate across the thread; show only this turn's.
                all_traces = state.get("tool_traces", [])
                new_traces = all_traces[st.session_state.trace_offset:]
                st.session_state.trace_offset = len(all_traces)

                messages = state.get("messages", [])
                answer = (
                    message_text(messages[-1]) if messages else "(no response)"
                )

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "traces": new_traces}
                )

                if state.get("is_halted_for_approval") and state.get("pending_action_id"):
                    staged = state.get("staged_actions") or []
                    latest = staged[-1] if staged else {}
                    st.session_state.pending_approval = {
                        "action": {
                            "action_id": state["pending_action_id"],
                            "action_type": latest.get("action_type"),
                            "target_id": latest.get("target_id"),
                            "summary": latest.get("summary"),
                            "payload": latest.get("payload"),
                        },
                        "token": state.get("pending_confirmation_token"),
                    }

            st.rerun()

    st.divider()
    st.markdown("##### Action audit trail")
    if DB_READY:
        from src.tools.action_tool import list_actions

        actions = list_actions()
        if actions:
            visible = (
                actions
                if user_context.role == UserRole.INTERNAL_OPS
                else [a for a in actions if a.get("account_id") == user_context.account_id]
            )
            st.dataframe(visible, width='stretch', hide_index=True)
        else:
            st.markdown(
                '<div class="muted">No actions staged yet.</div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            '<div class="muted">Audit trail unavailable until ingestion has run.</div>',
            unsafe_allow_html=True,
        )


# ------------------------ Tab 2: operations -------------------------------


def _render_detector(title: str, result: Dict[str, Any], caption: str = "") -> None:
    st.markdown(f"##### {title}")
    if caption:
        st.markdown(f'<div class="muted">{caption}</div>', unsafe_allow_html=True)

    status = result.get("status")
    if status == "unavailable":
        st.info(
            "This detector cannot be computed from the current schema. "
            f"{result.get('reason')}"
        )
        return
    if status == "error":
        st.error(result.get("error_message", "Unknown error."))
        return

    data = result.get("data") or []
    if not data:
        st.markdown('<div class="muted">Nothing detected.</div>',
                    unsafe_allow_html=True)
        return

    st.dataframe(data, width='stretch', hide_index=True)
    if result.get("caveat"):
        st.warning(result["caveat"])


if tab_ops is not None:
    with tab_ops:
        st.markdown("#### Operations Intelligence Plane")
        st.markdown(
            '<div class="muted">Proactive detection across all accounts. '
            "Every detector below independently refuses a customer session. "
            "Hiding this tab is a convenience, not the access control.</div>",
            unsafe_allow_html=True,
        )
        st.write("")

        if not DB_READY:
            st.warning(
                "**Operational database not built.** Place the candidate data "
                "pack in `data/raw/` and run "
                "`python -m src.ingestion.run_ingestion`."
            )
        else:
            from src.analytics.proactive_ops import get_ops_overview

            overview = get_ops_overview(user_context)
            kpis = overview.get("kpis", {})

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("SLA breached", kpis.get("sla_breached", 0))
            c2.metric("Approaching SLA", kpis.get("sla_approaching", 0))
            c3.metric("Systemic clusters", kpis.get("systemic_clusters", 0))
            worst = kpis.get("worst_carrier")
            c4.metric(
                "Worst carrier",
                worst["carrier"] if worst else "n/a",
                f"{worst['late_pickup_pct']}% late" if worst else None,
                delta_color="inverse",
            )

            st.markdown(
                f'<div class="muted">Measured against snapshot clock '
                f'<span class="mono">{overview.get("reference_clock")}</span>'
                "</div>",
                unsafe_allow_html=True,
            )
            st.divider()

            _render_detector(
                "🚚 Carrier delay & SLA breach risk",
                overview.get("carrier_delays", {}),
                "Late-pickup rate and average delay per carrier. Orders still "
                "awaiting pickup are measured against the snapshot clock, so an "
                "overdue-and-waiting pickup counts as late.",
            )
            st.divider()

            tickets = overview.get("urgent_tickets", {})
            _render_detector(
                "🔥 Urgent & overdue tickets",
                tickets,
                f"Ticket age computed from the snapshot clock. "
                f"SLA source: {tickets.get('sla_source', 'n/a')}.",
            )
            st.divider()

            _render_detector(
                "🌐 Systemic incident clusters",
                overview.get("issue_clusters", {}),
                "Issues recurring across multiple accounts. This indicates a "
                "systemic problem rather than one customer having a bad week.",
            )
