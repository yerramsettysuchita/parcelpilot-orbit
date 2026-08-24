"""LangGraph state definition for the ParcelPilot Orbit resolution agent."""

from __future__ import annotations

import operator
from datetime import datetime
from typing import Annotated, Any, Dict, List, Optional, Sequence, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from src.models.schemas import UserContext


class OrbitAgentState(TypedDict, total=False):
    """State carried through the ReAct graph.

    ``user_context`` is injected by the application at session start and is
    never written by the model -- it is the trust anchor that the tool factory
    closes over to scope every data read.

    ``reference_time`` pins the snapshot clock for the whole turn, so every node
    reasons against an identical "now".
    """

    messages: Annotated[Sequence[BaseMessage], add_messages]
    user_context: UserContext
    reference_time: Optional[datetime]

    # Accumulated across the turn rather than overwritten.
    staged_actions: Annotated[List[Dict[str, Any]], operator.add]
    tool_traces: Annotated[List[Dict[str, Any]], operator.add]

    # Records pre-resolved from ids named in the question, injected into the
    # agent's context so grounding does not depend on the model choosing to look.
    grounded_context: Optional[str]

    # Set when the graph interrupts ahead of a state-changing action.
    is_halted_for_approval: bool
    pending_action_id: Optional[str]
    pending_confirmation_token: Optional[str]

    # Populated by the UI when the human answers the interrupt.
    approval_granted: Optional[bool]


def initial_state(
    user_context: UserContext, messages: Sequence[BaseMessage]
) -> Dict[str, Any]:
    """Build a fully-populated starting state for a turn."""
    from src.config import get_reference_now

    return {
        # Stored as a plain dict, not the pydantic model. The checkpointer
        # msgpack-serialises state, and LangGraph warns that unregistered custom
        # types will be blocked in a future version; a dict round-trips cleanly
        # and `_coerce_user` rebuilds the model on the way out.
        "messages": list(messages),
        "user_context": user_context.model_dump(mode="json"),
        "reference_time": get_reference_now(),
        "grounded_context": None,
        "staged_actions": [],
        "tool_traces": [],
        "is_halted_for_approval": False,
        "pending_action_id": None,
        "pending_confirmation_token": None,
        "approval_granted": None,
    }


# Phase 0 name retained so older imports keep resolving.
AgentState = OrbitAgentState
