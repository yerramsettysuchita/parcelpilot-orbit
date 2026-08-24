"""Pydantic contracts shared across the agent, tools, and UI layers."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class UserRole(str, Enum):
    CUSTOMER = "customer"
    INTERNAL_OPS = "internal_ops"


class UserContext(BaseModel):
    """Session identity. The account_id here is the ONLY tenant key trusted by
    the data layer; it is never taken from model output or user prose."""

    user_id: str
    role: UserRole
    account_id: Optional[str] = None  # Populated for customers (e.g. 'ACCT-001')
    account_name: Optional[str] = None


class ActionStatus(str, Enum):
    PENDING_CONFIRMATION = "PENDING_CONFIRMATION"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXECUTED = "EXECUTED"


class StagedAction(BaseModel):
    """A state-changing action prepared but withheld pending human approval."""

    action_id: str
    action_type: str  # e.g. 'ESCALATE_TICKET', 'CREATE_SERVICE_CREDIT'
    target_id: str    # e.g. 'ORD-1001' or 'TICK-204'
    payload: Dict[str, Any]
    status: ActionStatus = ActionStatus.PENDING_CONFIRMATION
    requires_confirmation: bool = True
    summary: str


class ToolExecutionTrace(BaseModel):
    """One tool invocation, surfaced live in the UI trace visualiser."""

    tool_name: str
    input_args: Dict[str, Any]
    output_summary: str
    source_documents: Optional[List[str]] = None


class DocumentTier(int, Enum):
    """Deterministic source hierarchy (architectural invariant #3)."""

    CUSTOMER_AGREEMENT = 1   # Tier 1 -- overrides general policy
    CURRENT_POLICY_SOP = 2   # Tier 2 -- current standard
    PRODUCT_OPS = 3          # Tier 3 -- operational reference
    DEPRECATED = 99          # Excluded from retrieval


class RetrievedChunk(BaseModel):
    """A single retrieval hit carrying the authority metadata needed to
    adjudicate conflicts between sources."""

    text: str
    source_file: str
    tier: int
    authority_level: str
    account_id: str
    chunk_index: int
    distance: Optional[float] = None
    # True for historical ticket resolutions: usable as background, never as a
    # binding rule.
    context_only: bool = False

    @property
    def citation(self) -> str:
        return f"{self.source_file}#chunk{self.chunk_index}"
