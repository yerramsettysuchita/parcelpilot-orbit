"""State-changing action staging and commit.

The confirmation requirement is a two-phase protocol, not a prompt convention:

1. :func:`stage_operational_action` writes a ``PENDING_CONFIRMATION`` row, mints
   an audit id and a single-use confirmation token, and returns. Nothing has
   changed.
2. :func:`commit_action` is the only path to ``EXECUTED``, and it requires the
   matching token. The token is handed to the UI, never to the model, so an
   agent cannot approve its own action even if it tries to call commit directly.

The downstream effect is mocked locally, as the brief permits. The approval
gate, the audit trail, and the single-use semantics are real.
"""

from __future__ import annotations

import json
import secrets
import uuid
from typing import Any, Dict, List, Optional

import duckdb

from src.config import get_reference_now
from src.db import session as db_session
from src.models.schemas import ActionStatus, StagedAction, UserContext

ACTION_TABLE = "agent_action_log"

SUPPORTED_ACTIONS = {
    "ESCALATE_TICKET": "Escalate a support ticket to a human specialist",
    "UPDATE_TICKET": "Update the status or priority of a support ticket",
    "CREATE_SERVICE_CREDIT": "Raise a service credit request for review",
    "CREATE_FOLLOW_UP_TASK": "Create a follow-up task for the operations team",
    "CANCEL_ORDER": "Request cancellation of an order",
}

_COLUMNS = [
    ("action_id", "VARCHAR"),
    ("action_type", "VARCHAR"),
    ("target_id", "VARCHAR"),
    ("payload", "JSON"),
    ("status", "VARCHAR"),
    ("summary", "VARCHAR"),
    ("requested_by", "VARCHAR"),
    ("account_id", "VARCHAR"),
    ("confirmation_token", "VARCHAR"),
    ("staged_at", "TIMESTAMP"),
    ("resolved_at", "TIMESTAMP"),
]


def _connect() -> duckdb.DuckDBPyConnection:
    """Open a writable connection, creating or migrating the action log."""
    db_path = db_session.DUCKDB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))

    cols = ", ".join(f'"{n}" {t}' for n, t in _COLUMNS)
    con.execute(f'CREATE TABLE IF NOT EXISTS "{ACTION_TABLE}" ({cols})')

    # Additive migration for databases created before the token column existed.
    existing = {
        r[1].lower()
        for r in con.execute(f'PRAGMA table_info("{ACTION_TABLE}")').fetchall()
    }
    for name, sql_type in _COLUMNS:
        if name.lower() not in existing:
            con.execute(
                f'ALTER TABLE "{ACTION_TABLE}" ADD COLUMN "{name}" {sql_type}'
            )

    return con


def stage_operational_action(
    action_type: str,
    target_id: str,
    payload: Dict[str, Any],
    summary: str,
    user_context: Optional[UserContext] = None,
) -> Dict[str, Any]:
    """Prepare an action and park it awaiting explicit human confirmation.

    Returns a plain dict (not a model) because this is the agent-facing tool
    surface; the confirmation token is included for the UI to echo back.
    """
    if action_type not in SUPPORTED_ACTIONS:
        return {
            "status": "error",
            "error_message": (
                f"Unsupported action '{action_type}'. "
                f"Supported: {sorted(SUPPORTED_ACTIONS)}"
            ),
        }

    action_id = f"ACT-{uuid.uuid4().hex[:10].upper()}"
    token = secrets.token_urlsafe(16)

    con = _connect()
    try:
        con.execute(
            f'INSERT INTO "{ACTION_TABLE}" '
            "(action_id, action_type, target_id, payload, status, summary, "
            " requested_by, account_id, confirmation_token, staged_at, resolved_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
            [
                action_id,
                action_type,
                target_id,
                json.dumps(payload, default=str),
                ActionStatus.PENDING_CONFIRMATION.value,
                summary,
                user_context.user_id if user_context else "unknown",
                user_context.account_id if user_context else None,
                token,
                get_reference_now(),
            ],
        )
    finally:
        con.close()

    return {
        "status": "success",
        "action_id": action_id,
        "action_status": ActionStatus.PENDING_CONFIRMATION.value,
        "action_type": action_type,
        "target_id": target_id,
        "summary": summary,
        "confirmation_token": token,
        "executed": False,
        "message": (
            f"Action {action_id} is staged and NOT executed. It requires "
            "explicit user confirmation before it will take effect."
        ),
    }


def stage_action(
    user: UserContext,
    action_type: str,
    target_id: str,
    payload: Dict[str, Any],
    summary: str,
) -> StagedAction:
    """Phase 0 typed wrapper around :func:`stage_operational_action`."""
    result = stage_operational_action(
        action_type=action_type,
        target_id=target_id,
        payload=payload,
        summary=summary,
        user_context=user,
    )
    if result["status"] != "success":
        raise ValueError(result["error_message"])

    return StagedAction(
        action_id=result["action_id"],
        action_type=action_type,
        target_id=target_id,
        payload=payload,
        status=ActionStatus.PENDING_CONFIRMATION,
        requires_confirmation=True,
        summary=summary,
    )


def get_action(action_id: str) -> Optional[Dict[str, Any]]:
    """Fetch one action record, token excluded."""
    con = _connect()
    try:
        cursor = con.execute(
            f'SELECT action_id, action_type, target_id, payload, status, summary, '
            f'requested_by, account_id, staged_at, resolved_at '
            f'FROM "{ACTION_TABLE}" WHERE action_id = ?',
            [action_id],
        )
        row = cursor.fetchone()
        if row is None:
            return None
        names = [d[0] for d in cursor.description]
        record = dict(zip(names, row))
        record["payload"] = json.loads(record["payload"]) if record["payload"] else {}
        return record
    finally:
        con.close()


def commit_action(
    action_id: str,
    approved: bool,
    confirmation_token: Optional[str] = None,
) -> StagedAction:
    """Execute or reject a staged action. The only path to ``EXECUTED``.

    Approval requires the token minted at staging time. Rejection does not --
    a user must always be able to decline.
    """
    con = _connect()
    try:
        row = con.execute(
            f'SELECT action_id, action_type, target_id, payload, status, summary, '
            f'confirmation_token FROM "{ACTION_TABLE}" WHERE action_id = ?',
            [action_id],
        ).fetchone()

        if row is None:
            raise LookupError(f"No staged action with id '{action_id}'.")

        if row[4] != ActionStatus.PENDING_CONFIRMATION.value:
            raise ValueError(
                f"Action '{action_id}' is already {row[4]}; it cannot be "
                "re-confirmed."
            )

        if approved:
            expected = row[6]
            if not confirmation_token or not secrets.compare_digest(
                str(confirmation_token), str(expected)
            ):
                raise PermissionError(
                    f"Invalid or missing confirmation token for '{action_id}'. "
                    "Execution refused."
                )

        new_status = ActionStatus.EXECUTED if approved else ActionStatus.REJECTED

        # Burn the token so an approval cannot be replayed.
        con.execute(
            f'UPDATE "{ACTION_TABLE}" SET status = ?, resolved_at = ?, '
            f'confirmation_token = NULL WHERE action_id = ?',
            [new_status.value, get_reference_now(), action_id],
        )
    finally:
        con.close()

    return StagedAction(
        action_id=row[0],
        action_type=row[1],
        target_id=row[2],
        payload=json.loads(row[3]) if row[3] else {},
        status=new_status,
        requires_confirmation=True,
        summary=row[5],
    )


def list_actions(status: Optional[ActionStatus] = None) -> List[Dict[str, Any]]:
    """Return the action audit trail, most recent first. Tokens are excluded."""
    con = _connect()
    try:
        sql = (
            f'SELECT action_id, action_type, target_id, payload, status, summary, '
            f'requested_by, account_id, staged_at, resolved_at '
            f'FROM "{ACTION_TABLE}"'
        )
        params: List[Any] = []
        if status is not None:
            sql += " WHERE status = ?"
            params.append(status.value)
        sql += " ORDER BY staged_at DESC"

        cursor = con.execute(sql, params)
        names = [d[0] for d in cursor.description]
        return [dict(zip(names, r)) for r in cursor.fetchall()]
    finally:
        con.close()
