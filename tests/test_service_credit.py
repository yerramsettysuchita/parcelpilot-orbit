"""Deterministic service-credit calculation.

The real pack only exercises one eligible case, so the SOP percentage maths,
the INR 500 cap, the manager-approval threshold, and the monthly aggregate cap
are covered here against synthetic fixtures that hit the boundaries.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from src.db import session as db_session
from src.models.schemas import UserContext, UserRole

SNAPSHOT = "2026-08-16T11:00:00"

NORTHSTAR = UserContext(
    user_id="u-ns", role=UserRole.CUSTOMER, account_id="ACCT-001",
    account_name="Northstar Logistics",
)
LUMENWORKS = UserContext(
    user_id="u-lw", role=UserRole.CUSTOMER, account_id="ACCT-002",
    account_name="LumenWorks",
)
OPS = UserContext(user_id="u-ops", role=UserRole.INTERNAL_OPS)


@pytest.fixture
def clock(monkeypatch):
    from src.config import reset_clock_cache

    monkeypatch.setenv("PARCELPILOT_SNAPSHOT_OVERRIDE", SNAPSHOT)
    reset_clock_cache()
    yield
    reset_clock_cache()


@pytest.fixture
def credit_db(tmp_path: Path, monkeypatch, clock) -> Path:
    """Orders spanning the boundaries the real pack does not reach."""
    db_path = tmp_path / "credit.duckdb"
    con = duckdb.connect(str(db_path))

    con.execute(
        'CREATE TABLE accounts ("account_id" VARCHAR, "account_name" VARCHAR,'
        ' "plan" VARCHAR, "contract_file" VARCHAR)'
    )
    con.executemany(
        "INSERT INTO accounts VALUES (?, ?, ?, ?)",
        [
            ("ACCT-001", "Northstar Logistics", "Enterprise",
             "05_Northstar_Logistics_Enterprise_Agreement.pdf"),
            ("ACCT-002", "LumenWorks", "Growth",
             "06_LumenWorks_Service_Agreement.pdf"),
            ("ACCT-003", "Beacon Retail", "Standard", None),
        ],
    )

    con.execute(
        'CREATE TABLE orders ("order_id" VARCHAR, "account_id" VARCHAR,'
        ' "pickup_window_end" VARCHAR, "pickup_actual_at" VARCHAR,'
        ' "shipment_fee_inr" BIGINT, "carrier_fault" BOOLEAN,'
        ' "customer_fault" BOOLEAN)'
    )
    con.executemany(
        "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            # Northstar -> SOP rule (10% capped at 500), 3h late, carrier fault.
            # 10% of 4200 = 420, under the 500 cap.
            ("NS-PCT", "ACCT-001", "2026-08-16 08:00", None, 4200, True, False),
            # 10% of 12000 = 1200, so the INR 500 cap binds.
            ("NS-CAP", "ACCT-001", "2026-08-16 08:00", None, 12000, True, False),
            # Exactly at the 2h threshold: "more than" excludes equality.
            ("NS-EDGE", "ACCT-001", "2026-08-16 09:00", None, 4200, True, False),
            # Late and carrier fault, but the customer also caused an issue.
            ("NS-CUST", "ACCT-001", "2026-08-16 06:00", None, 4200, True, True),
            # Late but no carrier fault.
            ("NS-NOFAULT", "ACCT-001", "2026-08-16 06:00", None, 4200, False, False),
            # LumenWorks -> agreement: flat 300, but only past 4h.
            # 3h late: eligible under the SOP, NOT under their agreement.
            ("LW-3H", "ACCT-002", "2026-08-16 08:00", None, 4200, True, False),
            ("LW-5H", "ACCT-002", "2026-08-16 06:00", None, 4200, True, False),
            # Collected late rather than still waiting.
            ("LW-DONE", "ACCT-002", "2026-08-16 04:00", "2026-08-16 10:00",
             4200, True, False),
            # No contract at all -> default SOP.
            ("BR-PCT", "ACCT-003", "2026-08-16 06:00", None, 2000, True, False),
        ],
    )
    con.close()
    monkeypatch.setattr(db_session, "DUCKDB_PATH", db_path)
    return db_path


def _calc(order_id, user):
    from src.tools.credit_tool import calculate_service_credit

    return calculate_service_credit(order_id, user)


# ---------------------------------------------------------------------------
# Default SOP rule
# ---------------------------------------------------------------------------


def test_sop_percentage_under_cap(credit_db):
    r = _calc("NS-PCT", NORTHSTAR)
    assert r["eligible"] is True
    assert r["delay_hours"] == 3.0
    assert r["credit_amount_inr"] == 420.0  # 10% of 4200, under the 500 cap
    assert r["rule_applied"]["source_file"].startswith("03_Cancellation")


def test_sop_cap_binds_on_large_fee(credit_db):
    r = _calc("NS-CAP", NORTHSTAR)
    assert r["eligible"] is True
    assert r["credit_amount_inr"] == 500.0  # 10% would be 1200; capped
    assert "lower of INR 500" in r["calculation"]


def test_threshold_is_strictly_more_than(credit_db):
    """Exactly 2 hours is not 'more than 2 hours'."""
    r = _calc("NS-EDGE", NORTHSTAR)
    assert r["delay_hours"] == 2.0
    assert r["eligible"] is False
    assert r["credit_amount_inr"] == 0


def test_customer_fault_blocks_credit(credit_db):
    r = _calc("NS-CUST", NORTHSTAR)
    assert r["eligible"] is False
    assert any(
        not c["passed"] and "customer" in c["condition"] for c in r["checks"]
    )


def test_carrier_fault_required(credit_db):
    r = _calc("NS-NOFAULT", NORTHSTAR)
    assert r["eligible"] is False
    assert any(not c["passed"] and "carrier" in c["condition"] for c in r["checks"])


def test_account_without_contract_uses_sop(credit_db):
    r = _calc("BR-PCT", UserContext(
        user_id="u-br", role=UserRole.CUSTOMER, account_id="ACCT-003"))
    assert r["eligible"] is True
    assert r["credit_amount_inr"] == 200.0  # 10% of 2000
    assert r["rule_applied"]["tier"] == 2


# ---------------------------------------------------------------------------
# Agreement override
# ---------------------------------------------------------------------------


def test_agreement_raises_the_threshold_and_can_deny(credit_db):
    """LumenWorks' contract replaces the timing threshold, not just the amount.

    At 3 hours the default SOP would pay out. Their agreement sets the bar at
    4 hours, so the Tier 1 term makes them *less* eligible here. Getting the
    override direction right matters more than getting a payout.
    """
    r = _calc("LW-3H", LUMENWORKS)
    assert r["rule_applied"]["source_file"] == "06_LumenWorks_Service_Agreement.pdf"
    assert r["rule_applied"]["threshold_hours"] == 4.0
    assert r["delay_hours"] == 3.0
    assert r["eligible"] is False


def test_agreement_flat_amount(credit_db):
    r = _calc("LW-5H", LUMENWORKS)
    assert r["eligible"] is True
    assert r["credit_amount_inr"] == 300.0
    assert r["rule_applied"]["overrides_default"] is True
    assert r["delay_hours"] == 5.0


def test_delay_measured_to_actual_pickup_when_collected(credit_db):
    """A collected order is measured to its pickup, not to the clock."""
    r = _calc("LW-DONE", LUMENWORKS)
    assert r["still_awaiting_pickup"] is False
    assert r["delay_hours"] == 6.0  # 04:00 window end -> 10:00 pickup
    assert r["eligible"] is True


def test_uncollected_order_measured_against_snapshot_clock(credit_db):
    r = _calc("LW-5H", LUMENWORKS)
    assert r["still_awaiting_pickup"] is True
    assert r["reference_clock"].startswith("2026-08-16T11:00")


# ---------------------------------------------------------------------------
# Monthly cap and approval threshold
# ---------------------------------------------------------------------------


def test_monthly_cap_reduces_credit(credit_db):
    """Northstar's agreement caps aggregate monthly credits at INR 5,000."""
    from src.models.schemas import ActionStatus
    from src.tools.action_tool import commit_action, stage_operational_action

    # Burn INR 4,800 of the cap this month.
    staged = stage_operational_action(
        "CREATE_SERVICE_CREDIT", "NS-OLD", {"amount_inr": 4800},
        "Earlier credit.", NORTHSTAR,
    )
    committed = commit_action(
        staged["action_id"], approved=True,
        confirmation_token=staged["confirmation_token"],
    )
    assert committed.status == ActionStatus.EXECUTED

    r = _calc("NS-CAP", NORTHSTAR)
    assert r["monthly_cap_inr"] == 5000
    assert r["monthly_credits_already_issued_inr"] == 4800
    assert r["capped_by_monthly_aggregate"] is True
    assert r["credit_amount_inr"] == 200.0  # 500 requested, only 200 headroom


def test_manager_approval_threshold_flagged(credit_db, monkeypatch):
    import src.tools.credit_tool as credit_tool

    monkeypatch.setattr(credit_tool, "MANAGER_APPROVAL_THRESHOLD_INR", 100)
    r = _calc("NS-PCT", NORTHSTAR)
    assert r["requires_manager_approval"] is True
    assert "manager approval" in r["approval_note"]


# ---------------------------------------------------------------------------
# Isolation and robustness
# ---------------------------------------------------------------------------


def test_customer_cannot_calculate_for_another_account(credit_db):
    """The calculator reads through the scoped path, so it cannot cross tenants."""
    r = _calc("NS-PCT", LUMENWORKS)
    assert r["status"] == "not_found"
    assert "credit_amount_inr" not in r


def test_internal_ops_can_calculate_any_order(credit_db):
    r = _calc("NS-PCT", OPS)
    assert r["status"] == "success"
    assert r["eligible"] is True


def test_unknown_order_is_reported_not_invented(credit_db):
    r = _calc("ORD-NOPE", OPS)
    assert r["status"] == "not_found"
    assert "ORD-NOPE" in r["message"]


def test_result_shows_its_working(credit_db):
    """A reviewer must be able to check the arithmetic without rerunning it."""
    r = _calc("NS-CAP", NORTHSTAR)
    assert r["explanation"]
    assert r["rule_applied"]["clause"]
    assert len(r["checks"]) == 3
    for check in r["checks"]:
        assert check["condition"] and check["observed"]
        assert isinstance(check["passed"], bool)
