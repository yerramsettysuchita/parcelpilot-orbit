"""Deterministic service-credit calculation.

Every other invariant in this system is structural: the clock, tenant scoping,
deprecation filtering, entity grounding. Service credit was the exception --
the one rule the SOP specifies *numerically*, left to the model to work out in
prose. It happened to get the cases tested right, but "more than 4 hours" and
"the lower of INR 500 or 10% of the shipment fee" are arithmetic, and arithmetic
should not be probabilistic. A borderline case is exactly where prose slips.

So the maths moves here. The tool reads the order, resolves which rule governs
that account, computes eligibility and amount, and returns the working shown
alongside the clause it applied. The model's job becomes explaining a computed
result rather than deriving it.

Rule sources
------------
Cancellation & Service Credit SOP v4 (Tier 2, default):
    Eligible when the pickup is more than 2 hours past the end of the scheduled
    pickup window, the carrier is at fault, and there is no customer-caused
    issue. Credit is the lower of INR 500 or 10% of the shipment fee. Any
    individual credit above INR 1,000 requires manager approval.

LumenWorks Service Agreement (Tier 1, ACCT-002):
    More than 4 hours past the window end, carrier at fault, customer not at
    fault, gives a fixed INR 300. Replaces the default amount *and* threshold.

Northstar Logistics Enterprise Agreement (Tier 1, ACCT-001):
    Does not replace the credit rule, so the SOP applies, but caps monthly
    aggregate credits at INR 5,000.

The rules are keyed on the **contract filename**, and each account's contract is
read from the workbook, so this does not depend on account ids staying the same.
Encoding two contracts by hand is honest at this scale; clause-level extraction
is the right answer at two hundred, and is noted as future work in the README.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from src.config import get_reference_now
from src.models.schemas import UserContext, UserRole

SOP_SOURCE = "03_Cancellation_and_Service_Credit_SOP_v4.pdf"
MANAGER_APPROVAL_THRESHOLD_INR = 1000


@dataclass(frozen=True)
class CreditRule:
    """One account's governing failed-pickup credit rule."""

    source_file: str
    clause: str
    threshold_hours: float
    flat_amount_inr: Optional[int] = None
    percent_of_fee: Optional[float] = None
    percent_cap_inr: Optional[int] = None
    monthly_cap_inr: Optional[int] = None
    tier: int = 2

    def amount_for(self, shipment_fee: float) -> tuple[float, str]:
        """Return (amount, the arithmetic as a readable string)."""
        if self.flat_amount_inr is not None:
            return float(self.flat_amount_inr), (
                f"fixed INR {self.flat_amount_inr} per the agreement"
            )

        pct = self.percent_of_fee or 0.0
        raw = pct * float(shipment_fee)
        if self.percent_cap_inr is not None:
            amount = min(raw, float(self.percent_cap_inr))
            return amount, (
                f"lower of INR {self.percent_cap_inr} and "
                f"{pct:.0%} x INR {shipment_fee:g} (= INR {raw:g}) "
                f"-> INR {amount:g}"
            )
        return raw, f"{pct:.0%} x INR {shipment_fee:g} = INR {raw:g}"


DEFAULT_RULE = CreditRule(
    source_file=SOP_SOURCE,
    clause=(
        "A customer is eligible for a service credit when the pickup is more "
        "than 2 hours past the end of the scheduled pickup window, the carrier "
        "is at fault, and there is no customer-caused issue. The default credit "
        "is the lower of INR 500 or 10% of the shipment fee."
    ),
    threshold_hours=2.0,
    percent_of_fee=0.10,
    percent_cap_inr=500,
    tier=2,
)

# Keyed on contract filename, resolved per account from the workbook.
CONTRACT_RULES: Dict[str, CreditRule] = {
    "06_LumenWorks_Service_Agreement.pdf": CreditRule(
        source_file="06_LumenWorks_Service_Agreement.pdf",
        clause=(
            "If a pickup is more than 4 hours past the end of the scheduled "
            "pickup window, the carrier is at fault, and the customer is not at "
            "fault, LumenWorks receives a fixed INR 300 service credit. This "
            "clause replaces the default failed-pickup credit amount and timing "
            "threshold in the SOP."
        ),
        threshold_hours=4.0,
        flat_amount_inr=300,
        tier=1,
    ),
}

# Contracts that leave the credit rule alone but cap the monthly aggregate.
CONTRACT_MONTHLY_CAPS: Dict[str, int] = {
    "05_Northstar_Logistics_Enterprise_Agreement.pdf": 5000,
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def _as_datetime(value: Any) -> Optional[datetime]:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value
    text = str(value).strip().replace("/", "-")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%dT%H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _find(mapping: Dict[str, Any], *names: str) -> Optional[str]:
    lowered = {k.lower(): k for k in mapping}
    for name in names:
        if name in lowered:
            return lowered[name]
    for name in names:
        for key in lowered:
            if name in key:
                return lowered[key]
    return None


def _contract_file_for(user_context: UserContext, account_id: str) -> Optional[str]:
    """Which agreement governs this account, per the workbook."""
    from src.db.session import list_tables, scoped_query, table_columns

    internal = UserContext(
        user_id="credit-rule-lookup", role=UserRole.INTERNAL_OPS
    )
    for table in list_tables():
        if "account" not in table.lower():
            continue
        cols = {c: c for c in table_columns(table)}
        id_col = _find(cols, "account_id")
        file_col = _find(cols, "contract_file", "contract", "agreement")
        if not (id_col and file_col):
            continue
        rows = scoped_query(internal, table, filters={id_col: account_id}, limit=1)
        if rows:
            value = rows[0].get(file_col)
            return str(value) if value else None
    return None


def resolve_rule(user_context: UserContext, account_id: str) -> CreditRule:
    """Return the credit rule governing an account, agreement first."""
    contract = _contract_file_for(user_context, account_id)
    if contract and contract in CONTRACT_RULES:
        return CONTRACT_RULES[contract]

    cap = CONTRACT_MONTHLY_CAPS.get(contract or "")
    if cap:
        # Agreement leaves the rule alone but adds an aggregate cap.
        return CreditRule(
            source_file=DEFAULT_RULE.source_file,
            clause=DEFAULT_RULE.clause,
            threshold_hours=DEFAULT_RULE.threshold_hours,
            percent_of_fee=DEFAULT_RULE.percent_of_fee,
            percent_cap_inr=DEFAULT_RULE.percent_cap_inr,
            monthly_cap_inr=cap,
            tier=DEFAULT_RULE.tier,
        )
    return DEFAULT_RULE


def _credits_this_month(account_id: str, reference: datetime) -> float:
    """Sum executed service credits for the account in the snapshot month."""
    import json

    from src.tools.action_tool import ACTION_TABLE, _connect

    con = _connect()
    try:
        rows = con.execute(
            f'SELECT payload FROM "{ACTION_TABLE}" '
            "WHERE action_type = 'CREATE_SERVICE_CREDIT' AND status = 'EXECUTED' "
            "AND account_id = ? AND YEAR(staged_at) = ? AND MONTH(staged_at) = ?",
            [account_id, reference.year, reference.month],
        ).fetchall()
    except Exception:
        return 0.0
    finally:
        con.close()

    total = 0.0
    for (payload,) in rows:
        try:
            data = json.loads(payload) if payload else {}
            total += float(data.get("amount_inr") or 0)
        except (TypeError, ValueError):
            continue
    return total


# --------------------------------------------------------------------------
# The calculation
# --------------------------------------------------------------------------


def calculate_service_credit(
    order_id: str, user_context: UserContext
) -> Dict[str, Any]:
    """Decide failed-pickup credit eligibility for one order, deterministically.

    Delay is measured from the END of the booked pickup window. An order not yet
    collected is measured against the snapshot clock, so an overdue-and-waiting
    pickup counts rather than being invisible for having no actual pickup time.
    """
    from src.db.session import list_tables, scoped_query, table_columns

    reference = get_reference_now()

    order_table = next((t for t in list_tables() if "order" in t.lower()), None)
    if not order_table:
        return {"status": "unavailable", "reason": "No orders table found."}

    cols = {c: c for c in table_columns(order_table)}
    id_col = _find(cols, "order_id", "id")
    if not id_col:
        return {"status": "unavailable", "reason": "No order id column."}

    rows = scoped_query(
        user_context, order_table, filters={id_col: order_id}, limit=1
    )
    if not rows:
        return {
            "status": "not_found",
            "order_id": order_id,
            "message": (
                f"{order_id} was not found in any record this session may read. "
                "It may belong to another account."
            ),
        }

    order = rows[0]
    window_end_col = _find(cols, "pickup_window_end", "scheduled_pickup", "promised")
    actual_col = _find(cols, "pickup_actual_at", "actual_pickup", "picked_up_at")
    carrier_fault_col = _find(cols, "carrier_fault")
    customer_fault_col = _find(cols, "customer_fault")
    fee_col = _find(cols, "shipment_fee_inr", "shipment_fee", "order_value", "amount")
    account_col = _find(cols, "account_id")

    account_id = str(order.get(account_col)) if account_col else (
        user_context.account_id or ""
    )
    rule = resolve_rule(user_context, account_id)

    window_end = _as_datetime(order.get(window_end_col)) if window_end_col else None
    if window_end is None:
        return {
            "status": "unavailable",
            "order_id": order_id,
            "reason": "This order has no scheduled pickup window end, so delay "
                      "cannot be measured.",
        }

    actual = _as_datetime(order.get(actual_col)) if actual_col else None
    effective = actual or reference
    still_waiting = actual is None

    delay_hours = round((effective - window_end).total_seconds() / 3600.0, 2)
    carrier_fault = _as_bool(order.get(carrier_fault_col)) if carrier_fault_col else False
    customer_fault = _as_bool(order.get(customer_fault_col)) if customer_fault_col else False
    fee = float(order.get(fee_col) or 0) if fee_col else 0.0

    checks = [
        {
            "condition": f"pickup more than {rule.threshold_hours:g} hours past "
                         "the end of the booked window",
            "passed": delay_hours > rule.threshold_hours,
            "observed": (
                f"window ended {window_end:%Y-%m-%d %H:%M}; "
                + (
                    f"still not collected at the snapshot clock "
                    f"{reference:%Y-%m-%d %H:%M}"
                    if still_waiting
                    else f"collected {actual:%Y-%m-%d %H:%M}"
                )
                + f"; delay {delay_hours:g}h"
            ),
        },
        {
            "condition": "carrier at fault",
            "passed": carrier_fault,
            "observed": f"carrier_fault={carrier_fault}",
        },
        {
            "condition": "no customer-caused issue",
            "passed": not customer_fault,
            "observed": f"customer_fault={customer_fault}",
        },
    ]
    eligible = all(c["passed"] for c in checks)

    result: Dict[str, Any] = {
        "status": "success",
        "order_id": order_id,
        "account_id": account_id,
        "eligible": eligible,
        "reference_clock": reference.isoformat(),
        "delay_hours": delay_hours,
        "still_awaiting_pickup": still_waiting,
        "shipment_fee_inr": fee,
        "rule_applied": {
            "source_file": rule.source_file,
            "tier": rule.tier,
            "threshold_hours": rule.threshold_hours,
            "clause": rule.clause,
            "overrides_default": rule.tier == 1,
        },
        "checks": checks,
    }

    if not eligible:
        failed = [c["condition"] for c in checks if not c["passed"]]
        result["credit_amount_inr"] = 0
        result["explanation"] = (
            f"Not eligible. Failed: {'; '.join(failed)}. Rule applied: "
            f"{rule.source_file} (Tier {rule.tier})."
        )
        return result

    amount, working = rule.amount_for(fee)
    result["credit_amount_inr"] = round(amount, 2)
    result["calculation"] = working

    if rule.monthly_cap_inr is not None:
        used = _credits_this_month(account_id, reference)
        remaining = max(rule.monthly_cap_inr - used, 0.0)
        capped = min(amount, remaining)
        result["monthly_cap_inr"] = rule.monthly_cap_inr
        result["monthly_credits_already_issued_inr"] = used
        result["monthly_cap_remaining_inr"] = remaining
        if capped < amount:
            result["credit_amount_inr"] = round(capped, 2)
            result["capped_by_monthly_aggregate"] = True
            result["calculation"] = (
                f"{working}, reduced to INR {capped:g} by the monthly aggregate "
                f"cap of INR {rule.monthly_cap_inr} "
                f"(INR {used:g} already issued this month)"
            )

    final = float(result["credit_amount_inr"])
    result["requires_manager_approval"] = final > MANAGER_APPROVAL_THRESHOLD_INR
    if result["requires_manager_approval"]:
        result["approval_note"] = (
            f"Credits above INR {MANAGER_APPROVAL_THRESHOLD_INR} require manager "
            f"approval per {SOP_SOURCE}."
        )

    result["explanation"] = (
        f"Eligible. Delay {delay_hours:g}h exceeds the "
        f"{rule.threshold_hours:g}h threshold, carrier at fault, no customer "
        f"fault. Credit: {result['calculation']}. Rule applied: "
        f"{rule.source_file} (Tier {rule.tier})."
    )
    return result
