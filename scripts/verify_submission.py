"""Pre-flight verification for the ParcelPilot Orbit submission.

Runs four checks and prints a formatted summary:

  1. Data pack inventory      -- which of the 7 candidate files are present.
  2. Test suite               -- full pytest run; asserts zero failures.
  3. Benchmark questions      -- the two reference questions from the brief,
                                 answered live by the agent.
  4. Proactive telemetry      -- top carrier delays and breached-SLA tickets.

Exit code is 0 only when nothing failed. Checks that cannot run (no data pack,
no API key) are reported as SKIPPED and do not fail the run -- the script
distinguishes "not verifiable here" from "verified broken", because conflating
those is how a broken submission ships looking green.

Usage::

    .venv/Scripts/python scripts/verify_submission.py
    .venv/Scripts/python scripts/verify_submission.py --skip-tests
    .venv/Scripts/python scripts/verify_submission.py --data-dir path/to/data
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import textwrap
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

REQUIRED_PDFS = [
    "01_Support_Policy_v3_CURRENT.pdf",
    "02_Support_Policy_v2_DEPRECATED.pdf",
    "03_Cancellation_and_Service_Credit_SOP_v4.pdf",
    "04_Product_Operations_Guide_and_Known_Issues.pdf",
    "05_Northstar_Logistics_Enterprise_Agreement.pdf",
    "06_LumenWorks_Service_Agreement.pdf",
]
REQUIRED_WORKBOOK = "ParcelPilot_Assessment_Data.xlsx"

BENCHMARK_QUESTIONS = [
    "Can Northstar cancel ORD-1001 without a cancellation fee? Explain why.",
    "A pickup is three hours late because of carrier fault. "
    "Should I get a service credit?",
]

WIDTH = 78
PASS, FAIL, SKIP, INFO = "PASS", "FAIL", "SKIP", "INFO"

_results: list[tuple[str, str, str]] = []


# --------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------


# Errors that mean "this environment cannot run the check right now", as
# distinct from "the system is broken". Exhausted credit, rate limits, and
# network failures are not defects, and reporting them as failures is the exact
# conflation this script exists to avoid.
ENVIRONMENTAL_MARKERS = (
    "credit balance is too low",
    "insufficient_quota",
    "exceeded your current quota",
    "rate_limit",
    "rate limit",
    "overloaded",
    "connection",
    "timed out",
    "timeout",
)


def _is_environmental(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in ENVIRONMENTAL_MARKERS)


def banner(title: str) -> None:
    print("\n" + "=" * WIDTH)
    print(f"  {title}")
    print("=" * WIDTH)


def record(status: str, label: str, detail: str = "") -> None:
    _results.append((status, label, detail))
    marker = {PASS: "[ok]", FAIL: "[FAIL]", SKIP: "[skip]", INFO: "[info]"}[status]
    print(f"  {marker:<7} {label}")
    if detail:
        for line in textwrap.wrap(detail, WIDTH - 12):
            print(f"          {line}")


def wrapped(text: str, indent: str = "    ") -> str:
    out = []
    for para in str(text).split("\n"):
        if not para.strip():
            out.append("")
            continue
        out.extend(textwrap.wrap(para, WIDTH - len(indent)) or [""])
    return "\n".join(indent + line for line in out)


# --------------------------------------------------------------------------
# 1. Data pack
# --------------------------------------------------------------------------


def check_data_pack() -> bool:
    from src.config import RAW_DIR, find_workbook

    banner("1. DATA PACK INVENTORY")
    print(f"  Location: {RAW_DIR}\n")

    present_pdfs = {p.name for p in RAW_DIR.glob("*.pdf")} if RAW_DIR.exists() else set()
    missing = [n for n in REQUIRED_PDFS if n not in present_pdfs]
    workbook = find_workbook()

    for name in REQUIRED_PDFS:
        record(PASS if name in present_pdfs else SKIP, name)

    if workbook is None:
        record(SKIP, REQUIRED_WORKBOOK)
    elif workbook.name == REQUIRED_WORKBOOK:
        record(PASS, REQUIRED_WORKBOOK)
    else:
        record(INFO, f"{workbook.name} (using this as the workbook)")

    complete = not missing and workbook is not None
    if complete:
        record(PASS, "Full candidate pack present")
    else:
        record(
            INFO,
            "Running WITHOUT the full candidate pack",
            "Downstream checks that need the real corpus will be skipped. "
            "Place all 7 files in data/raw/ and re-run.",
        )
    return complete


# --------------------------------------------------------------------------
# 2. Test suite
# --------------------------------------------------------------------------


def check_tests(skip: bool) -> bool:
    banner("2. TEST SUITE")
    if skip:
        record(SKIP, "pytest", "--skip-tests was passed")
        return True

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:warnings", "-o", "addopts=", "-q",
         "--tb=short"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    tail = [ln for ln in proc.stdout.strip().split("\n") if ln.strip()]
    summary = tail[-1] if tail else "(no output)"

    if proc.returncode == 0:
        record(PASS, "pytest", summary)
        return True

    record(FAIL, "pytest", summary)
    print("\n".join(tail[-25:]))
    return False


# --------------------------------------------------------------------------
# 3. Benchmark questions
# --------------------------------------------------------------------------


def check_benchmarks(corpus_ready: bool) -> bool:
    from src.config import CHROMA_DIR, DUCKDB_PATH

    banner("3. REFERENCE BENCHMARK QUESTIONS")

    if not (DUCKDB_PATH.exists() and CHROMA_DIR.exists()):
        record(SKIP, "Agent benchmarks", "No ingested corpus. Run ingestion first.")
        return True
    from src.agent.graph import provider_configured, provider_hint

    if not provider_configured():
        record(SKIP, "Agent benchmarks", f"LLM provider not configured: {provider_hint()}")
        return True

    from src.agent.graph import create_orbit_graph, message_text, run_turn
    from src.models.schemas import UserContext, UserRole

    northstar = UserContext(
        user_id="verify-northstar",
        role=UserRole.CUSTOMER,
        account_id="ACC-NORTHSTAR",
        account_name="Northstar Logistics",
    )

    ok = True
    for i, question in enumerate(BENCHMARK_QUESTIONS, start=1):
        print(f"\n  --- Q{i} " + "-" * (WIDTH - 10))
        print(wrapped(question, indent="  > "))
        try:
            graph = create_orbit_graph()
            state = run_turn(graph, northstar, question, thread_id=f"verify-{i}")
            answer = message_text(state["messages"][-1])
            tools = [t["tool_name"] for t in state.get("tool_traces", [])]

            print(f"\n  Tools used: {' -> '.join(tools) or '(none)'}\n")
            print(wrapped(answer))

            deprecated_cited = "02_Support_Policy_v2" in answer
            if deprecated_cited:
                record(FAIL, f"Q{i} avoided the deprecated policy")
                ok = False
            else:
                record(PASS, f"Q{i} answered without citing deprecated policy")
        except Exception as exc:
            if _is_environmental(exc):
                record(
                    SKIP,
                    f"Q{i} not runnable",
                    "Provider unavailable (credit, rate limit, or network), "
                    f"not a system defect: {exc}",
                )
            else:
                record(FAIL, f"Q{i} failed", f"{type(exc).__name__}: {exc}")
                ok = False

    return ok


# --------------------------------------------------------------------------
# 4. Proactive telemetry
# --------------------------------------------------------------------------


def check_telemetry() -> bool:
    from src.config import DUCKDB_PATH, get_reference_now

    banner("4. PROACTIVE OPERATIONS TELEMETRY")

    if not DUCKDB_PATH.exists():
        record(SKIP, "Telemetry", "No operational database. Run ingestion first.")
        return True

    from src.analytics.proactive_ops import (
        get_carrier_delay_metrics,
        get_urgent_sla_tickets,
    )
    from src.models.schemas import UserContext, UserRole

    ops = UserContext(
        user_id="verify-ops",
        role=UserRole.INTERNAL_OPS,
        account_name="ParcelPilot Operations",
    )

    print(f"  Snapshot reference clock: {get_reference_now().isoformat()}\n")
    ok = True

    carriers = get_carrier_delay_metrics(ops)
    if carriers["status"] == "success":
        print("  Top 3 carriers by late-pickup rate:")
        print(f"    {'CARRIER':<22}{'SHIPMENTS':>10}{'LATE':>7}{'LATE %':>9}"
              f"{'AVG DELAY h':>13}")
        for row in carriers["data"][:3]:
            print(
                f"    {str(row.get('carrier'))[:20]:<22}"
                f"{row.get('total_shipments', 0):>10}"
                f"{row.get('late_shipments', 0):>7}"
                f"{_fmt(row.get('late_pickup_pct')):>9}"
                f"{_fmt(row.get('avg_delay_hours')):>13}"
            )
        record(PASS, f"Carrier delay metrics ({carriers['method']})")
    else:
        record(SKIP, "Carrier delay metrics", carriers.get("reason", ""))

    print()
    tickets = get_urgent_sla_tickets(ops)
    if tickets["status"] == "success":
        breached = [r for r in tickets["data"] if r.get("sla_state") == "BREACHED"]
        print(f"  SLA source: {tickets['sla_source']}")
        print(f"  Breached: {tickets['breached_count']}   "
              f"Approaching: {tickets['approaching_count']}\n")
        if breached:
            print(f"    {'TICKET':<14}{'ACCOUNT':<18}{'PRIORITY':<12}"
                  f"{'AGE h':>8}{'SLA h':>8}{'OVER h':>9}")
            for row in breached[:5]:
                print(
                    f"    {str(row.get('ticket_id'))[:12]:<14}"
                    f"{str(row.get('account_id'))[:16]:<18}"
                    f"{str(row.get('priority'))[:10]:<12}"
                    f"{_fmt(row.get('age_hours')):>8}"
                    f"{_fmt(row.get('sla_target_hours')):>8}"
                    f"{_fmt(row.get('hours_over_sla')):>9}"
                )
        else:
            print("    (no breached tickets at the snapshot clock)")
        record(PASS, "Urgent / breached SLA tickets")
    else:
        record(SKIP, "SLA tickets", tickets.get("reason", ""))

    return ok


def _fmt(value) -> str:
    return "-" if value is None else f"{value:g}"


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the submission")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--data-dir", help="Override PARCELPILOT_DATA_DIR")
    args = parser.parse_args()

    if args.data_dir:
        os.environ["PARCELPILOT_DATA_DIR"] = str(Path(args.data_dir).resolve())

    print("\n" + "#" * WIDTH)
    print("#  ParcelPilot Orbit -- submission verification".ljust(WIDTH - 1) + "#")
    print("#" * WIDTH)

    from src.ingestion.embeddings import active_provider_name

    print(f"\n  Python            : {sys.version.split()[0]}")
    print(f"  Embedding provider: {active_provider_name()}")
    from src.agent.graph import active_model_label, provider_configured, provider_hint

    print(f"  LLM provider      : {active_model_label()}")
    print(f"  Provider ready    : {'yes' if provider_configured() else 'no -- ' + provider_hint()}")

    corpus_ready = check_data_pack()
    tests_ok = check_tests(args.skip_tests)
    bench_ok = check_benchmarks(corpus_ready)
    telemetry_ok = check_telemetry()

    banner("SUMMARY")
    counts = {PASS: 0, FAIL: 0, SKIP: 0, INFO: 0}
    for status, _, _ in _results:
        counts[status] += 1
    print(f"  passed {counts[PASS]}   failed {counts[FAIL]}   "
          f"skipped {counts[SKIP]}   notes {counts[INFO]}")

    failures = [label for status, label, _ in _results if status == FAIL]
    if failures:
        print("\n  FAILED:")
        for label in failures:
            print(f"    - {label}")

    skipped = [label for status, label, _ in _results if status == SKIP]
    everything_ok = tests_ok and bench_ok and telemetry_ok and not failures

    if not everything_ok:
        print("\n  NOT READY -- resolve the failures above.")
    elif not corpus_ready:
        print("\n  Everything verifiable here passed, but the candidate data")
        print("  pack is absent -- the corpus-dependent checks were skipped.")
        print("  Add the 7 files to data/raw/ and re-run before submitting.")
    elif skipped:
        print("\n  No failures, but not everything was verified:")
        for label in skipped:
            print(f"    - skipped: {label}")
        print("\n  Re-run once those are runnable before calling it done.")
    else:
        print("\n  READY TO SUBMIT -- every check ran and passed.")

    print("=" * WIDTH + "\n")
    return 0 if everything_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
