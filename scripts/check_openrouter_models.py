"""List OpenRouter models that can actually run this agent.

ParcelPilot Orbit is built on tool calling: every answer comes from
`search_knowledge_base`, `query_operational_data`, or a staged action. A model
that cannot call tools cannot run it at all — it will simply reply in prose and
every grounded-answer assertion will fail.

That matters most on the free tier, where tool support is the exception rather
than the rule. This script asks OpenRouter directly instead of guessing:

  * ``--list``  (default) reads /api/v1/models, keeps only models whose
    ``supported_parameters`` include ``tools``, and marks which are free.
  * ``--test MODEL`` performs a live tool-calling round trip against one model,
    which is the only way to be sure — the catalogue advertises capability, it
    does not guarantee the model uses it well.

Usage::

    python scripts/check_openrouter_models.py
    python scripts/check_openrouter_models.py --free-only
    python scripts/check_openrouter_models.py --test deepseek/deepseek-chat
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

MODELS_URL = "https://openrouter.ai/api/v1/models"
BASE_URL = "https://openrouter.ai/api/v1"
WIDTH = 96


def _is_free(model: Dict[str, Any]) -> bool:
    pricing = model.get("pricing") or {}
    try:
        return (
            float(pricing.get("prompt", "1")) == 0.0
            and float(pricing.get("completion", "1")) == 0.0
        )
    except (TypeError, ValueError):
        return False


def fetch_models() -> List[Dict[str, Any]]:
    import httpx

    headers = {}
    key = os.getenv("OPENROUTER_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"

    resp = httpx.get(MODELS_URL, headers=headers, timeout=60.0)
    resp.raise_for_status()
    return resp.json().get("data", [])


def list_models(free_only: bool) -> int:
    try:
        models = fetch_models()
    except Exception as exc:
        print(f"Could not reach OpenRouter: {type(exc).__name__}: {exc}")
        return 1

    tool_capable = [
        m for m in models if "tools" in (m.get("supported_parameters") or [])
    ]
    if free_only:
        tool_capable = [m for m in tool_capable if _is_free(m)]

    tool_capable.sort(key=lambda m: (not _is_free(m), m.get("id", "")))

    print("=" * WIDTH)
    print("  OpenRouter models supporting TOOL CALLING")
    print(f"  {len(tool_capable)} of {len(models)} catalogue entries"
          f"{' (free tier only)' if free_only else ''}")
    print("=" * WIDTH)
    print(f"  {'MODEL ID':<52}{'CTX':>9}  {'PRICE $/M in-out':<20}")
    print("  " + "-" * (WIDTH - 4))

    free_ids = []
    for model in tool_capable:
        mid = model.get("id", "?")
        ctx = model.get("context_length") or 0
        pricing = model.get("pricing") or {}
        if _is_free(model):
            price = "FREE"
            free_ids.append(mid)
        else:
            try:
                pin = float(pricing.get("prompt", 0)) * 1_000_000
                pout = float(pricing.get("completion", 0)) * 1_000_000
                price = f"{pin:.2f} / {pout:.2f}"
            except (TypeError, ValueError):
                price = "?"
        print(f"  {mid[:50]:<52}{ctx:>9,}  {price:<20}")

    print("=" * WIDTH)
    if free_ids:
        print("\n  Free and tool-capable — try these first:\n")
        for mid in free_ids[:8]:
            print(f"    PARCELPILOT_AGENT_MODEL={mid}")
        print(
            "\n  Catalogue support is a claim, not a guarantee. Confirm with:\n"
            f"    python scripts/check_openrouter_models.py --test {free_ids[0]}"
        )
    else:
        print("\n  No free tool-capable models found. This agent cannot run")
        print("  without tool calling, so a paid model is required.")
    print()
    return 0


def test_model(model_id: str) -> int:
    """Round-trip a real tool call. The catalogue can be optimistic."""
    from langchain_core.tools import StructuredTool
    from langchain_openai import ChatOpenAI
    from pydantic import BaseModel, Field

    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        print("OPENROUTER_API_KEY is not set.")
        return 1

    class Args(BaseModel):
        query: str = Field(description="What to search the policy corpus for.")

    tool = StructuredTool.from_function(
        func=lambda query: {"results": ["a cancellation fee of 15 percent"]},
        name="search_knowledge_base",
        description="Search ParcelPilot policies, SOPs and customer agreements.",
        args_schema=Args,
    )

    print("=" * WIDTH)
    print(f"  Live tool-calling test: {model_id}")
    print("=" * WIDTH)

    try:
        llm = ChatOpenAI(
            model=model_id,
            base_url=BASE_URL,
            api_key=key,
            temperature=0,
            max_tokens=1024,
            default_headers={"X-Title": "ParcelPilot Orbit"},
        )
        bound = llm.bind_tools([tool])
        reply = bound.invoke(
            [{"role": "user",
              "content": "Look up the standard cancellation fee policy."}]
        )
    except Exception as exc:
        print(f"  FAIL — request error: {type(exc).__name__}: {exc}")
        return 1

    calls = getattr(reply, "tool_calls", None) or []
    if calls:
        print("  PASS — model emitted tool calls:")
        for call in calls:
            print(f"    {call['name']}({json.dumps(call.get('args', {}))})")
        print("\n  Usable. Set:")
        print("    PARCELPILOT_LLM_PROVIDER=openrouter")
        print(f"    PARCELPILOT_AGENT_MODEL={model_id}")
        print()
        return 0

    text = reply.content if isinstance(reply.content, str) else str(reply.content)
    print("  FAIL — model answered in prose instead of calling the tool.")
    print("  It cannot drive this agent, whatever the catalogue advertises.\n")
    print(f"  Reply: {text[:300]}")
    print()
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--free-only", action="store_true",
                        help="Show only zero-cost models.")
    parser.add_argument("--test", metavar="MODEL",
                        help="Live tool-calling round trip against one model.")
    args = parser.parse_args()

    if args.test:
        return test_model(args.test)
    return list_models(args.free_only)


if __name__ == "__main__":
    raise SystemExit(main())
