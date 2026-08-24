"""Probe a local Ollama server for models that can actually drive this agent.

Ollama reports a ``tools`` capability, but that only means the model accepts the
tool-calling API shape -- not that it uses it. Coder-tuned models in particular
advertise ``tools`` and then answer in prose, and small models emit a JSON blob
in the message text instead of a real tool call, which silently bypasses the
approval gate.

So this asks the server what it has, then actually makes a tool call.

Usage::

    python scripts/check_ollama_models.py              # probe every tools model
    python scripts/check_ollama_models.py qwen2.5:7b-instruct
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
TAGS_URL = BASE_URL.rsplit("/v1", 1)[0] + "/api/tags"
WIDTH = 92


def discover() -> list[str]:
    import httpx

    try:
        data = httpx.get(TAGS_URL, timeout=15.0).json()
    except Exception as exc:
        print(f"Cannot reach Ollama at {TAGS_URL}: {type(exc).__name__}: {exc}")
        print("Is `ollama serve` running?")
        return []

    models = []
    for m in data.get("models", []):
        if "tools" in (m.get("capabilities") or []):
            models.append(m["name"])
    return models


def probe(model: str) -> bool:
    from langchain_core.tools import StructuredTool
    from langchain_openai import ChatOpenAI
    from pydantic import BaseModel, Field

    class Args(BaseModel):
        query: str = Field(description="What to search the policy corpus for.")

    tool = StructuredTool.from_function(
        func=lambda query: {"results": ["a cancellation fee of INR 250"]},
        name="search_knowledge_base",
        description="Search ParcelPilot policies, SOPs and customer agreements.",
        args_schema=Args,
    )

    try:
        llm = ChatOpenAI(model=model, base_url=BASE_URL, api_key="ollama",
                         temperature=0, max_tokens=2048, timeout=600)
        start = time.time()
        reply = llm.bind_tools([tool]).invoke(
            [{"role": "user", "content": "Look up the standard cancellation fee policy."}]
        )
        elapsed = time.time() - start
    except Exception as exc:
        print(f"  ERROR  {model:36}         {type(exc).__name__}: {str(exc)[:60]}")
        return False

    calls = getattr(reply, "tool_calls", None) or []
    if calls:
        print(f"  PASS   {model:36} {elapsed:6.1f}s  {calls[0]['name']}"
              f"({calls[0].get('args')})")
        return True

    text = reply.content if isinstance(reply.content, str) else str(reply.content)
    print(f"  NOTOOL {model:36} {elapsed:6.1f}s  answered in prose: {text[:45]!r}")
    return False


def main() -> int:
    models = sys.argv[1:] or discover()
    if not models:
        print("No tool-capable models found. Pull one, e.g.:")
        print("  ollama pull qwen2.5:7b-instruct")
        return 1

    print("=" * WIDTH)
    print(f"  Live tool-calling probe against {BASE_URL}")
    print("=" * WIDTH)
    passed = [m for m in models if probe(m)]
    print("=" * WIDTH)

    if passed:
        print("\n  Usable locally:\n")
        for m in passed:
            print(f"    PARCELPILOT_LLM_PROVIDER=ollama")
            print(f"    PARCELPILOT_AGENT_MODEL={m}\n")
        print("  Emitting a tool call is necessary but not sufficient: 3B models")
        print("  pass this probe and still fail multi-step reasoning. Confirm with")
        print("  `python -m pytest tests/eval_suite.py`.")
    else:
        print("\n  Nothing usable. Pull a 7B+ instruct model:")
        print("    ollama pull qwen2.5:7b-instruct")
    print()
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
