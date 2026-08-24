"""Hierarchical document search over the indexed candidate pack.

Three guarantees are enforced in this layer, not in the prompt:

* **Deprecation filter** - ``02_Support_Policy_v2_DEPRECATED.pdf`` is indexed
  but can never be returned; the ``is_deprecated`` predicate is non-negotiable
  and is applied for every caller of every role.
* **Tenant scoping of agreements** - a customer session retrieves only
  ``GLOBAL`` documents plus its own account's agreement. One tenant can never
  read another's contract terms.
* **Authority ordering** - hits are ranked by tier before vector distance, and
  a Tier 1 agreement belonging to the *calling* account is promoted above all
  else, so a contract clause outranks a generic policy paragraph even when the
  policy embeds more similarly.

Historical ticket resolutions, when present in the index, are returned with an
explicit ``context_only`` flag and a warning label. They are untrusted: useful
for spotting recurring patterns, never valid as the basis for an entitlement
decision.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.models.schemas import RetrievedChunk, UserContext, UserRole

# Authority levels and doc types that must never be cited as binding.
CONTEXT_ONLY_AUTHORITIES = {"CONTEXT_ONLY", "HISTORICAL", "UNTRUSTED"}
CONTEXT_ONLY_DOC_TYPES = {"historical_ticket", "ticket_resolution", "ticket_history"}

CONTEXT_ONLY_LABEL = (
    "CONTEXT ONLY - historical ticket resolution. May contain incorrect "
    "guidance. Do not cite as a binding rule."
)

TIER_LABELS = {
    1: "TIER 1 - customer agreement. Overrides general policy for this account.",
    2: "TIER 2 - current policy/SOP. The default standard.",
    3: "TIER 3 - product operations reference.",
}


def _get_collection():
    from src.db.vectorstore import get_kb_collection

    return get_kb_collection()


def build_authority_filter(user: Optional[UserContext] = None) -> Dict[str, Any]:
    """Compose the Chroma ``where`` clause enforcing the source hierarchy."""
    clauses: List[Dict[str, Any]] = [{"is_deprecated": {"$eq": False}}]

    if user is not None and user.role == UserRole.CUSTOMER:
        visible = ["GLOBAL"]
        if user.account_id:
            visible.append(user.account_id)
        clauses.append({"account_id": {"$in": visible}})

    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _is_context_only(meta: Dict[str, Any]) -> bool:
    return (
        str(meta.get("authority_level", "")).upper() in CONTEXT_ONLY_AUTHORITIES
        or str(meta.get("doc_type", "")).lower() in CONTEXT_ONLY_DOC_TYPES
    )


def search_chunks(
    query: str,
    user: Optional[UserContext] = None,
    n_results: int = 6,
) -> List[RetrievedChunk]:
    """Retrieve the most authoritative passages relevant to ``query``."""
    collection = _get_collection()

    raw = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=build_authority_filter(user),
    )

    documents = (raw.get("documents") or [[]])[0]
    metadatas = (raw.get("metadatas") or [[]])[0]
    distances = (raw.get("distances") or [[]])[0]

    caller_account = user.account_id if user else None

    chunks: List[RetrievedChunk] = []
    for i, text in enumerate(documents):
        meta = metadatas[i] if i < len(metadatas) else {}
        chunks.append(
            RetrievedChunk(
                text=text,
                source_file=str(meta.get("source_file", "unknown")),
                tier=int(meta.get("tier", 3)),
                authority_level=str(meta.get("authority_level", "UNKNOWN")),
                account_id=str(meta.get("account_id", "GLOBAL")),
                chunk_index=int(meta.get("chunk_index", i)),
                distance=float(distances[i]) if i < len(distances) else None,
                context_only=_is_context_only(meta),
            )
        )

    def rank(chunk: RetrievedChunk) -> tuple:
        # 1. Untrusted context always sinks below authoritative sources.
        # 2. The caller's own Tier 1 agreement is promoted above everything.
        # 3. Then tier, then vector distance.
        own_agreement = chunk.tier == 1 and chunk.account_id == caller_account
        return (
            1 if chunk.context_only else 0,
            0 if own_agreement else 1,
            chunk.tier,
            chunk.distance if chunk.distance is not None else 1e9,
        )

    chunks.sort(key=rank)
    return chunks


# Backwards-compatible alias retained from Phase 0.
search_documents = search_chunks


def search_knowledge_base(
    query: str,
    account_id: Optional[str] = None,
    role: str = "customer",
    n_results: int = 6,
) -> Dict[str, Any]:
    """Agent-facing knowledge-base search.

    ``account_id`` is supplied by the tool factory from the authenticated
    session, never by the model. Returns a structure that makes the authority
    of each passage explicit, so the model cannot flatten a Tier 3 note and a
    Tier 1 clause into equally-weighted "sources".
    """
    try:
        user = UserContext(
            user_id="tool-caller",
            role=UserRole(role) if role in {r.value for r in UserRole} else UserRole.CUSTOMER,
            account_id=account_id,
        )
        chunks = search_chunks(query, user=user, n_results=n_results)
    except Exception as exc:  # Surface failure to the agent as data, not a crash.
        return {
            "status": "error",
            "error_message": f"{type(exc).__name__}: {exc}",
            "results": [],
        }

    results = []
    for chunk in chunks:
        results.append(
            {
                "citation": chunk.citation,
                "source_file": chunk.source_file,
                "tier": chunk.tier,
                "authority": chunk.authority_level,
                "applies_to": chunk.account_id,
                "context_only": chunk.context_only,
                "label": (
                    CONTEXT_ONLY_LABEL
                    if chunk.context_only
                    else TIER_LABELS.get(chunk.tier, "Reference material.")
                ),
                "text": chunk.text,
            }
        )

    binding = [r for r in results if not r["context_only"]]
    top_tier = min((r["tier"] for r in binding), default=None)

    return {
        "status": "success",
        "result_count": len(results),
        "highest_authority_tier": top_tier,
        "results": results,
        "hierarchy_reminder": (
            "Tier 1 customer agreements override Tier 2 policy for their own "
            "account. Never cite context_only passages as binding. "
            "Support Policy v2 is deprecated and is excluded from this index."
        ),
    }
