"""Explicit embedding provider selection.

Anthropic ships no embeddings API, so the vector store runs on **local CPU
embeddings** -- no key, no quota, no per-query cost, and reproducible offline.

Provider order (override with ``PARCELPILOT_EMBEDDING_PROVIDER``):

1. ``minilm`` *(default)* -- ``all-MiniLM-L6-v2`` executed through
   ``onnxruntime``, which Chroma already depends on. 384-dim and genuinely
   semantic. This is the same model ``sentence-transformers`` would provide,
   minus a ~2 GB torch install that has no Python 3.14 wheel.
2. ``openai`` -- ``text-embedding-3-small``. Only when explicitly selected *and*
   the account can actually serve a request.
3. ``hashing`` -- dependency-free deterministic lexical fallback. Correct but
   not semantic; used when onnxruntime is unavailable.

The embedding function must be identical on the index and query paths -- mixing
providers across one collection silently produces meaningless distances. That
is enforced structurally in :mod:`src.db.vectorstore`, which stamps the
provider into the collection metadata and refuses a mismatch.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from functools import lru_cache
from typing import List

from dotenv import load_dotenv

# Idempotent: provider selection must not depend on whether src.config
# happened to be imported first.
load_dotenv()

EMBEDDING_DIM = 768  # hashing fallback only; MiniLM is 384
OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
MINILM_MODEL = "all-MiniLM-L6-v2"

PROVIDER_MINILM = "minilm"
PROVIDER_OPENAI = "openai"
PROVIDER_HASHING = "hashing"

_TOKEN_RE = re.compile(r"[a-z0-9]+")


# --------------------------------------------------------------------------
# Local hashing fallback
# --------------------------------------------------------------------------


def _tokenise(text: str) -> List[str]:
    """Lowercase word tokens plus adjacent bigrams for mild phrase sensitivity."""
    unigrams = _TOKEN_RE.findall(text.lower())
    bigrams = [f"{a}_{b}" for a, b in zip(unigrams, unigrams[1:])]
    return unigrams + bigrams


def _bucket(token: str, dim: int) -> int:
    """Map a token to a vector index.

    Uses blake2b rather than :func:`hash`, whose per-process randomisation would
    make embeddings non-reproducible across runs and silently break a persisted
    index the moment the process restarted.
    """
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % dim


def embed_text_locally(text: str, dim: int = EMBEDDING_DIM) -> List[float]:
    """Deterministic sublinear-TF hashing embedding, L2-normalised."""
    counts: dict[int, float] = {}
    for token in _tokenise(text):
        idx = _bucket(token, dim)
        counts[idx] = counts.get(idx, 0.0) + 1.0

    vector = [0.0] * dim
    for idx, count in counts.items():
        vector[idx] = 1.0 + math.log(count)

    norm = math.sqrt(sum(v * v for v in vector))
    if norm > 0.0:
        vector = [v / norm for v in vector]
    return vector


def _make_hashing_ef():
    """Build the fallback EF, subclassing Chroma's interface when available."""
    try:
        from chromadb.api.types import EmbeddingFunction

        base = EmbeddingFunction
    except Exception:  # pragma: no cover - chromadb not installed
        base = object

    class HashingEmbeddingFunction(base):  # type: ignore[misc,valid-type]
        """Offline, deterministic lexical embedding function."""

        def __init__(self, dim: int = EMBEDDING_DIM):
            self.dim = dim

        def __call__(self, input):  # noqa: A002 - Chroma fixes this parameter name
            if isinstance(input, str):
                input = [input]
            return [embed_text_locally(str(doc), self.dim) for doc in input]

        @staticmethod
        def name() -> str:
            return "parcelpilot_hashing"

        def get_config(self) -> dict:
            return {"dim": self.dim}

        @staticmethod
        def build_from_config(config: dict):
            return HashingEmbeddingFunction(config.get("dim", EMBEDDING_DIM))

        def is_legacy(self) -> bool:
            return False

    return HashingEmbeddingFunction()


# --------------------------------------------------------------------------
# Provider probes
# --------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _minilm_usable() -> bool:
    """Confirm the ONNX MiniLM runtime loads before committing to it."""
    try:
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        ONNXMiniLM_L6_V2()(["probe"])
        return True
    except Exception:
        return False


@lru_cache(maxsize=4)
def _openai_embeddings_usable(key_fingerprint: str) -> bool:
    """Probe the provider once per key with a single cheap embedding call.

    Constructing ``OpenAIEmbeddingFunction`` succeeds even when the account
    cannot actually serve a request -- an expired key, an exhausted quota, no
    network. Those all fail at *call* time, i.e. midway through indexing, which
    would abort ingestion after doing real work.
    """
    try:
        from openai import OpenAI

        OpenAI(api_key=os.getenv("OPENAI_API_KEY")).embeddings.create(
            model=OPENAI_EMBEDDING_MODEL, input="ping"
        )
        return True
    except Exception:
        return False


def _requested_provider() -> str:
    """Provider requested by configuration, before viability is checked."""
    if os.getenv("PARCELPILOT_FORCE_LOCAL_EMBEDDINGS", "").lower() in {
        "1", "true", "yes",
    }:
        return PROVIDER_MINILM
    return (
        os.getenv("PARCELPILOT_EMBEDDING_PROVIDER", PROVIDER_MINILM).strip().lower()
        or PROVIDER_MINILM
    )


def resolve_provider() -> str:
    """Return the provider that will actually be used."""
    requested = _requested_provider()

    if requested == PROVIDER_OPENAI:
        key = os.getenv("OPENAI_API_KEY")
        if key and _openai_embeddings_usable(key[-8:]):
            return PROVIDER_OPENAI
        # Requested but unusable: fall through to a local provider.

    if requested == PROVIDER_HASHING:
        return PROVIDER_HASHING

    return PROVIDER_MINILM if _minilm_usable() else PROVIDER_HASHING


def get_embedding_function():
    """Return the embedding function for both indexing and querying."""
    provider = resolve_provider()

    if provider == PROVIDER_OPENAI:
        from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

        return OpenAIEmbeddingFunction(
            api_key=os.getenv("OPENAI_API_KEY"), model_name=OPENAI_EMBEDDING_MODEL
        )

    if provider == PROVIDER_MINILM:
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        return ONNXMiniLM_L6_V2()

    return _make_hashing_ef()


def active_provider_name() -> str:
    """Human-readable provider label, for ingestion logs and the UI."""
    provider = resolve_provider()
    requested = _requested_provider()

    if provider == PROVIDER_OPENAI:
        return f"openai:{OPENAI_EMBEDDING_MODEL}"

    if provider == PROVIDER_MINILM:
        label = f"local-minilm:{MINILM_MODEL} (384d, CPU, zero API cost)"
    else:
        label = f"local-hashing:{EMBEDDING_DIM}d (lexical fallback)"

    if requested == PROVIDER_OPENAI:
        label += " -- openai requested but not usable; check quota/billing"
    elif requested == PROVIDER_MINILM and provider == PROVIDER_HASHING:
        label += " -- onnxruntime unavailable, MiniLM could not load"
    return label


def reset_provider_cache() -> None:
    """Clear probe results. Call after changing configuration."""
    _openai_embeddings_usable.cache_clear()
    _minilm_usable.cache_clear()
