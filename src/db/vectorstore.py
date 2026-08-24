"""Single accessor for the ChromaDB knowledge-base collection.

Indexing and querying must share one embedding function. Routing both paths
through :func:`get_kb_collection` makes that structural rather than a
convention someone can forget — and the provider is stamped into the
collection metadata at creation so a later mismatch is caught loudly instead of
returning quietly meaningless distances.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.config import CHROMA_COLLECTION, CHROMA_DIR
from src.ingestion.embeddings import active_provider_name, get_embedding_function, resolve_provider


class EmbeddingProviderMismatch(RuntimeError):
    """Raised when a collection is queried with a different embedder than built it."""


def get_kb_collection(chroma_dir: Optional[Path] = None, check_provider: bool = True):
    """Open (or create) the knowledge-base collection with the explicit EF."""
    import chromadb

    path = Path(chroma_dir) if chroma_dir is not None else CHROMA_DIR
    path.mkdir(parents=True, exist_ok=True)

    provider = resolve_provider()

    client = chromadb.PersistentClient(path=str(path))
    collection = client.get_or_create_collection(
        name=CHROMA_COLLECTION,
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine", "embedding_provider": provider},
    )

    if check_provider:
        built_with = (collection.metadata or {}).get("embedding_provider")
        # Only meaningful once the index actually holds vectors.
        if built_with and built_with != provider and collection.count() > 0:
            raise EmbeddingProviderMismatch(
                f"This index was built with the '{built_with}' embedding provider "
                f"but is being queried with '{provider}' "
                f"({active_provider_name()}). Vector distances would be "
                f"meaningless. Either set "
                f"PARCELPILOT_EMBEDDING_PROVIDER={built_with}, or delete "
                f"{path} and re-run `python -m src.ingestion.run_ingestion`."
            )

    return collection
