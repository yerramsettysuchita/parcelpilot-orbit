"""Shared test configuration.

Embeddings are local by default (``all-MiniLM-L6-v2`` via onnxruntime), which is
also what ingestion uses, so tests and the real index agree. That agreement
matters: querying a collection with a different embedder than built it yields
meaningless distances, and :mod:`src.db.vectorstore` refuses that mismatch.

Set ``PARCELPILOT_EMBEDDING_PROVIDER=hashing`` to run without the ONNX model
(faster, fully offline, lexical only), but then rebuild any index you query.
"""

from __future__ import annotations

import os

# The app uses a durable SQLite checkpointer so a pending approval survives a
# process restart. Tests reuse fixed thread ids, so a durable store would carry
# state between runs and make trace assertions accumulate. Pin them to memory.
os.environ.setdefault("PARCELPILOT_CHECKPOINTER", "memory")
