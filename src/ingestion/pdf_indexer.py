"""PDF ingestion: chunks the candidate pack into ChromaDB with authority metadata.

Every chunk carries the tier, deprecation flag, and owning account that the
retrieval layer needs to enforce the deterministic source hierarchy
(architectural invariant #3) *at query time* rather than trusting the model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from pypdf import PdfReader


try:  # Preferred: LangChain's splitter, once the full stack is installed.
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:  # pragma: no cover - exercised only on minimal installs
    RecursiveCharacterTextSplitter = None  # type: ignore[assignment]


CHUNK_SIZE = 700
CHUNK_OVERLAP = 100

DOC_METADATA_REGISTRY: Dict[str, Dict] = {
    "01_Support_Policy_v3_CURRENT.pdf": {
        "tier": 2,
        "is_deprecated": False,
        "doc_type": "support_policy",
        "account_id": "GLOBAL",
        "authority_level": "CURRENT_STANDARD",
    },
    "02_Support_Policy_v2_DEPRECATED.pdf": {
        "tier": 99,
        "is_deprecated": True,
        "doc_type": "support_policy",
        "account_id": "GLOBAL",
        "authority_level": "DEPRECATED",
    },
    "03_Cancellation_and_Service_Credit_SOP_v4.pdf": {
        "tier": 2,
        "is_deprecated": False,
        "doc_type": "sop",
        "account_id": "GLOBAL",
        "authority_level": "CURRENT_STANDARD",
    },
    "04_Product_Operations_Guide_and_Known_Issues.pdf": {
        "tier": 3,
        "is_deprecated": False,
        "doc_type": "ops_guide",
        "account_id": "GLOBAL",
        "authority_level": "OPERATIONAL_REFERENCE",
    },
    "05_Northstar_Logistics_Enterprise_Agreement.pdf": {
        "tier": 1,
        "is_deprecated": False,
        "doc_type": "enterprise_agreement",
        "account_id": "ACCT-001",
        "authority_level": "TIER_1_OVERRIDE",
    },
    "06_LumenWorks_Service_Agreement.pdf": {
        "tier": 1,
        "is_deprecated": False,
        "doc_type": "enterprise_agreement",
        "account_id": "ACCT-002",
        "authority_level": "TIER_1_OVERRIDE",
    },
}

DEFAULT_METADATA = {
    "tier": 3,
    "is_deprecated": False,
    "doc_type": "general",
    "account_id": "GLOBAL",
    "authority_level": "UNKNOWN",
}



def resolve_contract_accounts() -> Dict[str, str]:
    """Map contract PDF filename -> owning account_id, read from the workbook.

    The accounts sheet carries a `contract_file` column naming each account's
    agreement, which makes it the authoritative binding. Deriving it beats
    hardcoding: the account ids in the real pack are ACCT-001/ACCT-002, not the
    ACC-NORTHSTAR style guessed before the data arrived, and a stale constant
    here silently prevents a customer from retrieving their own contract.

    Returns an empty mapping when the database or columns are absent, in which
    case DOC_METADATA_REGISTRY's static values stand.
    """
    try:
        import duckdb

        from src.db import session as db_session

        if not db_session.DUCKDB_PATH.exists():
            return {}

        con = duckdb.connect(str(db_session.DUCKDB_PATH), read_only=True)
        try:
            tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
            table = next((t for t in tables if "account" in t.lower()), None)
            if not table:
                return {}
            cols = {
                r[1].lower(): r[1]
                for r in con.execute(f'PRAGMA table_info("{table}")').fetchall()
            }
            file_col = next(
                (cols[c] for c in cols if "contract" in c and "file" in c), None
            )
            id_col = cols.get("account_id")
            if not (file_col and id_col):
                return {}

            rows = con.execute(
                f'SELECT "{file_col}", "{id_col}" FROM "{table}" '
                f'WHERE "{file_col}" IS NOT NULL'
            ).fetchall()
            return {str(f).strip(): str(a).strip() for f, a in rows if f and a}
        finally:
            con.close()
    except Exception:
        return {}

def _split_text(text: str) -> List[str]:
    """Chunk text, preferring LangChain's recursive splitter when available."""
    if RecursiveCharacterTextSplitter is not None:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
        )
        return splitter.split_text(text)

    # Minimal-install fallback with identical chunk geometry.
    chunks: List[str] = []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    for start in range(0, max(len(text), 1), step):
        piece = text[start : start + CHUNK_SIZE].strip()
        if piece:
            chunks.append(piece)
    return chunks


def index_pdf_documents(raw_docs_dir: Path, chroma_db_dir: Path) -> int:
    """Index candidate pack PDFs into ChromaDB with explicit authority metadata.

    Deprecated documents *are* ingested, flagged ``is_deprecated=True``, so the
    exclusion can be asserted as a filter contract in tests rather than being
    invisible. Returns the number of chunks written.
    """
    raw_docs_dir = Path(raw_docs_dir)
    chroma_db_dir = Path(chroma_db_dir)
    chroma_db_dir.mkdir(parents=True, exist_ok=True)

    # Imported here so the metadata registry stays dependency-free.
    from src.db.vectorstore import get_kb_collection

    collection = get_kb_collection(chroma_db_dir)

    documents: List[str] = []
    metadatas: List[Dict] = []
    ids: List[str] = []

    contract_accounts = resolve_contract_accounts()

    for pdf_path in sorted(raw_docs_dir.glob("*.pdf")):
        meta = dict(DOC_METADATA_REGISTRY.get(pdf_path.name, DEFAULT_METADATA))

        # The workbook is authoritative for which account owns a contract.
        if pdf_path.name in contract_accounts:
            meta["account_id"] = contract_accounts[pdf_path.name]

        reader = PdfReader(str(pdf_path))
        full_text = "\n".join((page.extract_text() or "") for page in reader.pages)
        if not full_text.strip():
            continue

        for idx, chunk in enumerate(_split_text(full_text)):
            documents.append(chunk)
            metadatas.append({**meta, "source_file": pdf_path.name, "chunk_index": idx})
            ids.append(f"{pdf_path.stem}_chunk_{idx}")

    if documents:
        # Batched to stay under Chroma's per-call embedding limits.
        batch = 200
        for start in range(0, len(documents), batch):
            collection.upsert(
                documents=documents[start : start + batch],
                metadatas=metadatas[start : start + batch],
                ids=ids[start : start + batch],
            )

    return len(documents)
