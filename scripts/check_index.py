"""Check hybrid RAG index health."""

import sys
from pathlib import Path
from collections import Counter

# --------------------------------------------------
# Add project root to Python path
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vector_store import (
    load_bm25_retriever,
    load_child_documents,
    load_docling_faiss_index,
    load_parent_documents,
)


def main() -> None:
    print("\n==============================")
    print("Hybrid RAG Index Health Check")
    print("==============================")

    parent_store = load_parent_documents()
    child_documents = load_child_documents()
    vectorstore = load_docling_faiss_index()
    bm25_retriever = load_bm25_retriever()

    print(f"\nParent documents: {len(parent_store)}")
    print(f"Child documents: {len(child_documents)}")

    content_types = Counter(
        doc.metadata.get("content_type", "unknown")
        for doc in child_documents
    )

    print("\nChild content types:")
    for content_type, count in content_types.items():
        print(f"- {content_type}: {count}")

    sources = Counter(
        doc.metadata.get("source", "unknown")
        for doc in child_documents
    )

    print("\nSources indexed:")
    for source, count in sources.items():
        print(f"- {source}: {count} child chunks")

    print("\nFAISS index loaded successfully.")
    print(f"FAISS docstore size: {len(vectorstore.docstore._dict)}")

    print("\nBM25 retriever loaded successfully.")
    print(f"BM25 k: {bm25_retriever.k}")

    print("\nIndex health check completed.")


if __name__ == "__main__":
    main()