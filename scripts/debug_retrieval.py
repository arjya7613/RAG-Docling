"""Debug hybrid retrieval from terminal.

Usage:
python scripts/debug_retrieval.py "What is true cost accounting?"
"""

import sys
from pathlib import Path

# --------------------------------------------------
# Add project root to Python path
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retriever import build_reranking_retriever


def main() -> None:
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    else:
        question = input("Enter question: ").strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    print("\n==============================")
    print("Hybrid Retrieval Debug")
    print("==============================")

    print(f"\nQuestion:\n{question}")

    retriever = build_reranking_retriever()

    documents = retriever.invoke(question)

    print(f"\nRetrieved parent documents: {len(documents)}")

    for index, doc in enumerate(documents, start=1):
        metadata = doc.metadata or {}

        print("\n" + "=" * 80)
        print(f"Rank: {index}")
        print(f"Source: {metadata.get('source')}")
        print(f"Year: {metadata.get('year')}")
        print(f"Page: {metadata.get('page')}")
        print(f"Section: {metadata.get('section_clean') or metadata.get('section')}")
        print(f"Content Type: {metadata.get('content_type')}")
        print(f"Rerank Rank: {metadata.get('rerank_rank')}")
        print(f"Rerank Score: {metadata.get('rerank_score')}")
        print("-" * 80)
        print(doc.page_content[:1800])
        print("=" * 80)


if __name__ == "__main__":
    main()