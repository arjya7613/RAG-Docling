"""Build hybrid FAO RAG index.

This script builds:
1. Parent documents
2. Child documents
3. FAISS dense index over child chunks
4. BM25 sparse retriever over child chunks
5. Pickle docstores for parent-child retrieval
"""

import os
import shutil

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS

from src.config import (
    BM25_RETRIEVER_K,
    DOCLING_VECTORSTORE_DIR,
)
from src.docling_page_loader import load_all_pdfs_pagewise_docling
from src.hybrid_chunker import create_parent_child_documents
from src.vector_store import (
    get_embeddings,
    save_bm25_retriever,
    save_child_documents,
    save_parent_documents,
)


def reset_vectorstore_dir(path: str) -> None:
    """
    Removes old FAISS index before building a fresh one.
    """

    if os.path.exists(path):
        shutil.rmtree(path)

    os.makedirs(path, exist_ok=True)


def main() -> None:
    print("\n======================================")
    print("Building FAO Hybrid Parent-Child Index")
    print("======================================")

    print("\nStep 1: Loading PDFs using page-wise Docling...")
    docling_documents = load_all_pdfs_pagewise_docling()

    print(f"Total Docling page documents: {len(docling_documents)}")

    if not docling_documents:
        raise RuntimeError("No Docling documents were loaded. Check PDF_DIR.")

    print("\nStep 2: Creating parent-child hybrid chunks...")
    parent_documents, child_documents = create_parent_child_documents(
        docling_documents
    )

    print(f"Total parent documents: {len(parent_documents)}")
    print(f"Total child documents: {len(child_documents)}")

    if not parent_documents:
        raise RuntimeError("No parent documents created.")

    if not child_documents:
        raise RuntimeError("No child documents created.")

    print("\nStep 3: Saving parent and child docstores...")
    save_parent_documents(parent_documents)
    save_child_documents(child_documents)

    print("\nStep 4: Creating FAISS dense index over child chunks...")
    embeddings = get_embeddings()

    reset_vectorstore_dir(DOCLING_VECTORSTORE_DIR)

    vectorstore = FAISS.from_documents(
        documents=child_documents,
        embedding=embeddings,
    )

    vectorstore.save_local(DOCLING_VECTORSTORE_DIR)

    print(f"FAISS child index saved at: {DOCLING_VECTORSTORE_DIR}")

    print("\nStep 5: Creating BM25 sparse retriever over child chunks...")
    bm25_retriever = BM25Retriever.from_documents(child_documents)
    bm25_retriever.k = BM25_RETRIEVER_K

    save_bm25_retriever(bm25_retriever)

    print("BM25 retriever saved successfully.")

    print("\n======================================")
    print("Hybrid index build completed.")
    print("======================================")


if __name__ == "__main__":
    main()
