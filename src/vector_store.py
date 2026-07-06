"""Embedding model, FAISS loading, and persistent docstore utilities."""

from __future__ import annotations

import os
import pickle
from typing import Dict, List

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from src.config import (
    DOCLING_VECTORSTORE_DIR,
    EMBEDDING_DEVICE,
    EMBEDDING_MODEL,
    PARENT_DOCSTORE_PATH,
    CHILD_DOCSTORE_PATH,
    BM25_RETRIEVER_PATH,
)


def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Load the local Hugging Face embedding model.

    The same embedding model must be used for:
    - building FAISS
    - loading FAISS
    - querying FAISS
    """

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": EMBEDDING_DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )


def save_pickle_object(obj, path: str) -> None:
    """
    Saves Python object using pickle.
    """

    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "wb") as file:
        pickle.dump(obj, file)


def load_pickle_object(path: str):
    """
    Loads Python object using pickle.
    """

    if not os.path.exists(path):
        raise FileNotFoundError(f"Pickle file not found: {path}")

    with open(path, "rb") as file:
        return pickle.load(file)


def save_parent_documents(parent_documents: List[Document]) -> None:
    """
    Saves parent documents as a parent_id -> Document dictionary.
    """

    parent_map: Dict[str, Document] = {}

    for doc in parent_documents:
        parent_id = doc.metadata.get("parent_id")

        if parent_id:
            parent_map[parent_id] = doc

    save_pickle_object(parent_map, PARENT_DOCSTORE_PATH)


def save_child_documents(child_documents: List[Document]) -> None:
    """
    Saves child documents for inspection/debugging.
    """

    save_pickle_object(child_documents, CHILD_DOCSTORE_PATH)


def load_parent_documents() -> Dict[str, Document]:
    """
    Loads parent_id -> parent Document mapping.
    """

    return load_pickle_object(PARENT_DOCSTORE_PATH)


def load_child_documents() -> List:
    """
    Loads child documents.
    """

    return load_pickle_object(CHILD_DOCSTORE_PATH)


def save_bm25_retriever(bm25_retriever) -> None:
    """
    Saves BM25 retriever.
    """

    save_pickle_object(bm25_retriever, BM25_RETRIEVER_PATH)


def load_bm25_retriever():
    """
    Loads BM25 retriever.
    """

    return load_pickle_object(BM25_RETRIEVER_PATH)


def load_docling_faiss_index(
    embeddings: HuggingFaceEmbeddings | None = None,
) -> FAISS:
    """
    Load FAISS index built from child chunks.
    """

    if not os.path.exists(DOCLING_VECTORSTORE_DIR):
        raise FileNotFoundError(
            f"FAISS child index not found at {DOCLING_VECTORSTORE_DIR}. "
            "Please run build_docling_faiss_index.py first."
        )

    embeddings = embeddings or get_embeddings()

    return FAISS.load_local(
        DOCLING_VECTORSTORE_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )