"""Hybrid parent-child retriever.

Retrieval flow:

1. Dense retrieval from FAISS over child chunks.
2. Sparse BM25 retrieval over child chunks.
3. Merge/deduplicate child results.
4. Map child chunks to parent chunks.
5. Cross-encoder rerank parent documents.
6. Return top parent documents to the RAG chain.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from src.config import (
    BM25_RETRIEVER_K,
    DENSE_RETRIEVER_K,
    HYBRID_TOP_K,
    RERANK_TOP_K,
    RERANKER_MODEL,
)
from src.vector_store import (
    load_bm25_retriever,
    load_docling_faiss_index,
    load_parent_documents,
)


class HybridParentChildRetriever(BaseRetriever):
    """
    Custom LangChain retriever combining:

    - FAISS dense retrieval
    - BM25 sparse retrieval
    - Parent-child mapping
    - Cross-encoder reranking

    It returns parent documents, not child documents.
    """

    dense_retriever: object = Field(default=None)
    bm25_retriever: object = Field(default=None)
    parent_store: Dict[str, Document] = Field(default_factory=dict)
    cross_encoder: object = Field(default=None)

    dense_k: int = DENSE_RETRIEVER_K
    bm25_k: int = BM25_RETRIEVER_K
    hybrid_top_k: int = HYBRID_TOP_K
    rerank_top_k: int = RERANK_TOP_K

    def _dedupe_documents(self, documents: List[Document]) -> List:
        """
        Deduplicates child documents using child_id or page_content.
        """

        seen = set()
        unique_documents = []

        for doc in documents:
            metadata = doc.metadata or {}

            key = (
                metadata.get("child_id")
                or metadata.get("chunk_id")
                or doc.page_content[:300]
            )

            if key in seen:
                continue

            seen.add(key)
            unique_documents.append(doc)

        return unique_documents

    def _map_children_to_parents(
        self,
        child_documents: List[Document],
    ) -> List:
        """
        Converts retrieved child chunks into parent documents.
        """

        parent_documents = []
        seen_parent_ids = set()

        for child_doc in child_documents:
            metadata = child_doc.metadata or {}
            parent_id = metadata.get("parent_id")

            if not parent_id:
                continue

            if parent_id in seen_parent_ids:
                continue

            parent_doc = self.parent_store.get(parent_id)

            if not parent_doc:
                continue

            seen_parent_ids.add(parent_id)
            parent_documents.append(parent_doc)

        return parent_documents

    def _rerank_documents(
        self,
        query: str,
        documents: List[Document],
    ) -> List:
        """
        Reranks parent documents using cross-encoder scores.
        """

        if not documents:
            return []

        pairs = [(query, doc.page_content) for doc in documents]

        scores = self.cross_encoder.score(pairs)

        scored_documents = list(zip(documents, scores))
        scored_documents.sort(key=lambda item: item[1], reverse=True)

        reranked_documents = []

        for rank, (doc, score) in enumerate(scored_documents[: self.rerank_top_k], start=1):
            metadata = doc.metadata.copy()
            metadata["rerank_score"] = float(score)
            metadata["rerank_rank"] = rank

            reranked_documents.append(
                Document(
                    page_content=doc.page_content,
                    metadata=metadata,
                )
            )

        return reranked_documents

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
    ) -> List:
        """
        Main retrieval method used by LangChain.
        """

        dense_docs = self.dense_retriever.invoke(query)
        bm25_docs = self.bm25_retriever.invoke(query)

        dense_docs = dense_docs[: self.dense_k]
        bm25_docs = bm25_docs[: self.bm25_k]

        merged_child_docs = self._dedupe_documents(dense_docs + bm25_docs)
        merged_child_docs = merged_child_docs[: self.hybrid_top_k]

        parent_docs = self._map_children_to_parents(merged_child_docs)

        reranked_parent_docs = self._rerank_documents(query, parent_docs)

        return reranked_parent_docs


def build_reranking_retriever(vectorstore=None) -> BaseRetriever:
    """
    Builds the upgraded hybrid parent-child retriever.
    """

    vectorstore = vectorstore or load_docling_faiss_index()

    dense_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": DENSE_RETRIEVER_K,
            "fetch_k": 50,
            "lambda_mult": 0.45,
        },
    )

    bm25_retriever = load_bm25_retriever()
    bm25_retriever.k = BM25_RETRIEVER_K

    parent_store = load_parent_documents()

    cross_encoder = HuggingFaceCrossEncoder(
        model_name=RERANKER_MODEL,
    )

    return HybridParentChildRetriever(
        dense_retriever=dense_retriever,
        bm25_retriever=bm25_retriever,
        parent_store=parent_store,
        cross_encoder=cross_encoder,
        dense_k=DENSE_RETRIEVER_K,
        bm25_k=BM25_RETRIEVER_K,
        hybrid_top_k=HYBRID_TOP_K,
        rerank_top_k=RERANK_TOP_K,
    )