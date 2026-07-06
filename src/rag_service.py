"""Conversational RAG service using hybrid parent-child retrieval."""

from __future__ import annotations

from typing import Any, Dict, Iterator, List

from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_google_genai import ChatGoogleGenerativeAI

from src.citations import format_citations
from src.config import (
    ANSWER_TEMPERATURE,
    CONTEXTUALIZE_PROMPT_PATH,
    GOOGLE_API_KEY,
    LLM_MODEL,
    QA_PROMPT_PATH,
)
from src.retriever import build_reranking_retriever


def _load_prompt_text(path: str) -> str:
    """
    Loads prompt text from a file.
    """

    with open(path, "r", encoding="utf-8") as file:
        return file.read().strip()


def _build_llm() -> ChatGoogleGenerativeAI:
    """
    Builds Gemini LLM for reformulation and answer generation.
    """

    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY not found. Please set it in your .env file.")

    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=ANSWER_TEMPERATURE,
    )


def format_retrieved_chunks(documents: List[Document]) -> List[Dict[str, Any]]:
    """
    Converts retrieved parent documents into readable chunk details.
    """

    retrieved_chunks: List[Dict[str, Any]] = []

    for index, doc in enumerate(documents, start=1):
        metadata = doc.metadata or {}

        source = (
            metadata.get("source")
            or metadata.get("file_name")
            or metadata.get("filename")
            or metadata.get("document_name")
            or "Unknown source"
        )

        page = (
            metadata.get("page")
            or metadata.get("page_number")
            or metadata.get("page_label")
            or "Unknown page"
        )

        content_type = metadata.get("content_type", "text")

        retrieved_chunks.append(
            {
                "chunk_id": index,
                "source": source,
                "page": page,
                "content_type": content_type,
                "rerank_rank": metadata.get("rerank_rank"),
                "rerank_score": metadata.get("rerank_score"),
                "chunk_text": doc.page_content,
                "metadata": metadata,
            }
        )

    return retrieved_chunks


def format_retrieved_chunks_as_text(documents: List[Document]) -> str:
    """
    Converts retrieved parent chunks into copy-paste friendly text.
    """

    chunks = format_retrieved_chunks(documents)

    formatted_parts: List[str] = []

    for chunk in chunks:
        formatted_parts.append(
            f"""Chunk {chunk["chunk_id"]}:
Source: {chunk["source"]}
Page: {chunk["page"]}
Content Type: {chunk["content_type"]}
Rerank Rank: {chunk["rerank_rank"]}
Rerank Score: {chunk["rerank_score"]}
Retrieved Text:
{chunk["chunk_text"]}"""
        )

    return "\n\n".join(formatted_parts)


class RAGService:
    """
    Stateful conversational RAG service.

    Uses:
    - history-aware reformulation
    - hybrid parent-child retrieval
    - grounded Gemini answer generation
    """

    def __init__(self) -> None:
        self._store: Dict[str, ChatMessageHistory] = {}

        llm = _build_llm()
        retriever = build_reranking_retriever()

        contextualize_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _load_prompt_text(CONTEXTUALIZE_PROMPT_PATH)),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        history_aware_retriever = create_history_aware_retriever(
            llm,
            retriever,
            contextualize_prompt,
        )

        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _load_prompt_text(QA_PROMPT_PATH)),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        question_answer_chain = create_stuff_documents_chain(
            llm,
            qa_prompt,
        )

        rag_chain = create_retrieval_chain(
            history_aware_retriever,
            question_answer_chain,
        )

        self._conversational_chain = RunnableWithMessageHistory(
            rag_chain,
            self._get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer",
        )

    def _get_session_history(self, session_id: str) -> BaseChatMessageHistory:
        """
        Gets or creates chat history for one session.
        """

        if session_id not in self._store:
            self._store[session_id] = ChatMessageHistory()

        return self._store[session_id]

    def reset_session(self, session_id: str) -> None:
        """
        Clears chat history for one session.
        """

        self._store.pop(session_id, None)

    def answer(self, question: str, session_id: str) -> Dict[str, Any]:
        """
        Non-streaming answer method.
        """

        result = self._conversational_chain.invoke(
            {"input": question},
            config={"configurable": {"session_id": session_id}},
        )

        documents: List[Document] = result.get("context", [])

        retrieved_chunks = format_retrieved_chunks(documents)
        retrieved_chunks_text = format_retrieved_chunks_as_text(documents)

        return {
            "answer": result.get("answer", ""),
            "citations": format_citations(documents, question),
            "retrieved_chunks": retrieved_chunks,
            "retrieved_chunks_text": retrieved_chunks_text,
            "source_documents": documents,
        }

    def stream(self, question: str, session_id: str) -> Iterator[Dict[str, Any]]:
        """
        Streaming answer method.
        """

        for chunk in self._conversational_chain.stream(
            {"input": question},
            config={"configurable": {"session_id": session_id}},
        ):
            yield chunk