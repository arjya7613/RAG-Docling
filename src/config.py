"""Central configuration for the FAO RAG chatbot."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------
# Base Directory
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_path(path_value: str) -> str:
    """
    Converts relative paths from .env into absolute paths.
    """
    path = Path(path_value)

    if path.is_absolute():
        return str(path)

    return str(BASE_DIR / path)


# --------------------------------------------------
# Secrets
# --------------------------------------------------
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


# --------------------------------------------------
# Paths
# --------------------------------------------------
PDF_DIR = _resolve_path(
    os.getenv("PDF_DIR", "data/pdfs")
)

DOCLING_VECTORSTORE_DIR = _resolve_path(
    os.getenv("DOCLING_VECTORSTORE_DIR", "vectorstore/faiss_child_index")
)

PARENT_DOCSTORE_PATH = _resolve_path(
    os.getenv("PARENT_DOCSTORE_PATH", "vectorstore/parent_documents.pkl")
)

CHILD_DOCSTORE_PATH = _resolve_path(
    os.getenv("CHILD_DOCSTORE_PATH", "vectorstore/child_documents.pkl")
)

BM25_RETRIEVER_PATH = _resolve_path(
    os.getenv("BM25_RETRIEVER_PATH", "vectorstore/bm25_retriever.pkl")
)

DOCLING_MODELS_PATH = _resolve_path(
    os.getenv("DOCLING_MODELS_PATH", "docling_models")
)


# --------------------------------------------------
# Local Models
# --------------------------------------------------
EMBEDDING_MODEL = _resolve_path(
    os.getenv("EMBEDDING_MODEL", "hugging_face_model/all-MiniLM-L6-v2")
)

RERANKER_MODEL = _resolve_path(
    os.getenv("RERANKER_MODEL", "hugging_face_model/ms-marco-MiniLM-L12-v2")
)

LLM_MODEL = os.getenv("LLM_MODEL", "gemini-1.5-flash")

EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")


# --------------------------------------------------
# Parent-Child Chunking
# --------------------------------------------------
PARENT_CHUNK_SIZE = int(os.getenv("PARENT_CHUNK_SIZE", "2600"))
PARENT_CHUNK_OVERLAP = int(os.getenv("PARENT_CHUNK_OVERLAP", "300"))

CHILD_CHUNK_SIZE = int(os.getenv("CHILD_CHUNK_SIZE", "750"))
CHILD_CHUNK_OVERLAP = int(os.getenv("CHILD_CHUNK_OVERLAP", "120"))


# --------------------------------------------------
# Retrieval / Reranking
# --------------------------------------------------
DENSE_RETRIEVER_K = int(os.getenv("DENSE_RETRIEVER_K", "12"))
BM25_RETRIEVER_K = int(os.getenv("BM25_RETRIEVER_K", "12"))
HYBRID_TOP_K = int(os.getenv("HYBRID_TOP_K", "18"))
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "5"))


# --------------------------------------------------
# Conversation / Generation
# --------------------------------------------------
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "6"))
ANSWER_TEMPERATURE = float(os.getenv("ANSWER_TEMPERATURE", "0.2"))


# --------------------------------------------------
# Prompts
# --------------------------------------------------
QA_PROMPT_PATH = _resolve_path(
    os.getenv("QA_PROMPT_PATH", "prompts/qa_prompt.txt")
)

CONTEXTUALIZE_PROMPT_PATH = _resolve_path(
    os.getenv("CONTEXTUALIZE_PROMPT_PATH", "prompts/contextualize_prompt.txt")
)


# --------------------------------------------------
# Runtime Validation
# --------------------------------------------------
def validate_runtime_config() -> None:
    """
    Validate required runtime configuration before launching the Streamlit app.
    """

    if not GOOGLE_API_KEY:
        raise ValueError(
            "GOOGLE_API_KEY is not set. Add it to your .env file."
        )

    if not os.path.exists(PDF_DIR):
        raise FileNotFoundError(
            f"PDF directory not found: {PDF_DIR}"
        )

    if not os.path.exists(DOCLING_VECTORSTORE_DIR):
        raise FileNotFoundError(
            f"FAISS child index not found at: {DOCLING_VECTORSTORE_DIR}. "
            "Run build_docling_faiss_index.py first."
        )

    if not os.path.exists(PARENT_DOCSTORE_PATH):
        raise FileNotFoundError(
            f"Parent docstore not found at: {PARENT_DOCSTORE_PATH}. "
            "Run build_docling_faiss_index.py first."
        )

    if not os.path.exists(CHILD_DOCSTORE_PATH):
        raise FileNotFoundError(
            f"Child docstore not found at: {CHILD_DOCSTORE_PATH}. "
            "Run build_docling_faiss_index.py first."
        )

    if not os.path.exists(BM25_RETRIEVER_PATH):
        raise FileNotFoundError(
            f"BM25 retriever not found at: {BM25_RETRIEVER_PATH}. "
            "Run build_docling_faiss_index.py first."
        )

    if not os.path.exists(EMBEDDING_MODEL):
        raise FileNotFoundError(
            f"Embedding model not found at: {EMBEDDING_MODEL}"
        )

    if not os.path.exists(RERANKER_MODEL):
        raise FileNotFoundError(
            f"Reranker model not found at: {RERANKER_MODEL}"
        )

    if not os.path.exists(QA_PROMPT_PATH):
        raise FileNotFoundError(
            f"QA prompt file not found at: {QA_PROMPT_PATH}"
        )

    if not os.path.exists(CONTEXTUALIZE_PROMPT_PATH):
        raise FileNotFoundError(
            f"Contextualize prompt file not found at: {CONTEXTUALIZE_PROMPT_PATH}"
        )