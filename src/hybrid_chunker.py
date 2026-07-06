"""Hybrid chunking with parent-child retrieval support.

This module converts page-wise Docling Markdown documents into:

1. Parent documents:
   Larger section-aware chunks used as final LLM context.

2. Child documents:
   Smaller searchable chunks embedded in FAISS and indexed in BM25.

Why this is better:
- Parent chunks preserve full section/table meaning.
- Child chunks improve retrieval precision.
- Tables are preserved as complete parent/child chunks.
- Dense retrieval and BM25 both operate on child chunks.
"""

from __future__ import annotations

import re
import uuid
from typing import Dict, List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    CHILD_CHUNK_OVERLAP,
    CHILD_CHUNK_SIZE,
    PARENT_CHUNK_OVERLAP,
    PARENT_CHUNK_SIZE,
)

MIN_CHUNK_LENGTH = 120


# --------------------------------------------------
# Cleaning Helpers
# --------------------------------------------------
def remove_markdown_image_tags(text: str) -> str:
    """
    Removes Docling image placeholders like <!-- image -->.
    """

    text = re.sub(r"<!--\s*image\s*-->", "", text, flags=re.IGNORECASE)
    return text.strip()


def normalize_whitespace(text: str) -> str:
    """
    Normalizes repeated whitespace while preserving paragraph boundaries.
    """

    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_heading_text(heading: str) -> str:
    """
    Removes Markdown heading symbols from section title.
    """

    if not heading:
        return "Untitled Section"

    return heading.strip().lstrip("#").strip()

def looks_like_heading_line(line: str) -> bool:
    """
    Detects heading-like lines when Docling does not provide Markdown headings.

    Handles cases like:
    SUMMARY
    KEY MESSAGES
    CHAPTER 1
    1 INTRODUCTION
    2.1 Agrifood systems resilience
    """

    if not line:
        return False

    cleaned = line.strip()

    if len(cleaned) < 3 or len(cleaned) > 140:
        return False

    # Avoid treating long sentences as headings.
    if cleaned.endswith(".") and len(cleaned.split()) > 8:
        return False

    upper_ratio = sum(1 for char in cleaned if char.isupper()) / max(
        1,
        sum(1 for char in cleaned if char.isalpha())
    )

    heading_patterns = [
        r"^summary$",
        r"^executive summary$",
        r"^key messages$",
        r"^conclusion[s]?$",
        r"^chapter\s+\d+",
        r"^\d+(\.\d+)*\s+[A-Z].+",
        r"^part\s+\d+",
    ]

    lower_cleaned = cleaned.lower()

    if any(re.match(pattern, lower_cleaned) for pattern in heading_patterns):
        return True

    # Uppercase short lines are often section titles.
    if upper_ratio >= 0.75 and len(cleaned.split()) <= 8:
        return True

    return False


def infer_section_from_content(content: str, fallback: str = "Untitled Section") -> str:
    """
    Infers a usable section name from page content when Markdown heading is missing.
    """

    if not content:
        return fallback

    lines = [
        line.strip()
        for line in content.splitlines()
        if line.strip()
    ]

    for line in lines[:8]:
        clean_line = clean_heading_text(line)

        if looks_like_heading_line(clean_line):
            return clean_line

    # Special fallback: if first word/phrase is SUMMARY.
    first_text = " ".join(lines[:3]).strip()

    summary_match = re.match(r"^(SUMMARY)\b", first_text, flags=re.IGNORECASE)
    if summary_match:
        return "SUMMARY"

    return fallback


def extract_table_title_from_text(text: str, heading: str = "") -> str:
    """
    Extracts table title from heading or table content.

    Detects examples like:
    Table 1. Hidden costs of agrifood systems
    Table 2: Cost drivers by region
    TABLE 3 ...
    """

    heading_clean = clean_heading_text(heading)

    if re.search(r"\btable\s+\d+", heading_clean, flags=re.IGNORECASE):
        return heading_clean

    lines = [
        line.strip().strip("|").strip()
        for line in text.splitlines()
        if line.strip()
    ]

    for line in lines[:10]:
        line_clean = clean_heading_text(line)

        match = re.search(
            r"\b(table\s+\d+[\w\.\-]*[:.\s-]*.+)",
            line_clean,
            flags=re.IGNORECASE,
        )

        if match:
            return match.group(1).strip()

    return ""

# --------------------------------------------------
# Content Type Detection
# --------------------------------------------------
def is_table_heading(heading: str) -> bool:
    """
    Detects headings like Table 1, Table 2.1, etc.
    """

    heading_clean = clean_heading_text(heading).lower()
    return bool(re.search(r"\btable\s+\d+", heading_clean))


def is_figure_heading(heading: str) -> bool:
    """
    Detects headings like Figure 1, Figure 2.1, etc.
    """

    heading_clean = clean_heading_text(heading).lower()
    return bool(re.search(r"\bfigure\s+\d+", heading_clean))


def is_markdown_table_block(block: str) -> bool:
    """
    Detects Markdown tables extracted by Docling.
    """

    lines = block.strip().splitlines()

    if len(lines) < 2:
        return False

    pipe_lines = [line for line in lines if "|" in line]

    if len(pipe_lines) < 2:
        return False

    has_separator = any(
        set(line.strip()) <= set("|-: ") and "-" in line
        for line in pipe_lines
    )

    return has_separator or len(pipe_lines) >= 3


def extract_markdown_table_columns(text: str) -> List:
    """
    Extracts first Markdown table header row as column names.
    """

    lines = [line.strip() for line in text.splitlines() if "|" in line]

    if not lines:
        return []

    header_line = lines[0].strip().strip("|")
    columns = [cell.strip() for cell in header_line.split("|")]

    return [column for column in columns if column]


def is_table_of_contents_like(text: str) -> bool:
    """
    Detects table-of-contents style pages that usually reduce RAG quality.
    """

    lower_text = text.lower()

    toc_keywords = [
        "contents",
        "core messages",
        "foreword",
        "summary",
        "figure",
        "table",
        "page",
    ]

    keyword_count = sum(1 for keyword in toc_keywords if keyword in lower_text)

    figure_count = len(re.findall(r"\bfigure\s+\d+", lower_text))
    table_count = len(re.findall(r"\btable\s+\d+", lower_text))

    if keyword_count >= 4 and (figure_count >= 3 or table_count >= 2):
        return True

    if "|" in text and keyword_count >= 4 and figure_count >= 2:
        return True

    return False


def is_low_value_section(text: str, heading: str) -> bool:
    """
    Filters out covers, citation pages, copyright text, and extremely small chunks.
    """

    cleaned_text = normalize_whitespace(remove_markdown_image_tags(text))
    lower_text = cleaned_text.lower()
    lower_heading = heading.lower()

    if not cleaned_text:
        return True

    if len(cleaned_text) < MIN_CHUNK_LENGTH:
        return True

    skip_phrases = [
        "required citation",
        "cover photograph",
        "some rights reserved",
        "isbn",
        "sales, rights and licensing",
        "third-party materials",
        "food and agriculture organization of the united nations",
    ]

    if any(phrase in lower_text for phrase in skip_phrases):
        return True

    if "required citation" in lower_heading:
        return True

    if is_table_of_contents_like(cleaned_text):
        return True

    return False


# --------------------------------------------------
# Section Splitting
# --------------------------------------------------
def split_markdown_by_headings(markdown_text: str) -> List[Dict[str, str]]:
    """
    Splits Docling Markdown into heading-aware sections.
    """

    markdown_text = normalize_whitespace(remove_markdown_image_tags(markdown_text))

    lines = markdown_text.splitlines()
    sections = []

    current_heading = "Untitled Section"
    current_content = []

    for line in lines:
        stripped_line = line.strip()

        if re.match(r"^#{1,6}\s+", stripped_line):
            if current_content:
                sections.append(
                    {
                        "heading": current_heading,
                        "content": "\n".join(current_content).strip(),
                    }
                )

            current_heading = stripped_line
            current_content = [stripped_line]

        else:
            current_content.append(line)

    if current_content:
        sections.append(
            {
                "heading": current_heading,
                "content": "\n".join(current_content).strip(),
            }
        )

    return [section for section in sections if section["content"].strip()]


def build_contextual_text(content: str, metadata: dict) -> str:
    """
    Adds metadata prefix inside chunk text.

    This improves retrieval and also makes Streamlit retrieved chunks easier to inspect.
    """

    source = metadata.get("source", "Unknown source")
    year = metadata.get("year", "Unknown year")
    page = metadata.get("page", "Unknown page")
    section = metadata.get("section_clean") or metadata.get("section") or "Untitled Section"
    content_type = metadata.get("content_type", "unknown")
    table_title = metadata.get("table_title", "")

    prefix = (
        f"Document: {source}\n"
        f"Year: {year}\n"
        f"Page: {page}\n"
        f"Section: {section}\n"
    )

    if table_title:
        prefix += f"Table Title: {table_title}\n"

    prefix += f"Content Type: {content_type}\n\n"

    return prefix + content.strip()


# --------------------------------------------------
# Parent Creation
# --------------------------------------------------
def create_parent_documents(docling_documents: List[Document]) -> List:
    """
    Creates larger parent documents from Docling page-wise Markdown.

    Parent documents are the final context sent to the LLM.
    """

    parent_documents: List[Document] = []

    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=PARENT_CHUNK_SIZE,
        chunk_overlap=PARENT_CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    for doc in docling_documents:
        base_metadata = doc.metadata.copy()
        page_content = normalize_whitespace(remove_markdown_image_tags(doc.page_content))

        if not page_content:
            continue

        sections = split_markdown_by_headings(page_content)

        for section in sections:
            heading = section["heading"]
            content = normalize_whitespace(remove_markdown_image_tags(section["content"]))

            if is_low_value_section(content, heading):
                continue

            table_heading = is_table_heading(heading)
            figure_heading = is_figure_heading(heading)
            markdown_table = is_markdown_table_block(content)

            metadata = base_metadata.copy()
            inferred_section = clean_heading_text(heading)

            if inferred_section.lower() == "untitled section":
                inferred_section = infer_section_from_content(
                    content=content,
                    fallback="Untitled Section",
                )

            metadata["section"] = inferred_section
            metadata["section_clean"] = inferred_section
            metadata["chunk_source"] = "hybrid_parent_docling"
            metadata["parent_id"] = str(uuid.uuid4())

            if table_heading or (markdown_table and not figure_heading):
                metadata["content_type"] = "docling_table_markdown"

                table_title = extract_table_title_from_text(
                    text=content,
                    heading=heading,
                )

                if not table_title:
                    table_title = inferred_section

                metadata["table_title"] = table_title
                metadata["table_columns"] = extract_markdown_table_columns(content)

                parent_text = build_contextual_text(content, metadata)

                parent_documents.append(
                    Document(
                        page_content=parent_text,
                        metadata=metadata,
                    )
                )

                continue

            if figure_heading:
                metadata["content_type"] = "docling_figure_text"

                parent_text = build_contextual_text(content, metadata)

                parent_documents.append(
                    Document(
                        page_content=parent_text,
                        metadata=metadata,
                    )
                )

                continue

            metadata["content_type"] = "docling_text"

            parent_parts = parent_splitter.split_text(content)

            for parent_index, parent_part in enumerate(parent_parts, start=1):
                if is_low_value_section(parent_part, heading):
                    continue

                child_metadata = metadata.copy()
                child_metadata["parent_id"] = str(uuid.uuid4())
                child_metadata["parent_part"] = parent_index

                parent_text = build_contextual_text(parent_part, child_metadata)

                parent_documents.append(
                    Document(
                        page_content=parent_text,
                        metadata=child_metadata,
                    )
                )

    return parent_documents


# --------------------------------------------------
# Child Creation
# --------------------------------------------------
def create_child_documents(parent_documents: List[Document]) -> List:
    """
    Creates smaller child chunks from parent documents.

    Child chunks are used for:
    - FAISS dense retrieval
    - BM25 sparse retrieval

    Retrieved child chunks are mapped back to their parent chunks.
    """

    child_documents: List[Document] = []

    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHILD_CHUNK_SIZE,
        chunk_overlap=CHILD_CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    child_counter = 1

    for parent_doc in parent_documents:
        parent_metadata = parent_doc.metadata.copy()
        parent_id = parent_metadata["parent_id"]
        content_type = parent_metadata.get("content_type", "docling_text")

        # Preserve tables as complete searchable children.
        if content_type == "docling_table_markdown":
            child_metadata = parent_metadata.copy()
            child_metadata["child_id"] = f"child_{child_counter}"
            child_metadata["chunk_id"] = child_counter
            child_metadata["chunk_source"] = "hybrid_child_table"

            child_documents.append(
                Document(
                    page_content=parent_doc.page_content,
                    metadata=child_metadata,
                )
            )

            child_counter += 1
            continue

        child_parts = child_splitter.split_text(parent_doc.page_content)

        for child_index, child_part in enumerate(child_parts, start=1):
            if len(child_part.strip()) < MIN_CHUNK_LENGTH:
                continue

            child_metadata = parent_metadata.copy()
            child_metadata["parent_id"] = parent_id
            child_metadata["child_id"] = f"child_{child_counter}"
            child_metadata["child_part"] = child_index
            child_metadata["chunk_id"] = child_counter
            child_metadata["chunk_source"] = "hybrid_child_text"

            child_documents.append(
                Document(
                    page_content=child_part.strip(),
                    metadata=child_metadata,
                )
            )

            child_counter += 1

    return child_documents


def create_parent_child_documents(docling_documents: List[Document]):
    """
    Main entry point.

    Returns:
    - parent_documents
    - child_documents
    """

    parent_documents = create_parent_documents(docling_documents)
    child_documents = create_child_documents(parent_documents)

    return parent_documents, child_documents