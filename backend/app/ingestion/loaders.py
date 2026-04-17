import logging
from pathlib import Path
from datetime import datetime
from typing import Optional

import fitz  # PyMuPDF
from docx import Document as DocxDocument

from app.ingestion.models import Document

logger = logging.getLogger(__name__)


def load_document(file_path: str, tenant_id: str) -> Document:
    """
    Load a document from disk and return a normalised Document object.
    Supports PDF, DOCX, HTML, and Markdown. Raises ValueError for
    unsupported formats.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    # Infer file type from extension. We normalise to lowercase and strip the dot.
    file_type = path.suffix.lower().lstrip(".")

    # Route to the correct parser based on file extension
    parsers = {
        "pdf":  _load_pdf,
        "docx": _load_docx,
        "html": _load_html,
        "htm":  _load_html,
        "md":   _load_markdown,
    }

    if file_type not in parsers:
        raise ValueError(
            f"Unsupported file type: {file_type}. "
            f"Supported types: {list(parsers.keys())}"
        )

    logger.info(f"Loading {file_type.upper()} document: {path.name} "
                f"(tenant: {tenant_id})")

    # Call the appropriate parser — each returns a dict of extracted fields
    extracted = parsers[file_type](path)

    return Document(
        text=extracted["text"],
        file_name=path.name,
        file_path=str(path.resolve()),
        file_type=file_type,
        tenant_id=tenant_id,
        **{k: v for k, v in extracted.items() if k != "text"},
    )


# ── Format-specific parsers ───────────────────────────────────────────────────
# Each returns a dict with "text" plus any metadata fields it can extract.
# They never return a Document directly — that assembly happens in load_document.

def _load_pdf(path: Path) -> dict:
    """
    Extract text and metadata from a PDF using PyMuPDF.
    Joins text across all pages with newlines between them.
    """
    doc = fitz.open(str(path))

    # fitz.Document.metadata returns a dict with keys like "title", "author",
    # "creationDate". Values may be empty strings — we normalise to None.
    raw_meta = doc.metadata

    # Extract text from every page and join.
    # page.get_text("text") returns plain text; "blocks" would give us
    # positional data but is harder to reassemble correctly.
    pages_text = []
    for page in doc:
        pages_text.append(page.get_text("text"))

    full_text = "\n".join(pages_text).strip()

    # Parse PDF date format: "D:20240115120000" → datetime
    created_at = _parse_pdf_date(raw_meta.get("creationDate"))

    return {
        "text": full_text,
        "title": raw_meta.get("title") or None,
        "author": raw_meta.get("author") or None,
        "created_at": created_at,
        "page_count": len(doc),
    }


def _load_docx(path: Path) -> dict:
    """
    Extract text and metadata from a DOCX file using python-docx.
    Preserves paragraph structure with newlines.
    """
    doc = DocxDocument(str(path))

    # doc.paragraphs is a list of Paragraph objects.
    # .text gives us the plain string content of each paragraph.
    # We filter empty paragraphs to avoid runs of blank lines.
    text = "\n".join(
        p.text for p in doc.paragraphs if p.text.strip()
    )

    # Core properties live in doc.core_properties
    props = doc.core_properties

    return {
        "text": text,
        "title": props.title or None,
        "author": props.author or None,
        # python-docx returns datetime objects directly — no parsing needed
        "created_at": props.created,
        "page_count": None,  # DOCX has no reliable page count without rendering
    }


def _load_html(path: Path) -> dict:
    """
    Extract visible text from an HTML file using BeautifulSoup.
    Handles malformed tags and attribute values containing > correctly.
    """
    from bs4 import BeautifulSoup

    content = path.read_text(encoding="utf-8", errors="replace")

    # lxml parser is faster and more lenient with malformed HTML than
    # Python's built-in html.parser. Critical for SEC EDGAR filings
    # which are often technically malformed but browser-renderable.
    soup = BeautifulSoup(content, "lxml")

    # Attempt to extract title from <title> tag before removing head
    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else None

    # Remove tags that contain no useful text content.
    # script/style are code, not document content.
    # head contains machine metadata, not human-readable text.
    for tag in soup(["script", "style", "head"]):
        tag.decompose()

    # get_text with separator preserves word boundaries across tags.
    # Without separator, "<td>Revenue</td><td>$1M</td>" becomes
    # "Revenue$1M" — the separator ensures "Revenue $1M".
    text = soup.get_text(separator=" ")

    # Collapse runs of whitespace left behind by removed tags
    import re
    text = re.sub(r"\s+", " ", text).strip()

    return {
        "text": text,
        "title": title,
        "author": None,
        "created_at": None,
        "page_count": None,
    }


def _load_markdown(path: Path) -> dict:
    """
    Read a Markdown file as plain text.
    Markdown syntax is left intact — the chunker will handle it appropriately.
    """
    text = path.read_text(encoding="utf-8", errors="replace").strip()

    # Attempt to extract title from first H1 heading if present
    title: Optional[str] = None
    for line in text.splitlines():
        if line.startswith("# "):
            title = line.lstrip("# ").strip()
            break

    return {
        "text": text,
        "title": title,
        "author": None,
        "created_at": None,
        "page_count": None,
    }


def _parse_pdf_date(date_str: Optional[str]) -> Optional[datetime]:
    """
    Parse PDF date format "D:YYYYMMDDHHmmSS" into a datetime object.
    Returns None if the string is missing or malformed.
    """
    if not date_str or not date_str.startswith("D:"):
        return None
    try:
        # Strip "D:" prefix and timezone suffix, parse core datetime
        core = date_str[2:16]
        return datetime.strptime(core, "%Y%m%d%H%M%S")
    except ValueError:
        logger.warning(f"Could not parse PDF date: {date_str}")
        return None