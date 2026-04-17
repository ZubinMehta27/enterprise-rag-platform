# backend/app/ingestion/chunker.py

import logging
import re
from typing import List

from app.ingestion.models import Document, Chunk

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# These values come from config.py in the real pipeline. Defined here as
# module-level constants for now so the chunker is testable in isolation.
# We'll wire them to Settings in the pipeline assembly step.
# ---------------------------------------------------------------------------

FIXED_CHUNK_SIZE = 512        # tokens (approximate — we use words as proxy)
FIXED_CHUNK_OVERLAP = 51      # ~10% overlap — preserves context at boundaries
SEMANTIC_MIN_CHUNK = 100      # minimum words in a semantic chunk
SEMANTIC_MAX_CHUNK = 600      # maximum words — hard ceiling to prevent
                               # oversized chunks reaching the embedder

# Document types that use fixed chunking.
# Everything else gets semantic chunking.
FIXED_CHUNK_TYPES = {"pdf"}   # Financial/structured PDFs
                               # Note: prose PDFs are an edge case we'll
                               # address in the eval notebook


def chunk_document(document: Document) -> List[Chunk]:
    """
    Split a Document into Chunks using a strategy appropriate for its type.
    Returns an ordered list of Chunk objects ready for embedding.
    """
    if not document.text.strip():
        logger.warning(
            f"Document {document.doc_id} ({document.file_name}) "
            f"has no extractable text. Returning empty chunk list."
        )
        return []

    # Select strategy based on file type
    if document.file_type in FIXED_CHUNK_TYPES:
        strategy = "fixed"
        chunks_text = _fixed_size_chunks(document.text)
    else:
        strategy = "semantic"
        chunks_text = _semantic_chunks(document.text)

    logger.info(
        f"Chunked {document.file_name} into {len(chunks_text)} chunks "
        f"using {strategy} strategy"
    )

    # Assemble Chunk objects from raw text pieces
    return [
        Chunk(
            doc_id=document.doc_id,
            chunk_index=i,
            text=chunk_text,
            token_count=_approximate_token_count(chunk_text),
            file_name=document.file_name,
            file_type=document.file_type,
            tenant_id=document.tenant_id,
            title=document.title,
            page_count=document.page_count,
            chunk_strategy=strategy,
        )
        for i, chunk_text in enumerate(chunks_text)
    ]


# ── Strategy implementations ──────────────────────────────────────────────────

def _fixed_size_chunks(text: str) -> List[str]:
    """
    Split text into fixed-size windows of approximately FIXED_CHUNK_SIZE words
    with FIXED_CHUNK_OVERLAP word overlap between adjacent chunks.

    Overlap exists because ideas often straddle chunk boundaries. Without
    overlap, a sentence split across two chunks is half-retrievable at best.
    With overlap, both chunks contain the full sentence.

    Example with size=5, overlap=2:
        words:   [A B C D E F G H I J]
        chunk 0: [A B C D E]
        chunk 1: [D E F G H]   ← D E repeated from chunk 0
        chunk 2: [G H I J]     ← G H repeated from chunk 1
    """
    words = text.split()

    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):
        end = start + FIXED_CHUNK_SIZE
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))

        # Advance by (chunk_size - overlap) so the next chunk
        # begins overlap words before the current chunk ended
        start += FIXED_CHUNK_SIZE - FIXED_CHUNK_OVERLAP

    return chunks


def _semantic_chunks(text: str) -> List[str]:
    """
    Split text at natural paragraph boundaries, then merge small paragraphs
    and split oversized ones to keep chunks within a useful size range.

    Strategy:
    1. Split on blank lines (paragraph breaks) — the primary semantic boundary
    2. Merge adjacent paragraphs that are too small to embed meaningfully
    3. Split any paragraph that exceeds SEMANTIC_MAX_CHUNK words
    """
    # Step 1: split on blank lines
    # \n\n+ catches single and multiple blank lines
    raw_paragraphs = re.split(r"\n\n+", text.strip())

    # Strip whitespace and discard empty strings
    paragraphs = [p.strip() for p in raw_paragraphs if p.strip()]

    if not paragraphs:
        return []

    # Step 2: merge small adjacent paragraphs
    # A paragraph under SEMANTIC_MIN_CHUNK words is too small to embed
    # meaningfully on its own — merge it with its neighbour
    merged = _merge_small_paragraphs(paragraphs)

    # Step 3: split any chunk that exceeds the maximum size
    final_chunks = []
    for chunk in merged:
        word_count = len(chunk.split())
        if word_count > SEMANTIC_MAX_CHUNK:
            # Fall back to fixed chunking for this oversized paragraph
            # This handles dense legal paragraphs with no internal breaks
            final_chunks.extend(_fixed_size_chunks(chunk))
        else:
            final_chunks.append(chunk)

    return final_chunks


def _merge_small_paragraphs(paragraphs: List[str]) -> List[str]:
    """
    Merge adjacent paragraphs until each chunk meets the minimum word count.
    Uses a greedy left-to-right pass: accumulate paragraphs until the running
    total exceeds SEMANTIC_MIN_CHUNK words, then emit and start a new chunk.

    Known limitation: this merger is blind to section boundaries. If multiple
    short paragraphs straddle a section heading, they may be merged across
    a topic boundary, degrading embedding quality. 
    
    Fix: detect heading patterns
    (ALL CAPS lines, lines matching "Section \d+", markdown ## headings) and
    treat them as hard split points. Tracked for chunking experiments notebook.
    """
    merged = []
    current_parts = []
    current_word_count = 0

    for paragraph in paragraphs:
        word_count = len(paragraph.split())
        current_parts.append(paragraph)
        current_word_count += word_count

        if current_word_count >= SEMANTIC_MIN_CHUNK:
            merged.append("\n\n".join(current_parts))
            current_parts = []
            current_word_count = 0

    # Don't discard the last group even if it's under the minimum —
    # it's the end of the document, there's nothing left to merge with
    if current_parts:
        merged.append("\n\n".join(current_parts))

    return merged


def _approximate_token_count(text: str) -> int:
    """
    Approximate token count using word count * 1.3.
    OpenAI tokenizers average ~1.3 tokens per word for English text.
    This is a fast approximation — we use tiktoken for exact counts
    when precise batching is needed in the embedder.
    """
    return int(len(text.split()) * 1.3)