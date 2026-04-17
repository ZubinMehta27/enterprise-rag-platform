import pytest
from app.ingestion.models import Document, Chunk
from app.ingestion.chunker import (
    chunk_document,
    _fixed_size_chunks,
    _semantic_chunks,
    FIXED_CHUNK_SIZE,
    FIXED_CHUNK_OVERLAP,
    SEMANTIC_MIN_CHUNK,
)


def make_document(
    text: str,
    file_type: str = "docx",
    tenant_id: str = "test-tenant",
) -> Document:
    """
    Build a minimal Document for chunker tests.
    Bypasses the loader entirely — we're testing chunker logic in isolation.
    """
    return Document(
        text=text,
        file_name=f"test.{file_type}",
        file_path=f"/tmp/test.{file_type}",
        file_type=file_type,
        tenant_id=tenant_id,
    )


def make_long_text(word: str, count: int) -> str:
    """
    Generate a text string with exactly `count` repetitions of `word`.
    Useful for testing chunk size boundaries precisely.
    """
    return " ".join([word] * count)


# ── Test classes ──────────────────────────────────────────────────────────────

class TestEmptyDocument:

    def test_empty_text_returns_empty_list(self):
        """Empty text must return [] not raise, not return a Chunk with empty text."""
        doc = make_document(text="   ", file_type="docx")

        result = chunk_document(doc)

        assert result == []

    def test_whitespace_only_returns_empty_list(self):
        """Whitespace-only text is treated the same as empty — no chunks produced."""
        doc = make_document(text="\n\n\n\t   \n", file_type="docx")

        result = chunk_document(doc)

        assert result == []


class TestStrategySelection:

    def test_pdf_uses_fixed_chunking(self):
        """PDF documents must always use fixed chunking strategy."""
        # Need enough text to produce at least one chunk
        doc = make_document(
            text=make_long_text("revenue", 600),
            file_type="pdf"
        )

        chunks = chunk_document(doc)

        assert len(chunks) > 0
        # Every chunk must record the strategy that produced it
        assert all(c.chunk_strategy == "fixed" for c in chunks)

    def test_docx_uses_semantic_chunking(self):
        """DOCX documents must always use semantic chunking strategy."""
        text = "\n\n".join([
            make_long_text("policy", 50),
            make_long_text("employee", 50),
            make_long_text("leave", 50),
        ])
        doc = make_document(text=text, file_type="docx")

        chunks = chunk_document(doc)

        assert len(chunks) > 0
        assert all(c.chunk_strategy == "semantic" for c in chunks)

    def test_md_uses_semantic_chunking(self):
        """Markdown documents use semantic chunking — same as prose."""
        text = "\n\n".join([
            make_long_text("policy", 50),
            make_long_text("employee", 50),
        ])
        doc = make_document(text=text, file_type="md")

        chunks = chunk_document(doc)

        assert all(c.chunk_strategy == "semantic" for c in chunks)

    def test_html_uses_semantic_chunking(self):
        """HTML documents use semantic chunking."""
        text = "\n\n".join([
            make_long_text("policy", 50),
            make_long_text("employee", 50),
        ])
        doc = make_document(text=text, file_type="html")

        chunks = chunk_document(doc)

        assert all(c.chunk_strategy == "semantic" for c in chunks)


class TestChunkProvenance:
    """
    Every chunk must correctly inherit identity fields from its parent Document.
    A dropped tenant_id is a multi-tenancy violation.
    A wrong chunk_index breaks reading order reconstruction.
    """

    def test_doc_id_inherited_on_all_chunks(self):
        """Every chunk carries the parent document's doc_id."""
        doc = make_document(text=make_long_text("word", 300), file_type="docx")

        chunks = chunk_document(doc)

        assert all(c.doc_id == doc.doc_id for c in chunks)

    def test_tenant_id_inherited_on_all_chunks(self):
        """
        tenant_id must appear on every chunk — this is the field that
        enforces multi-tenant isolation at the vector store level.
        A single chunk with the wrong tenant_id is a data leak.
        """
        doc = make_document(
            text=make_long_text("word", 300),
            file_type="docx",
            tenant_id="acme-corp"
        )

        chunks = chunk_document(doc)

        assert all(c.tenant_id == "acme-corp" for c in chunks)

    def test_chunk_index_is_sequential_from_zero(self):
        """
        chunk_index must be 0, 1, 2, ... in order.
        Used to reconstruct reading order when adjacent chunks are retrieved.
        """
        doc = make_document(text=make_long_text("word", 600), file_type="pdf")

        chunks = chunk_document(doc)

        expected_indices = list(range(len(chunks)))
        actual_indices = [c.chunk_index for c in chunks]
        assert actual_indices == expected_indices

    def test_all_chunks_are_chunk_instances(self):
        """chunk_document must return List[Chunk], not List[str] or mixed types."""
        doc = make_document(text=make_long_text("word", 300), file_type="docx")

        chunks = chunk_document(doc)

        assert all(isinstance(c, Chunk) for c in chunks)


class TestFixedChunking:

    def test_produces_multiple_chunks_for_long_text(self):
        """Text longer than FIXED_CHUNK_SIZE words must produce more than one chunk."""
        # 600 words > FIXED_CHUNK_SIZE (512) so must produce at least 2 chunks
        doc = make_document(
            text=make_long_text("revenue", 600),
            file_type="pdf"
        )

        chunks = chunk_document(doc)

        assert len(chunks) > 1

    def test_overlap_means_adjacent_chunks_share_words(self):
        """
        Adjacent chunks must share FIXED_CHUNK_OVERLAP words at their boundary.
        This is the core overlap guarantee — if it breaks, boundary sentences
        become half-retrievable.

        We test the private function directly here because we need precise
        control over word count to verify overlap exactly.
        """
        # 600 words will produce exactly 2 chunks with our settings:
        # chunk 0: words 0-511
        # chunk 1: words 461-600  (starts OVERLAP words before chunk 0 ended)
        text = make_long_text("word", 600)
        chunks = _fixed_size_chunks(text)

        assert len(chunks) >= 2

        # Get the last FIXED_CHUNK_OVERLAP words of chunk 0
        chunk0_words = chunks[0].split()
        chunk1_words = chunks[1].split()

        tail_of_chunk0 = chunk0_words[-FIXED_CHUNK_OVERLAP:]
        head_of_chunk1 = chunk1_words[:FIXED_CHUNK_OVERLAP]

        assert tail_of_chunk0 == head_of_chunk1, (
            f"Expected {FIXED_CHUNK_OVERLAP} overlapping words between "
            f"chunk 0 and chunk 1. "
            f"Tail of chunk 0: {tail_of_chunk0[:5]}... "
            f"Head of chunk 1: {head_of_chunk1[:5]}..."
        )

    def test_no_text_is_lost(self):
        """
        All words in the original document must appear in at least one chunk.
        Overlap means words appear in multiple chunks — that's correct.
        But no word must be dropped entirely.
        """
        original_words = set(make_long_text("revenue", 200).split())
        doc = make_document(
            text=" ".join(original_words),
            file_type="pdf"
        )

        chunks = chunk_document(doc)
        all_chunk_words = set(
            word
            for chunk in chunks
            for word in chunk.text.split()
        )

        assert original_words.issubset(all_chunk_words)


class TestSemanticChunking:

    def test_respects_paragraph_boundaries(self):
        """
        Semantic chunking must not merge paragraphs that together exceed
        SEMANTIC_MIN_CHUNK words. Each emitted chunk must meet the minimum.
        """
        # Two paragraphs each well over the minimum — should stay separate
        para1 = make_long_text("policy", 150)
        para2 = make_long_text("expense", 150)
        text = f"{para1}\n\n{para2}"

        chunks = _semantic_chunks(text)

        assert len(chunks) == 2
        # Each chunk contains only its own paragraph's word
        assert "policy" in chunks[0]
        assert "expense" in chunks[1]
        # The expense paragraph must not bleed into the policy chunk
        assert "expense" not in chunks[0]

    def test_small_paragraphs_are_merged(self):
        """
        Paragraphs under SEMANTIC_MIN_CHUNK words must be merged with
        neighbours. A 10-word paragraph must not become a standalone chunk.
        """
        # Three tiny paragraphs — each well under the 100-word minimum
        tiny_paras = "\n\n".join([
            "This is a short paragraph.",
            "This is another short paragraph.",
            "And a third short paragraph.",
        ])

        chunks = _semantic_chunks(tiny_paras)

        # All three must be merged into one chunk, not three separate chunks
        assert len(chunks) == 1

    def test_oversized_paragraph_falls_back_to_fixed(self):
        """
        A single paragraph exceeding SEMANTIC_MAX_CHUNK words must be split
        using fixed chunking. The semantic chunker must never emit a chunk
        larger than SEMANTIC_MAX_CHUNK words.
        """
        # One massive paragraph with no internal breaks — 800 words
        giant_paragraph = make_long_text("legal", 800)

        chunks = _semantic_chunks(giant_paragraph)

        # Must produce multiple chunks
        assert len(chunks) > 1
        # No individual chunk must exceed the maximum
        for chunk in chunks:
            word_count = len(chunk.split())
            assert word_count <= FIXED_CHUNK_SIZE, (
                f"Chunk exceeds maximum size: {word_count} words. "
                f"Fallback to fixed chunking should have prevented this."
            )