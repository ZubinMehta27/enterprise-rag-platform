import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from typing import List

from app.ingestion.models import Chunk, EmbeddedChunk
from app.ingestion.embedder import (
    embed_chunks,
    _make_batches,
    BATCH_SIZE,
    EMBEDDING_MODEL,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_chunk(text: str, index: int = 0) -> Chunk:
    """Build a minimal Chunk for embedder tests."""
    return Chunk(
        doc_id="test-doc-001",
        chunk_index=index,
        text=text,
        token_count=len(text.split()),
        file_name="test.pdf",
        file_type="pdf",
        tenant_id="test-tenant",
        chunk_strategy="fixed",
    )


def make_fake_embedding(index: int, dims: int = 10) -> List[float]:
    """
    Deterministic fake embedding — unique per index.
    chunk 0 → [0.0, 0.0, ...], chunk 1 → [1.0, 1.0, ...]
    Uniqueness is what makes order-preservation bugs detectable.
    """
    return [float(index)] * dims


def make_mock_response(texts: List[str], start_index: int = 0):
    """
    Mock OpenAI embeddings response mirroring real API structure.
    response.data is a list of objects with .index and .embedding attributes.
    """
    mock_response = MagicMock()
    mock_response.data = [
        MagicMock(
            index=i,
            embedding=make_fake_embedding(start_index + i)
        )
        for i in range(len(texts))
    ]
    return mock_response


def make_mock_client(chunks: List[Chunk], start_index: int = 0) -> MagicMock:
    """
    Build a fully configured mock OpenAI client returning predictable vectors.
    Extracted as a helper because every EmbedChunks test needs the same setup.
    """
    mock_client = MagicMock()
    mock_client.embeddings.create = AsyncMock(
        return_value=make_mock_response(
            [c.text for c in chunks],
            start_index=start_index,
        )
    )
    return mock_client


# ── Batching tests ────────────────────────────────────────────────────────────

class TestMakeBatches:

    def test_single_batch_when_chunks_under_limit(self):
        """Fewer chunks than BATCH_SIZE produces exactly one batch."""
        chunks = [make_chunk(f"text {i}", i) for i in range(10)]

        batches = _make_batches(chunks, BATCH_SIZE)

        assert len(batches) == 1
        assert len(batches[0]) == 10

    def test_multiple_batches_when_chunks_exceed_limit(self):
        """250 chunks with batch_size=100 produces 3 batches."""
        chunks = [make_chunk(f"text {i}", i) for i in range(250)]

        batches = _make_batches(chunks, 100)

        assert len(batches) == 3
        assert len(batches[0]) == 100
        assert len(batches[1]) == 100
        assert len(batches[2]) == 50

    def test_last_batch_can_be_smaller(self):
        """Last batch contains the remainder — never padded."""
        chunks = [make_chunk(f"text {i}", i) for i in range(105)]

        batches = _make_batches(chunks, 100)

        assert len(batches[1]) == 5

    def test_empty_input_produces_no_batches(self):
        """Empty input produces empty batch list — no API calls made."""
        batches = _make_batches([], BATCH_SIZE)

        assert batches == []

    def test_no_chunks_are_lost_in_batching(self):
        """Total chunks across all batches must equal input count."""
        chunks = [make_chunk(f"text {i}", i) for i in range(250)]

        batches = _make_batches(chunks, 100)

        assert sum(len(b) for b in batches) == 250


# ── embed_chunks tests ────────────────────────────────────────────────────────

class TestEmbedChunks:

    async def test_empty_input_returns_empty_list(self):
        """Empty chunk list returns [] without making any API calls."""
        result = await embed_chunks([])

        assert result == []

    async def test_returns_one_embedded_chunk_per_input_chunk(self):
        """
        Output length must exactly match input length.
        Any mismatch means chunks were silently dropped.
        """
        chunks = [make_chunk(f"text {i}", i) for i in range(3)]

        with patch("app.ingestion.embedder.AsyncOpenAI") as mock_class:
            mock_class.return_value = make_mock_client(chunks)
            result = await embed_chunks(chunks)

        assert len(result) == 3

    async def test_order_is_preserved(self):
        """
        Chunk 0 must get vector 0, chunk 1 must get vector 1.
        Order preservation is the core correctness guarantee of the embedder.
        """
        chunks = [make_chunk(f"text {i}", i) for i in range(3)]

        with patch("app.ingestion.embedder.AsyncOpenAI") as mock_class:
            mock_class.return_value = make_mock_client(chunks)
            result = await embed_chunks(chunks)

        assert result[0].chunk.chunk_index == 0
        assert result[0].embedding == [0.0] * 10

        assert result[1].chunk.chunk_index == 1
        assert result[1].embedding == [1.0] * 10

        assert result[2].chunk.chunk_index == 2
        assert result[2].embedding == [2.0] * 10

    async def test_embedding_model_recorded_on_every_result(self):
        """
        embedding_model must be set on every EmbeddedChunk.
        Unlabelled vectors cannot be safely re-indexed if we switch models.
        """
        chunks = [make_chunk("some text", 0)]

        with patch("app.ingestion.embedder.AsyncOpenAI") as mock_class:
            mock_class.return_value = make_mock_client(chunks)
            result = await embed_chunks(chunks)

        assert result[0].embedding_model == EMBEDDING_MODEL

    async def test_all_results_are_embedded_chunk_instances(self):
        """embed_chunks must return List[EmbeddedChunk], not List[dict]."""
        chunks = [make_chunk(f"text {i}", i) for i in range(3)]

        with patch("app.ingestion.embedder.AsyncOpenAI") as mock_class:
            mock_class.return_value = make_mock_client(chunks)
            result = await embed_chunks(chunks)

        assert all(isinstance(r, EmbeddedChunk) for r in result)


# ── Retry logic tests ─────────────────────────────────────────────────────────

class TestRetryLogic:

    async def test_retries_on_rate_limit_then_succeeds(self):
        """
        Rate limit on first attempt triggers retry.
        Second attempt succeeds — embed_chunks returns normally.
        """
        chunks = [make_chunk("text", 0)]
        success_response = make_mock_response([chunks[0].text])

        with patch("app.ingestion.embedder.AsyncOpenAI") as mock_class:
            mock_client = MagicMock()
            mock_class.return_value = mock_client
            mock_client.embeddings.create = AsyncMock(
                side_effect=[
                    Exception("429 rate limit exceeded"),
                    success_response,
                ]
            )
            with patch("app.ingestion.embedder.asyncio.sleep", new_callable=AsyncMock):
                result = await embed_chunks(chunks)

        assert len(result) == 1

    async def test_raises_after_max_retries_exhausted(self):
        """
        All retries failing must raise — never return partial results.
        Partial indexing is worse than no indexing.
        """
        chunks = [make_chunk("text", 0)]

        with patch("app.ingestion.embedder.AsyncOpenAI") as mock_class:
            mock_client = MagicMock()
            mock_class.return_value = mock_client
            mock_client.embeddings.create = AsyncMock(
                side_effect=Exception("429 rate limit exceeded")
            )
            with patch("app.ingestion.embedder.asyncio.sleep", new_callable=AsyncMock):
                with pytest.raises(Exception):
                    await embed_chunks(chunks)

    async def test_non_retryable_error_raises_immediately(self):
        """
        Auth error must raise immediately — retrying a 401 never helps.
        call_count == 1 verifies no retries were attempted.
        """
        chunks = [make_chunk("text", 0)]

        with patch("app.ingestion.embedder.AsyncOpenAI") as mock_class:
            mock_client = MagicMock()
            mock_class.return_value = mock_client
            mock_client.embeddings.create = AsyncMock(
                side_effect=Exception("401 unauthorized invalid api key")
            )
            with patch("app.ingestion.embedder.asyncio.sleep", new_callable=AsyncMock):
                with pytest.raises(Exception):
                    await embed_chunks(chunks)

            assert mock_client.embeddings.create.call_count == 1