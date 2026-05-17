import pytest
from unittest.mock import MagicMock, patch, call
from typing import List

from qdrant_client.models import PointStruct

from app.ingestion.models import Chunk, EmbeddedChunk
from app.ingestion.qdrant_writer import (
    write_embedded_chunks,
    ensure_collection_exists,
    collection_name_for_tenant,
    VECTOR_DIMENSIONS,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_embedded_chunk(
    chunk_index: int = 0,
    tenant_id: str = "test-tenant",
    doc_id: str = "test-doc-001",
) -> EmbeddedChunk:
    """Build a minimal EmbeddedChunk for writer tests."""
    chunk = Chunk(
        doc_id=doc_id,
        chunk_index=chunk_index,
        text=f"This is chunk {chunk_index}",
        token_count=10,
        file_name="test.pdf",
        file_type="pdf",
        tenant_id=tenant_id,
        chunk_strategy="fixed",
    )
    return EmbeddedChunk(
        chunk=chunk,
        embedding=[0.1] * VECTOR_DIMENSIONS,
        embedding_model="text-embedding-3-large",
    )


# ── Collection naming tests ───────────────────────────────────────────────────

class TestCollectionNaming:

    def test_collection_name_format(self):
        """Collection name must follow tenant_ prefix convention."""
        result = collection_name_for_tenant("acme-corp")

        assert result == "tenant_acme-corp"

    def test_different_tenants_get_different_collections(self):
        """
        Two different tenant IDs must produce two different collection names.
        If they collide, tenants share a collection — data breach.
        """
        name_a = collection_name_for_tenant("acme-corp")
        name_b = collection_name_for_tenant("globex-inc")

        assert name_a != name_b

    def test_collection_name_contains_tenant_id(self):
        """
        The tenant ID must appear in the collection name so it's
        identifiable in Qdrant's admin UI without a lookup table.
        """
        tenant_id = "my-special-tenant"

        result = collection_name_for_tenant(tenant_id)

        assert tenant_id in result


# ── ensure_collection_exists tests ───────────────────────────────────────────

class TestEnsureCollectionExists:

    def test_calls_get_or_create_with_correct_collection_name(self):
        """
        ensure_collection_exists must call get_or_create_collection
        with the tenant-scoped name, not a generic name.
        """
        mock_client = MagicMock()

        ensure_collection_exists(mock_client, "acme-corp")

        mock_client.get_or_create_collection.assert_called_once()
        call_kwargs = mock_client.get_or_create_collection.call_args
        assert call_kwargs.kwargs["collection_name"] == "tenant_acme-corp"

    def test_vector_dimensions_match_embedding_model(self):
        """
        Collection must be created with VECTOR_DIMENSIONS=3072.
        Wrong dimensions cause Qdrant to reject upserts silently or loudly
        depending on version — both are bad.
        """
        mock_client = MagicMock()

        ensure_collection_exists(mock_client, "acme-corp")

        call_kwargs = mock_client.get_or_create_collection.call_args
        vectors_config = call_kwargs.kwargs["vectors_config"]
        assert vectors_config.size == VECTOR_DIMENSIONS

    def test_uses_cosine_distance(self):
        """
        OpenAI embeddings are optimised for cosine similarity.
        Wrong distance metric degrades retrieval quality silently.
        """
        from qdrant_client.models import Distance

        mock_client = MagicMock()

        ensure_collection_exists(mock_client, "acme-corp")

        call_kwargs = mock_client.get_or_create_collection.call_args
        vectors_config = call_kwargs.kwargs["vectors_config"]
        assert vectors_config.distance == Distance.COSINE


# ── write_embedded_chunks tests ───────────────────────────────────────────────

class TestWriteEmbeddedChunks:

    def test_empty_input_returns_zero(self):
        """
        Empty list writes nothing and returns 0.
        Must not call upsert — an empty upsert is a wasted API call.
        """
        with patch("app.ingestion.qdrant_writer.get_qdrant_client") as mock_get_client:
            result = write_embedded_chunks([], "test-tenant")

        assert result == 0
        mock_get_client.assert_not_called()

    def test_returns_count_of_written_points(self):
        """
        Return value must equal the number of chunks written.
        Callers use this to log and verify ingestion completeness.
        """
        chunks = [make_embedded_chunk(i) for i in range(5)]

        with patch("app.ingestion.qdrant_writer.get_qdrant_client") as mock_get_client:
            mock_client = MagicMock()
            mock_get_client.return_value = mock_client

            result = write_embedded_chunks(chunks, "test-tenant")

        assert result == 5

    def test_upsert_called_with_correct_collection(self):
        """
        upsert must target the tenant-scoped collection, not a default.
        Wrong collection = data written to wrong tenant's index.
        """
        chunks = [make_embedded_chunk(0, tenant_id="acme-corp")]

        with patch("app.ingestion.qdrant_writer.get_qdrant_client") as mock_get_client:
            mock_client = MagicMock()
            mock_get_client.return_value = mock_client

            write_embedded_chunks(chunks, "acme-corp")

        call_kwargs = mock_client.upsert.call_args.kwargs
        assert call_kwargs["collection_name"] == "tenant_acme-corp"

    def test_upsert_called_once_for_all_chunks(self):
        """
        All chunks must be written in a single upsert call, not one per chunk.
        One upsert per chunk would be the naive loop we explicitly avoided.
        """
        chunks = [make_embedded_chunk(i) for i in range(10)]

        with patch("app.ingestion.qdrant_writer.get_qdrant_client") as mock_get_client:
            mock_client = MagicMock()
            mock_get_client.return_value = mock_client

            write_embedded_chunks(chunks, "test-tenant")

        assert mock_client.upsert.call_count == 1

    def test_points_contain_chunk_text_in_payload(self):
        """
        Each point's payload must contain the chunk text.
        Without text in the payload, retrieved points are unrenderable
        — we'd have a vector but nothing to show the user.
        """
        chunk = make_embedded_chunk(0)
        expected_text = chunk.chunk.text

        with patch("app.ingestion.qdrant_writer.get_qdrant_client") as mock_get_client:
            mock_client = MagicMock()
            mock_get_client.return_value = mock_client

            write_embedded_chunks([chunk], "test-tenant")

        points = mock_client.upsert.call_args.kwargs["points"]
        assert len(points) == 1
        assert points[0].payload["text"] == expected_text

    def test_points_contain_tenant_id_in_payload(self):
        """
        tenant_id must appear in every point's payload as defence-in-depth.
        Primary isolation is the collection boundary. Payload is the second lock.
        """
        chunk = make_embedded_chunk(0, tenant_id="acme-corp")

        with patch("app.ingestion.qdrant_writer.get_qdrant_client") as mock_get_client:
            mock_client = MagicMock()
            mock_get_client.return_value = mock_client

            write_embedded_chunks([chunk], "acme-corp")

        points = mock_client.upsert.call_args.kwargs["points"]
        assert points[0].payload["tenant_id"] == "acme-corp"

    def test_different_tenants_write_to_different_collections(self):
        """
        Two write calls for different tenants must target different collections.
        This is the core multi-tenancy correctness test.
        """
        chunk_a = make_embedded_chunk(0, tenant_id="acme-corp")
        chunk_b = make_embedded_chunk(0, tenant_id="globex-inc")

        with patch("app.ingestion.qdrant_writer.get_qdrant_client") as mock_get_client:
            mock_client = MagicMock()
            mock_get_client.return_value = mock_client

            write_embedded_chunks([chunk_a], "acme-corp")
            write_embedded_chunks([chunk_b], "globex-inc")

        assert mock_client.upsert.call_count == 2
        first_call = mock_client.upsert.call_args_list[0].kwargs
        second_call = mock_client.upsert.call_args_list[1].kwargs
        assert first_call["collection_name"] != second_call["collection_name"]
        assert first_call["collection_name"] == "tenant_acme-corp"
        assert second_call["collection_name"] == "tenant_globex-inc"

    def test_point_id_is_derived_from_chunk_id(self):
        """
        Point ID must be the chunk's chunk_id.
        This makes upsert idempotent — re-ingesting the same chunk
        overwrites the existing point rather than creating a duplicate.
        """
        chunk = make_embedded_chunk(0)
        expected_id = str(chunk.chunk.chunk_id)

        with patch("app.ingestion.qdrant_writer.get_qdrant_client") as mock_get_client:
            mock_client = MagicMock()
            mock_get_client.return_value = mock_client

            write_embedded_chunks([chunk], "test-tenant")

        points = mock_client.upsert.call_args.kwargs["points"]
        assert str(points[0].id) == expected_id