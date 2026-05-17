import logging
import uuid
from typing import List

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
)

from app.ingestion.models import EmbeddedChunk
from app.core.config import get_settings

logger = logging.getLogger(__name__)

# Dimensionality of text-embedding-3-large vectors.
# Must match the model — if we switch models, this must change too.
# Mismatched dimensions cause Qdrant to reject the entire upsert silently
# in some versions, or raise a hard error in others. Either way, wrong.
VECTOR_DIMENSIONS = 3072


def get_qdrant_client() -> QdrantClient:
    """
    Create and return a Qdrant client configured from settings.
    Called once per ingestion job — not a singleton, because connection
    state should not persist across requests in an async context.
    """
    settings = get_settings()
    return QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
    )


def collection_name_for_tenant(tenant_id: str) -> str:
    """
    Derive the Qdrant collection name from a tenant ID.
    Centralised here so the naming convention is enforced in one place.
    If this function changes, all collection references change with it.

    Example: "acme-corp" → "tenant_acme-corp"
    The prefix distinguishes tenant collections from any system collections.
    """
    return f"tenant_{tenant_id}"


def ensure_collection_exists(client: QdrantClient, tenant_id: str) -> None:
    """
    Create the tenant's Qdrant collection if it doesn't already exist.
    Uses get_or_create_collection for atomic creation — safe under concurrent
    ingestion jobs for the same tenant.
    """
    collection = collection_name_for_tenant(tenant_id)

    client.get_or_create_collection(
        collection_name=collection,
        vectors_config=VectorParams(
            size=VECTOR_DIMENSIONS,
            distance=Distance.COSINE,
        ),
    )
    logger.info(f"Ensured collection '{collection}' exists for tenant '{tenant_id}'")


def write_embedded_chunks(
    embedded_chunks: List[EmbeddedChunk],
    tenant_id: str,
) -> int:
    """
    Write a list of EmbeddedChunks to the tenant's Qdrant collection.
    Returns the number of points successfully written.

    Uses upsert semantics — re-ingesting the same chunk_id overwrites
    the existing point rather than creating a duplicate.
    """
    if not embedded_chunks:
        logger.warning("write_embedded_chunks called with empty list — nothing to write")
        return 0

    client = get_qdrant_client()
    ensure_collection_exists(client, tenant_id)
    collection = collection_name_for_tenant(tenant_id)

    points = [
        _build_point(embedded_chunk)
        for embedded_chunk in embedded_chunks
    ]

    client.upsert(
        collection_name=collection,
        points=points,
    )

    logger.info(
        f"Wrote {len(points)} points to collection '{collection}'"
    )
    return len(points)


def _build_point(embedded_chunk: EmbeddedChunk) -> PointStruct:
    """
    Convert an EmbeddedChunk into a Qdrant PointStruct.

    The point ID is the chunk_id — this is what makes upsert idempotent.
    The payload stores everything needed to reconstruct the chunk at
    retrieval time without loading the original document.
    """
    chunk = embedded_chunk.chunk

    return PointStruct(
        # Qdrant point IDs must be UUIDs or unsigned integers.
        # chunk_id is already a UUID string — we convert to UUID object.
        id=str(uuid.UUID(chunk.chunk_id)),
        vector=embedded_chunk.embedding,
        payload={
            # Content — returned at retrieval time for citation display
            "text": chunk.text,
            "chunk_index": chunk.chunk_index,

            # Source provenance — needed for citations
            "doc_id": chunk.doc_id,
            "file_name": chunk.file_name,
            "file_type": chunk.file_type,
            "title": chunk.title,
            "page_count": chunk.page_count,

            # Tenant isolation — stored in payload for filtering
            # Note: primary isolation is at the collection level.
            # Storing tenant_id in payload provides a second layer —
            # application-level filtering as a defence-in-depth measure.
            "tenant_id": chunk.tenant_id,

            # Retrieval quality metadata
            "chunk_strategy": chunk.chunk_strategy,
            "token_count": chunk.token_count,

            # Embedding metadata
            "embedding_model": embedded_chunk.embedding_model,
        }
    )