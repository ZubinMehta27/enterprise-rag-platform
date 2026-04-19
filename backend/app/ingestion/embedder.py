import asyncio
import logging
from typing import List, Any
import importlib


from openai import AsyncOpenAI

from app.ingestion.models import Chunk, EmbeddedChunk
from app.core.config import get_settings

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "text-embedding-3-large"
BATCH_SIZE = 100
MAX_RETRIES = 3
RETRY_BASE_DELAY = 1.0


async def embed_chunks(chunks: List[Chunk]) -> List[EmbeddedChunk]:
    """
    Embed a list of Chunks using OpenAI text-embedding-3-large.
    Batches requests to reduce API calls and implements exponential backoff
    on rate limit errors. Returns EmbeddedChunks in the same order as input.
    """
    if not chunks:
        return []

    settings = get_settings()
    global AsyncOpenAI
    if AsyncOpenAI is None:
        openai = importlib.import_module("openai")
        AsyncOpenAI = openai.AsyncOpenAI

    client = AsyncOpenAI(api_key=settings.openai_api_key)

    # Split chunks into batches
    batches = _make_batches(chunks, BATCH_SIZE)

    logger.info(
        f"Embedding {len(chunks)} chunks in {len(batches)} batches "
        f"(batch_size={BATCH_SIZE})"
    )

    # Embed each batch, collecting all vectors in order
    all_vectors: List[List[float]] = []

    for batch_index, batch in enumerate(batches):
        vectors = await _embed_batch_with_retry(
            client=client,
            texts=[chunk.text for chunk in batch],
            batch_index=batch_index,
        )
        all_vectors.extend(vectors)

    # Zip chunks with their vectors — order is guaranteed by sequential batching
    # zip() stops at the shorter iterable — assert equal length first to catch
    # any silent mismatch between chunks sent and vectors received
    if len(all_vectors) != len(chunks):
        logger.error(
            f"Vector count mismatch: sent {len(chunks)} chunks, "
            f"received {len(all_vectors)} vectors. "
            f"This indicates a silent batch failure."
        )
        raise RuntimeError(
            f"Embedding produced {len(all_vectors)} vectors for {len(chunks)} chunks. "
            f"Ingestion aborted to prevent partial indexing."
        )

    return [
        EmbeddedChunk(
            chunk=chunk,
            embedding=vector,
            embedding_model=EMBEDDING_MODEL,
        )
        for chunk, vector in zip(chunks, all_vectors)
    ]


# ── Private helpers ───────────────────────────────────────────────────────────

def _make_batches(chunks: List[Chunk], batch_size: int) -> List[List[Chunk]]:
    """
    Split a flat list of chunks into sequential batches of at most batch_size.
    The last batch may be smaller than batch_size.

    Example: 250 chunks, batch_size=100 → [[0..99], [100..199], [200..249]]
    """
    return [
        chunks[i : i + batch_size]
        for i in range(0, len(chunks), batch_size)
    ]


async def _embed_batch_with_retry(
    client: Any,
    texts: List[str],
    batch_index: int,
) -> List[List[float]]:
    """
    Embed a single batch of texts with exponential backoff retry.
    Retries on rate limit (429) and transient server errors (5xx).
    Raises after MAX_RETRIES exhausted.
    """
    last_exception = None

    for attempt in range(MAX_RETRIES):
        try:
            response = await client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=texts,
            )

            # OpenAI returns embeddings in the same order as the input texts.
            # We sort by index defensively — the API contract guarantees order
            # but an explicit sort costs nothing and prevents subtle bugs if
            # the contract is ever violated.
            sorted_data = sorted(response.data, key=lambda x: x.index)
            return [item.embedding for item in sorted_data]

        except Exception as e:
            last_exception = e
            error_str = str(e).lower()

            # Determine if this error is retryable
            is_rate_limit = "429" in error_str or "rate limit" in error_str
            is_server_error = "5" in error_str and "server" in error_str

            if not (is_rate_limit or is_server_error):
                # Non-retryable error (bad request, auth failure, etc.)
                # Fail immediately — retrying won't help
                logger.error(
                    f"Non-retryable error on batch {batch_index}: {e}"
                )
                raise

            # Exponential backoff: 1s, 2s, 4s
            delay = RETRY_BASE_DELAY * (2 ** attempt)
            logger.warning(
                f"Batch {batch_index} attempt {attempt + 1}/{MAX_RETRIES} "
                f"failed ({type(e).__name__}). "
                f"Retrying in {delay}s..."
            )
            await asyncio.sleep(delay)

    # All retries exhausted
    logger.error(
        f"Batch {batch_index} failed after {MAX_RETRIES} attempts. "
        f"Last error: {last_exception}"
    )
    raise last_exception