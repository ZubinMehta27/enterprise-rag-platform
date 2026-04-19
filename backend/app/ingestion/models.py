from datetime import datetime
from typing import List, Optional
import uuid
from pydantic import BaseModel, Field


class Document(BaseModel):
    """
    Represents a parsed document ready for chunking and embedding.
    This is the uniform output of every loader, regardless of source format.
    """

    # Core content
    text: str

    # Identity
    doc_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    file_name: str
    file_path: str
    file_type: str  # "pdf" | "docx" | "html" | "md"

    # Human-readable metadata (best-effort; None if not extractable)
    title: Optional[str] = None
    author: Optional[str] = None
    created_at: Optional[datetime] = None
    page_count: Optional[int] = None

    # System metadata
    tenant_id: str
    ingested_at: datetime = Field(default_factory=datetime.utcnow)

    class Config:
        # Allows us to store extra fields without Pydantic rejecting them.
        # Useful when a specific parser can extract additional format-specific
        # metadata we haven't anticipated here.
        extra = "allow"

# Note: We don't include chunking metadata here because chunking happens after this step. 
# Document is the raw output of loaders. 
# And chunking is a separate step that transforms Documents into Chunks. 
# This separation of concerns keeps our data model clean and focused on the role of each class.
class Chunk(BaseModel):
    """
    A single chunk of text ready for embedding and storage in Qdrant.
    Each chunk is independently retrievable and carries full source provenance.
    """

    # Identity
    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    doc_id: str          # Parent document — links back to Document.doc_id
    chunk_index: int     # Position in the document (0-based). Used to
                         # reconstruct reading order when adjacent chunks
                         # are both retrieved.

    # Content
    text: str
    token_count: int     # Approximate token count — used for embedding
                         # batch sizing and to flag oversized chunks

    # Source provenance — inherited from parent Document
    # Duplicated here so each Chunk is self-contained at retrieval time.
    # A retrieved chunk must be citable without loading its parent Document.
    file_name: str
    file_type: str
    tenant_id: str
    title: Optional[str] = None
    page_count: Optional[int] = None

    # Chunking metadata
    chunk_strategy: str  # "fixed" | "semantic" — records which strategy
                         # produced this chunk. Essential for eval analysis
                         # and debugging retrieval quality.

class EmbeddedChunk(BaseModel):
    """
    A Chunk paired with its embedding vector, ready for storage in Qdrant.
    This is the final output of the ingestion pipeline before vector storage.
    """
    chunk: Chunk
    embedding: List[float]
    embedding_model: str  # Records which model produced this vector.
                          # Essential if we switch embedding models later —
                          # vectors from different models are not comparable
                          # and must be re-indexed separately.