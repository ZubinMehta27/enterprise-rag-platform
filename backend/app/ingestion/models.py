from datetime import datetime
from typing import Optional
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