from typing import Any, Dict, List
from pydantic import BaseModel, Field, model_validator


class DocumentChunk(BaseModel):
    """Represents a chunk of text extracted from a source document."""

    text: str = Field(..., description="The textual content of the chunk")
    source: str = Field(..., description="Source document identifier or filepath")
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Source metadata (e.g., section headers, line offsets)",
    )

    @model_validator(mode="before")
    @classmethod
    def handle_metadata_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "source_metadata" in data and "metadata" not in data:
                data["metadata"] = data.pop("source_metadata")
        return data

    @property
    def source_metadata(self) -> Dict[str, Any]:
        return self.metadata


class RetrievalResult(BaseModel):
    """Represents a retrieved document chunk with its similarity score and source."""

    chunk: DocumentChunk = Field(..., description="The retrieved document chunk")
    similarity_score: float = Field(..., description="Cosine similarity score")
    source: str = Field(..., description="Source document identifier or filepath")

    @model_validator(mode="before")
    @classmethod
    def populate_source_from_chunk(cls, data: Any) -> Any:
        if isinstance(data, dict) and ("source" not in data or not data["source"]):
            chunk = data.get("chunk")
            if isinstance(chunk, DocumentChunk):
                data["source"] = chunk.source
            elif isinstance(chunk, dict) and "source" in chunk:
                data["source"] = chunk["source"]
        return data


class QueryRequest(BaseModel):
    """Represents an incoming user query request."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The user's natural language query",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of chunks to retrieve",
    )


class GenerationResponse(BaseModel):
    """Represents the generated answer and its supporting source citations."""

    answer: str = Field(..., description="The generated answer or abstention message")
    citations: List[str] = Field(
        default_factory=list,
        description="List of source identifiers cited in the answer",
    )


class IngestRequest(BaseModel):
    """Represents a request to ingest a Markdown document into the live index."""

    content: str = Field(
        ...,
        min_length=1,
        max_length=100_000,
        description="Raw Markdown document content to chunk and index",
    )
    source: str = Field(
        ...,
        min_length=1,
        max_length=256,
        description="Source identifier (e.g., docs/custom.md)",
    )


class IngestResponse(BaseModel):
    """Represents the result of ingesting a document."""

    source: str = Field(..., description="Source identifier of the ingested document")
    chunks_added: int = Field(..., ge=0, description="Number of chunks added")
    total_chunks: int = Field(..., ge=0, description="Total indexed chunks")


class HealthResponse(BaseModel):
    """Represents service health and index readiness."""

    status: str = Field(..., description="Service health status")
    indexed_chunks: int = Field(..., ge=0, description="Number of indexed chunks")
