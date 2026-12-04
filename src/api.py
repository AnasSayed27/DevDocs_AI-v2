import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.security import APIKeyHeader

from src.generator import LLMServiceError, RAGGenerator
from src.retriever import MarkdownChunker, NumpyRetriever, TfidfEmbedder
from src.schemas import (
    DocumentChunk,
    GenerationResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    RetrievalResult,
)
from src.security import verify_api_key

DOCS_DIR = Path("docs")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


class _MockModels:
    def generate_content(self, model: str, contents: str) -> SimpleNamespace:
        return SimpleNamespace(
            text="Grounded response generated in MOCK_LLM=1 offline mode."
        )


class _MockGenAIClient:
    def __init__(self) -> None:
        self.models = _MockModels()


class DocumentIndex:
    """Thread-safe in-memory Markdown chunk + TF-IDF NumpyRetriever index."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._chunker = MarkdownChunker(header_level=2)
        self._chunks: list[DocumentChunk] = []
        self._embedder: TfidfEmbedder | None = None
        self._retriever: NumpyRetriever | None = None

    def _rebuild_unlocked(self) -> None:
        if not self._chunks:
            self._embedder = None
            self._retriever = None
            return
        self._embedder = TfidfEmbedder(self._chunks)
        embeddings = self._embedder.embed_corpus(self._chunks)
        self._retriever = NumpyRetriever(
            chunks=list(self._chunks),
            chunk_embeddings=embeddings,
        )

    def load_directory(self, directory: Path) -> int:
        """Load all *.md files from directory and rebuild the index."""
        loaded_chunks: list[DocumentChunk] = []
        if directory.is_dir():
            for path in sorted(directory.glob("*.md")):
                content = path.read_text(encoding="utf-8")
                source = f"{directory.name}/{path.name}"
                loaded_chunks.extend(self._chunker.chunk(content=content, source=source))

        with self._lock:
            self._chunks = loaded_chunks
            self._rebuild_unlocked()
            return len(self._chunks)

    def ingest(self, content: str, source: str) -> tuple[int, int]:
        """Chunk and append a Markdown document, returning (chunks_added, total_chunks)."""
        new_chunks = self._chunker.chunk(content=content, source=source)
        if not new_chunks:
            return 0, self.chunk_count()
        with self._lock:
            self._chunks.extend(new_chunks)
            self._rebuild_unlocked()
            return len(new_chunks), len(self._chunks)

    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]:
        """Embed query and return top_k ranked RetrievalResults."""
        with self._lock:
            if self._embedder is None or self._retriever is None or not self._chunks:
                return []
            query_vec = self._embedder.embed_text(query)
            return self._retriever.retrieve(query_embedding=query_vec, top_k=top_k)

    def chunk_count(self) -> int:
        with self._lock:
            return len(self._chunks)


def require_api_key(api_key: str | None = Security(api_key_header)) -> None:
    """Fail-closed X-API-Key dependency for protected endpoints."""
    expected_key = os.environ.get("DEV_DOCS_API_KEY") or os.environ.get("API_KEY")
    if not expected_key or not api_key:
        raise HTTPException(status_code=401, detail="Invalid API key")
    verify_api_key(api_key, expected_key)


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
    index = DocumentIndex()
    index.load_directory(DOCS_DIR)
    fastapi_app.state.index = index
    yield


app = FastAPI(title="DevDocs AI v2", version="0.2.0", lifespan=lifespan)


def _get_index() -> DocumentIndex:
    index: DocumentIndex | None = getattr(app.state, "index", None)
    if index is None:
        index = DocumentIndex()
        index.load_directory(DOCS_DIR)
        app.state.index = index
    return index


@app.get("/health", response_model=HealthResponse)
def health_endpoint() -> HealthResponse:
    """Unauthenticated liveness/readiness probe returning indexed chunk count."""
    index = _get_index()
    return HealthResponse(status="ok", indexed_chunks=index.chunk_count())


@app.post(
    "/ingest",
    response_model=IngestResponse,
    dependencies=[Depends(require_api_key)],
)
def ingest_endpoint(request: IngestRequest) -> IngestResponse:
    """Chunk and index a Markdown document dynamically."""
    if not request.content.strip():
        raise HTTPException(
            status_code=422,
            detail="Document content must not be empty.",
        )
    index = _get_index()
    chunks_added, total_chunks = index.ingest(
        content=request.content,
        source=request.source,
    )
    return IngestResponse(
        source=request.source,
        chunks_added=chunks_added,
        total_chunks=total_chunks,
    )


@app.post(
    "/query",
    response_model=GenerationResponse,
    dependencies=[Depends(require_api_key)],
)
def query_endpoint(request: QueryRequest) -> GenerationResponse:
    """Accept a QueryRequest, run retrieval and generation, and return GenerationResponse."""
    index = _get_index()
    retrieval_results = index.retrieve(query=request.query, top_k=request.top_k)

    client = _MockGenAIClient() if os.environ.get("MOCK_LLM") == "1" else None
    generator = RAGGenerator(retrieval_results=retrieval_results, client=client)
    try:
        response = generator.generate(query=request.query)
    except LLMServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return GenerationResponse.model_validate(response.model_dump())
