# Architecture Overview

## System Components
DevDocs AI v2 is a zero-vector-DB Retrieval-Augmented Generation (RAG) microservice built with FastAPI, Pydantic v2, and pure NumPy.
At startup, the FastAPI lifespan hook loads Markdown documentation from the `docs/` directory, chunks sections with `MarkdownChunker`, and indexes them in `NumpyRetriever`.

## Request Flow
Client requests to `POST /query` are authenticated via `X-API-Key`, validated by `QueryRequest`, embedded with `TfidfEmbedder`, and ranked by cosine similarity.
If the highest similarity score meets `SIMILARITY_THRESHOLD` (`0.3`), `RAGGenerator` wraps the user query in `<user_input>` delimiters and calls Gemini (`gemini-3.5-flash-lite`) to produce a grounded answer with `source#header` citations.

## Dynamic Ingestion
Operators and developers can add new Markdown documentation at runtime using `POST /ingest`.
Ingested chunks are appended to the in-memory corpus and the TF-IDF vocabulary and embeddings matrix are rebuilt atomically so subsequent `POST /query` calls can retrieve them immediately.
