from contextlib import asynccontextmanager
import json
from pathlib import Path
import sys
import time
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI  # noqa: E402
from fastapi.responses import StreamingResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src.common.config import (  # noqa: E402
    COLLECTION,
    EMBED_MODEL,
    HYBRID_COLLECTION,
    HYBRID_PREFETCH_LIMIT,
    LLM_MODEL,
    MANIFEST,
    RERANK_CANDIDATES,
    RERANK_MODEL,
    RERANK_TOP_N,
    SPARSE_MODEL,
)
from src.generate.generator import answer_question, stream_answer  # noqa: E402
from src.generate.schemas import RAGResponse  # noqa: E402
from src.index.embedder import get_embedder, get_sparse_embedder  # noqa: E402
from src.retrieve.reranker import get_reranker  # noqa: E402
from src.retrieve.retriever import retrieve, retrieve_and_rerank, retrieve_hybrid  # noqa: E402

FUNDS = sorted({meta["fund"] for meta in MANIFEST.values()})


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_embedder()
    get_sparse_embedder()
    get_reranker()
    yield


app = FastAPI(
    title="InvestIQ API",
    description="Mutual Fund RAG backend over Qdrant (Hybrid RRF + Cross-Encoder Reranker) + Ollama",
    version="0.3.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    mode: Literal["dense", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    top_k: int = Field(default=RERANK_TOP_N, ge=1, le=20)
    candidate_k: int = Field(default=RERANK_CANDIDATES, ge=1, le=100)
    prefetch_limit: int = Field(default=HYBRID_PREFETCH_LIMIT, ge=1, le=100)
    rerank_model: str = RERANK_MODEL
    fund: str | None = None
    doc_type: str | None = None
    model: str = LLM_MODEL


def _run_retrieve(req: QueryRequest) -> list[dict]:
    if req.mode == "hybrid_rerank":
        return retrieve_and_rerank(
            query=req.question,
            top_k=req.top_k,
            candidate_k=req.candidate_k,
            prefetch_limit=req.prefetch_limit,
            collection_name=HYBRID_COLLECTION,
            rerank_model=req.rerank_model,
            fund=req.fund,
            doc_type=req.doc_type,
        )
    if req.mode == "hybrid":
        return retrieve_hybrid(
            query=req.question,
            top_k=req.top_k,
            prefetch_limit=req.prefetch_limit,
            collection_name=HYBRID_COLLECTION,
            fund=req.fund,
            doc_type=req.doc_type,
        )
    return retrieve(
        query=req.question,
        top_k=req.top_k,
        collection_name=COLLECTION,
        fund=req.fund,
        doc_type=req.doc_type,
    )


@app.get("/")
def root() -> dict:
    return {
        "service": "InvestIQ API",
        "status": "ok",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "collections": {"dense": COLLECTION, "hybrid": HYBRID_COLLECTION},
        "embed_model": EMBED_MODEL,
        "sparse_model": SPARSE_MODEL,
        "rerank_model": RERANK_MODEL,
        "llm_model": LLM_MODEL,
        "funds": FUNDS,
    }


@app.post("/api/retrieve")
def retrieve_endpoint(req: QueryRequest) -> dict:
    t0 = time.perf_counter()
    chunks = _run_retrieve(req)
    return {
        "chunks": chunks,
        "retrieval_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


@app.post("/api/chat", response_model=RAGResponse)
def chat_endpoint(req: QueryRequest) -> RAGResponse:
    return answer_question(
        question=req.question,
        top_k=req.top_k,
        mode=req.mode,
        prefetch_limit=req.prefetch_limit,
        candidate_k=req.candidate_k,
        rerank_model=req.rerank_model,
        fund=req.fund,
        doc_type=req.doc_type,
        model=req.model,
    )


@app.post("/api/chat/stream")
def chat_stream_endpoint(req: QueryRequest) -> StreamingResponse:
    def event_stream():
        t0 = time.perf_counter()
        chunks = _run_retrieve(req)
        retrieval_ms = round((time.perf_counter() - t0) * 1000, 1)
        yield json.dumps({"type": "sources", "chunks": chunks, "retrieval_ms": retrieval_ms}) + "\n"
        for event in stream_answer(req.question, chunks, model=req.model):
            yield json.dumps(event) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")
