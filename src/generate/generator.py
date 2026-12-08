from collections.abc import Iterator
import json
import time

import httpx

from src.common.config import (
    COLLECTION,
    HYBRID_COLLECTION,
    HYBRID_PREFETCH_LIMIT,
    LLM_MODEL,
    RERANK_CANDIDATES,
    RERANK_MODEL,
    get_ollama_url,
)
from src.generate.schemas import GeneratedAnswer, RAGResponse
from src.retrieve.retriever import retrieve, retrieve_and_rerank, retrieve_hybrid

SYSTEM_PROMPT = """You are InvestIQ, a factual Mutual Fund Q&A assistant.
Answer the user's question ONLY using the numbered context chunks provided below.

Rules:
1. Do not use outside knowledge, guess, or extrapolate missing numbers, dates, or rules.
2. Pay careful attention to which mutual fund and as-on date each chunk belongs to. Do not mix figures from different funds.
3. If the provided context does not contain enough information to answer the question, set `answerable` to false, `citations` to [], and `answer` to "Not found in the provided documents.".
4. When answering, copy exact `fund`, `source_file`, `doc_type`, `as_on_date`, and `location` values into `citations` for every chunk you relied on.
5. Return valid JSON matching the requested schema."""

STREAM_SYSTEM_PROMPT = """You are InvestIQ, a factual Mutual Fund Q&A assistant.
Answer the user's question ONLY using the numbered context chunks provided below.

Rules:
1. Do not use outside knowledge, guess, or extrapolate missing numbers, dates, or rules.
2. Pay careful attention to which mutual fund and as-on date each chunk belongs to. Do not mix figures from different funds.
3. Cite supporting chunks inline using their bracketed number, e.g. [1] or [2].
4. If the provided context does not contain enough information to answer the question, reply with exactly:
Not found in the provided documents."""


def format_context(chunks: list[dict]) -> str:
    """Format retrieved Qdrant payloads as numbered context blocks."""
    blocks = []
    for i, ch in enumerate(chunks, start=1):
        header = (
            f"[{i}] fund={ch.get('fund', '')} | source_file={ch.get('source_file', '')} | "
            f"doc_type={ch.get('doc_type', '')} | as_on_date={ch.get('as_on_date', '')} | "
            f"location={ch.get('location', '')} | score={ch.get('score', '')}"
        )
        blocks.append(f"{header}\n{ch.get('text', '')}")
    return "\n\n".join(blocks)


def _build_messages(question: str, chunks: list[dict], system_prompt: str) -> list[dict]:
    user_prompt = f"Context:\n{format_context(chunks)}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def generate_answer(
    question: str,
    chunks: list[dict],
    model: str = LLM_MODEL,
    timeout: float = 200.0,
) -> tuple[GeneratedAnswer, dict]:
    """Call Ollama /api/chat with JSON schema structured output."""
    if not chunks:
        return (
            GeneratedAnswer(
                answer="Not found in the provided documents.",
                answerable=False,
                citations=[],
            ),
            {"prompt_tokens": 0, "completion_tokens": 0},
        )

    payload = {
        "model": model,
        "stream": False,
        "format": GeneratedAnswer.model_json_schema(),
        "options": {"temperature": 0.0},
        "messages": _build_messages(question, chunks, SYSTEM_PROMPT),
    }

    url = f"{get_ollama_url()}/api/chat"
    resp = httpx.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()

    raw_content = data["message"]["content"]
    parsed = GeneratedAnswer.model_validate_json(raw_content)
    if not parsed.answerable:
        parsed.citations = []

    usage = {
        "prompt_tokens": int(data.get("prompt_eval_count", 0) or 0),
        "completion_tokens": int(data.get("eval_count", 0) or 0),
    }
    return parsed, usage


def stream_answer(
    question: str,
    chunks: list[dict],
    model: str = LLM_MODEL,
    timeout: float = 200.0,
) -> Iterator[dict]:
    """Stream response tokens from Ollama /api/chat, yielding token and done events."""
    if not chunks:
        yield {"type": "token", "text": "Not found in the provided documents."}
        yield {
            "type": "done",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "ttft_ms": 0.0,
            "latency_ms": 0.0,
        }
        return

    payload = {
        "model": model,
        "stream": True,
        "options": {"temperature": 0.0},
        "messages": _build_messages(question, chunks, STREAM_SYSTEM_PROMPT),
    }

    url = f"{get_ollama_url()}/api/chat"
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    prompt_tokens = 0
    completion_tokens = 0

    with httpx.stream("POST", url, json=payload, timeout=timeout) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            event = json.loads(line)
            delta = event.get("message", {}).get("content", "")
            if delta:
                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - t0) * 1000, 1)
                yield {"type": "token", "text": delta}
            if event.get("done"):
                prompt_tokens = int(event.get("prompt_eval_count", 0) or 0)
                completion_tokens = int(event.get("eval_count", 0) or 0)
                break

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    yield {
        "type": "done",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": ttft_ms if ttft_ms is not None else latency_ms,
        "latency_ms": latency_ms,
    }


def _fetch_chunks(
    question: str,
    top_k: int,
    collection_name: str | None,
    mode: str,
    prefetch_limit: int,
    candidate_k: int,
    rerank_model: str,
    fund: str | None,
    doc_type: str | None,
    source_file: str | None,
) -> list[dict]:
    if mode == "hybrid_rerank":
        return retrieve_and_rerank(
            query=question,
            top_k=top_k,
            candidate_k=candidate_k,
            prefetch_limit=prefetch_limit,
            collection_name=collection_name or HYBRID_COLLECTION,
            rerank_model=rerank_model,
            fund=fund,
            doc_type=doc_type,
            source_file=source_file,
        )
    if mode == "hybrid":
        return retrieve_hybrid(
            query=question,
            top_k=top_k,
            prefetch_limit=prefetch_limit,
            collection_name=collection_name or HYBRID_COLLECTION,
            fund=fund,
            doc_type=doc_type,
            source_file=source_file,
        )
    return retrieve(
        query=question,
        top_k=top_k,
        collection_name=collection_name or COLLECTION,
        fund=fund,
        doc_type=doc_type,
        source_file=source_file,
    )


def answer_question(
    question: str,
    top_k: int = 5,
    collection_name: str | None = None,
    fund: str | None = None,
    doc_type: str | None = None,
    source_file: str | None = None,
    model: str = LLM_MODEL,
    mode: str = "dense",
    prefetch_limit: int = HYBRID_PREFETCH_LIMIT,
    candidate_k: int = RERANK_CANDIDATES,
    rerank_model: str = RERANK_MODEL,
) -> RAGResponse:
    """Run dense, hybrid, or hybrid+rerank retrieval followed by grounded generation."""
    t0 = time.perf_counter()
    chunks = _fetch_chunks(
        question=question,
        top_k=top_k,
        collection_name=collection_name,
        mode=mode,
        prefetch_limit=prefetch_limit,
        candidate_k=candidate_k,
        rerank_model=rerank_model,
        fund=fund,
        doc_type=doc_type,
        source_file=source_file,
    )
    generated, usage = generate_answer(question=question, chunks=chunks, model=model)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    return RAGResponse(
        question=question,
        answer=generated.answer,
        answerable=generated.answerable,
        citations=generated.citations,
        retrieved=chunks,
        model=model,
        latency_ms=latency_ms,
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
    )


def stream_answer_question(
    question: str,
    top_k: int = 5,
    collection_name: str | None = None,
    fund: str | None = None,
    doc_type: str | None = None,
    source_file: str | None = None,
    model: str = LLM_MODEL,
    mode: str = "dense",
    prefetch_limit: int = HYBRID_PREFETCH_LIMIT,
    candidate_k: int = RERANK_CANDIDATES,
    rerank_model: str = RERANK_MODEL,
) -> tuple[list[dict], Iterator[dict]]:
    """Retrieve chunks and return them alongside a token stream from Ollama."""
    chunks = _fetch_chunks(
        question=question,
        top_k=top_k,
        collection_name=collection_name,
        mode=mode,
        prefetch_limit=prefetch_limit,
        candidate_k=candidate_k,
        rerank_model=rerank_model,
        fund=fund,
        doc_type=doc_type,
        source_file=source_file,
    )
    return chunks, stream_answer(question=question, chunks=chunks, model=model)
