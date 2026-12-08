from functools import lru_cache

from fastembed.rerank.cross_encoder import TextCrossEncoder

from src.common.config import FASTEMBED_CACHE_DIR, RERANK_MODEL, RERANK_TOP_N


@lru_cache(maxsize=2)
def get_reranker(model_name: str = RERANK_MODEL) -> TextCrossEncoder:
    """Load and cache the FastEmbed ONNX Cross-Encoder reranker."""
    FASTEMBED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        return TextCrossEncoder(
            model_name=model_name,
            cache_dir=str(FASTEMBED_CACHE_DIR),
            local_files_only=True,
        )
    except Exception:
        return TextCrossEncoder(
            model_name=model_name,
            cache_dir=str(FASTEMBED_CACHE_DIR),
        )


def rerank_chunks(
    query: str,
    chunks: list[dict],
    top_n: int = RERANK_TOP_N,
    model_name: str = RERANK_MODEL,
) -> list[dict]:
    """Score candidate chunks with a cross-encoder and return the top_n sorted descending."""
    if not chunks or top_n <= 0:
        return []

    reranker = get_reranker(model_name=model_name)
    docs = [c.get("text", "") for c in chunks]
    scores = [float(s) for s in reranker.rerank(query, docs)]

    ranked: list[dict] = []
    for chunk, score in zip(chunks, scores):
        item = dict(chunk)
        item["rrf_score"] = item.get("score")
        item["rerank_score"] = round(score, 4)
        item["score"] = item["rerank_score"]
        ranked.append(item)

    ranked.sort(key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_n]
