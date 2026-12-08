from functools import lru_cache

from fastembed import SparseTextEmbedding, TextEmbedding

from src.common.config import EMBED_MODEL, FASTEMBED_CACHE_DIR, SPARSE_MODEL


@lru_cache(maxsize=1)
def get_embedder(model_name: str = EMBED_MODEL) -> TextEmbedding:
    """Load and cache the FastEmbed dense embedding model (preferring local cache)."""
    FASTEMBED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        return TextEmbedding(
            model_name=model_name,
            cache_dir=str(FASTEMBED_CACHE_DIR),
            local_files_only=True,
        )
    except Exception:
        return TextEmbedding(
            model_name=model_name,
            cache_dir=str(FASTEMBED_CACHE_DIR),
        )


@lru_cache(maxsize=1)
def get_sparse_embedder(model_name: str = SPARSE_MODEL) -> SparseTextEmbedding:
    """Load and cache the FastEmbed sparse BM25 embedding model."""
    FASTEMBED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        return SparseTextEmbedding(
            model_name=model_name,
            cache_dir=str(FASTEMBED_CACHE_DIR),
            local_files_only=True,
        )
    except Exception:
        return SparseTextEmbedding(
            model_name=model_name,
            cache_dir=str(FASTEMBED_CACHE_DIR),
        )


def embedding_dim(model_name: str = EMBED_MODEL) -> int:
    """Return vector dimension for the configured embedding model."""
    return TextEmbedding.get_embedding_size(model_name)


def embed_passages(texts: list[str], batch_size: int = 64) -> list[list[float]]:
    """Embed document passages into normalized float vectors."""
    if not texts:
        return []
    model = get_embedder()
    return [vec.tolist() for vec in model.passage_embed(texts, batch_size=batch_size)]


def embed_query(query: str) -> list[float]:
    """Embed a single search query with BGE query formatting."""
    model = get_embedder()
    vec = next(iter(model.query_embed(query)))
    return vec.tolist()


def embed_sparse_passages(texts: list[str], batch_size: int = 64) -> list[dict]:
    """Embed document passages into BM25 sparse vectors ({indices, values})."""
    if not texts:
        return []
    model = get_sparse_embedder()
    return [
        {"indices": vec.indices.tolist(), "values": vec.values.tolist()}
        for vec in model.passage_embed(texts, batch_size=batch_size)
    ]


def embed_sparse_query(query: str) -> dict:
    """Embed a single search query into a BM25 sparse vector."""
    model = get_sparse_embedder()
    vec = next(iter(model.query_embed(query)))
    return {"indices": vec.indices.tolist(), "values": vec.values.tolist()}
