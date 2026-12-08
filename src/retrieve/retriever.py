import argparse
import sys

from qdrant_client import models

from src.common.config import (
    COLLECTION,
    DENSE_VECTOR_NAME,
    HYBRID_COLLECTION,
    HYBRID_PREFETCH_LIMIT,
    HYBRID_TOP_K,
    RERANK_CANDIDATES,
    RERANK_MODEL,
    RERANK_TOP_N,
    SPARSE_VECTOR_NAME,
)
from src.index.embedder import embed_query, embed_sparse_query
from src.index.qdrant_store import get_qdrant_client
from src.retrieve.reranker import rerank_chunks


def _build_filter(
    fund: str | None = None,
    doc_type: str | None = None,
    source_file: str | None = None,
) -> models.Filter | None:
    conditions = []
    if fund:
        conditions.append(
            models.FieldCondition(key="fund", match=models.MatchValue(value=fund))
        )
    if doc_type:
        conditions.append(
            models.FieldCondition(key="doc_type", match=models.MatchValue(value=doc_type))
        )
    if source_file:
        conditions.append(
            models.FieldCondition(
                key="source_file", match=models.MatchValue(value=source_file)
            )
        )
    return models.Filter(must=conditions) if conditions else None


def _format_hits(points) -> list[dict]:
    results = []
    for pt in points:
        payload = dict(pt.payload or {})
        payload["score"] = round(pt.score, 4)
        results.append(payload)
    return results


def retrieve(
    query: str,
    top_k: int = 5,
    collection_name: str = COLLECTION,
    fund: str | None = None,
    doc_type: str | None = None,
    source_file: str | None = None,
) -> list[dict]:
    """Perform dense cosine-similarity retrieval from Qdrant."""
    client = get_qdrant_client()
    query_vec = embed_query(query)
    q_filter = _build_filter(fund=fund, doc_type=doc_type, source_file=source_file)

    response = client.query_points(
        collection_name=collection_name,
        query=query_vec,
        query_filter=q_filter,
        limit=top_k,
        with_payload=True,
    )
    return _format_hits(response.points)


def retrieve_hybrid(
    query: str,
    top_k: int = HYBRID_TOP_K,
    prefetch_limit: int = HYBRID_PREFETCH_LIMIT,
    collection_name: str = HYBRID_COLLECTION,
    fund: str | None = None,
    doc_type: str | None = None,
    source_file: str | None = None,
) -> list[dict]:
    """Perform hybrid dense + BM25 retrieval fused via Reciprocal Rank Fusion (RRF)."""
    client = get_qdrant_client()
    dense_vec = embed_query(query)
    sparse_vec = embed_sparse_query(query)
    q_filter = _build_filter(fund=fund, doc_type=doc_type, source_file=source_file)

    response = client.query_points(
        collection_name=collection_name,
        prefetch=[
            models.Prefetch(
                query=dense_vec,
                using=DENSE_VECTOR_NAME,
                filter=q_filter,
                limit=prefetch_limit,
            ),
            models.Prefetch(
                query=models.SparseVector(**sparse_vec),
                using=SPARSE_VECTOR_NAME,
                filter=q_filter,
                limit=prefetch_limit,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=top_k,
        with_payload=True,
    )
    return _format_hits(response.points)


def retrieve_and_rerank(
    query: str,
    top_k: int = RERANK_TOP_N,
    candidate_k: int = RERANK_CANDIDATES,
    prefetch_limit: int = HYBRID_PREFETCH_LIMIT,
    collection_name: str = HYBRID_COLLECTION,
    rerank_model: str = RERANK_MODEL,
    fund: str | None = None,
    doc_type: str | None = None,
    source_file: str | None = None,
) -> list[dict]:
    """Retrieve candidate_k hybrid RRF chunks, then cross-encoder rerank down to top_k."""
    candidates = retrieve_hybrid(
        query=query,
        top_k=candidate_k,
        prefetch_limit=max(prefetch_limit, candidate_k),
        collection_name=collection_name,
        fund=fund,
        doc_type=doc_type,
        source_file=source_file,
    )
    return rerank_chunks(
        query=query,
        chunks=candidates,
        top_n=top_k,
        model_name=rerank_model,
    )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Dense, hybrid, or hybrid+rerank retrieval test.")
    parser.add_argument("query", help="User question to search in Qdrant.")
    parser.add_argument("--mode", choices=("dense", "hybrid", "hybrid_rerank"), default="hybrid_rerank")
    parser.add_argument("-k", "--top-k", type=int, default=None)
    parser.add_argument("--candidate-k", type=int, default=RERANK_CANDIDATES)
    parser.add_argument("--prefetch-limit", type=int, default=HYBRID_PREFETCH_LIMIT)
    parser.add_argument("--rerank-model", default=RERANK_MODEL)
    parser.add_argument("--fund", default=None)
    parser.add_argument("--doc-type", default=None)
    args = parser.parse_args()

    if args.mode == "hybrid_rerank":
        hits = retrieve_and_rerank(
            args.query,
            top_k=args.top_k or RERANK_TOP_N,
            candidate_k=args.candidate_k,
            prefetch_limit=args.prefetch_limit,
            rerank_model=args.rerank_model,
            fund=args.fund,
            doc_type=args.doc_type,
        )
    elif args.mode == "hybrid":
        hits = retrieve_hybrid(
            args.query,
            top_k=args.top_k or HYBRID_TOP_K,
            prefetch_limit=args.prefetch_limit,
            fund=args.fund,
            doc_type=args.doc_type,
        )
    else:
        hits = retrieve(
            args.query,
            top_k=args.top_k or 5,
            fund=args.fund,
            doc_type=args.doc_type,
        )

    for i, hit in enumerate(hits, start=1):
        print(
            f"\n[{i}] score={hit['score']} | {hit.get('fund')} | "
            f"{hit.get('doc_type')} | {hit.get('source_file')} ({hit.get('location')})"
        )
        print(hit.get("text", "")[:400])


if __name__ == "__main__":
    main()
