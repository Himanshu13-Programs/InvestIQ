import argparse
import sys

from qdrant_client import models

from src.common.config import (
    COLLECTION,
    DENSE_VECTOR_NAME,
    HYBRID_COLLECTION,
    HYBRID_PREFETCH_LIMIT,
    HYBRID_TOP_K,
    SPARSE_VECTOR_NAME,
)
from src.index.embedder import embed_query, embed_sparse_query
from src.index.qdrant_store import get_qdrant_client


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


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Dense or hybrid retrieval test.")
    parser.add_argument("query", help="User question to search in Qdrant.")
    parser.add_argument("--mode", choices=("dense", "hybrid"), default="hybrid")
    parser.add_argument("-k", "--top-k", type=int, default=HYBRID_TOP_K)
    parser.add_argument("--prefetch-limit", type=int, default=HYBRID_PREFETCH_LIMIT)
    parser.add_argument("--fund", default=None)
    parser.add_argument("--doc-type", default=None)
    args = parser.parse_args()

    if args.mode == "hybrid":
        hits = retrieve_hybrid(
            args.query,
            top_k=args.top_k,
            prefetch_limit=args.prefetch_limit,
            fund=args.fund,
            doc_type=args.doc_type,
        )
    else:
        hits = retrieve(args.query, top_k=args.top_k, fund=args.fund, doc_type=args.doc_type)

    for i, hit in enumerate(hits, start=1):
        print(
            f"\n[{i}] score={hit['score']} | {hit.get('fund')} | "
            f"{hit.get('doc_type')} | {hit.get('source_file')} ({hit.get('location')})"
        )
        print(hit.get("text", "")[:400])


if __name__ == "__main__":
    main()
