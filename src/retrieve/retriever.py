import argparse
import sys

from qdrant_client import models

from src.common.config import COLLECTION
from src.index.embedder import embed_query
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

    results = []
    for pt in response.points:
        payload = dict(pt.payload or {})
        payload["score"] = round(pt.score, 4)
        results.append(payload)
    return results


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Dense baseline retrieval test.")
    parser.add_argument("query", help="User question to search in Qdrant.")
    parser.add_argument("-k", "--top-k", type=int, default=5)
    parser.add_argument("--fund", default=None)
    parser.add_argument("--doc-type", default=None)
    args = parser.parse_args()

    hits = retrieve(args.query, top_k=args.top_k, fund=args.fund, doc_type=args.doc_type)
    for i, hit in enumerate(hits, start=1):
        print(
            f"\n[{i}] score={hit['score']} | {hit.get('fund')} | "
            f"{hit.get('doc_type')} | {hit.get('source_file')} ({hit.get('location')})"
        )
        print(hit.get("text", "")[:400])


if __name__ == "__main__":
    main()
