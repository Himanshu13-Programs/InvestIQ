import argparse
import uuid

from qdrant_client import QdrantClient, models

from src.common.config import (
    COLLECTION,
    DENSE_VECTOR_NAME,
    HYBRID_COLLECTION,
    QDRANT_PATH,
    SPARSE_VECTOR_NAME,
    get_qdrant_config,
)
from src.common.schemas import Chunk
from src.index.embedder import embed_passages, embed_sparse_passages, embedding_dim
from src.ingest.chunker import build_chunks

PAYLOAD_INDEX_FIELDS = ("fund", "doc_type", "source_file", "as_on_date")


def get_qdrant_client() -> QdrantClient:
    """Connect to Qdrant Cloud via .env credentials, or fall back to local storage."""
    endpoint, api_key = get_qdrant_config()
    if endpoint:
        return QdrantClient(url=endpoint, api_key=api_key, timeout=60)
    return QdrantClient(path=str(QDRANT_PATH))


def chunk_point_id(chunk_id: str) -> str:
    """Deterministically map a string chunk_id to a UUID for idempotent upserts."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def _ensure_payload_indexes(client: QdrantClient, collection_name: str) -> None:
    for field in PAYLOAD_INDEX_FIELDS:
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
        )


def ensure_collection(
    client: QdrantClient,
    collection_name: str = COLLECTION,
    vector_size: int | None = None,
    recreate: bool = False,
) -> None:
    """Create the dense Qdrant collection and payload keyword indexes if needed."""
    size = vector_size or embedding_dim()
    exists = client.collection_exists(collection_name)

    if exists and recreate:
        client.delete_collection(collection_name)
        exists = False

    if not exists:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=size,
                distance=models.Distance.COSINE,
            ),
        )

    _ensure_payload_indexes(client, collection_name)


def ensure_hybrid_collection(
    client: QdrantClient,
    collection_name: str = HYBRID_COLLECTION,
    vector_size: int | None = None,
    recreate: bool = False,
) -> None:
    """Create the hybrid Qdrant collection (dense + BM25 sparse with IDF modifier)."""
    size = vector_size or embedding_dim()
    exists = client.collection_exists(collection_name)

    if exists and recreate:
        client.delete_collection(collection_name)
        exists = False

    if not exists:
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=size,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )

    _ensure_payload_indexes(client, collection_name)


def _fetch_baseline_vectors(
    client: QdrantClient, source_collection: str = COLLECTION
) -> dict[str, list[float]]:
    """Scroll existing dense vectors from `mf_baseline` keyed by point UUID."""
    if not client.collection_exists(source_collection):
        return {}
    vectors_by_id: dict[str, list[float]] = {}
    offset = None
    while True:
        records, offset = client.scroll(
            collection_name=source_collection,
            limit=256,
            offset=offset,
            with_payload=False,
            with_vectors=True,
        )
        for rec in records:
            if isinstance(rec.vector, list):
                vectors_by_id[str(rec.id)] = rec.vector
        if offset is None:
            break
    print(f"Loaded {len(vectors_by_id)} dense vectors from '{source_collection}'.", flush=True)
    return vectors_by_id


def index_chunks(
    chunks: list[Chunk],
    collection_name: str = COLLECTION,
    batch_size: int = 64,
    recreate: bool = False,
) -> int:
    """Embed and upsert dense chunks into Qdrant, returning exact point count."""
    client = get_qdrant_client()
    ensure_collection(client, collection_name=collection_name, recreate=recreate)

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embed_passages([c.text for c in batch], batch_size=batch_size)
        points = [
            models.PointStruct(
                id=chunk_point_id(chunk.chunk_id),
                vector=vec,
                payload=chunk.to_payload(),
            )
            for chunk, vec in zip(batch, vectors)
        ]
        client.upsert(collection_name=collection_name, points=points, wait=True)
        print(f"Upserted {min(start + batch_size, len(chunks))}/{len(chunks)} chunks", flush=True)

    return client.count(collection_name=collection_name, exact=True).count


def index_hybrid_chunks(
    chunks: list[Chunk],
    collection_name: str = HYBRID_COLLECTION,
    batch_size: int = 64,
    recreate: bool = False,
    from_baseline: bool = False,
) -> int:
    """Embed and upsert dense + BM25 sparse vectors into the hybrid Qdrant collection."""
    client = get_qdrant_client()
    ensure_hybrid_collection(client, collection_name=collection_name, recreate=recreate)

    cached_dense = _fetch_baseline_vectors(client) if from_baseline else {}

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        pids = [chunk_point_id(c.chunk_id) for c in batch]
        if cached_dense and all(pid in cached_dense for pid in pids):
            dense_vecs = [cached_dense[pid] for pid in pids]
        else:
            dense_vecs = embed_passages([c.text for c in batch], batch_size=batch_size)

        sparse_vecs = embed_sparse_passages([c.text for c in batch], batch_size=batch_size)
        points = [
            models.PointStruct(
                id=pid,
                vector={
                    DENSE_VECTOR_NAME: dvec,
                    SPARSE_VECTOR_NAME: models.SparseVector(**svec),
                },
                payload=chunk.to_payload(),
            )
            for pid, chunk, dvec, svec in zip(pids, batch, dense_vecs, sparse_vecs)
        ]
        client.upsert(collection_name=collection_name, points=points, wait=True)
        print(
            f"Upserted hybrid {min(start + batch_size, len(chunks))}/{len(chunks)} chunks",
            flush=True,
        )

    return client.count(collection_name=collection_name, exact=True).count


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Qdrant dense or hybrid index.")
    parser.add_argument("--mode", choices=("dense", "hybrid"), default="dense")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the collection before indexing.",
    )
    parser.add_argument(
        "--from-baseline",
        action="store_true",
        help="In hybrid mode, reuse existing dense vectors from mf_baseline.",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        default=None,
        help="Optional subset of source filenames from MANIFEST to index/upsert.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    chunks = build_chunks()
    if args.files:
        wanted = set(args.files)
        chunks = [c for c in chunks if c.source_file in wanted]
    print(
        f"Built {len(chunks)} chunks across {len({c.source_file for c in chunks})} files.",
        flush=True,
    )

    if args.mode == "hybrid":
        total = index_hybrid_chunks(
            chunks,
            batch_size=args.batch_size,
            recreate=args.recreate,
            from_baseline=args.from_baseline,
        )
        print(f"Collection '{HYBRID_COLLECTION}' now holds {total} points.", flush=True)
    else:
        total = index_chunks(chunks, batch_size=args.batch_size, recreate=args.recreate)
        print(f"Collection '{COLLECTION}' now holds {total} points.", flush=True)


if __name__ == "__main__":
    main()
