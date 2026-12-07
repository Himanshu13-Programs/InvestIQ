import argparse
import uuid

from qdrant_client import QdrantClient, models

from src.common.config import COLLECTION, QDRANT_PATH, get_qdrant_config
from src.common.schemas import Chunk
from src.index.embedder import embed_passages, embedding_dim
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

    for field in PAYLOAD_INDEX_FIELDS:
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
        )


def index_chunks(
    chunks: list[Chunk],
    collection_name: str = COLLECTION,
    batch_size: int = 64,
    recreate: bool = False,
) -> int:
    """Embed and upsert chunks into Qdrant, returning the exact collection point count."""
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
        print(f"Upserted {min(start + batch_size, len(chunks))}/{len(chunks)} chunks")

    return client.count(collection_name=collection_name, exact=True).count


def main() -> None:
    parser = argparse.ArgumentParser(description="Build dense baseline Qdrant index.")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the collection before indexing.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    chunks = build_chunks()
    print(f"Built {len(chunks)} chunks across {len({c.source_file for c in chunks})} files.")
    total = index_chunks(chunks, batch_size=args.batch_size, recreate=args.recreate)
    print(f"Collection '{COLLECTION}' now holds {total} points.")


if __name__ == "__main__":
    main()
