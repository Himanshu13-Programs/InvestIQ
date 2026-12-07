from functools import lru_cache
import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from tokenizers import Tokenizer

from src.common.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBED_MODEL,
    MANIFEST,
    RAW_DIR,
    TOKENIZER_DIR,
)
from src.common.schemas import Chunk
from src.ingest.excel_reader import read_excel
from src.ingest.pdf_reader import read_pdf

DEFAULT_SEPARATORS: list[str] = [
    r"\n[ \t]*\n",  # paragraph breaks (PyMuPDF often emits spaces on blank lines)
    r"\n",          # line breaks
    r"\. ",         # sentence boundaries
    r" ",           # word boundaries
    r"",            # character fallback
]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


@lru_cache(maxsize=1)
def get_tokenizer() -> Tokenizer:
    """Load the Hugging Face BGE tokenizer (local cache preferred)."""
    tok_file = TOKENIZER_DIR / "tokenizer.json"
    if not tok_file.exists():
        from huggingface_hub import hf_hub_download

        tok_file = Path(hf_hub_download(repo_id=EMBED_MODEL, filename="tokenizer.json"))
    tok = Tokenizer.from_file(str(tok_file))
    tok.no_truncation()
    tok.no_padding()
    return tok


def count_tokens(text: str) -> int:
    """Count tokens using the Hugging Face tokenizer without special tokens."""
    return len(get_tokenizer().encode(text, add_special_tokens=False).ids)


@lru_cache(maxsize=8)
def get_splitter(size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> RecursiveCharacterTextSplitter:
    """Build a LangChain recursive splitter backed by the Hugging Face tokenizer."""
    assert 0 <= overlap < size // 2, "overlap must be non-negative and less than half the chunk size"
    get_tokenizer()
    return RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        length_function=count_tokens,
        separators=DEFAULT_SEPARATORS,
        is_separator_regex=True,
        keep_separator="end",
    )


def split_text(
    text: str,
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Recursively split text into token-bounded chunks with overlap."""
    text = text.strip()
    if not text:
        return []
    return [piece.strip() for piece in get_splitter(size, overlap).split_text(text) if piece.strip()]


def _records(path: Path):
    """Yield (id_part, location, text) for every page or row of a file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        for r in read_pdf(path):
            yield f"p{r['page_number']}", f"page {r['page_number']}", r["text"]
    elif suffix == ".xlsx":
        for r in read_excel(path):
            yield (
                f"{_slug(r['sheet'])}_r{r['row']}",
                f"sheet {r['sheet']} row {r['row']}",
                r["text"],
            )
    else:
        raise ValueError(f"Unsupported file type: {path.name}")


def build_chunks() -> list[Chunk]:
    chunks = []
    for filename, meta in MANIFEST.items():
        path = RAW_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"In MANIFEST but not in data/raw: {filename}")
        key = _slug(path.stem)
        for id_part, location, text in _records(path):
            for n, piece in enumerate(split_text(text, CHUNK_SIZE, CHUNK_OVERLAP)):
                chunks.append(
                    Chunk(
                        chunk_id=f"{key}_{id_part}_c{n}",
                        text=piece,
                        source_file=filename,
                        doc_type=meta["doc_type"],
                        as_on_date=meta["as_on_date"],
                        location=location,
                        fund=meta.get("fund", ""),
                    )
                )
    return chunks


if __name__ == "__main__":
    import sys
    from collections import defaultdict

    sys.stdout.reconfigure(encoding="utf-8")
    chunks = build_chunks()
    tok = get_tokenizer()

    sizes = defaultdict(list)
    for c in chunks:
        sizes[c.source_file].append(len(c.text))
    for name, s in sizes.items():
        print(f"{name}: {len(s)} chunks | chars min {min(s)}, avg {sum(s) // len(s)}, max {max(s)}")

    ids = [c.chunk_id for c in chunks]
    tok_lens = [count_tokens(c.text) for c in chunks]
    print(f"\nTotal: {len(chunks)} chunks | ids unique: {len(set(ids)) == len(ids)}")
    print(f"Tokens per chunk: min {min(tok_lens)}, avg {sum(tok_lens) // len(tok_lens)}, max {max(tok_lens)} (limit {CHUNK_SIZE})")
    print(f"Longest chunk: {max(len(c.text) for c in chunks)} chars")

    wanted = {"sheet SLMF row 174", "sheet SLMF row 178"}
    shown_factsheet = False
    for c in chunks:
        if c.location in wanted or (c.doc_type == "factsheet" and not shown_factsheet):
            shown_factsheet = shown_factsheet or c.doc_type == "factsheet"
            print(f"\n--- {c.chunk_id} | {c.location} | as on {c.as_on_date} ---")
            print(c.text[:600])
