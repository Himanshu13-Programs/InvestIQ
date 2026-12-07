import sys
import random
from collections import defaultdict
from pathlib import Path

# Lets `python scripts/inspect_chunks.py` find the src package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import PROCESSED_DIR  # noqa: E402
import src.ingest.chunker as chunker          # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

chunks = chunker.build_chunks()

# 1. Dump everything to a file you can scroll through in VS Code.
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
out = PROCESSED_DIR / "chunks_review.txt"
with open(out, "w", encoding="utf-8") as f:
    for c in chunks:
        f.write(f"=== {c.chunk_id} | {c.doc_type} | {c.location} | {len(c.text)} chars ===\n")
        f.write(c.text + "\n\n")
print(f"Wrote {len(chunks)} chunks to {out}\n")

# 2. Size statistics per document type.
by_type = defaultdict(list)
for c in chunks:
    by_type[c.doc_type].append(c)
print("SIZES (characters)")
for t, cs in by_type.items():
    s = [len(c.text) for c in cs]
    print(f"  {t:10} {len(cs):4} chunks | min {min(s):4} avg {sum(s) // len(s):4} max {max(s):4}")

# 3. Automatic checks.
print("\nCHECKS")
bad_chars = ["`", "Ō", "Æ", "æ", "\ufffd"]
for ch in bad_chars:
    n = sum(1 for c in chunks if ch in c.text)
    print(f"  chunks containing {ch!r}: {n}")

ids = [c.chunk_id for c in chunks]
print(f"  chunk ids unique: {len(set(ids)) == len(ids)}")

texts = [c.text for c in chunks]
print(f"  duplicate chunk texts: {len(texts) - len(set(texts))}")

no_header = [c for c in chunks if not c.text.startswith("[")]
print(f"  chunks without a context header: {len(no_header)}"
      "  (expected 0 in smart mode, all in naive mode)")

tiny = sorted(chunks, key=lambda c: len(c.text))[:5]
print("  5 shortest chunks:")
for c in tiny:
    print(f"    {len(c.text):4} chars | {c.chunk_id} | {c.text[:70]!r}")

skipped = getattr(chunker, "SKIPPED", [])
pages = sorted(p for _, p in skipped)
print(f"\nSKIPPED SID PAGES ({len(pages)}): {pages}")

# 4. Reproducible sample to read by eye: 3 per doc type + key Excel rows.
random.seed(42)
sample = []
for t, cs in by_type.items():
    sample += random.sample(cs, min(3, len(cs)))
wanted = {"sheet SLMF row 11", "sheet SLMF row 97", "sheet SLMF row 104", "sheet SLMF row 178"}
sample += [c for c in chunks if c.location in wanted and c not in sample]

print("\nSAMPLE CHUNKS (first 500 chars each)")
for c in sample:
    print(f"\n--- {c.chunk_id} | {c.location} ---")
    print(c.text[:500])