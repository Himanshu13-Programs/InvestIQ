from pathlib import Path
import pymupdf


def read_pdf(path: Path) -> list[dict]:
    """One record per non-empty page. page_number is 1-based (what a PDF viewer shows)."""
    pages = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc):
            text = page.get_text("text").strip()
            if not text:
                continue
            pages.append({
                "source_file": path.name,
                "page_index": i,
                "page_number": i + 1,
                "text": text,
            })
    return pages


if __name__ == "__main__":
    import sys
    from src.common.config import RAW_DIR, MANIFEST

    sys.stdout.reconfigure(encoding="utf-8")
    for name in MANIFEST:
        if not name.lower().endswith(".pdf"):
            continue
        pages = read_pdf(RAW_DIR / name)
        total = sum(len(p["text"]) for p in pages)
        print(f"{name}: {len(pages)} non-empty pages, {total} chars")

    sample = read_pdf(RAW_DIR / "SBI-Large-Midcap-Fund-Factsheet-October-2026.pdf")[0]
    print("\n--- factsheet, page", sample["page_number"], "---")
    print(sample["text"])