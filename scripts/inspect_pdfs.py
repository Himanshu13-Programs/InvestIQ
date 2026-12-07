from src.common.config import RAW_DIR
from pathlib import Path
import pymupdf

def inspect_pdf(path: Path, preview_pages: int = 2) -> None:
    doc = pymupdf.open(path)
    print(f"\n=== {path.name}: {doc.page_count} pages ===")
    for i, page in enumerate(doc):
        text = page.get_text("text")
        n_images = len(page.get_images())
        n_tables = len(page.find_tables().tables)
        print(f"page index {i} (page {i + 1}) | chars={len(text)} | images={n_images} | tables_found={n_tables}")
        if i < preview_pages:
            print("-" * 60)
            print(text[:1500])
            print("-" * 60)

if __name__ == "__main__":
    for pdf in sorted(RAW_DIR.glob("*.pdf")):
        inspect_pdf(pdf)