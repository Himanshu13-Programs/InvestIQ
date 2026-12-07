from pathlib import Path
import openpyxl


def read_excel(path: Path) -> list[dict]:
    """One record per non-empty row. Naive on purpose: no headers, no units."""
    wb = openpyxl.load_workbook(path, data_only=True)
    records = []
    for ws in wb.worksheets:
        for r, row in enumerate(ws.iter_rows(values_only=True), start=1):
            cells = [" ".join(str(v).split()) for v in row if v is not None]
            cells = [c for c in cells if c]
            if not cells:
                continue
            records.append({
                "source_file": path.name,
                "sheet": ws.title,
                "row": r,
                "text": " | ".join(cells),
            })
    return records


if __name__ == "__main__":
    import sys
    from src.common.config import RAW_DIR

    sys.stdout.reconfigure(encoding="utf-8")
    path = next(RAW_DIR.glob("SBI-LARGE-MIDCAP-FUND-MONTHLY*.xlsx"))
    recs = read_excel(path)
    print(f"{path.name}: {len(recs)} non-empty rows, {sum(len(x['text']) for x in recs)} chars")
    for x in recs:
        if x["row"] in (4, 6, 11):
            print(f"row {x['row']}: {x['text']}")
    print("last 5 rows:")
    for x in recs[-5:]:
        print(f"row {x['row']}: {x['text'][:200]}")