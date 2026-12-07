import sys
from pathlib import Path
import openpyxl
from openpyxl.utils import get_column_letter

start = int(sys.argv[1]) if len(sys.argv) > 1 else 61
path = next(Path("data/raw").glob("SBI-LARGE-MIDCAP-FUND-MONTHLY*.xlsx"))
ws = openpyxl.load_workbook(path, data_only=True).worksheets[0]
for r, row in enumerate(ws.iter_rows(min_row=start, values_only=True), start=start):
    cells = [f"{get_column_letter(i)}={v!r}" for i, v in enumerate(row, 1) if v is not None]
    if cells:
        print(r, " | ".join(cells))