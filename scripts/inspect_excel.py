from pathlib import Path
import openpyxl

path = next(Path("data/raw").glob("SBI-LARGE-MIDCAP-FUND-MONTHLY*.xlsx"))
vals = openpyxl.load_workbook(path, data_only=True)    # cached values
forms = openpyxl.load_workbook(path, data_only=False)  # formulas

for ws in vals.worksheets:
    wf = forms[ws.title]
    print(f"\n=== sheet {ws.title!r}: {ws.max_row} rows x {ws.max_column} cols ===")
    print("hidden columns:", [k for k, d in ws.column_dimensions.items() if d.hidden])
    print("merged ranges:", len(ws.merged_cells.ranges))
    print("images:", len(ws._images))

    formulas = [c.coordinate for row in wf.iter_rows() for c in row
                if isinstance(c.value, str) and c.value.startswith("=")]
    empty_cached = [co for co in formulas if ws[co].value is None]
    print(f"formula cells: {len(formulas)} | with no cached value: {len(empty_cached)}")

    filled = sum(1 for row in ws.iter_rows() for c in row if c.value is not None)
    print(f"non-empty cells: {filled} of {ws.max_row * ws.max_column}")

    for row in ws.iter_rows(min_row=1, max_row=60):
        cells = [f"{c.coordinate}={c.value!r}" for c in row if c.value is not None]
        if cells:
            print(" | ".join(cells))