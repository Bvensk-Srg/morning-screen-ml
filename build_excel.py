"""
Export the dashboard's six CSVs into one formatted Excel workbook.

    .venv/bin/python build_excel.py
    ->  ~/Desktop/Arcelik Excel Data/Arcelik_Dashboard_Data.xlsx

Sheets: README (what each sheet and column means) + Stores, Staff, Models, Rivals,
Sales, Targets. Values are copied exactly as they are in the CSVs. Re-run after the
CSVs change.
"""

import os
import re
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

_LOCAL = Path.home() / "Desktop" / "449 Files"
DATA_DIR = Path(os.environ.get("ARCELIK_DATA_DIR")
                or (_LOCAL if (_LOCAL / "sales.csv").exists() else Path(__file__).parent / "data"))
OUT_DIR = Path.home() / "Desktop" / "Arcelik Excel Data"
OUT = OUT_DIR / "Arcelik_Dashboard_Data.xlsx"

SHEETS = ["stores", "staff", "models", "rivals", "sales", "targets"]
DATE_COLS = {"opened_date", "hire_date", "date"}
# Excel number formats per column (anything not listed stays General)
NUM_FORMATS = {
    "size_sqm": "#,##0", "capacity": "#,##0", "noise_db": "0", "warranty_years": "0", "quantity": "0",
    "list_price_try": "#,##0", "unit_price_try": "#,##0", "target_revenue_try": "#,##0", "target_units": "#,##0",
    "discount_pct": "0%", "discount_try": "#,##0.00", "net_amount_try": "#,##0.00",
}

FONT = "Arial"
HEADER_FILL = PatternFill("solid", start_color="0B1426")   # the dashboard's space blue
HEADER_FONT = Font(name=FONT, bold=True, color="FFFFFF", size=10)
BODY_FONT = Font(name=FONT, size=10)
THIN = Side(style="thin", color="C9D1E0")


def column_docs() -> dict[str, list[tuple[str, str, str]]]:
    """Pull (column, type, description) rows for each CSV from the dataset README."""
    docs, current = {}, None
    readme = DATA_DIR / "README.md"
    if not readme.exists():
        return docs
    clean = lambda t: re.sub(r"[`*]", "", t).strip()
    for line in readme.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^## (\w+)\.csv", line)
        if m:
            current = m.group(1)
            docs[current] = []
        elif current and line.startswith("| `"):
            cells = [c for c in line.strip("|").split("|")]
            if len(cells) >= 3:
                docs[current].append((clean(cells[0]), clean(cells[1]), clean("|".join(cells[2:]))))
        elif line.startswith("## "):
            current = None
    return docs


def write_table(ws, df: pd.DataFrame) -> None:
    """Write a DataFrame with a styled header, number formats, filter and frozen header row."""
    ws.append(list(df.columns))
    for row in df.itertuples(index=False):
        ws.append([None if (isinstance(v, float) and pd.isna(v)) else v for v in row])
    for cell in ws[1]:
        cell.font, cell.fill = HEADER_FONT, HEADER_FILL
        cell.alignment = Alignment(vertical="center")
    for col_idx, name in enumerate(df.columns, start=1):
        letter = get_column_letter(col_idx)
        fmt = "yyyy-mm-dd" if name in DATE_COLS else NUM_FORMATS.get(name)
        for (cell,) in ws.iter_rows(min_row=2, min_col=col_idx, max_col=col_idx):
            cell.font = BODY_FONT
            if fmt:
                cell.number_format = fmt
        sample = [str(name)] + [str(v) for v in df[name].head(500)]
        ws.column_dimensions[letter].width = min(max(len(s) for s in sample) + 3, 45)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def write_readme(ws, frames: dict[str, pd.DataFrame], docs: dict) -> None:
    """First sheet: what the workbook is, one line per sheet, then every column explained."""
    title = Font(name=FONT, bold=True, size=14)
    bold = Font(name=FONT, bold=True, size=10)
    ws["A1"] = "Arçelik Morning Screen — dashboard data"
    ws["A1"].font = title
    ws["A2"] = ("Synthetic demo data: stores, people, model codes, specs and prices are invented, not real "
                "Arçelik figures. Period 1 Sep 2025 – 31 Oct 2026; amounts in Turkish lira (TRY), VAT included.")
    ws["A3"] = f"Exported from the CSV files in: {DATA_DIR}"
    for r in (2, 3):
        ws[f"A{r}"].font = BODY_FONT
    row = 5
    ws.cell(row, 1, "Sheet").font = HEADER_FONT
    ws.cell(row, 2, "Rows").font = HEADER_FONT
    ws.cell(row, 3, "One row per…").font = HEADER_FONT
    for c in range(1, 4):
        ws.cell(row, c).fill = HEADER_FILL
    grain = {"stores": "store", "staff": "staff member", "models": "Arçelik/Beko model",
             "rivals": "rival model (one per Arçelik/Beko model)", "sales": "product line in a transaction",
             "targets": "staff member per month"}
    for name in SHEETS:
        row += 1
        ws.cell(row, 1, name.capitalize()).font = BODY_FONT
        ws.cell(row, 2, len(frames[name])).font = BODY_FONT
        ws.cell(row, 2).number_format = "#,##0"
        ws.cell(row, 3, grain[name]).font = BODY_FONT
    row += 2
    ws.cell(row, 1, "Columns").font = Font(name=FONT, bold=True, size=12)
    for name in SHEETS:
        row += 2
        ws.cell(row, 1, name.capitalize()).font = bold
        row += 1
        for c, h in enumerate(["Column", "Type", "Description"], start=1):
            cell = ws.cell(row, c, h)
            cell.font, cell.fill = HEADER_FONT, HEADER_FILL
        for col, typ, desc in docs.get(name, [(c, "", "") for c in frames[name].columns]):
            row += 1
            for c, v in enumerate([col, typ, desc], start=1):
                cell = ws.cell(row, c, v)
                cell.font = BODY_FONT
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                cell.border = Border(bottom=THIN)
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 12
    ws.column_dimensions["C"].width = 100


def main() -> None:
    frames = {}
    for name in SHEETS:
        df = pd.read_csv(DATA_DIR / f"{name}.csv", keep_default_na=False if name == "sales" else True)
        for col in DATE_COLS & set(df.columns):
            df[col] = pd.to_datetime(df[col])
        frames[name] = df

    wb = Workbook()
    write_readme(wb.active, frames, column_docs())
    wb.active.title = "README"
    for name in SHEETS:
        write_table(wb.create_sheet(name.capitalize()), frames[name])

    OUT_DIR.mkdir(exist_ok=True)
    wb.save(OUT)
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
    for name in SHEETS:
        print(f"  {name.capitalize():8} {len(frames[name]):>6,} rows × {frames[name].shape[1]} columns")


if __name__ == "__main__":
    main()
