"""Look at LEGO instruction books as pictures, for writing the answer key.

    python tools/instruction_pages.py 42082                 contact sheets of every book: 9 pages to an image
    python tools/instruction_pages.py 42082 6245460 112     one page, large
    python tools/instruction_pages.py 42082 6245460 110-114 several pages, large

Pictures go to instructions/<set>/pages/ (gitignored, like the books). Page numbers are the PDF's own page
order counted from 1, which is what the answer key cites; the number printed on a page may differ.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
BOOKS = ROOT / "instructions"


def books(set_no: str) -> list[Path]:
    return sorted(p for p in (BOOKS / set_no).glob("*.pdf"))


def book(set_no: str, ref: str) -> Path:
    hit = [p for p in books(set_no) if ref.lower() in p.stem.lower()]
    if len(hit) != 1:
        raise SystemExit(f"book '{ref}' matches {len(hit)} of: " + ", ".join(p.stem for p in books(set_no)))
    return hit[0]


def sheets(set_no: str, per: int = 9, width: int = 1800) -> list[Path]:
    out_dir = BOOKS / set_no / "pages"
    out_dir.mkdir(exist_ok=True)
    made = []
    cols = 3
    for pdf in books(set_no):
        doc = pymupdf.open(pdf)
        n = doc.page_count
        for start in range(0, n, per):
            name = out_dir / f"{pdf.stem}-sheet-p{start + 1:03d}-{min(n, start + per):03d}.png"
            made.append(name)
            if name.exists():
                continue
            cell = width // cols
            pages = [doc[i] for i in range(start, min(n, start + per))]
            rows = (len(pages) + cols - 1) // cols
            r0 = pages[0].rect
            cell_h = int(cell * r0.height / r0.width) + 22
            sheet = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, rows * cell_h), False)
            sheet.clear_with(255)
            for k, pg in enumerate(pages):
                pix = pg.get_pixmap(matrix=pymupdf.Matrix(cell / pg.rect.width, cell / pg.rect.width), alpha=False)
                x, y = (k % cols) * cell, (k // cols) * cell_h + 22
                pix.set_origin(x, y)
                sheet.copy(pix, pix.irect)
            # label each cell with its page number by drawing on a PDF page then rasterising is costly;
            # the file name carries the range and cells run left to right, top to bottom
            sheet.save(name)
        doc.close()
    return made


def pages(set_no: str, ref: str, span: str, width: int = 1600) -> list[Path]:
    pdf = book(set_no, ref)
    lo, _, hi = span.partition("-")
    lo, hi = int(lo), int(hi or lo)
    out_dir = BOOKS / set_no / "pages"
    out_dir.mkdir(exist_ok=True)
    doc = pymupdf.open(pdf)
    made = []
    for p in range(lo, min(hi, doc.page_count) + 1):
        pg = doc[p - 1]
        name = out_dir / f"{pdf.stem}-p{p:03d}.png"
        pg.get_pixmap(matrix=pymupdf.Matrix(width / pg.rect.width, width / pg.rect.width), alpha=False).save(name)
        made.append(name)
    doc.close()
    return made


def main():
    a = sys.argv[1:]
    if len(a) == 1:
        for p in sheets(a[0]):
            print(p)
    elif len(a) == 3:
        for p in pages(*a):
            print(p)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
