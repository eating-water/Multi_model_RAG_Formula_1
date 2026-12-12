"""
render_page_images.py
=====================
Renders all PDF pages that have page_image_path set in ChromaDB
but whose PNG files don't exist on disk yet.

Run ONCE before starting the app:
    python render_page_images.py

No API calls — just renders pages from your existing PDFs using pdfplumber.
This fixes the issue where vision summaries exist in ChromaDB but the
PNG files were never saved because the old ingest ran before save_page_image
was added.
"""

import sqlite3
import sys
from pathlib import Path
from collections import defaultdict

try:
    import pdfplumber
except ImportError:
    sys.exit("pip install pdfplumber")

try:
    from PIL import Image
except ImportError:
    sys.exit("pip install Pillow")

# ── Config ────────────────────────────────────────────────────────────────────
CHROMA_SQLITE   = Path("chroma_db/chroma.sqlite3")
PDF_SEARCH_DIRS = [
    Path("data/regulations"),
    Path("data/technical_drawings"),
    Path("data/stewards_decisions"),
]
PAGE_IMAGES_DIR = Path("page_images")
RENDER_DPI      = 150   # matches what ingest.py used


def get_required_pages() -> dict:
    """
    Read ChromaDB and return {pdf_filename: set(page_numbers)}
    for all pages that have a non-empty page_image_path but
    whose PNG doesn't exist yet.
    """
    if not CHROMA_SQLITE.exists():
        sys.exit(f"ChromaDB not found at {CHROMA_SQLITE}. Run from your MM_RAG folder.")

    con = sqlite3.connect(str(CHROMA_SQLITE))
    cur = con.cursor()

    cur.execute("""
        SELECT DISTINCT
            em_img.string_value  AS img_path,
            em_fn.string_value   AS filename,
            em_pg.int_value      AS page_num
        FROM embedding_metadata em_img
        JOIN embedding_metadata em_fn ON em_img.id = em_fn.id
        JOIN embedding_metadata em_pg ON em_img.id = em_pg.id
        WHERE em_img.key = 'page_image_path'
        AND   em_fn.key  = 'filename'
        AND   em_pg.key  = 'page'
        AND   em_img.string_value != ''
        ORDER BY em_fn.string_value, em_pg.int_value
    """)
    rows = cur.fetchall()
    con.close()

    needed = defaultdict(set)
    for img_path, filename, page_num in rows:
        png = Path(img_path)
        if not png.exists():
            needed[filename].add(page_num)

    return dict(needed)


def find_pdf(filename: str) -> Path | None:
    """Search all PDF dirs for a given filename."""
    for d in PDF_SEARCH_DIRS:
        p = d / filename
        if p.exists():
            return p
    return None


def render_pages(pdf_path: Path, pages: set) -> int:
    """Render specific pages from a PDF and save as PNGs."""
    PAGE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    stem    = pdf_path.stem
    saved   = 0

    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        for page_num in sorted(pages):
            if page_num < 1 or page_num > total_pages:
                print(f"    [WARN] p.{page_num} out of range (doc has {total_pages} pages)")
                continue

            out_path = PAGE_IMAGES_DIR / f"{stem}_p{page_num:04d}.png"
            if out_path.exists():
                saved += 1
                continue

            page    = pdf.pages[page_num - 1]   # pdfplumber is 0-indexed
            pil_img = page.to_image(resolution=RENDER_DPI).original
            pil_img.convert("RGB").save(out_path, format="PNG", optimize=True)
            saved += 1

    return saved


def main():
    print("=" * 60)
    print("  RENDER PAGE IMAGES")
    print("=" * 60)

    needed = get_required_pages()

    if not needed:
        print("\nAll page images already exist. Nothing to do.")
        return

    total_pages = sum(len(v) for v in needed.values())
    print(f"\nNeed to render {total_pages} pages across {len(needed)} PDFs\n")

    total_saved = 0
    for filename, pages in sorted(needed.items()):
        pdf_path = find_pdf(filename)
        if pdf_path is None:
            print(f"  [SKIP] {filename} — PDF not found in search dirs")
            continue

        print(f"  Rendering {len(pages)} pages from {filename} ...")
        n = render_pages(pdf_path, pages)
        total_saved += n
        print(f"    OK {n} images saved")

    print(f"\n{'='*60}")
    print(f"  DONE — {total_saved} images saved to {PAGE_IMAGES_DIR}/")
    print(f"{'='*60}")
    print("\nYou can now run: streamlit run streamlit_app.py")


if __name__ == "__main__":
    main()
