"""
ingest.py  —  MM-RAG ingestion pipeline
Fixes addressed:
  Bug 1 — Indexes all 4 source types: regulations PDFs, telemetry CSVs,
           stewards-decision PDFs, technical-drawing PDFs
  Bug 2 — Uses pdfplumber for table extraction + page-image summarisation
           via Groq Vision (llama-4-scout) so dimension tables/diagrams captured.
           Uses the same GROQ_API_KEY as the main pipeline — no extra account.
  Bug 5 — Stores source_type + doc_id metadata on every chunk for
           later per-collection routing and cross-encoder reranking
"""

import os
import re
import sys
import json
import time
import hashlib
from pathlib import Path

import io
import chromadb
import pandas as pd
import pdfplumber
from PIL import Image
from groq import Groq
from sentence_transformers import SentenceTransformer

# ── Configuration ────────────────────────────────────────────────────────────

DATA_DIR        = Path("data")
REGS_DIR        = DATA_DIR / "regulations"
TELEMETRY_DIR   = DATA_DIR / "telemetry_csvs"
STEWARDS_DIR    = DATA_DIR / "stewards_decisions"
DRAWINGS_DIR    = DATA_DIR / "technical_drawings"
CHROMA_PATH     = "chroma_db"
PAGE_IMAGES_DIR = Path("page_images")   # rendered PDF page PNGs saved here

EMBED_MODEL     = "all-MiniLM-L6-v2"
# Groq vision model — uses your existing GROQ_API_KEY, no new account needed
VISION_MODEL    = "meta-llama/llama-4-scout-17b-16e-instruct"
CHUNK_SIZE      = 800
CHUNK_OVERLAP   = 150

GROQ_API_KEY    = os.environ.get("GROQ_API_KEY", "").strip()

# Collections — one per source type so Bug 3 query router can target them
COLLECTION_REGS      = "regulations"
COLLECTION_TELEMETRY = "telemetry"
COLLECTION_STEWARDS  = "stewards"
COLLECTION_DRAWINGS  = "drawings"

# ── Helpers ──────────────────────────────────────────────────────────────────

embedder = SentenceTransformer(EMBED_MODEL)


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks on word boundaries."""
    words = text.split()
    chunks, buf, buf_len = [], [], 0
    for word in words:
        buf.append(word)
        buf_len += len(word) + 1
        if buf_len >= size:
            chunks.append(" ".join(buf))
            # keep last `overlap` chars worth of words for next chunk
            keep, kept = [], 0
            for w in reversed(buf):
                kept += len(w) + 1
                keep.insert(0, w)
                if kept >= overlap:
                    break
            buf, buf_len = keep, kept
    if buf:
        chunks.append(" ".join(buf))
    return chunks


def stable_id(source: str, index: int) -> str:
    h = hashlib.md5(f"{source}:{index}".encode()).hexdigest()[:8]
    return f"{Path(source).stem}_{index}_{h}"


def embed(texts: list[str]) -> list[list[float]]:
    return embedder.encode(texts, show_progress_bar=False).tolist()


# ── Vision summariser — uses Groq (no separate API key needed) ───────────────

def summarise_page_image(image: Image.Image, context: str = "") -> str:
    """
    Send a PDF page rendered as an image to a Groq vision model and get a
    structured text summary of all numbers, tables, and technical specs.

    Uses GROQ_API_KEY (same key already required for generation) so no
    additional account or key is needed.

    Groq vision model used: meta-llama/llama-4-scout-17b-16e-instruct
    — supports image input, free on the Groq free tier.

    Falls back gracefully with a warning if the key is missing or the
    call fails (ingest continues without the vision pass for that page).
    """
    if not GROQ_API_KEY:
        print("  [Vision] Skipping — GROQ_API_KEY not set")
        return ""

    # Convert PIL image → JPEG bytes → base64 string
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=85)
    b64 = __import__("base64").b64encode(buf.getvalue()).decode()

    prompt = (
        "You are an F1 technical analyst reading a page from an FIA regulation "
        "or technical drawing document. "
        "Extract ALL numerical values, dimensions, table data, article numbers, "
        "and technical specifications visible on this page. "
        "Preserve every number exactly as shown. "
        "Format your response as structured plain text — "
        "use headings for sections, and list every measurement on its own line. "
        f"Additional context about this page: {context}"
    )

    try:
        client = Groq(api_key=GROQ_API_KEY)
        response = client.chat.completions.create(
            model=VISION_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            max_tokens=1024,
            temperature=0.1,
        )
        return response.choices[0].message.content.strip()

    except Exception as e:
        msg = str(e)
        # Parse wait time directly from Groq's rate-limit message, e.g.
        # "Please try again in 4m43.0s"  or  "Please try again in 30s"
        wait_match = re.search(r"try again in\s+((?:(\d+)m)?(\d+(?:\.\d+)?)s)", msg)
        if "rate_limit_exceeded" in msg and wait_match:
            minutes = int(wait_match.group(2) or 0)
            seconds = float(wait_match.group(3) or 0)
            total_wait = int(minutes * 60 + seconds) + 5  # +5s buffer
            print(f"  [Vision] Rate limit hit — waiting {total_wait}s then retrying…")
            time.sleep(total_wait)
            # Retry once after the wait
            try:
                client2 = Groq(api_key=GROQ_API_KEY)
                resp2 = client2.chat.completions.create(
                    model=VISION_MODEL,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                            {"type": "text", "text": prompt},
                        ],
                    }],
                    max_tokens=1024,
                    temperature=0.1,
                )
                return resp2.choices[0].message.content.strip()
            except Exception as e2:
                print(f"  [Vision] Retry also failed: {e2}")
                return ""
        print(f"  [Vision] Warning on page ({context}): {e}")
        return ""


def page_is_data_heavy(page) -> bool:
    """Heuristic: if text is sparse but the page has tables/drawings, use vision."""
    text = page.extract_text() or ""
    tables = page.extract_tables()
    has_tables = bool(tables and any(tables))
    short_text = len(text.strip()) < 300
    return has_tables or short_text




def save_page_image(pil_img, pdf_name: str, page_num: int) -> str:
    """Save a rendered PDF page as PNG. Returns path stored in ChromaDB metadata
    so the Streamlit UI can display the actual diagram when a chunk is retrieved.
    Skips saving if the file already exists (re-ingest safe)."""
    PAGE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    stem     = Path(pdf_name).stem
    out_path = PAGE_IMAGES_DIR / f"{stem}_p{page_num:04d}.png"
    if not out_path.exists():
        pil_img.convert("RGB").save(out_path, format="PNG", optimize=True)
    return str(out_path)

# ── Source-type ingestors ─────────────────────────────────────────────────────

def ingest_regulation_pdf(path: Path, collection) -> int:
    """
    Bug 2 fix: use pdfplumber for table-aware extraction.
    Pages that are data-heavy (dimension tables, diagrams) are also
    sent to Groq Vision to capture content that text extraction misses.
    """
    print(f"  [Regs] {path.name}")
    ids, docs, metas, embeds = [], [], [], []

    with pdfplumber.open(path) as pdf:
        for page_num, page in enumerate(pdf.pages, 1):
            chunks_for_page = []

            # 1. Standard text extraction
            text = page.extract_text() or ""

            # 2. Table extraction — join cells with | separator
            tables = page.extract_tables() or []
            for table in tables:
                table_text = "\n".join(
                    " | ".join(str(cell or "").strip() for cell in row)
                    for row in table if row
                )
                if table_text.strip():
                    text += "\n\n[TABLE]\n" + table_text + "\n[/TABLE]"

            # 3. Vision pass for data-heavy pages (Bug 2)
            page_image_path = ""
            if page_is_data_heavy(page):
                pil_img = page.to_image(resolution=150).original
                # Save the rendered page so the UI can display it alongside the answer
                page_image_path = save_page_image(pil_img, path.name, page_num)
                vision_summary = summarise_page_image(
                    pil_img,
                    context=f"Page {page_num} of {path.name}"
                )
                if vision_summary:
                    text += "\n\n[VISION SUMMARY]\n" + vision_summary + "\n[/VISION SUMMARY]"

            if text.strip():
                chunks_for_page = chunk_text(text)

            for i, chunk in enumerate(chunks_for_page):
                doc_id = stable_id(str(path), page_num * 100 + i)
                ids.append(doc_id)
                docs.append(chunk)
                metas.append({
                    "source_type": "regulation",
                    "filename": path.name,
                    "page": page_num,
                    "chunk_index": i,
                    "page_image_path": page_image_path,   # "" for text-only pages
                })

    if ids:
        _upsert_batch(collection, ids, docs, metas)
    return len(ids)


def ingest_stewards_pdf(path: Path, collection) -> int:
    """Stewards decisions — same table-aware extraction, tagged source_type=stewards."""
    print(f"  [Stewards] {path.name}")
    ids, docs, metas = [], [], []

    with pdfplumber.open(path) as pdf:
        for page_num, page in enumerate(pdf.pages, 1):
            text = page.extract_text() or ""
            tables = page.extract_tables() or []
            for table in tables:
                table_text = "\n".join(
                    " | ".join(str(cell or "").strip() for cell in row)
                    for row in table if row
                )
                if table_text.strip():
                    text += "\n\n[TABLE]\n" + table_text + "\n[/TABLE]"

            for i, chunk in enumerate(chunk_text(text)):
                doc_id = stable_id(str(path), page_num * 100 + i)
                ids.append(doc_id)
                docs.append(chunk)
                metas.append({
                    "source_type": "stewards",
                    "filename": path.name,
                    "page": page_num,
                    "chunk_index": i,
                })

    if ids:
        _upsert_batch(collection, ids, docs, metas)
    return len(ids)


def ingest_drawing_pdf(path: Path, collection) -> int:
    """
    Technical drawings — every page is image-summarised by Groq Vision
    because the content is almost entirely graphical.
    """
    print(f"  [Drawings] {path.name}")
    ids, docs, metas = [], [], []

    with pdfplumber.open(path) as pdf:
        for page_num, page in enumerate(pdf.pages, 1):
            pil_img = page.to_image(resolution=150).original
            # Save every drawing page — they are entirely graphical so the UI
            # should always show the image alongside the retrieved text
            page_image_path = save_page_image(pil_img, path.name, page_num)
            vision_text = summarise_page_image(
                pil_img,
                context=f"Technical drawing page {page_num} of {path.name}"
            )
            # Also grab any embedded text
            raw_text = (page.extract_text() or "").strip()
            combined = "\n\n".join(filter(None, [raw_text, vision_text]))

            for i, chunk in enumerate(chunk_text(combined)):
                doc_id = stable_id(str(path), page_num * 100 + i)
                ids.append(doc_id)
                docs.append(chunk)
                metas.append({
                    "source_type": "drawing",
                    "filename": path.name,
                    "page": page_num,
                    "chunk_index": i,
                    "page_image_path": page_image_path,   # always set for drawings
                })

    if ids:
        _upsert_batch(collection, ids, docs, metas)
    return len(ids)


def ingest_telemetry_csv(path: Path, collection) -> int:
    """
    Bug 1 fix: ingest telemetry CSV data.

    Two strategies depending on file type:
    • *_laps.csv / *_results.csv  — each row becomes a self-contained
      text document with all fields labelled.
    • *_telemetry.csv             — dense time-series; group by driver
      and summarise statistics rather than indexing every row.
    """
    print(f"  [Telemetry] {path.name}")
    ids, docs, metas = [], [], []

    try:
        df = pd.read_csv(path)
    except Exception as e:
        print(f"    Warning: could not read {path.name}: {e}")
        return 0

    # Extract race + driver info from filename
    # e.g. 2024_bahrain_VER_fastest_lap_telemetry.csv
    parts = path.stem.split("_")
    year  = parts[0] if parts else "unknown"
    race  = parts[1] if len(parts) > 1 else "unknown"
    driver = parts[2] if len(parts) > 2 and len(parts[2]) == 3 else "all"

    is_telemetry = "telemetry" in path.stem
    is_results   = "results" in path.stem

    if is_telemetry:
        # Summarise the telemetry trace rather than indexing every row
        doc = _summarise_telemetry(df, driver, race, year, path.name)
        doc_id = stable_id(str(path), 0)
        ids.append(doc_id)
        docs.append(doc)
        metas.append({
            "source_type": "telemetry",
            "filename": path.name,
            "year": year,
            "race": race,
            "driver": driver,
            "data_kind": "fastest_lap_telemetry",
        })

    elif is_results:
        # One document per driver row
        for row_idx, row in df.iterrows():
            doc = f"Race result — {year} {race.title()} GP\n"
            doc += "\n".join(f"{col}: {row[col]}" for col in df.columns)
            doc_id = stable_id(str(path), int(row_idx))
            ids.append(doc_id)
            docs.append(doc)
            metas.append({
                "source_type": "telemetry",
                "filename": path.name,
                "year": year,
                "race": race,
                "driver": str(row.get("Driver", row.get("Abbreviation", "UNK"))),
                "data_kind": "race_result",
            })

    else:
        # Lap-by-lap data — one doc per driver's session
        driver_col = next((c for c in df.columns if c.lower() in ("driver", "abbreviation")), None)
        if driver_col:
            for drv, grp in df.groupby(driver_col):
                doc = _summarise_lap_data(grp, str(drv), race, year, path.name)
                doc_id = stable_id(str(path), hash(str(drv)) & 0xFFFF)
                ids.append(doc_id)
                docs.append(doc)
                metas.append({
                    "source_type": "telemetry",
                    "filename": path.name,
                    "year": year,
                    "race": race,
                    "driver": str(drv),
                    "data_kind": "lap_data",
                })
        else:
            # Flat — chunk as text
            text = df.to_string(index=False)
            for i, chunk in enumerate(chunk_text(text)):
                doc_id = stable_id(str(path), i)
                ids.append(doc_id)
                docs.append(chunk)
                metas.append({
                    "source_type": "telemetry",
                    "filename": path.name,
                    "year": year,
                    "race": race,
                    "driver": driver,
                    "data_kind": "laps",
                })

    if ids:
        _upsert_batch(collection, ids, docs, metas)
    return len(ids)


def _summarise_telemetry(df: pd.DataFrame, driver: str, race: str, year: str, filename: str) -> str:
    """Create a rich text summary of a fastest-lap telemetry trace."""
    lines = [f"Fastest lap telemetry — {year} {race.title()} GP — Driver: {driver}"]
    lines.append(f"Source file: {filename}")
    lines.append(f"Total telemetry samples: {len(df)}")

    for col in df.columns:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            lines.append(
                f"{col}: min={series.min():.3f}, max={series.max():.3f}, "
                f"mean={series.mean():.3f}, std={series.std():.3f}"
            )
        else:
            unique_vals = series.dropna().unique()
            lines.append(f"{col}: {', '.join(str(v) for v in unique_vals[:10])}")

    # Fastest lap time if present
    for time_col in ("LapTime", "lap_time", "Time"):
        if time_col in df.columns:
            try:
                ft = pd.to_timedelta(df[time_col].dropna()).min()
                lines.append(f"Fastest lap time recorded: {ft}")
            except Exception:
                pass
            break

    # Top speed
    for spd_col in ("Speed", "speed", "SpeedI1", "SpeedFL"):
        if spd_col in df.columns:
            lines.append(f"Top speed ({spd_col}): {df[spd_col].max():.1f} km/h")
            break

    return "\n".join(lines)


def _summarise_lap_data(grp: pd.DataFrame, driver: str, race: str, year: str, filename: str) -> str:
    lines = [f"Lap data — {year} {race.title()} GP — Driver: {driver}"]
    lines.append(f"Total laps: {len(grp)}")

    for time_col in ("LapTime", "lap_time", "Time"):
        if time_col in grp.columns:
            try:
                times = pd.to_timedelta(grp[time_col].dropna())
                lines.append(f"Fastest lap: {times.min()}, Average lap: {times.mean()}")
            except Exception:
                numeric = pd.to_numeric(grp[time_col], errors="coerce").dropna()
                if not numeric.empty:
                    lines.append(f"Fastest lap: {numeric.min():.3f}s, Average: {numeric.mean():.3f}s")
            break

    for col in grp.columns:
        if col.lower() in ("compound", "tyre", "tire"):
            lines.append(f"Compounds used: {grp[col].value_counts().to_dict()}")

    lines.append("\nAll rows (selected columns):")
    keep_cols = [c for c in grp.columns if c.lower() not in ("driverid",)][:8]
    lines.append(grp[keep_cols].to_string(index=False))

    return "\n".join(lines)


# ── Chroma upsert helper ──────────────────────────────────────────────────────

def _upsert_batch(collection, ids, docs, metas, batch_size=100):
    for i in range(0, len(ids), batch_size):
        b_ids   = ids[i:i+batch_size]
        b_docs  = docs[i:i+batch_size]
        b_metas = metas[i:i+batch_size]
        b_embs  = embed(b_docs)
        collection.upsert(
            ids=b_ids,
            documents=b_docs,
            metadatas=b_metas,
            embeddings=b_embs,
        )


# ── Main ──────────────────────────────────────────────────────────────────────

VALID_SOURCES = ("regulations", "telemetry", "stewards", "drawings")


def main():
    # Parse optional --only flag
    # Usage: python ingest.py --only drawings
    #        python ingest.py --only regulations stewards
    #        python ingest.py               (runs all four)
    only: set[str] = set()
    args = sys.argv[1:]
    if "--only" in args:
        idx = args.index("--only")
        targets = args[idx + 1:]
        for t in targets:
            if t not in VALID_SOURCES:
                print(f"[ERROR] Unknown source '{t}'. Valid: {VALID_SOURCES}")
                sys.exit(1)
            only.add(t)

    run_all = not only

    print("=" * 70)
    print("  MM-RAG INGESTION")
    if only:
        print(f"  Mode: --only {' '.join(sorted(only))}")
    else:
        print("  Mode: all sources")
    print("=" * 70)

    client = chromadb.PersistentClient(path=CHROMA_PATH)

    col_regs      = client.get_or_create_collection(COLLECTION_REGS)
    col_telemetry = client.get_or_create_collection(COLLECTION_TELEMETRY)
    col_stewards  = client.get_or_create_collection(COLLECTION_STEWARDS)
    col_drawings  = client.get_or_create_collection(COLLECTION_DRAWINGS)

    totals = {"regulations": 0, "telemetry": 0, "stewards": 0, "drawings": 0}

    if (run_all or "regulations" in only) and REGS_DIR.exists():
        print("\n[regulations] Ingesting regulations PDFs …")
        for pdf in sorted(REGS_DIR.glob("*.pdf")):
            totals["regulations"] += ingest_regulation_pdf(pdf, col_regs)

    if (run_all or "telemetry" in only) and TELEMETRY_DIR.exists():
        print("\n[telemetry] Ingesting telemetry CSVs …")
        for csv in sorted(TELEMETRY_DIR.glob("*.csv")):
            totals["telemetry"] += ingest_telemetry_csv(csv, col_telemetry)

    if (run_all or "stewards" in only) and STEWARDS_DIR.exists():
        print("\n[stewards] Ingesting stewards decision PDFs …")
        for pdf in sorted(STEWARDS_DIR.glob("*.pdf")):
            totals["stewards"] += ingest_stewards_pdf(pdf, col_stewards)

    if (run_all or "drawings" in only) and DRAWINGS_DIR.exists():
        print("\n[drawings] Ingesting technical drawing PDFs …")
        # Clear the drawings collection first so we don't double-index
        # pages that were partially done before the rate limit hit
        if only == {"drawings"}:
            print("  Clearing existing drawings collection for clean re-index …")
            client.delete_collection(COLLECTION_DRAWINGS)
            col_drawings = client.get_or_create_collection(COLLECTION_DRAWINGS)
        for pdf in sorted(DRAWINGS_DIR.glob("*.pdf")):
            totals["drawings"] += ingest_drawing_pdf(pdf, col_drawings)

    print("\n" + "=" * 70)
    print("  INGESTION COMPLETE")
    print("=" * 70)
    for src, count in totals.items():
        status = "(skipped)" if (only and src not in only) else ""
        print(f"  {src:20s}: {count:5d} chunks  {status}")
    print(f"  {'TOTAL (this run)':20s}: {sum(totals.values()):5d} chunks")
    print("=" * 70)

    # Load existing manifest and merge so we don't wipe previous counts
    manifest_path = "ingest_manifest.json"
    try:
        with open(manifest_path) as f:
            existing = json.load(f)
    except FileNotFoundError:
        existing = {}

    for src, count in totals.items():
        if count > 0:
            existing[src] = count

    with open(manifest_path, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"\nManifest updated: {manifest_path}")
    print(json.dumps(existing, indent=2))


if __name__ == "__main__":
    main()
