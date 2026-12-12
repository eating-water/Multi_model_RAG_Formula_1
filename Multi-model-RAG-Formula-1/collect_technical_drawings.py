"""
collect_technical_drawings.py
==============================
NOTE: Genuine F1 technical drawings (actual team CAD/engineering documents)
are NOT publicly available — they are highly confidential IP.

What IS publicly available and useful for this project:
  1. FIA regulation diagrams embedded in the technical regs PDFs
     (car geometry envelopes, zone definitions, reference planes)
     -> Already captured when you ingest the tech_regs PDFs!

  2. FIA homologation diagrams from the regulations appendices

  3. Research/academic F1 aerodynamics papers with diagrams

This script fetches the FIA technical regulation appendix PDFs that contain
official geometry/zone diagrams — the closest thing to "official drawings".

Run: python collect_technical_drawings.py
Output: ./data/technical_drawings/*.pdf
"""

import time
import requests
from pathlib import Path
from urllib.parse import quote

OUTPUT_DIR = Path("./data/technical_drawings")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FIA_BASE = "https://www.fia.com/sites/default/files/"

# FIA documents that contain actual technical diagrams
DRAWING_SOURCES = [
    # Driving Standards Guidelines (has corner diagrams, overtaking zones)
    ("f1_driving_standards_guidelines_version_4.1_feb_20_2025.pdf",
     "2025_driving_standards_guidelines_with_diagrams.pdf",
     FIA_BASE),

    # 2026 Technical Regs (contains zone diagrams, reference plane drawings)
    # These are already in your regulations folder, so we skip re-downloading
    # and instead note which pages contain diagrams
]

# Academic papers with F1 technical diagrams (open access)
ACADEMIC_SOURCES = [
    ("https://www.ijert.org/research/design-of-formula-one-racing-car-IJERTV4IS040962.pdf",
     "f1_car_design_aerodynamics_cad_diagrams.pdf"),
]


def download(url: str, save_path: Path, session: requests.Session) -> bool:
    try:
        r = session.get(url, timeout=30, allow_redirects=True)
        if r.status_code == 200 and len(r.content) > 10000:
            save_path.write_bytes(r.content)
            print(f"  OK  {save_path.name} ({len(r.content)//1024} KB)")
            return True
        print(f"  SKIP {save_path.name} (HTTP {r.status_code})")
        return False
    except Exception as e:
        print(f"  ERR  {save_path.name}: {e}")
        return False


def main():
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0 (research; F1 RAG project)"

    print(f"\nFetching technical diagram sources -> {OUTPUT_DIR}\n")

    # FIA docs with diagrams
    for filename, local_name, base in DRAWING_SOURCES:
        path = OUTPUT_DIR / local_name
        if path.exists():
            print(f"  EXISTS {local_name}")
            continue
        url = base + quote(filename)
        download(url, path, session)
        time.sleep(0.5)

    # Academic papers
    for url, local_name in ACADEMIC_SOURCES:
        path = OUTPUT_DIR / local_name
        if path.exists():
            print(f"  EXISTS {local_name}")
            continue
        download(url, path, session)
        time.sleep(0.5)

    # Write a note file explaining what's in this folder
    note = OUTPUT_DIR / "README.txt"
    note.write_text("""technical_drawings/ — Contents & Sources
==========================================

FILES IN THIS FOLDER:
- 2025_driving_standards_guidelines_with_diagrams.pdf
  Source: FIA official (fia.com)
  Contains: Corner diagrams, overtaking zone illustrations, track limit definitions
  Useful for: Grounding stewards decisions in visual rule context

- f1_car_design_aerodynamics_cad_diagrams.pdf
  Source: IJERT open-access academic paper
  Contains: Front wing, rear wing, wheel CAD views with NACA profiles

IMPORTANT NOTE ON ACTUAL TEAM DRAWINGS:
Real F1 team CAD drawings are strictly confidential IP — never published.
The FIA technical regulations PDFs (already in data/regulations/) contain:
  - Article 3: Car body geometry envelope diagrams
  - Article 10: Wing zone diagrams
  - Article 15: Cockpit/survival cell cross-sections
  - Appendix diagrams with reference plane definitions

For the Multimodal RAG pipeline, these regulation diagram pages ARE the
"technical_drawings" data — they are processed by the Vision LLM (Gemini)
in the full pipeline to extract structured descriptions of the geometries.
""")
    print(f"\n  CREATED README.txt")

    print(f"\nDone. Files in {OUTPUT_DIR}:")
    for f in sorted(OUTPUT_DIR.iterdir()):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
