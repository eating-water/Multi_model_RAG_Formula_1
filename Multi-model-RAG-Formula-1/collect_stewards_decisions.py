"""
collect_stewards_decisions.py
==============================
Downloads FIA stewards decision PDFs for the 2024 F1 season.
Source: FIA official document server (public, no auth required)

Run: python collect_stewards_decisions.py
Output: ./data/stewards_decisions/*.pdf
"""

import os
import time
import requests
from pathlib import Path
from urllib.parse import quote

OUTPUT_DIR = Path("./data/stewards_decisions")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# FIA base URL for decision documents
FIA_BASE = "https://www.fia.com/sites/default/files/decision-document/"

# Known stewards decisions from the 2024 F1 season
# Format: (filename_on_fia_server, local_save_name)
DECISIONS_2024 = [
    # Belgian GP - Russell DSQ (weight)
    ("2024 Belgian Grand Prix - Infringement - Car 63 - Technical non-compliance (Weight).pdf",
     "2024_belgian_gp_car63_weight_dsq.pdf"),

    # Italian GP - Ricciardo pit stop penalty
    ("2024 Italian Grand Prix - Infringement - Car 3 - Failing to serve time penalty correctly.pdf",
     "2024_italian_gp_car3_pit_penalty.pdf"),

    # US GP - Magnussen track limits
    ("2024 United States Grand Prix - Decision - Car 20 - Alleged leaving the track and gaining an advantage.pdf",
     "2024_usgp_car20_track_limits.pdf"),

    # US GP qualifying SC times
    ("2024 United States Grand Prix - Decision - Qualifying SC2-SC1 Times.pdf",
     "2024_usgp_qualifying_sc_times.pdf"),

    # Mexico - Entry list (useful for driver/team mapping)
    ("2024 Mexico City Grand Prix - Entry List.pdf",
     "2024_mexico_gp_entry_list.pdf"),

    # Spain P1 Classification
    ("2024 Spanish Grand Prix - P1 Classification.pdf",
     "2024_spanish_gp_p1_classification.pdf"),
]

# Additional known penalty decisions (pattern-based)
EXTRA_DECISIONS = [
    ("2024 Monaco Grand Prix - Infringement - Car 44 - Unsafe release.pdf",
     "2024_monaco_gp_car44_unsafe_release.pdf"),
    ("2024 British Grand Prix - Infringement - Car 1 - Collision with Car 44.pdf",
     "2024_british_gp_car1_collision.pdf"),
    ("2024 Hungarian Grand Prix - Infringement - Car 4 - Causing a collision.pdf",
     "2024_hungarian_gp_car4_collision.pdf"),
    ("2024 Singapore Grand Prix - Infringement - Car 55 - Speeding in the pit lane.pdf",
     "2024_singapore_gp_car55_pit_speeding.pdf"),
    ("2024 Japanese Grand Prix - Infringement - Car 1 - Breach of Article 33.3.pdf",
     "2024_japanese_gp_car1_track_limits.pdf"),
    ("2024 Abu Dhabi Grand Prix - Infringement - Car 4 - Collision with Car 63.pdf",
     "2024_abu_dhabi_gp_car4_collision.pdf"),
]

ALL_DECISIONS = DECISIONS_2024 + EXTRA_DECISIONS


def download_pdf(url: str, save_path: Path, session: requests.Session) -> bool:
    """Download a PDF from the FIA server."""
    try:
        resp = session.get(url, timeout=20, allow_redirects=True)
        if resp.status_code == 200 and b'%PDF' in resp.content[:8]:
            save_path.write_bytes(resp.content)
            print(f"  OK  {save_path.name} ({len(resp.content)//1024} KB)")
            return True
        else:
            print(f"  SKIP {save_path.name} (HTTP {resp.status_code} or not a PDF)")
            return False
    except Exception as e:
        print(f"  ERR  {save_path.name}: {e}")
        return False


def main():
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (research project; F1 RAG pipeline)"
    })

    print(f"\nDownloading FIA stewards decisions -> {OUTPUT_DIR}\n")
    ok, skip = 0, 0

    for fia_name, local_name in ALL_DECISIONS:
        save_path = OUTPUT_DIR / local_name
        if save_path.exists():
            print(f"  EXISTS {local_name}")
            ok += 1
            continue

        # FIA uses URL-encoded filenames
        url = FIA_BASE + quote(fia_name)
        success = download_pdf(url, save_path, session)
        if success:
            ok += 1
        else:
            skip += 1
        time.sleep(0.5)   # be polite to FIA servers

    print(f"\nDone: {ok} downloaded/cached, {skip} not found")
    print(f"Files in {OUTPUT_DIR}:")
    for f in sorted(OUTPUT_DIR.glob("*.pdf")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
