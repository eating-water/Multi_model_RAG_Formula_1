"""
generate_track_maps.py
======================
Generates circuit track map images for all races in your telemetry dataset
using FastF1 and registers them in a new ChromaDB "circuit_maps" collection.

Run ONCE after render_page_images.py:
    python generate_track_maps.py

Requirements:
    pip install fastf1 matplotlib

How it works:
  1. Uses FastF1 to get the GPS/XY track coordinates for each circuit
  2. Draws a styled track map PNG and saves to page_images/
  3. Registers each map in ChromaDB "circuit_maps" with rich text metadata
     so queries like "show me the Monaco circuit" retrieve the image
"""

import sys
import hashlib
from pathlib import Path

try:
    import fastf1
    import fastf1.plotting
except ImportError:
    sys.exit("pip install fastf1")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.collections import LineCollection
    import numpy as np
except ImportError:
    sys.exit("pip install matplotlib numpy")

try:
    import chromadb
    from sentence_transformers import SentenceTransformer
except ImportError:
    sys.exit("pip install chromadb sentence-transformers")

# ── Config ────────────────────────────────────────────────────────────────────
CHROMA_PATH     = "chroma_db"
COLLECTION_NAME = "circuit_maps"
CACHE_DIR       = "fastf1_cache"
PAGE_IMAGES_DIR = Path("page_images")
EMBED_MODEL     = "all-MiniLM-L6-v2"

# Races in our telemetry — (year, round_number, slug, full_name)
RACES = [
    (2024, 1,  "bahrain",   "Bahrain Grand Prix",        "Bahrain International Circuit"),
    (2024, 8,  "monaco",    "Monaco Grand Prix",          "Circuit de Monaco"),
    (2024, 11, "british",   "British Grand Prix",         "Silverstone Circuit"),
    (2024, 13, "belgian",   "Belgian Grand Prix",         "Circuit de Spa-Francorchamps"),
    (2024, 18, "usgp",      "United States Grand Prix",   "Circuit of the Americas"),
    (2024, 22, "abu",       "Abu Dhabi Grand Prix",       "Yas Marina Circuit"),
]

# Circuit facts for rich retrieval text
CIRCUIT_FACTS = {
    "bahrain":  "Bahrain International Circuit, 5.412km, 15 corners, desert circuit, hot conditions. Known for heavy braking zones into T1 and T4. DRS zones on main straight and back straight.",
    "monaco":   "Circuit de Monaco, 3.337km, 19 corners, street circuit, no DRS effectiveness. Slowest circuit on calendar. Famous Casino Square, Swimming Pool, and Tunnel sections. No overtaking.",
    "british":  "Silverstone Circuit, 5.891km, 18 corners, high-speed British classic. Maggots-Becketts-Chapel complex is one of F1's greatest sequences. Strong winds affect aerodynamic balance.",
    "belgian":  "Circuit de Spa-Francorchamps, 7.004km, 19 corners, longest circuit. Eau Rouge/Raidillon uphill complex iconic. Weather changes rapidly. Long Kemmel Straight for DRS overtaking.",
    "usgp":     "Circuit of the Americas, 5.513km, 20 corners, purpose-built US venue. T1 blind crest is iconic. Esses section in sectors 2-3. Multiple DRS zones.",
    "abu":      "Yas Marina Circuit, 5.281km, 16 corners, night race season finale. Marina and hotel sections. Revised layout since 2021 increases speeds. Multiple DRS zones.",
}


def draw_track_map(session, race_slug: str, full_name: str) -> Path:
    """Draw a circuit track map coloured by speed and save as PNG."""
    PAGE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PAGE_IMAGES_DIR / f"circuit_{race_slug}.png"

    if out_path.exists():
        print(f"  [EXISTS] {out_path.name}")
        return out_path

    try:
        # Get fastest lap telemetry for track map
        lap = session.laps.pick_fastest()
        tel = lap.get_telemetry()

        x = tel["X"].values
        y = tel["Y"].values
        speed = tel["Speed"].values

        # Normalise coords
        x = x - x.mean()
        y = y - y.mean()

        # Create speed-coloured line segments
        points   = np.array([x, y]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)

        fig, ax = plt.subplots(figsize=(10, 8), facecolor="#1a1a2e")
        ax.set_facecolor("#1a1a2e")
        ax.set_aspect("equal")
        ax.axis("off")

        # Track outline (slightly wider, dark)
        ax.plot(x, y, color="#333355", linewidth=14, solid_capstyle="round",
                solid_joinstyle="round", zorder=1)

        # Speed-coloured track
        norm = plt.Normalize(speed.min(), speed.max())
        lc   = LineCollection(segments, cmap="RdYlGn", norm=norm,
                              linewidth=6, zorder=2)
        lc.set_array(speed)
        ax.add_collection(lc)

        # Start/finish marker
        ax.plot(x[0], y[0], "o", color="#ffffff", markersize=10, zorder=3)
        ax.annotate("S/F", (x[0], y[0]), color="white",
                    fontsize=9, ha="center", va="bottom",
                    xytext=(0, 12), textcoords="offset points")

        # Colour bar
        cbar = fig.colorbar(lc, ax=ax, fraction=0.03, pad=0.02,
                             orientation="vertical")
        cbar.set_label("Speed (km/h)", color="white", fontsize=10)
        cbar.ax.yaxis.set_tick_params(color="white")
        plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

        # Title
        ax.set_title(full_name, color="white", fontsize=14,
                     fontweight="bold", pad=12)

        plt.tight_layout()
        fig.savefig(out_path, dpi=120, bbox_inches="tight",
                    facecolor="#1a1a2e")
        plt.close(fig)
        print(f"  [SAVED] {out_path.name}")
        return out_path

    except Exception as e:
        print(f"  [WARN] Could not draw track map for {race_slug}: {e}")
        # Fallback: plain coordinate plot
        try:
            lap = session.laps.pick_fastest()
            pos = lap.get_pos_data()
            fig, ax = plt.subplots(figsize=(8, 6), facecolor="#1a1a2e")
            ax.set_facecolor("#1a1a2e")
            ax.plot(pos["X"], pos["Y"], color="#e10600", linewidth=3)
            ax.axis("off")
            ax.set_title(full_name, color="white", fontsize=12, fontweight="bold")
            plt.tight_layout()
            fig.savefig(out_path, dpi=120, bbox_inches="tight", facecolor="#1a1a2e")
            plt.close(fig)
            print(f"  [SAVED fallback] {out_path.name}")
            return out_path
        except Exception as e2:
            print(f"  [SKIP] {race_slug}: {e2}")
            return None


def main():
    fastf1.Cache.enable_cache(CACHE_DIR)

    embedder  = SentenceTransformer(EMBED_MODEL)
    db_client = chromadb.PersistentClient(path=CHROMA_PATH)

    # Drop and recreate so re-runs are clean
    try:
        db_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = db_client.create_collection(COLLECTION_NAME)

    print("=" * 60)
    print("  GENERATE CIRCUIT TRACK MAPS")
    print("=" * 60)

    ids, docs, metas, embeds = [], [], [], []

    for year, rnd, slug, full_name, circuit_name in RACES:
        print(f"\n[{slug}] Loading {full_name} ...")
        try:
            session = fastf1.get_session(year, rnd, "R")
            session.load(telemetry=True, laps=True, weather=False)
        except Exception as e:
            print(f"  [SKIP] Could not load session: {e}")
            continue

        img_path = draw_track_map(session, slug, full_name)
        if img_path is None:
            continue

        # Build rich text document for retrieval
        facts = CIRCUIT_FACTS.get(slug, "")
        doc = (
            f"Circuit Track Map: {full_name}\n"
            f"Circuit: {circuit_name}\n"
            f"Race slug: {slug}\n"
            f"Season: {year}\n"
            f"Track map shows car speed coloured by GPS coordinates — "
            f"green = high speed, red = low speed / braking zones.\n"
            f"{facts}"
        )

        doc_id = hashlib.md5(f"circuit_map_{slug}".encode()).hexdigest()[:12]
        ids.append(doc_id)
        docs.append(doc)
        metas.append({
            "source_type":    "circuit_map",
            "filename":       f"circuit_{slug}.png",
            "race":           slug,
            "full_name":      full_name,
            "circuit_name":   circuit_name,
            "page_image_path": str(img_path),
        })

    if ids:
        embs = embedder.encode(docs, show_progress_bar=True).tolist()
        collection.add(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
        print(f"\nOK {len(ids)} circuit maps indexed in ChromaDB collection '{COLLECTION_NAME}'")
    else:
        print("\nNo maps generated.")

    print("\n" + "=" * 60)
    print("  DONE")
    print("=" * 60)


if __name__ == "__main__":
    main()
