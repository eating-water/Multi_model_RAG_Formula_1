"""
collect_telemetry_csvs.py
==========================
Downloads F1 telemetry data for key 2024 races using the FastF1 library.
FastF1 pulls from the official F1 livetiming API (free, no key needed).

Run: python collect_telemetry_csvs.py

Output: ./data/telemetry_csvs/
  - {race}_{driver}_lap_telemetry.csv   <- speed, throttle, brake, DRS, RPM etc.
  - {race}_laps.csv                     <- all lap times for all drivers
  - {race}_results.csv                  <- race results/standings

Columns in telemetry CSV:
  Time, RPM, Speed, nGear, Throttle, Brake, DRS, Distance,
  X, Y, Z (track position), SessionTime, Driver
"""

import fastf1
import pandas as pd
from pathlib import Path

OUTPUT_DIR = Path("./data/telemetry_csvs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR  = Path("./fastf1_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

fastf1.Cache.enable_cache(str(CACHE_DIR))

# Races to collect: (year, round_number, race_name_slug)
# Chosen for variety: different circuit types, notable incidents
RACES = [
    (2024, 1,  "bahrain"),        # Season opener
    (2024, 8,  "monaco"),         # Street circuit
    (2024, 11, "british"),        # Silverstone - Verstappen/Hamilton incident
    (2024, 13, "belgian"),        # Russell DSQ race
    (2024, 18, "usgp"),           # Sprint weekend
    (2024, 22, "abu_dhabi"),      # Season finale
]

# Drivers to pull detailed telemetry for (top 3 + notable)
TARGET_DRIVERS = ["VER", "NOR", "HAM", "LEC"]


def fetch_race(year: int, round_num: int, slug: str):
    print(f"\n{'='*60}")
    print(f"  {year} Round {round_num} — {slug.upper()}")
    print('='*60)

    try:
        session = fastf1.get_session(year, round_num, 'R')
        session.load(telemetry=True, laps=True, weather=False)
    except Exception as e:
        print(f"  ERROR loading session: {e}")
        return

    prefix = f"{year}_{slug}"

    # 1. All laps CSV
    laps_path = OUTPUT_DIR / f"{prefix}_laps.csv"
    if not laps_path.exists():
        try:
            laps = session.laps[["Driver", "LapNumber", "LapTime", "Sector1Time",
                                  "Sector2Time", "Sector3Time", "SpeedI1", "SpeedI2",
                                  "SpeedFL", "SpeedST", "Compound", "TyreLife",
                                  "FreshTyre", "PitInTime", "PitOutTime", "IsPersonalBest"]].copy()
            # Convert timedelta cols to seconds
            for col in ["LapTime", "Sector1Time", "Sector2Time", "Sector3Time"]:
                if col in laps.columns:
                    laps[col] = laps[col].dt.total_seconds()
            laps.to_csv(laps_path, index=False)
            print(f"  OK laps CSV: {laps_path.name} ({len(laps)} rows)")
        except Exception as e:
            print(f"  WARN laps CSV failed: {e}")

    # 2. Results CSV
    results_path = OUTPUT_DIR / f"{prefix}_results.csv"
    if not results_path.exists():
        try:
            results = session.results[["DriverNumber", "Abbreviation", "FullName",
                                       "TeamName", "GridPosition", "Position",
                                       "Status", "Points"]].copy()
            results.to_csv(results_path, index=False)
            print(f"  OK results CSV: {results_path.name} ({len(results)} rows)")
        except Exception as e:
            print(f"  WARN results CSV failed: {e}")

    # 3. Per-driver fastest-lap telemetry
    for drv in TARGET_DRIVERS:
        tel_path = OUTPUT_DIR / f"{prefix}_{drv}_fastest_lap_telemetry.csv"
        if tel_path.exists():
            print(f"  EXISTS {tel_path.name}")
            continue
        try:
            drv_laps = session.laps.pick_driver(drv)
            fastest  = drv_laps.pick_fastest()
            tel      = fastest.get_telemetry()
            tel["Driver"] = drv
            tel["LapNumber"] = fastest["LapNumber"]
            # Convert timedelta cols to seconds
            for col in ["Time", "SessionTime"]:
                if col in tel.columns:
                    tel[col] = tel[col].dt.total_seconds()
            tel.to_csv(tel_path, index=False)
            print(f"  OK telemetry: {tel_path.name} ({len(tel)} rows)")
        except Exception as e:
            print(f"  WARN {drv} telemetry: {e}")


def main():
    print("\nCollecting F1 telemetry via FastF1")
    print(f"Output -> {OUTPUT_DIR}\n")

    for year, rnd, slug in RACES:
        fetch_race(year, rnd, slug)

    print("\n" + "="*60)
    print("DONE — files collected:")
    for f in sorted(OUTPUT_DIR.glob("*.csv")):
        size_kb = f.stat().st_size // 1024
        print(f"  {f.name} ({size_kb} KB)")


if __name__ == "__main__":
    main()
