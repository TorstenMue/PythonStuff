#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# berechnet die scheinbaren Positionen der galileischen Monde an einem gegebenen
# Tag. Dabei wird der Winkelabstand ausgewertet und mögliche Bedeckungen
# angezeigt.
# Beispiel: 21.05.2026

# hinweise:
#  die Dateien de442s.bsp und jup310.bsp müssen neben dem Script liegen
#  vor der Ausführung muss noch:
#    pip install skyfield jplephem pandas
#  gemacht werden

from __future__ import annotations

import math
from datetime import datetime, timedelta
from itertools import combinations
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from skyfield.api import load, wgs84

# ============================================================================
# KONFIGURATION
# ============================================================================

YEAR = 2026
MONTH = 5
DAY = 20

TIMEZONE = ZoneInfo("Europe/Berlin")

# Dresden
LAT_DEG = 51.0504
LON_DEG = 13.7373
ELEVATION_M = 120.0

# Minutenintervall
INTERVAL_MINUTES = 1

# Schwellwert für enge Annäherung / mögliche Bedeckung
OCCULTATION_THRESHOLD_ARCSEC = 1.5

# Nur lokale Dateien!
JUP310_FILE = Path("jup310.bsp")
DE442S_FILE = Path("de442s.bsp")

POSITIONS_CSV = "galilean_moons_positions_2026-05-21_dresden.csv"
EVENTS_CSV = "galilean_moons_occultation_candidates_2026-05-21_dresden.csv"

MOONS = {
    "Io": "io",
    "Europa": "europa",
    "Ganymed": "ganymede",
    "Kallisto": "callisto",
}

# Mittlere physikalische Radien der Monde in km
MOON_RADII_KM = {
    "Io": 1821.6,
    "Europa": 1560.8,
    "Ganymed": 2634.1,
    "Kallisto": 2410.3,
}


# ============================================================================
# HILFSFUNKTIONEN
# ============================================================================

def check_required_files() -> None:
    missing = []
    if not JUP310_FILE.exists():
        missing.append(str(JUP310_FILE))
    if not DE442S_FILE.exists():
        missing.append(str(DE442S_FILE))

    if missing:
        raise FileNotFoundError(
            "Folgende lokale Kernel-Dateien fehlen:\n"
            + "\n".join(f"  - {name}" for name in missing)
            + "\n\nLege beide Dateien in dasselbe Verzeichnis wie das Skript."
        )


def load_combined_ephemeris():
    planets = load(str(DE442S_FILE))
    jup = load(str(JUP310_FILE))
    jup.segments.extend(planets.segments)
    return jup


def wrap_ra_difference_hours(ra1_h: float, ra2_h: float) -> float:
    return ((ra1_h - ra2_h + 12.0) % 24.0) - 12.0


def angular_separation_arcsec(ra1, dec1, ra2, dec2) -> float:
    dra_deg = wrap_ra_difference_hours(ra1.hours, ra2.hours) * 15.0
    mean_dec_deg = (dec1.degrees + dec2.degrees) / 2.0
    dra_proj_deg = dra_deg * math.cos(math.radians(mean_dec_deg))
    ddec_deg = dec1.degrees - dec2.degrees
    return math.hypot(dra_proj_deg, ddec_deg) * 3600.0


def relative_offset_from_jupiter_arcsec(jupiter_app, moon_app):
    ra_j, dec_j, _ = jupiter_app.radec()
    ra_m, dec_m, dist_m = moon_app.radec()

    dra_hours = wrap_ra_difference_hours(ra_m.hours, ra_j.hours)
    ddec_deg = dec_m.degrees - dec_j.degrees

    dx_arcsec = dra_hours * 15.0 * 3600.0 * math.cos(math.radians(dec_j.degrees))
    dy_arcsec = ddec_deg * 3600.0
    sep_arcsec = math.hypot(dx_arcsec, dy_arcsec)

    return {
        "dx_arcsec": dx_arcsec,
        "dy_arcsec": dy_arcsec,
        "sep_arcsec": sep_arcsec,
        "ra_hours": ra_m.hours,
        "dec_degrees": dec_m.degrees,
        "distance_km": dist_m.km,
    }


def angular_radius_arcsec(radius_km: float, distance_km: float) -> float:
    # Kleinwinkelnäherung
    return (radius_km / distance_km) * 206264.80624709636


def format_hms(hours: float) -> str:
    total_seconds = int(round(hours * 3600.0))
    hh = (total_seconds // 3600) % 24
    mm = (total_seconds % 3600) // 60
    ss = total_seconds % 60
    return f"{hh:02d}:{mm:02d}:{ss:02d}"


def format_dms(deg: float) -> str:
    sign = "+" if deg >= 0 else "-"
    abs_deg = abs(deg)
    d = int(abs_deg)
    m_float = (abs_deg - d) * 60.0
    m = int(m_float)
    s = (m_float - m) * 60.0
    return f"{sign}{d:02d}°{m:02d}'{s:04.1f}\""


# ============================================================================
# HAUPTPROGRAMM
# ============================================================================

def main() -> None:
    check_required_files()

    ts = load.timescale()
    eph = load_combined_ephemeris()

    earth = eph["earth"]
    observer = earth + wgs84.latlon(LAT_DEG, LON_DEG, ELEVATION_M)

    # Für Jupiter selbst
    jupiter_barycenter = eph["jupiter barycenter"]
    jupiter_center = eph["jupiter"]

    moon_bodies = {name: eph[key] for name, key in MOONS.items()}

    start_local = datetime(YEAR, MONTH, DAY, 0, 0, 0, tzinfo=TIMEZONE)
    end_local = start_local + timedelta(days=1)

    position_rows = []
    event_rows = []

    current_local = start_local
    while current_local < end_local:
        t = ts.from_datetime(current_local.astimezone(ZoneInfo("UTC")))

        # Jupiterzentrum für relative Offsets
        jupiter_app = observer.at(t).observe(jupiter_center).apparent()
        jup_ra, jup_dec, jup_dist = jupiter_app.radec()
        jup_alt, jup_az, _ = observer.at(t).observe(jupiter_barycenter).apparent().altaz()

        moon_apparents = {}
        moon_radec_dist = {}

        for moon_name, moon_body in moon_bodies.items():
            moon_app = observer.at(t).observe(moon_body).apparent()
            moon_apparents[moon_name] = moon_app
            moon_radec_dist[moon_name] = moon_app.radec()

        row = {
            "Zeit_lokal": current_local.strftime("%Y-%m-%d %H:%M %Z"),
            "Jupiter_Hoehe_deg": round(jup_alt.degrees, 3),
            "Jupiter_Azimut_deg": round(jup_az.degrees, 3),
            "Jupiter_RA": format_hms(jup_ra.hours),
            "Jupiter_Dec": format_dms(jup_dec.degrees),
            "Jupiter_Distanz_km": round(jup_dist.km, 0),
        }

        for moon_name, moon_app in moon_apparents.items():
            rel = relative_offset_from_jupiter_arcsec(jupiter_app, moon_app)
            row[f"{moon_name}_dx_arcsec"] = round(rel["dx_arcsec"], 3)
            row[f"{moon_name}_dy_arcsec"] = round(rel["dy_arcsec"], 3)
            row[f"{moon_name}_sep_from_jupiter_arcsec"] = round(rel["sep_arcsec"], 3)
            row[f"{moon_name}_RA"] = format_hms(rel["ra_hours"])
            row[f"{moon_name}_Dec"] = format_dms(rel["dec_degrees"])
            row[f"{moon_name}_Distanz_km"] = round(rel["distance_km"], 0)

        position_rows.append(row)

        for moon1, moon2 in combinations(moon_bodies.keys(), 2):
            ra1, dec1, dist1 = moon_radec_dist[moon1]
            ra2, dec2, dist2 = moon_radec_dist[moon2]

            separation_arcsec = angular_separation_arcsec(ra1, dec1, ra2, dec2)

            # scheinbare Halbmesser
            r1_arcsec = angular_radius_arcsec(MOON_RADII_KM[moon1], dist1.km)
            r2_arcsec = angular_radius_arcsec(MOON_RADII_KM[moon2], dist2.km)

            # geometrisches Kriterium für echte Überdeckung der Scheibchen
            disks_overlap = separation_arcsec <= (r1_arcsec + r2_arcsec)

            # Vorder-/Hintergrund
            if dist1.km <= dist2.km:
                foreground = moon1
                background = moon2
            else:
                foreground = moon2
                background = moon1

            # Kandidaten melden, entweder per fester Schwelle oder echter Scheibenüberlappung
            if separation_arcsec <= OCCULTATION_THRESHOLD_ARCSEC or disks_overlap:
                event_rows.append({
                    "Zeit_lokal": current_local.strftime("%Y-%m-%d %H:%M %Z"),
                    "Mond_1": moon1,
                    "Mond_2": moon2,
                    "Winkelabstand_arcsec": round(separation_arcsec, 4),
                    f"{moon1}_Halbmesser_arcsec": round(r1_arcsec, 4),
                    f"{moon2}_Halbmesser_arcsec": round(r2_arcsec, 4),
                    "Scheiben_ueberlappen": disks_overlap,
                    "Vordergrund": foreground,
                    "Hintergrund": background,
                    f"{moon1}_Distanz_km": round(dist1.km, 0),
                    f"{moon2}_Distanz_km": round(dist2.km, 0),
                })

        current_local += timedelta(minutes=INTERVAL_MINUTES)

    df_positions = pd.DataFrame(position_rows)
    df_events = pd.DataFrame(event_rows)

    df_positions.to_csv(POSITIONS_CSV, index=False, encoding="utf-8")
    df_events.to_csv(EVENTS_CSV, index=False, encoding="utf-8")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 320)

    print("\n=== POSITIONEN ===\n")
    print(df_positions.to_string(index=False))
    print(f"\nGespeichert: {POSITIONS_CSV}")

    print("\n=== ENGE ANNÄHERUNGEN / BEDECKUNGSKANDIDATEN ===\n")
    if df_events.empty:
        print("Keine Kandidaten gefunden.")
    else:
        print(df_events.to_string(index=False))
        print(f"\nGespeichert: {EVENTS_CSV}")

    print("\nHinweise:")
    print("dx_arcsec > 0  : östlich von Jupiter")
    print("dx_arcsec < 0  : westlich von Jupiter")
    print("dy_arcsec > 0  : nördlich von Jupiter")
    print("dy_arcsec < 0  : südlich von Jupiter")
    print("Scheiben_ueberlappen = True bedeutet: die scheinbaren Mondscheiben überdecken sich geometrisch.")
    print("Vordergrund ist der nähere Mond aus Sicht des Beobachters.")


if __name__ == "__main__":
    main()
