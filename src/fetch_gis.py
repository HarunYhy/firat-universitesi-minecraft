#!/usr/bin/env python3
"""Download and cache real GIS datasets for Fırat Üniversitesi campus."""

import gzip
import json
import os
import subprocess
import time
import urllib.request

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# Bounding box covering Teknokent (W), Mühendislik (S), Rektörlük & Hastane (E), Spor Salonu & hills (N)
LON_MIN, LAT_MIN, LON_MAX, LAT_MAX = 39.1720, 38.6708, 39.2092, 38.6868

OSM_URL = f"https://api.openstreetmap.org/api/0.6/map.json?bbox={LON_MIN},{LAT_MIN},{LON_MAX},{LAT_MAX}"
MS_URL = (
    "https://minedbuildings.z5.web.core.windows.net/global-buildings/2026-02-03/"
    "global-buildings.geojsonl/RegionName=Turkey/quadkey=122110311/"
    "part-00094-4feead82-d499-422b-94cb-c036c212127a.c000.csv.gz"
)
HEADERS = {"User-Agent": "FiratUniMCBuilder/1.0"}


def curl_fetch(url: str, timeout: int = 60, retries: int = 3) -> bytes:
    """Fetch URL forcing IPv4 via curl (avoids IPv6 SSL handshake timeouts in VM)."""
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            res = subprocess.run(
                ["curl", "-4", "-fsSL", "--max-time", str(timeout), "-A", "FiratUniMCBuilder/1.0", url],
                capture_output=True,
                check=True,
            )
            return res.stdout
        except subprocess.CalledProcessError as exc:
            last_err = exc.stderr.decode(errors="ignore")
            print(f"  Retry {attempt}/{retries} for {url[:80]}... ({last_err.strip()})")
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def fetch_osm() -> dict:
    out_path = os.path.join(DATA_DIR, "osm_firat.json")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 100_000:
        print(f"[OSM] Using cached {out_path}")
        with open(out_path, "r", encoding="utf-8") as f:
            return json.load(f)
    print(f"[OSM] Fetching {OSM_URL} ...")
    raw = curl_fetch(OSM_URL, timeout=60)
    data = json.loads(raw.decode("utf-8"))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"[OSM] Saved {len(raw):,} bytes -> {out_path}")
    return data


def fetch_ms_buildings() -> list:
    out_path = os.path.join(DATA_DIR, "ms_buildings.json")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 50_000:
        print(f"[MS] Using cached {out_path}")
        with open(out_path, "r", encoding="utf-8") as f:
            return json.load(f)
    print(f"[MS] Fetching Microsoft Global ML Building Footprints (quadkey 122110311) ...")
    gz_bytes = curl_fetch(MS_URL, timeout=120)
    text = gzip.decompress(gz_bytes).decode("utf-8")
    features = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        feat = json.loads(line)
        geom = feat.get("geometry", {})
        if geom.get("type") != "Polygon":
            continue
        ring = geom["coordinates"][0]
        lons = [pt[0] for pt in ring]
        lats = [pt[1] for pt in ring]
        if max(lons) < LON_MIN or min(lons) > LON_MAX or max(lats) < LAT_MIN or min(lats) > LAT_MAX:
            continue
        features.append(feat)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(features, f)
    print(f"[MS] Filtered {len(features)} buildings in bbox -> {out_path}")
    return features


def fetch_elevation() -> dict:
    out_path = os.path.join(DATA_DIR, "elevation_grid.json")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 5_000:
        print(f"[DEM] Using cached {out_path}")
        with open(out_path, "r", encoding="utf-8") as f:
            return json.load(f)

    nx, ny = 48, 24  # 1152 points
    lats = [LAT_MIN + (LAT_MAX - LAT_MIN) * i / (ny - 1) for i in range(ny)]
    lons = [LON_MIN + (LON_MAX - LON_MIN) * j / (nx - 1) for j in range(nx)]

    coords = [(la, lo) for la in lats for lo in lons]
    print(f"[DEM] Fetching {len(coords)} elevation points ({nx}x{ny}) via Open-Meteo (IPv4) ...")
    elevations = []
    batch_size = 96
    for start in range(0, len(coords), batch_size):
        batch = coords[start : start + batch_size]
        q_lat = ",".join(f"{p[0]:.6f}" for p in batch)
        q_lon = ",".join(f"{p[1]:.6f}" for p in batch)
        url = f"https://api.open-meteo.com/v1/elevation?latitude={q_lat}&longitude={q_lon}"
        raw = curl_fetch(url, timeout=30)
        obj = json.loads(raw.decode("utf-8"))
        elevations.extend(obj["elevation"])
        print(f"  Batch {start // batch_size + 1}/{(len(coords) + batch_size - 1) // batch_size}: {len(elevations)}/{len(coords)}")
        time.sleep(0.25)

    assert len(elevations) == nx * ny, f"Expected {nx * ny}, got {len(elevations)}"
    grid = {
        "nx": nx,
        "ny": ny,
        "lon_min": LON_MIN,
        "lon_max": LON_MAX,
        "lat_min": LAT_MIN,
        "lat_max": LAT_MAX,
        "lats": lats,
        "lons": lons,
        "elevations": elevations,  # row-major [iy][ix], iy=0 is lat_min (south)
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(grid, f)
    print(f"[DEM] Saved range {min(elevations):.1f}m .. {max(elevations):.1f}m -> {out_path}")
    return grid


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    osm = fetch_osm()
    ms = fetch_ms_buildings()
    dem = fetch_elevation()

    nodes = sum(1 for e in osm["elements"] if e["type"] == "node")
    ways = sum(1 for e in osm["elements"] if e["type"] == "way")
    osm_b = sum(1 for e in osm["elements"] if e["type"] == "way" and "building" in e.get("tags", {}))
    print("\n=== GIS FETCH SUMMARY ===")
    print(f"OSM: {nodes} nodes, {ways} ways ({osm_b} building ways)")
    print(f"MS Building Footprints in bbox: {len(ms)}")
    print(f"DEM Elevation grid: {dem['nx']}x{dem['ny']} ({len(dem['elevations'])} pts), "
          f"{min(dem['elevations']):.1f}m - {max(dem['elevations']):.1f}m")


if __name__ == "__main__":
    main()
