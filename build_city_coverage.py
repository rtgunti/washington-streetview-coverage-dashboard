#!/usr/bin/env python3
"""Precompute dashboard reports from canonical roads and annual coverage flags."""

import argparse
import json
import sqlite3
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from pyproj import CRS, Transformer
from shapely.geometry import shape


PROVIDERS = ("mapillary", "kartaview", "srview")
YEARS = range(2020, 2027)
BOUNDARY_TYPES = (
    ("_city_plus", "City Plus"),
    ("_city", "City"),
    ("_uga", "UGA"),
    ("_cdp", "CDP"),
    ("_ui", "UI"),
)
NAMES_ENDING_IN_CITY = {"benton_city", "coulee_city", "electric_city", "royal_city"}


def polygon_parts(geometry):
    if geometry.geom_type == "Polygon":
        yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from polygon_parts(part)


def load_boundaries(directory):
    cities, polygons = [], []
    for path in sorted(directory.glob("gs_*_ai_input.geojson")):
        slug = path.stem.removeprefix("gs_").removesuffix("_ai_input")
        name, kind = slug, "Processing boundary"
        if slug in NAMES_ENDING_IN_CITY:
            kind = "City"
        else:
            for suffix, label in BOUNDARY_TYPES:
                if slug.endswith(suffix):
                    name, kind = slug.removesuffix(suffix), label
                    break
        source = json.loads(path.read_text(encoding="utf-8"))
        crs = source.get("crs", {}).get("properties", {}).get("name", "OGC:CRS84")
        transform = Transformer.from_crs(CRS.from_user_input(crs), 5070, always_xy=True)
        parts = [
            part
            for feature in source["features"]
            if feature.get("geometry") is not None
            for part in polygon_parts(shapely.make_valid(shape(feature["geometry"])))
        ]
        projected = shapely.transform(shapely.union_all(parts), transform.transform, interleaved=False)
        polygon = shapely.union_all(list(polygon_parts(shapely.make_valid(projected))))
        if polygon.is_empty or not shapely.is_valid(polygon):
            raise ValueError(f"Invalid processing boundary: {path.name}")
        cities.append((len(cities), slug, name.replace("_", " ").title(), kind))
        polygons.append(polygon)
    if not cities:
        raise ValueError(f"No processing boundaries found in {directory}")
    return cities, np.asarray(polygons, dtype=object)


def clip_roads(roads, polygons, staging):
    schema = pa.schema([
        ("city_id", pa.int32()), ("segment_id", pa.string()),
        ("road_class", pa.string()), ("metres", pa.float64()),
    ])
    columns = ["segment_id", "road_class", "segment_length_m", "geometry_wkb"]
    shapely.prepare(polygons)
    matched = 0
    with pq.ParquetWriter(staging, schema, compression="zstd") as writer:
        for number, batch in enumerate(
            pq.ParquetFile(roads).iter_batches(batch_size=100_000, columns=columns), start=1
        ):
            lines = shapely.from_wkb(batch["geometry_wkb"].to_numpy(zero_copy_only=False))
            city, road = shapely.STRtree(lines).query(polygons, predicate="intersects")
            if len(road):
                selected = lines[road]
                city_polygons = polygons[city]
                length = batch["segment_length_m"].to_numpy(zero_copy_only=False)[road].copy()
                edge = ~shapely.covers(city_polygons, selected)
                if edge.any():
                    inside = shapely.length(shapely.intersection(city_polygons[edge], selected[edge]))
                    full = shapely.length(selected[edge])
                    ratio = np.divide(inside, full, out=np.zeros_like(inside), where=full > 0)
                    length[edge] *= np.clip(ratio, 0, 1)
                keep = np.isfinite(length) & (length > 0)
                writer.write_table(pa.Table.from_arrays([
                    pa.array(city[keep], type=pa.int32()),
                    batch["segment_id"].take(road[keep]).cast(pa.string()),
                    batch["road_class"].take(road[keep]).cast(pa.string()).fill_null("unknown"),
                    pa.array(length[keep]),
                ], schema=schema))
                matched += int(keep.sum())
            if number % 10 == 0:
                print(f"Road batches scanned: {number}; boundary intersections: {matched:,}", flush=True)
    if not matched:
        raise ValueError("No roads intersect the supplied processing boundaries")


def aggregate(staging, coverage, database, cities, scratch):
    paths = [str(coverage / f"{provider}_{year}_segment_coverage.parquet")
             for provider in PROVIDERS for year in YEARS]
    missing = [path for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("Missing annual coverage inputs: " + ", ".join(missing))
    with duckdb.connect(config={"threads": 2, "memory_limit": "800MB", "temp_directory": str(scratch)}) as con:
        con.execute(
            """
            CREATE TEMP TABLE patterns AS
            WITH masks AS (
                SELECT segment_id,
                       bit_or(1 << (capture_year - 2020)) FILTER (provider = 'Mapillary') AS mapillary,
                       bit_or(1 << (capture_year - 2020)) FILTER (provider = 'KartaView') AS kartaview,
                       bit_or(1 << (capture_year - 2020)) FILTER (provider = 'SRView') AS srview
                FROM read_parquet(?)
                WHERE coverage_pct > 0
                GROUP BY segment_id
            )
            SELECT city_id, road_class, coalesce(mapillary, 0) AS mapillary,
                   coalesce(kartaview, 0) AS kartaview, coalesce(srview, 0) AS srview,
                   sum(metres) AS metres
            FROM read_parquet(?) AS roads
            LEFT JOIN masks USING (segment_id)
            GROUP BY ALL
            """,
            [paths, str(staging)],
        )
        # Both views use the same road measure. Only the set of eligible years changes.
        result = con.execute(
            """
            WITH periods AS (
                SELECT year, mode,
                       CASE WHEN mode = 'Annual' THEN 1 << (year - 2020)
                            ELSE (2 << (year - 2020)) - 1 END AS year_mask
                FROM range(2020, 2027) AS years(year)
                CROSS JOIN (VALUES ('Annual'), ('Cumulative')) AS modes(mode)
            ), totals AS (
                SELECT city_id, year, mode, coalesce(road_class, 'ALL') AS road_class,
                       sum(metres) AS road_m,
                       sum(CASE WHEN ((mapillary | kartaview | srview) & year_mask) != 0
                                THEN metres ELSE 0 END) AS any_m,
                       sum(CASE WHEN (mapillary & year_mask) != 0 THEN metres ELSE 0 END) AS mapillary_m,
                       sum(CASE WHEN (kartaview & year_mask) != 0 THEN metres ELSE 0 END) AS kartaview_m,
                       sum(CASE WHEN (srview & year_mask) != 0 THEN metres ELSE 0 END) AS srview_m
                FROM patterns CROSS JOIN periods
                GROUP BY GROUPING SETS ((city_id, year, mode, road_class), (city_id, year, mode))
            )
            SELECT city_id, year, mode, road_class, road_m / 1000,
                   any_m / 1000, mapillary_m / 1000, kartaview_m / 1000, srview_m / 1000,
                   100 * any_m / road_m, 100 * mapillary_m / road_m,
                   100 * kartaview_m / road_m, 100 * srview_m / road_m
            FROM totals
            ORDER BY city_id, year, mode, road_class
            """
        )
        with sqlite3.connect(database) as out:
            out.executescript(
                """
                CREATE TABLE cities (
                    city_id INTEGER PRIMARY KEY, slug TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL, kind TEXT NOT NULL
                );
                CREATE TABLE coverage (
                    city_id INTEGER NOT NULL, year INTEGER NOT NULL, mode TEXT NOT NULL,
                    road_class TEXT NOT NULL, road_km REAL NOT NULL, any_km REAL NOT NULL,
                    mapillary_km REAL NOT NULL, kartaview_km REAL NOT NULL, srview_km REAL NOT NULL,
                    any_pct REAL NOT NULL, mapillary_pct REAL NOT NULL,
                    kartaview_pct REAL NOT NULL, srview_pct REAL NOT NULL,
                    PRIMARY KEY (city_id, year, mode, road_class)
                ) WITHOUT ROWID;
                """
            )
            out.executemany("INSERT INTO cities VALUES (?, ?, ?, ?)", cities)
            while rows := result.fetchmany(10_000):
                out.executemany("INSERT INTO coverage VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boundaries", required=True, type=Path)
    parser.add_argument("--roads", required=True, type=Path, help="Canonical EPSG:5070 road-segment parquet")
    parser.add_argument("--coverage", required=True, type=Path, help="Annual segment coverage parquet directory")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "assets/city_coverage.sqlite")
    args = parser.parse_args()
    cities, polygons = load_boundaries(args.boundaries)
    print(f"Loaded {len(cities):,} processing boundaries", flush=True)
    with tempfile.TemporaryDirectory(dir=args.output.resolve().parent) as directory:
        scratch = Path(directory)
        staged = scratch / "clipped.parquet"
        database = scratch / args.output.name
        clip_roads(args.roads, polygons, staged)
        aggregate(staged, args.coverage, database, cities, scratch)
        database.replace(args.output)
    print(f"Wrote {args.output} ({args.output.stat().st_size / 1024**2:.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()
