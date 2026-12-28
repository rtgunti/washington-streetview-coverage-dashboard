#!/usr/bin/env python3
"""Precompute city coverage reports and map layers from canonical roads."""

import argparse
import gzip
import json
import sqlite3
import tempfile
from contextlib import closing
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from pyproj import CRS, Transformer
from shapely.geometry import mapping, shape


PROVIDERS = ("mapillary", "kartaview", "srview")
YEARS = range(2020, 2027)
OVERVIEW_ID = -1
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
        ("geometry_wkb", pa.binary()),
    ])
    columns = ["segment_id", "road_class", "segment_length_m", "geometry_wkb"]
    # The dissolved polygon parts have disjoint interiors. Clip against each part
    # individually so the spatial index can skip roads outside the footprints.
    footprint = np.asarray(list(polygon_parts(shapely.union_all(polygons))), dtype=object)
    clip_polygons = np.concatenate((polygons, footprint))
    shapely.prepare(clip_polygons)
    matched = 0
    with pq.ParquetWriter(staging, schema, compression="zstd") as writer:
        for number, batch in enumerate(
            pq.ParquetFile(roads).iter_batches(batch_size=100_000, columns=columns), start=1
        ):
            lines = shapely.from_wkb(batch["geometry_wkb"].to_numpy(zero_copy_only=False))
            city, road = shapely.STRtree(lines).query(clip_polygons, predicate="intersects")
            if len(road):
                selected = lines[road]
                city_polygons = clip_polygons[city]
                length = batch["segment_length_m"].to_numpy(zero_copy_only=False)[road].copy()
                edge = ~shapely.covers(city_polygons, selected)
                if edge.any():
                    clipped = shapely.intersection(city_polygons[edge], selected[edge])
                    inside = shapely.length(clipped)
                    full = shapely.length(selected[edge])
                    ratio = np.divide(inside, full, out=np.zeros_like(inside), where=full > 0)
                    length[edge] *= np.clip(ratio, 0, 1)
                    selected[edge] = clipped
                keep = np.isfinite(length) & (length > 0)
                overview = city >= len(polygons)
                city[overview] = OVERVIEW_ID
                selected[overview] = None
                writer.write_table(pa.Table.from_arrays([
                    pa.array(city[keep], type=pa.int32()),
                    batch["segment_id"].take(road[keep]).cast(pa.string()),
                    batch["road_class"].take(road[keep]).cast(pa.string()).fill_null("unknown"),
                    pa.array(length[keep]),
                    pa.array(shapely.to_wkb(selected[keep]), type=pa.binary()),
                ], schema=schema))
                matched += int(keep.sum())
            if number % 10 == 0:
                print(f"Road batches scanned: {number}; boundary intersections: {matched:,}", flush=True)
    if not matched:
        raise ValueError("No roads intersect the supplied processing boundaries")


def encode_geometry(geometry, transform):
    wgs84 = shapely.transform(geometry, transform.transform, interleaved=False)
    wgs84 = shapely.transform(wgs84, lambda coordinates: np.round(coordinates, 6))
    text = json.dumps(mapping(wgs84), separators=(",", ":"), allow_nan=False)
    return gzip.compress(text.encode(), compresslevel=6, mtime=0)


def city_layers(con, staging, out, cities, polygons):
    transform = Transformer.from_crs(5070, 4326, always_xy=True)
    out.executescript(
        """
        CREATE TABLE city_boundary (
            city_id INTEGER PRIMARY KEY, geometry BLOB NOT NULL
        );
        CREATE TABLE city_map_layer (
            layer_id INTEGER PRIMARY KEY, geometry BLOB NOT NULL
        );
        CREATE TABLE city_map_period (
            city_id INTEGER NOT NULL, year INTEGER NOT NULL, mode TEXT NOT NULL,
            provider TEXT NOT NULL, layer_id INTEGER NOT NULL,
            PRIMARY KEY (city_id, year, mode, provider)
        ) WITHOUT ROWID;
        CREATE TABLE city_map_year_pattern (
            city_id INTEGER NOT NULL, provider TEXT NOT NULL, year_mask INTEGER NOT NULL,
            geometry BLOB NOT NULL, PRIMARY KEY (city_id, provider, year_mask)
        ) WITHOUT ROWID;
        """
    )
    out.executemany(
        "INSERT INTO city_boundary VALUES (?, ?)",
        ((city[0], encode_geometry(polygon, transform)) for city, polygon in zip(cities, polygons)),
    )
    rows = con.execute(
        """
        SELECT roads.city_id, masks.mapillary, masks.kartaview, masks.srview, geometry_wkb
        FROM read_parquet(?) AS roads JOIN masks USING (segment_id)
        WHERE roads.city_id >= 0
        ORDER BY roads.city_id
        """,
        [str(staging)],
    )
    batches = iter(lambda: rows.fetchmany(20_000), [])
    for city_id, matches in groupby((row for batch in batches for row in batch), key=itemgetter(0)):
        records = list(matches)
        geometries = shapely.from_wkb([row[4] for row in records])
        # Intersection can produce collections with points. Keep line parts only,
        # including lines nested in a collection's MultiLineString.
        parts, indexes = shapely.get_parts(geometries, return_index=True)
        lines, parents = shapely.get_parts(parts, return_index=True)
        keep = shapely.get_type_id(lines) == 1
        lines, indexes = lines[keep], indexes[parents[keep]]
        for column, provider in enumerate(PROVIDERS, 1):
            flags = np.array([row[column] or 0 for row in records], dtype=np.uint8)[indexes]
            active_years = int(np.bitwise_or.reduce(flags, initial=0))
            if not active_years:
                continue
            for pattern in np.unique(flags[flags != 0]):
                geometry = shapely.line_merge(shapely.multilinestrings(lines[flags == pattern]))
                out.execute(
                    "INSERT INTO city_map_year_pattern VALUES (?, ?, ?, ?)",
                    (city_id, provider, int(pattern), encode_geometry(geometry, transform)),
                )
            layer_ids = {}
            for year in YEARS:
                bit = 1 << (year - YEARS.start)
                for mode, mask in (("Annual", bit), ("Cumulative", (bit << 1) - 1)):
                    mask &= active_years
                    if not mask:
                        continue
                    if mask not in layer_ids:
                        geometry = shapely.line_merge(shapely.multilinestrings(lines[(flags & mask) != 0]))
                        layer_ids[mask] = out.execute(
                            "INSERT INTO city_map_layer (geometry) VALUES (?)",
                            (encode_geometry(geometry, transform),),
                        ).lastrowid
                    out.execute(
                        "INSERT INTO city_map_period VALUES (?, ?, ?, ?, ?)",
                        (city_id, year, mode, provider, layer_ids[mask]),
                    )


def aggregate(staging, coverage, database, cities, polygons, scratch):
    paths = [str(coverage / f"{provider}_{year}_segment_coverage.parquet")
             for provider in PROVIDERS for year in YEARS]
    missing = [path for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("Missing annual coverage inputs: " + ", ".join(missing))
    with duckdb.connect(config={"threads": 2, "memory_limit": "800MB", "temp_directory": str(scratch)}) as con:
        con.execute(
            """
            CREATE TEMP TABLE masks AS
                SELECT segment_id,
                       bit_or(1 << (capture_year - 2020)) FILTER (provider = 'Mapillary') AS mapillary,
                       bit_or(1 << (capture_year - 2020)) FILTER (provider = 'KartaView') AS kartaview,
                       bit_or(1 << (capture_year - 2020)) FILTER (provider = 'SRView') AS srview,
                       any_value(road_class) AS source_road_class,
                       max(segment_length_m) AS segment_length_m
                FROM read_parquet(?)
                WHERE coverage_pct > 0
                GROUP BY segment_id
            """,
            [paths],
        )
        con.execute(
            """
            CREATE TEMP TABLE patterns AS
            SELECT city_id, road_class, coalesce(mapillary, 0) AS mapillary,
                   coalesce(kartaview, 0) AS kartaview, coalesce(srview, 0) AS srview,
                   sum(metres) AS metres
            FROM read_parquet(?) AS roads
            LEFT JOIN masks USING (segment_id)
            GROUP BY ALL
            """,
            [str(staging)],
        )
        con.execute("""
            CREATE TEMP TABLE periods AS
            SELECT start_year, year,
                   ((2 << (year - 2020)) - (1 << (start_year - 2020))) AS year_mask
            FROM range(2020, 2027) AS starts(start_year)
            CROSS JOIN range(2020, 2027) AS ends(year)
            WHERE start_year <= year
        """)
        result = con.execute(
            """
            WITH totals AS (
                SELECT city_id, year, start_year, coalesce(road_class, 'ALL') AS road_class,
                       sum(metres) AS road_m,
                       sum(CASE WHEN ((mapillary | kartaview | srview) & year_mask) != 0
                                THEN metres ELSE 0 END) AS any_m,
                       sum(CASE WHEN (mapillary & year_mask) != 0 THEN metres ELSE 0 END) AS mapillary_m,
                       sum(CASE WHEN (kartaview & year_mask) != 0 THEN metres ELSE 0 END) AS kartaview_m,
                       sum(CASE WHEN (srview & year_mask) != 0 THEN metres ELSE 0 END) AS srview_m
                FROM patterns CROSS JOIN periods
                WHERE city_id >= 0
                GROUP BY GROUPING SETS ((city_id, year, start_year, road_class), (city_id, year, start_year))
            )
            SELECT city_id, year, start_year, road_class, road_m / 1000,
                   any_m / 1000, mapillary_m / 1000, kartaview_m / 1000, srview_m / 1000,
                   100 * any_m / road_m, 100 * mapillary_m / road_m,
                   100 * kartaview_m / road_m, 100 * srview_m / road_m
            FROM totals
            ORDER BY city_id, year, start_year, road_class
            """
        )
        with closing(sqlite3.connect(database)) as out, out:
            out.executescript(
                """
                CREATE TABLE cities (
                    city_id INTEGER PRIMARY KEY, slug TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL, kind TEXT NOT NULL
                );
                CREATE TABLE coverage (
                    city_id INTEGER NOT NULL, year INTEGER NOT NULL, start_year INTEGER NOT NULL,
                    road_class TEXT NOT NULL, road_km REAL NOT NULL, any_km REAL NOT NULL,
                    mapillary_km REAL NOT NULL, kartaview_km REAL NOT NULL, srview_km REAL NOT NULL,
                    any_pct REAL NOT NULL, mapillary_pct REAL NOT NULL,
                    kartaview_pct REAL NOT NULL, srview_pct REAL NOT NULL,
                    PRIMARY KEY (city_id, year, start_year, road_class)
                ) WITHOUT ROWID;
                CREATE TABLE statewide_windows (
                    year INTEGER NOT NULL, start_year INTEGER NOT NULL, road_class TEXT NOT NULL,
                    sources INTEGER NOT NULL, road_km REAL NOT NULL, segments INTEGER NOT NULL,
                    mapillary_km REAL NOT NULL, kartaview_km REAL NOT NULL, srview_km REAL NOT NULL,
                    PRIMARY KEY (year, start_year, road_class, sources)
                ) WITHOUT ROWID;
                CREATE TABLE city_overview (
                    year INTEGER NOT NULL, start_year INTEGER NOT NULL, sources INTEGER NOT NULL,
                    road_km REAL NOT NULL, PRIMARY KEY (year, start_year, sources)
                ) WITHOUT ROWID;
                """
            )
            out.executemany("INSERT INTO cities VALUES (?, ?, ?, ?)", cities)
            while rows := result.fetchmany(10_000):
                out.executemany("INSERT INTO coverage VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
            statewide = con.execute("""
                WITH grouped AS (
                    SELECT coalesce(source_road_class, 'unknown') AS road_class,
                           coalesce(mapillary, 0) AS mapillary, coalesce(kartaview, 0) AS kartaview,
                           coalesce(srview, 0) AS srview, sum(segment_length_m) / 1000 AS km,
                           count(*) AS segments
                    FROM masks GROUP BY ALL
                ), active AS (
                    SELECT year, start_year, road_class, km, segments,
                           ((mapillary & year_mask) != 0)::INTEGER AS m,
                           ((kartaview & year_mask) != 0)::INTEGER AS k,
                           ((srview & year_mask) != 0)::INTEGER AS s
                    FROM grouped CROSS JOIN periods
                )
                SELECT year, start_year, road_class, m+k+s AS sources, sum(km), sum(segments)::BIGINT,
                       sum(m*km), sum(k*km), sum(s*km)
                FROM active WHERE m+k+s > 0 GROUP BY year, start_year, road_class, sources
            """)
            out.executemany("INSERT INTO statewide_windows VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            statewide.fetchall())
            overview = con.execute("""
                WITH active AS (
                    SELECT year, start_year, metres,
                           ((mapillary & year_mask) != 0)::INTEGER
                           + ((kartaview & year_mask) != 0)::INTEGER
                           + ((srview & year_mask) != 0)::INTEGER AS sources
                    FROM patterns CROSS JOIN periods WHERE city_id = ?
                )
                SELECT year, start_year, sources, sum(metres) / 1000
                FROM active GROUP BY year, start_year, sources
            """, [OVERVIEW_ID])
            out.executemany("INSERT INTO city_overview VALUES (?, ?, ?, ?)", overview.fetchall())
            print("Building city boundary and provider vector layers", flush=True)
            city_layers(con, staging, out, cities, polygons)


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
        aggregate(staged, args.coverage, database, cities, polygons, scratch)
        database.replace(args.output)
    print(f"Wrote {args.output} ({args.output.stat().st_size / 1024**2:.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()
