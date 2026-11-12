"""Deterministic raw-source CSV loader and synthetic fixture generator for Postgres sandboxes."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql
import yaml

from pipeline_rca.sandbox.docker_pg import SandboxDatabase

_INT_RE = re.compile(r"^-?\d+$")
_NUM_RE = re.compile(r"^-?\d+\.\d+$")
_BOOL_VALS = {"true", "false"}
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}")


def infer_pg_column_type(col_name: str, values: list[str]) -> str:
    """Infer an accurate Postgres column type from CSV sample values and column naming."""
    non_empty = [v.strip() for v in values if v is not None and v.strip() != ""]
    lower_name = col_name.lower()

    if not non_empty:
        if lower_name.endswith(("_id", "_cents", "_count")):
            return "BIGINT"
        if lower_name.endswith(("_at", "_ts")):
            return "TIMESTAMP"
        if lower_name.endswith("_date"):
            return "DATE"
        return "TEXT"

    if all(_INT_RE.match(v) for v in non_empty):
        return "BIGINT"
    if all(_INT_RE.match(v) or _NUM_RE.match(v) for v in non_empty):
        return "NUMERIC(18,4)"
    if all(v.lower() in _BOOL_VALS for v in non_empty):
        return "BOOLEAN"
    if all(_ISO_DATE_RE.match(v) for v in non_empty) and "ts" not in lower_name:
        return "DATE"
    if all(_ISO_TS_RE.match(v) for v in non_empty):
        return "TIMESTAMP"
    return "TEXT"


def load_raw_csv_seeds(
    db: SandboxDatabase,
    seeds_dir: Path,
    raw_schema: str = "raw",
) -> dict[str, int]:
    """Create `raw.<table_name>` tables from CSV files and return row counts loaded."""
    loaded_counts: dict[str, int] = {}
    if not seeds_dir.exists():
        return loaded_counts

    csv_files = sorted(seeds_dir.glob("*.csv"))
    if not csv_files:
        return loaded_counts

    with psycopg.connect(db.dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(raw_schema))
            )

            for csv_path in csv_files:
                table_name = csv_path.stem
                with csv_path.open("r", encoding="utf-8", newline="") as fh:
                    reader = csv.reader(fh)
                    try:
                        headers = [h.strip() for h in next(reader)]
                    except StopIteration:
                        continue
                    rows = list(reader)

                col_types: list[str] = []
                for idx, col in enumerate(headers):
                    col_vals = [r[idx] if idx < len(r) else "" for r in rows]
                    col_types.append(infer_pg_column_type(col, col_vals))

                col_defs = [
                    sql.SQL("{} {}").format(sql.Identifier(col), sql.SQL(pg_type))
                    for col, pg_type in zip(headers, col_types, strict=True)
                ]
                cur.execute(
                    sql.SQL("DROP TABLE IF EXISTS {}.{} CASCADE").format(
                        sql.Identifier(raw_schema), sql.Identifier(table_name)
                    )
                )
                cur.execute(
                    sql.SQL("CREATE TABLE {}.{} ({})").format(
                        sql.Identifier(raw_schema),
                        sql.Identifier(table_name),
                        sql.SQL(", ").join(col_defs),
                    )
                )

                if rows:
                    placeholders = sql.SQL(", ").join(sql.Placeholder() for _ in headers)
                    insert_stmt = sql.SQL("INSERT INTO {}.{} ({}) VALUES ({})").format(
                        sql.Identifier(raw_schema),
                        sql.Identifier(table_name),
                        sql.SQL(", ").join(sql.Identifier(h) for h in headers),
                        placeholders,
                    )
                    typed_rows: list[tuple[Any, ...]] = []
                    for raw_row in rows:
                        padded = [
                            (raw_row[i].strip() if i < len(raw_row) else "")
                            for i in range(len(headers))
                        ]
                        converted = tuple(None if val == "" else val for val in padded)
                        typed_rows.append(converted)
                    cur.executemany(insert_stmt, typed_rows)

                loaded_counts[table_name] = len(rows)

    return loaded_counts


def synthesize_minimal_sources_if_missing(
    db: SandboxDatabase,
    project_dir: Path,
    catalog_columns_by_source: dict[str, dict[str, str]] | None = None,
    raw_schema: str = "raw",
    row_count: int = 20,
) -> dict[str, int]:
    """Synthesize deterministic 20-row raw tables when a bundle omits `seeds/` CSVs."""
    created: dict[str, int] = {}
    catalog_columns_by_source = catalog_columns_by_source or {}

    source_tables: dict[str, dict[str, str]] = {}
    for yml_path in sorted(project_dir.rglob("*.yml")):
        try:
            doc = yaml.safe_load(yml_path.read_text(encoding="utf-8")) or {}
        except Exception:  # noqa: BLE001
            continue
        for src in doc.get("sources", []) or []:
            schema_name = src.get("schema") or src.get("name") or raw_schema
            if schema_name != raw_schema:
                continue
            for tbl in src.get("tables", []) or []:
                tname = tbl.get("name")
                if not tname:
                    continue
                cols: dict[str, str] = {}
                for col in tbl.get("columns", []) or []:
                    cname = col.get("name")
                    if cname:
                        cols[cname] = col.get("data_type") or infer_pg_column_type(cname, [])
                if tname in catalog_columns_by_source:
                    cols.update(catalog_columns_by_source[tname])
                if cols:
                    source_tables[tname] = cols

    if not source_tables:
        return created

    with psycopg.connect(db.dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(raw_schema))
            )
            for tname, cols in source_tables.items():
                col_defs = [
                    sql.SQL("{} {}").format(sql.Identifier(c), sql.SQL(dtype))
                    for c, dtype in cols.items()
                ]
                cur.execute(
                    sql.SQL("CREATE TABLE IF NOT EXISTS {}.{} ({})").format(
                        sql.Identifier(raw_schema),
                        sql.Identifier(tname),
                        sql.SQL(", ").join(col_defs),
                    )
                )
                col_names = list(cols.keys())
                insert_stmt = sql.SQL("INSERT INTO {}.{} ({}) VALUES ({})").format(
                    sql.Identifier(raw_schema),
                    sql.Identifier(tname),
                    sql.SQL(", ").join(sql.Identifier(c) for c in col_names),
                    sql.SQL(", ").join(sql.Placeholder() for _ in col_names),
                )
                synth_rows: list[tuple[Any, ...]] = []
                for idx in range(1, row_count + 1):
                    vals: list[Any] = []
                    for c, dtype in cols.items():
                        up = dtype.upper()
                        if "INT" in up:
                            vals.append(idx if c.endswith("_id") else idx * 100)
                        elif "NUMERIC" in up or "DECIMAL" in up or "FLOAT" in up:
                            vals.append(round(idx * 12.5, 2))
                        elif "DATE" in up and "TIME" not in up:
                            vals.append(f"2026-09-{(idx % 28) + 1:02d}")
                        elif "TIME" in up:
                            vals.append(f"2026-09-{(idx % 28) + 1:02d} 10:00:00")
                        elif "BOOL" in up:
                            vals.append(True)
                        else:
                            vals.append(f"{c}_{idx}")
                    synth_rows.append(tuple(vals))
                cur.executemany(insert_stmt, synth_rows)
                created[tname] = row_count

    return created
