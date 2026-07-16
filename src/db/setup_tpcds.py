"""
One-time setup: generates TPC-DS synthetic data into a local DuckDB file
using DuckDB's built-in tpcds extension.

Run directly:
    python -m src.db.setup_tpcds

Scale factor is read from TPCDS_SCALE_FACTOR in .env (default 1, i.e. ~1GB).
Safe to re-run -- it drops and regenerates the schema each time so you can
change the scale factor and just run it again.
"""

import sys
import time

import duckdb

from config.settings import settings


def main() -> None:
    settings.duckdb_full_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Generating TPC-DS data (scale factor {settings.tpcds_scale_factor}) "
          f"into {settings.duckdb_full_path}")
    print("This downloads the tpcds extension on first run and can take a "
          "few minutes depending on scale factor.")

    start = time.perf_counter()
    con = duckdb.connect(str(settings.duckdb_full_path))
    try:
        con.sql("INSTALL tpcds")
        con.sql("LOAD tpcds")

        # dsdgen populates the currently-open database's main schema.
        # Re-running drops existing TPC-DS tables first so scale factor
        # changes take effect cleanly.
        existing = con.sql("""
            SELECT table_name FROM information_schema.tables
            WHERE table_schema = 'main'
        """).fetchall()
        tpcds_table_names = {
            "call_center", "catalog_page", "catalog_returns", "catalog_sales",
            "customer", "customer_address", "customer_demographics", "date_dim",
            "household_demographics", "income_band", "inventory", "item",
            "promotion", "reason", "ship_mode", "store", "store_returns",
            "store_sales", "time_dim", "warehouse", "web_page", "web_returns",
            "web_sales", "web_site",
        }
        for (table_name,) in existing:
            if table_name.lower() in tpcds_table_names:
                con.sql(f'DROP TABLE IF EXISTS "{table_name}"')

        con.sql(f"CALL dsdgen(sf={settings.tpcds_scale_factor})")

        row_counts = con.sql("""
            SELECT table_name, estimated_size
            FROM duckdb_tables()
            WHERE schema_name = 'main'
            ORDER BY table_name
        """).fetchall()
    finally:
        con.close()

    elapsed = time.perf_counter() - start
    print(f"\nDone in {elapsed:.1f}s. Tables generated:")
    for name, size in row_counts:
        print(f"  {name:<24} ~{size:,} rows")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nSetup failed: {e}", file=sys.stderr)
        sys.exit(1)
