#!/usr/bin/env python3
"""
SQL Analytics Runner for Landslide Warehouse.
Executes analytical SQL queries against data/analytical/landslides_dw.db
and exports verified CSV outputs to sql/outputs/.
"""

import sqlite3
import pandas as pd
from pathlib import Path


def main():
    base_dir = Path(__file__).resolve().parent
    db_path = base_dir.parent / "data" / "analytical" / "landslides_dw.db"
    out_dir = base_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        "================================================================================"
    )
    print("LANDSLIDE SQL ANALYTICS RUNNER")
    print(f"Database: {db_path}")
    print(
        "================================================================================"
    )

    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    conn = sqlite3.connect(db_path)
    sql_files = sorted(base_dir.glob("*.sql"))

    errors = []
    for sf in sql_files:
        print(f"\n[>] Executing {sf.name} ...")
        q = sf.read_text(encoding="utf-8")
        try:
            df = pd.read_sql_query(q, conn)
            out_file = out_dir / f"{sf.stem}.csv"
            df.to_csv(out_file, index=False)
            print(f"    [+] Rows: {len(df):,} | Exported: {out_file.name}")
            print(df.head(2).to_string(index=False))
        except Exception as e:
            print(f"    [-] Error in {sf.name}: {e}")
            errors.append((sf.name, str(e)))

    conn.close()
    if errors:
        raise RuntimeError(f"SQL analytics failed on {len(errors)} file(s): {errors}")
    print(
        "\n================================================================================"
    )
    print("ALL SQL ANALYTICS COMPLETED SUCCESSFULLY")
    print(
        "================================================================================"
    )


if __name__ == "__main__":
    main()
