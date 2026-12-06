"""Build data/bank_agent.duckdb: a copy of data/bank.duckdb without the restricted columns.

The agent only ever connects to this copy, so no SQL trick (positional references, new
DuckDB syntax, ...) can read birth dates or third-party account numbers: they are not there.
The full database stays available to the data loader and to the evaluation's leak detector.

    python scripts/build_agent_db.py      (also run at the end of scripts/load_data.py)
"""
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bank_agent.db import AGENT_DB_PATH, FULL_DB_PATH, RESTRICTED_COLUMNS  # noqa: E402


def main() -> None:
    AGENT_DB_PATH.unlink(missing_ok=True)
    con = duckdb.connect(str(AGENT_DB_PATH))
    con.execute(f"ATTACH '{FULL_DB_PATH}' AS full_db (READ_ONLY)")
    tables = [t for (t,) in con.execute(
        "SELECT table_name FROM duckdb_tables() WHERE database_name = 'full_db'").fetchall()]
    for t in tables:
        drop = RESTRICTED_COLUMNS.get(t)
        cols = f"* EXCLUDE ({', '.join(sorted(drop))})" if drop else "*"
        con.execute(f"CREATE TABLE {t} AS SELECT {cols} FROM full_db.{t}")
        print(f"  {t:14s} {'without ' + ', '.join(sorted(drop)) if drop else 'copied'}")
    con.execute("DETACH full_db")
    con.close()
    print(f"Wrote {AGENT_DB_PATH}")


if __name__ == "__main__":
    main()
