"""SQLite storage for company financials (Feature 4: Joshua).

The cleaned dataset (data/clean_companies.csv) is loaded into a `companies`
table in data/companies.db the first time it is needed, and reloaded whenever
the CSV changes (for example after re-running prepare_data.py). Every lookup
after that is a parameterized SQL query.
"""
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import pandas as pd

from api.schemas import ratio_cols

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_PATH = DATA_DIR / "clean_companies.csv"
DB_PATH = DATA_DIR / "companies.db"  # ignored by git via *.db

_ratio_sql = ",\n    ".join(f"{col} REAL NOT NULL" for col in ratio_cols)
CREATE_TABLES_SQL = f"""
CREATE TABLE IF NOT EXISTS companies (
    company_name TEXT NOT NULL,
    year INTEGER NOT NULL,
    {_ratio_sql},
    bankrupt_next_year INTEGER NOT NULL CHECK (bankrupt_next_year IN (0, 1)),
    PRIMARY KEY (company_name, year)
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

COLUMNS = ["company_name", "year", *ratio_cols, "bankrupt_next_year"]

# Two requests arriving at the same time must not both load the CSV.
_load_lock = threading.Lock()


def _load_csv(conn, csv_version):
    """Replace the companies table with the contents of the CSV."""
    df = pd.read_csv(CSV_PATH, usecols=COLUMNS)[COLUMNS]
    placeholders = ", ".join("?" for _ in COLUMNS)
    rows = (
        (str(r[0]), int(r[1]), *(float(v) for v in r[2:-1]), int(r[-1]))
        for r in df.itertuples(index=False, name=None)
    )
    with conn:  # one transaction: either the whole CSV loads or nothing changes
        conn.execute("DELETE FROM companies")
        conn.executemany(f"INSERT INTO companies ({', '.join(COLUMNS)}) VALUES ({placeholders})", rows)
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('csv_version', ?)", (csv_version,)
        )


def _connect():
    """Open a connection, loading (or reloading) the CSV if the table is missing or out of date.

    Raises FileNotFoundError if data/clean_companies.csv does not exist.
    """
    csv_version = str(CSV_PATH.stat().st_mtime_ns)  # FileNotFoundError if the CSV is missing
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # rows behave like dicts
    try:
        conn.executescript(CREATE_TABLES_SQL)
        with _load_lock:
            row = conn.execute("SELECT value FROM meta WHERE key = 'csv_version'").fetchone()
            if row is None or row["value"] != csv_version:
                _load_csv(conn, csv_version)
    except Exception:
        conn.close()
        raise
    return conn


def _like_pattern(text):
    """Turn search text into a LIKE pattern that matches it literally.

    Company names contain underscores (C_12), which LIKE would otherwise treat
    as a wildcard, so %, _ and the escape character itself are escaped.
    """
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def search_companies(search=None, bankrupt_only=False, limit=50):
    """Return one summary row per company whose name contains `search` (case-insensitive).

    Results are in natural order (C_2 before C_10).
    """
    sql = """
        SELECT company_name,
               MIN(year) AS first_year,
               MAX(year) AS last_year,
               COUNT(*) AS num_years,
               MAX(bankrupt_next_year) AS went_bankrupt
        FROM companies
        WHERE 1=1
    """
    params = []
    if search:
        sql += " AND company_name LIKE ? ESCAPE '\\'"
        params.append(_like_pattern(search))
    sql += " GROUP BY company_name"
    if bankrupt_only:
        sql += " HAVING MAX(bankrupt_next_year) = 1"
    sql += " ORDER BY LENGTH(company_name), company_name LIMIT ?"
    params.append(limit)

    with closing(_connect()) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [{**dict(row), "went_bankrupt": bool(row["went_bankrupt"])} for row in rows]


def get_company(company_name):
    """Return every year of one company's data, oldest first. Empty list if the company is unknown."""
    sql = f"SELECT {', '.join(COLUMNS)} FROM companies WHERE company_name = ? ORDER BY year"
    with closing(_connect()) as conn:
        rows = conn.execute(sql, (company_name,)).fetchall()
    return [{**dict(row), "bankrupt_next_year": bool(row["bankrupt_next_year"])} for row in rows]
