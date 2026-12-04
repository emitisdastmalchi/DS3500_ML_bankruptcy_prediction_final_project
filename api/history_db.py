"""SQLite storage for prediction history (Feature 2: Sophia).

Every prediction made through POST /predict is saved as one row in the
`predictions` table. GET /history reads it back with optional filters.
"""
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

# data/predictions.db is created automatically (and ignored by git via *.db)
DB_PATH = Path(__file__).resolve().parent.parent / "data" / "predictions.db"

RATIO_COLUMNS = [
    "debt_to_equity",
    "liabilities_to_assets",
    "current_ratio",
    "working_capital_to_assets",
    "roa",
    "ebit_to_assets",
    "retained_earnings_to_assets",
    "market_value_to_liabilities",
    "sales_to_assets",
]

_ratio_sql = ",\n    ".join(f"{col} REAL NOT NULL" for col in RATIO_COLUMNS)
CREATE_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    {_ratio_sql},
    probability REAL NOT NULL,
    risk_level TEXT NOT NULL CHECK (risk_level IN ('low', 'medium', 'high'))
)
"""


def _connect():
    """Open a connection and make sure the table exists."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # rows behave like dicts
    conn.execute(CREATE_TABLE_SQL)
    return conn


def save_prediction(inputs, probability, risk_level):
    """Save one prediction. `inputs` is a dict with the 9 ratios. Returns the new row id."""
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")  # UTC
    columns = ["created_at", *RATIO_COLUMNS, "probability", "risk_level"]
    values = [
        created_at,
        *(float(inputs[col]) for col in RATIO_COLUMNS),
        float(probability),
        risk_level,
    ]
    placeholders = ", ".join("?" for _ in columns)
    sql = f"INSERT INTO predictions ({', '.join(columns)}) VALUES ({placeholders})"

    with closing(_connect()) as conn, conn:  # `with conn` commits the insert
        cursor = conn.execute(sql, values)
        return cursor.lastrowid


def get_history(risk_level=None, start_date=None, end_date=None, limit=50):
    """Return saved predictions, newest first, filtered by risk level and/or date range."""
    sql = "SELECT * FROM predictions WHERE 1=1"
    params = []

    if risk_level is not None:
        sql += " AND risk_level = ?"
        params.append(risk_level)
    if start_date is not None:
        sql += " AND date(created_at) >= ?"
        params.append(start_date.isoformat())
    if end_date is not None:
        sql += " AND date(created_at) <= ?"
        params.append(end_date.isoformat())

    sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
    params.append(limit)

    with closing(_connect()) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(row) for row in rows]