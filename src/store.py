"""SQLite günlüğü: işlenen her yorum kaydedilir, yönetici paneli buradan okur."""
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "moderation.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS comments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    text TEXT NOT NULL,
    score REAL NOT NULL,
    decision TEXT NOT NULL,   -- modelin kararı: YAYINLA / MODRATÖR / ENGELLE
    final TEXT NOT NULL,      -- geçerli karar (yönetici karantinayı çözünce değişir)
    reviewed INTEGER NOT NULL DEFAULT 0,
    origin TEXT NOT NULL,     -- canli / toplu
    engine TEXT NOT NULL
)
"""


def _connect(path: Path = DB_PATH) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute(SCHEMA)
    return con


def log_many(rows, path: Path = DB_PATH) -> None:
    """rows: (text, score, decision, origin, engine) demetleri."""
    now = datetime.now().isoformat(timespec="seconds")
    data = [(now, t, float(s), d, d, 0, o, e) for t, s, d, o, e in rows]
    with closing(_connect(path)) as con:
        con.executemany(
            "INSERT INTO comments (ts, text, score, decision, final, reviewed, origin, engine) "
            "VALUES (?,?,?,?,?,?,?,?)", data)
        con.commit()


def fetch_all(path: Path = DB_PATH) -> pd.DataFrame:
    with closing(_connect(path)) as con:
        df = pd.read_sql_query("SELECT * FROM comments ORDER BY id DESC", con)
    if not df.empty:
        df["ts"] = pd.to_datetime(df["ts"])
    return df


def review(comment_id: int, final: str, path: Path = DB_PATH) -> None:
    with closing(_connect(path)) as con:
        con.execute("UPDATE comments SET final=?, reviewed=1 WHERE id=?", (final, int(comment_id)))
        con.commit()


def clear_all(path: Path = DB_PATH) -> None:
    with closing(_connect(path)) as con:
        con.execute("DELETE FROM comments")
        con.commit()
