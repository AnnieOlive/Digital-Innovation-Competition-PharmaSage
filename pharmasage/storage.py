from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from .models import Evidence
from .vector_db import init_vector_table, upsert_evidence_vector


APP_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = APP_DIR / "data"
DB_PATH = DATA_DIR / "pharmasage.db"


def init_db() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS risk_ledger (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                query TEXT NOT NULL,
                mode TEXT NOT NULL,
                daily_score REAL NOT NULL,
                sma_7d REAL NOT NULL,
                delta REAL NOT NULL,
                clinical_score REAL NOT NULL,
                regulatory_score REAL NOT NULL,
                market_score REAL NOT NULL,
                supply_chain_score REAL NOT NULL,
                live_run INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS evidence_store (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ledger_id INTEGER,
                source TEXT NOT NULL,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                url TEXT,
                term TEXT,
                cui TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (ledger_id) REFERENCES risk_ledger(id)
            )
            """
        )
        try:
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS evidence_fts
                USING fts5(title, text, source, content='evidence_store', content_rowid='id')
                """
            )
        except sqlite3.OperationalError:
            pass
        init_vector_table(conn)


def seed_baseline_if_needed() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        count = conn.execute("SELECT COUNT(*) FROM risk_ledger").fetchone()[0]
        if count:
            return
        start = datetime.now() - timedelta(days=10)
        baseline = [13.2, 15.1, 12.4, 17.0, 16.6, 14.8, 18.1, 15.7, 16.4, 14.9]
        for idx, score in enumerate(baseline):
            created_at = (start + timedelta(days=idx)).isoformat(timespec="seconds")
            conn.execute(
                """
                INSERT INTO risk_ledger (
                    created_at, query, mode, daily_score, sma_7d, delta,
                    clinical_score, regulatory_score, market_score, supply_chain_score, live_run
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    "historical baseline",
                    "Stable",
                    score,
                    score,
                    0,
                    score / 4,
                    score / 4,
                    score / 4,
                    score / 4,
                    0,
                ),
            )


def read_ledger() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(
            "SELECT * FROM risk_ledger ORDER BY created_at ASC",
            conn,
            parse_dates=["created_at"],
        )


def persist_result(
    query: str,
    mode: str,
    scores: dict[str, float],
    daily_score: float,
    sma_7d: float,
    delta: float,
    evidence: list[Evidence],
    live_run: bool,
) -> None:
    created_at = datetime.now().isoformat(timespec="seconds")
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            """
            INSERT INTO risk_ledger (
                created_at, query, mode, daily_score, sma_7d, delta,
                clinical_score, regulatory_score, market_score, supply_chain_score, live_run
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                query,
                mode,
                daily_score,
                sma_7d,
                delta,
                scores["Clinical"],
                scores["Regulatory"],
                scores["Market"],
                scores["Supply Chain"],
                1 if live_run else 0,
            ),
        )
        ledger_id = cursor.lastrowid
        for item in evidence:
            cursor = conn.execute(
                """
                INSERT INTO evidence_store (
                    ledger_id, source, title, text, url, term, cui, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ledger_id,
                    item.source,
                    item.title,
                    item.text,
                    item.url,
                    item.term,
                    item.cui,
                    created_at,
                ),
            )
            evidence_id = cursor.lastrowid
            try:
                conn.execute(
                    """
                    INSERT INTO evidence_fts(rowid, title, text, source)
                    VALUES (?, ?, ?, ?)
                    """,
                    (evidence_id, item.title, item.text, item.source),
                )
            except sqlite3.OperationalError:
                pass
            upsert_evidence_vector(conn, evidence_id, item.title, item.text, created_at)


def keyword_search(term: str) -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        try:
            return pd.read_sql_query(
                """
                SELECT source, title, snippet(evidence_fts, 1, '[', ']', '...', 12) AS text_match
                FROM evidence_fts
                WHERE evidence_fts MATCH ?
                LIMIT 10
                """,
                conn,
                params=(term,),
            )
        except sqlite3.OperationalError:
            return pd.read_sql_query(
                """
                SELECT source, title, substr(text, 1, 240) AS text_match
                FROM evidence_store
                WHERE lower(title || ' ' || text) LIKE '%' || lower(?) || '%'
                LIMIT 10
                """,
                conn,
                params=(term,),
            )
