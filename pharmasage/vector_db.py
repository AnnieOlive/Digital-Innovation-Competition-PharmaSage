from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


VECTOR_DIM = 96
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{2,}")


def embed_text(text: str, dim: int = VECTOR_DIM) -> list[float]:
    """Create a deterministic local embedding for portable vector search."""
    vector = np.zeros(dim, dtype=float)
    tokens = TOKEN_RE.findall(text.lower())
    if not tokens:
        return vector.tolist()

    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign

    norm = np.linalg.norm(vector)
    if norm:
        vector = vector / norm
    return vector.round(6).tolist()


def cosine_similarity(left: list[float], right: list[float]) -> float:
    left_vec = np.array(left, dtype=float)
    right_vec = np.array(right, dtype=float)
    denom = np.linalg.norm(left_vec) * np.linalg.norm(right_vec)
    if not denom:
        return 0.0
    return float(np.dot(left_vec, right_vec) / denom)


def init_vector_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS evidence_vectors (
            evidence_id INTEGER PRIMARY KEY,
            dim INTEGER NOT NULL,
            embedding_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (evidence_id) REFERENCES evidence_store(id)
        )
        """
    )


def upsert_evidence_vector(conn: sqlite3.Connection, evidence_id: int, title: str, text: str, created_at: str) -> None:
    embedding = embed_text(f"{title}\n{text}")
    conn.execute(
        """
        INSERT OR REPLACE INTO evidence_vectors (evidence_id, dim, embedding_json, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (evidence_id, len(embedding), json.dumps(embedding), created_at),
    )


def search_vectors(db_path: Path, query: str, top_k: int = 8) -> pd.DataFrame:
    query_embedding = embed_text(query)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                e.source,
                e.title,
                substr(e.text, 1, 280) AS text_preview,
                e.url,
                v.embedding_json
            FROM evidence_vectors v
            JOIN evidence_store e ON e.id = v.evidence_id
            """
        ).fetchall()

    scored = []
    for source, title, text_preview, url, embedding_json in rows:
        try:
            score = cosine_similarity(query_embedding, json.loads(embedding_json))
        except (json.JSONDecodeError, TypeError, ValueError):
            score = 0.0
        if not math.isnan(score):
            scored.append(
                {
                    "score": round(score, 4),
                    "source": source,
                    "title": title,
                    "text_preview": text_preview,
                    "url": url,
                }
            )

    scored.sort(key=lambda row: row["score"], reverse=True)
    return pd.DataFrame(scored[:top_k])
