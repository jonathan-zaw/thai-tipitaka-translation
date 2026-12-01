"""Search the D-Tipitaka thai_mcu SQLite database.

This module is an early prototype for proving that Thai MCU PDF text
can be matched against the thai_mcu table. It uses substring matching
only: exact LIKE, then optional whitespace-normalized matching.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_THAI_MCU_DB = PROJECT_ROOT / "D-tipitaka" / "1.2" / "thai_mcu.db"

_RESULT_COLUMNS = (
    "volume",
    "page",
    "items",
    "header",
    "footer",
    "display",
    "content",
)


def connect_thai_mcu(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open the thai_mcu database in read-only fashion for querying.

    The connection is not forced into SQLite URI read-only mode so that
    a plain filesystem path continues to work. Callers must not modify
    the database.
    """
    path = Path(db_path) if db_path is not None else DEFAULT_THAI_MCU_DB
    if not path.exists():
        raise FileNotFoundError(f"thai_mcu database not found: {path}")
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def normalize_thai_text(text: str | None) -> str:
    """Collapse whitespace differences from PDF extraction.

    Line breaks, tabs, and repeated spaces become a single space.
    Leading and trailing whitespace is removed.

    Thai characters and punctuation are kept unchanged.
    """
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def _escape_like(value: str) -> str:
    """Escape LIKE wildcards so user text is matched literally."""
    return (
        value.replace("\\", "\\\\")
        .replace("%", "\\%")
        .replace("_", "\\_")
    )


def _row_to_result(row: sqlite3.Row) -> dict[str, Any]:
    return {column: row[column] for column in _RESULT_COLUMNS}


def _longest_token(text: str) -> str:
    tokens = [token for token in text.split(" ") if token]
    if not tokens:
        return ""
    return max(tokens, key=len)


def search_thai_mcu(
    query: str,
    limit: int = 10,
    *,
    db_path: Path | str | None = None,
    normalized: bool = False,
) -> list[dict[str, Any]]:
    """Search thai_mcu.content for a Thai query string.

    By default this is an exact SQL substring match (LIKE).

    If ``normalized`` is True, whitespace is collapsed on both the query
    and each candidate row before the substring test. A distinctive
    space-free token is still used as a SQL prefilter so the full table
    is not scanned in Python unless necessary.

    SQL is parameterized. The query string is never concatenated into
    the statement.
    """
    if limit <= 0 or not query:
        return []

    if normalized:
        return _search_normalized(query, limit=limit, db_path=db_path)

    like_pattern = f"%{_escape_like(query)}%"
    sql = f"""
        SELECT {", ".join(_RESULT_COLUMNS)}
        FROM thai_mcu
        WHERE content LIKE ? ESCAPE '\\'
        LIMIT ?
    """
    connection = connect_thai_mcu(db_path)
    try:
        cursor = connection.execute(sql, (like_pattern, limit))
        return [_row_to_result(row) for row in cursor.fetchall()]
    finally:
        connection.close()


def search_thai_mcu_normalized(
    query: str,
    limit: int = 10,
    *,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Whitespace-normalized substring search of thai_mcu.content."""
    return search_thai_mcu(
        query,
        limit=limit,
        db_path=db_path,
        normalized=True,
    )


def _search_normalized(
    query: str,
    *,
    limit: int,
    db_path: Path | str | None,
) -> list[dict[str, Any]]:
    normalized_query = normalize_thai_text(query)
    if not normalized_query:
        return []

    prefilter_token = _longest_token(normalized_query)
    like_pattern = f"%{_escape_like(prefilter_token)}%"
    sql = f"""
        SELECT {", ".join(_RESULT_COLUMNS)}
        FROM thai_mcu
        WHERE content LIKE ? ESCAPE '\\'
    """
    connection = connect_thai_mcu(db_path)
    try:
        cursor = connection.execute(sql, (like_pattern,))
        results: list[dict[str, Any]] = []
        for row in cursor:
            content = row["content"] or ""
            if normalized_query in normalize_thai_text(content):
                results.append(_row_to_result(row))
                if len(results) >= limit:
                    break
        return results
    finally:
        connection.close()
