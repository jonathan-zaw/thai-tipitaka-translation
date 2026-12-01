"""Search the local pali_siam SQLite database and map Thai MCU rows to it.

The generated database lives at data/pali_siam.db, imported from the
read-only D-tipitaka dump. This module does not write to D-tipitaka/.

Thai MCU volume 9 {N} brace markers correspond to pali_siam items / [N]
in the same volume. Thai MCU page numbers and Thai [N] items do not.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from dtipitaka_search import PROJECT_ROOT, connect_thai_mcu


DEFAULT_PALI_SIAM_DB = PROJECT_ROOT / "data" / "pali_siam.db"

_RESULT_COLUMNS = ("volume", "page", "items", "content")

BRACE_RE = re.compile(r"\{([๐-๙]+)\}")
BRACKET_RE = re.compile(r"\[([๐-๙]+)\]")
THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")


def connect_pali_siam(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else DEFAULT_PALI_SIAM_DB
    if not path.exists():
        raise FileNotFoundError(f"pali_siam database not found: {path}")
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def thai_numeral_to_int(value: str) -> int:
    return int(value.translate(THAI_DIGITS))


def extract_brace_numbers(text: str | None) -> list[int]:
    """Return Thai MCU {N} markers as Arabic integers, in reading order."""
    if not text:
        return []
    return [thai_numeral_to_int(match) for match in BRACE_RE.findall(text)]


def extract_bracket_numbers(text: str | None) -> list[int]:
    if not text:
        return []
    return [thai_numeral_to_int(match) for match in BRACKET_RE.findall(text)]


def parse_items(items: str | None) -> list[int]:
    if not items:
        return []
    numbers: list[int] = []
    for part in items.split():
        if part.isdigit():
            numbers.append(int(part))
    return numbers


def _escape_like(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("%", "\\%")
        .replace("_", "\\_")
    )


def _row_to_result(row: sqlite3.Row) -> dict[str, Any]:
    return {column: row[column] for column in _RESULT_COLUMNS}


def search_pali_siam(
    query: str,
    limit: int = 10,
    *,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Exact SQL substring search of pali_siam.content."""
    if limit <= 0 or not query:
        return []
    like_pattern = f"%{_escape_like(query)}%"
    sql = f"""
        SELECT {", ".join(_RESULT_COLUMNS)}
        FROM pali_siam
        WHERE content LIKE ? ESCAPE '\\'
        LIMIT ?
    """
    connection = connect_pali_siam(db_path)
    try:
        cursor = connection.execute(sql, (like_pattern, limit))
        return [_row_to_result(row) for row in cursor.fetchall()]
    finally:
        connection.close()


def search_pali_siam_by_item(
    volume: int,
    item: int,
    *,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return pali_siam rows in a volume whose items field includes item."""
    connection = connect_pali_siam(db_path)
    try:
        rows = connection.execute(
            f"""
            SELECT {", ".join(_RESULT_COLUMNS)}
            FROM pali_siam
            WHERE volume = ?
            ORDER BY page
            """,
            (volume,),
        ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            if item in parse_items(row["items"]):
                results.append(_row_to_result(row))
        return results
    finally:
        connection.close()


def _previous_brace_number(volume: int, page: int, connection: sqlite3.Connection) -> int | None:
    rows = connection.execute(
        """
        SELECT page, content
        FROM thai_mcu
        WHERE volume = ? AND page <= ?
        ORDER BY page
        """,
        (volume, page),
    ).fetchall()
    last: int | None = None
    for row in rows:
        numbers = extract_brace_numbers(row["content"])
        if numbers:
            last = numbers[-1]
    return last


def lookup_pali_for_thai_mcu(
    volume: int,
    page: int,
    *,
    thai_db_path: Path | str | None = None,
    pali_db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Map one Thai MCU volume/page to pali_siam rows via {N} brace markers.

    Thai MCU [N] / items are a separate numbering scheme and are not used
    as the Pāli key. If the Thai page has no {N}, the most recent previous
    brace on that volume is treated as the current Pāli item (continuation).
    """
    thai_conn = connect_thai_mcu(thai_db_path)
    try:
        thai_row = thai_conn.execute(
            """
            SELECT volume, page, items, header, content
            FROM thai_mcu
            WHERE volume = ? AND page = ?
            """,
            (volume, page),
        ).fetchone()
        if thai_row is None:
            return {
                "thai_volume": volume,
                "thai_page": page,
                "thai_items": None,
                "pali_items": [],
                "brace_source": None,
                "pali_rows": [],
            }
        braces = extract_brace_numbers(thai_row["content"])
        if braces:
            # A page may repeat the same {N} next to several Thai [N] markers.
            pali_items = list(dict.fromkeys(braces))
            brace_source = "page"
        else:
            previous = _previous_brace_number(volume, page, thai_conn)
            pali_items = [previous] if previous is not None else []
            brace_source = "previous_page" if previous is not None else None
    finally:
        thai_conn.close()

    pali_rows: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()
    for item in pali_items:
        for row in search_pali_siam_by_item(volume, item, db_path=pali_db_path):
            key = (row["volume"], row["page"], row["items"])
            if key in seen:
                continue
            seen.add(key)
            pali_rows.append(row)

    return {
        "thai_volume": thai_row["volume"],
        "thai_page": thai_row["page"],
        "thai_items": thai_row["items"],
        "thai_brackets": extract_bracket_numbers(thai_row["content"]),
        "pali_items": pali_items,
        "brace_source": brace_source,
        "pali_rows": pali_rows,
    }
