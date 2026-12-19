"""Centralized R18 scene and line classification predicates shared across AI modules."""

from __future__ import annotations

from typing import Any, Mapping

R18_HEART_CHARS: tuple[str, ...] = ("♡", "♥")


def r18_predicate_sql(alias: str = "") -> str:
    """Return a SQLite boolean expression matching a single R18 dialogue row.

    Uses literal `SUBSTR` / `INSTR` checks instead of `LIKE '%_h%'` so underscores
    are matched literally (e.g. `80_shion_st01` is NOT falsely classified as R18).
    Normalizes case and NULLs across `picture_name`, `clean_text`, and `jp_text`.
    """
    prefix = f"{alias}." if alias else ""
    pic = f"LOWER(COALESCE({prefix}picture_name, ''))"
    clean = f"COALESCE({prefix}clean_text, '')"
    jp = f"COALESCE({prefix}jp_text, '')"
    return (
        "("
        f"SUBSTR({pic}, 1, 3) = 'ev_' "
        f"OR SUBSTR({pic}, 1, 3) = 'cg_' "
        f"OR INSTR({pic}, '_h') > 0 "
        f"OR INSTR({clean}, '♡') > 0 "
        f"OR INSTR({clean}, '♥') > 0 "
        f"OR INSTR({jp}, '♡') > 0 "
        f"OR INSTR({jp}, '♥') > 0"
        ")"
    )


def r18_events_cte_sql(*, cte_name: str = "r18_events") -> str:
    """Return a SQLite `WITH <cte_name> AS (...)` CTE for R18 `(source_file, event_id)` scenes."""
    return (
        f"WITH {cte_name} AS (\n"
        "    SELECT DISTINCT source_file, event_id\n"
        "    FROM lines\n"
        "    WHERE event_id IS NOT NULL\n"
        "      AND source_file NOT LIKE 'Scripts.%'\n"
        f"      AND {r18_predicate_sql()}\n"
        ")"
    )


def is_r18_line(
    row: Mapping[str, Any],
    r18_events: set[tuple[str, int]] | None = None,
) -> bool:
    """Return True if a single dialogue row is R18 (equivalent to `r18_predicate_sql()` + scene set)."""
    pic = str(row.get("picture_name") or "").lower()
    if pic.startswith("ev_") or pic.startswith("cg_") or "_h" in pic:
        return True
    clean = str(row.get("clean_text") or "")
    jp = str(row.get("jp_text") or "")
    if any(ch in clean or ch in jp for ch in R18_HEART_CHARS):
        return True
    if r18_events:
        sf = str(row.get("source_file") or "")
        eid = row.get("event_id")
        if eid is not None and not sf.startswith("Scripts.") and (sf, int(eid)) in r18_events:
            return True
    return False
