"""
Event reports: how many people searched an event and saved photos from it.

Only totals are kept. Who searched is never written down: the visitor's own
signed cookie remembers which events they were already counted for, so the
same phone isn't counted as a new person every time.
"""
import logging

from fastapi import Request

from app import database

logger = logging.getLogger(__name__)

_COUNTS = ("searches", "people_searched", "people_found", "photos_saved", "people_saved")
# Few enough to fit in the cookie next to everything else it holds.
_REMEMBERED = 12


def _first_time(request: Request, what: str, kind: str, event_id: int) -> bool:
    mark = f"{what}{kind[0]}{event_id}"
    seen = request.session.get("counted", [])
    if mark in seen:
        return False
    request.session["counted"] = [mark, *seen][:_REMEMBERED]
    return True


def _add(kind: str, event_id: int, **counts: int) -> None:
    """Counting must never get in a guest's way, so problems are only logged."""
    try:
        values = [counts.get(name, 0) for name in _COUNTS]
        with database.get_connection() as conn:
            conn.execute(
                f"INSERT INTO event_stats (kind, event_id, {', '.join(_COUNTS)}) VALUES (?, ?, ?, ?, ?, ?, ?) "
                f"ON CONFLICT (kind, event_id) DO UPDATE SET "
                + ", ".join(f"{name} = event_stats.{name} + excluded.{name}" for name in _COUNTS),
                (kind, event_id, *values),
            )
            conn.commit()
    except database.DB_ERRORS:
        logger.exception("Couldn't update the report for %s id=%s", kind, event_id)


def count_search(request: Request, kind: str, event_id: int, found: bool) -> None:
    _add(
        kind, event_id, searches=1,
        people_searched=int(_first_time(request, "s", kind, event_id)),
        people_found=int(found and _first_time(request, "f", kind, event_id)),
    )


def count_saved(request: Request, file_ids: list[str]) -> None:
    """Photos a guest downloaded. All of them come from one event."""
    if not file_ids:
        return
    with database.get_connection() as conn:
        photo = conn.execute(
            "SELECT folder_id, program_id FROM photos WHERE drive_file_id = ?", (file_ids[0],)
        ).fetchone()
    if photo is None:
        return
    kind, event_id = ("program", photo["program_id"]) if photo["program_id"] else ("folder", photo["folder_id"])
    if event_id is not None:
        _add(kind, event_id, photos_saved=len(file_ids),
             people_saved=int(_first_time(request, "d", kind, event_id)))


def for_church(church_id: int, admin_id: int | None = None) -> list[dict]:
    """Every event and service of a church with its totals, newest first.
    With an account id, only the ones that person added."""
    found = []
    totals = ", ".join(f"COALESCE(s.{name}, 0) AS {name}" for name in _COUNTS)
    mine, params = ("", (church_id,)) if admin_id is None else (" AND e.admin_account_id = ?", (church_id, admin_id))
    with database.get_connection() as conn:
        for kind, table, name, added in (
            ("program", "programs", "e.name", "e.created_at"),
            ("folder", "folders", "COALESCE(NULLIF(e.event_name, ''), e.label)", "e.date_added"),
        ):
            found += [{**dict(r), "kind": kind} for r in conn.execute(
                f"""SELECT e.id, {name} AS name, COALESCE(e.event_date, {added}) AS day, {totals}
                FROM {table} e LEFT JOIN event_stats s ON s.kind = '{kind}' AND s.event_id = e.id
                WHERE e.church_id = ?{mine}""", params,
            ).fetchall()]
    return sorted(found, key=lambda e: (e["day"], e["id"]), reverse=True)


def totals(events: list[dict]) -> dict:
    return {name: sum(e[name] for e in events) for name in _COUNTS}
