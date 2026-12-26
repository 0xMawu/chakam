"""
Display formatting for service labels and dates.

Folder labels reach the database from two places (the admin form and the
Drive watcher), so the same day can be stored as "29 November 2026" or
"29-11-2026 (Auto)". Guests should always see one style.
"""
import re
from datetime import date, datetime

# What a service is called when it only has a date.
SERVICE_NAME = "Church service"

_AUTO_SUFFIX_RE = re.compile(r"\s*\(Auto\)\s*$", re.IGNORECASE)
_DATE_FORMATS = (
    "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y",
    "%d %B %Y", "%d %b %Y", "%B %d %Y", "%B %d, %Y", "%b %d %Y", "%b %d, %Y",
)


def format_date(value: date) -> str:
    return f"{value.day} {value.strftime('%B %Y')}"


def parse_date(text: str | None) -> date | None:
    """The date a label stands for, or None if it isn't a plain date."""
    text = _AUTO_SUFFIX_RE.sub("", text or "").strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def format_service_label(label: str) -> str:
    """"29-11-2026 (Auto)" -> "29 November 2026". Labels that aren't a
    plain date are kept as written, minus the "(Auto)" marker."""
    parsed = parse_date(label)
    if parsed:
        return format_date(parsed)
    return _AUTO_SUFFIX_RE.sub("", label or "").strip() or (label or "")


def format_timestamp_date(value: str | None) -> str:
    """"2026-12-09 10:00:00" -> "9 December 2026"."""
    if not value:
        return ""
    try:
        return format_date(date.fromisoformat(value[:10]))
    except ValueError:
        return value[:10]


def guest_event_list(events: list[dict]) -> list[dict]:
    """Events and services for guests, newest first, each with a title, a date
    and its address, plus its church when the event was found by searching.
    Two at one church with the same title and date get a number, so they can
    still be told apart."""
    out = []
    for event in events:
        if event["kind"] == "program":
            when = event["event_date"] or event["created_at"][:10]
            out.append({
                "title": event["name"], "date": format_timestamp_date(when), "sort": when,
                "url": f"/events/{event['id']}/find", "count": event["photo_count"], "ready": True,
            })
        else:
            label = format_service_label(event["label"])
            parsed = parse_date(event["label"])
            when = event["event_date"] or (parsed.isoformat() if parsed else event["date_added"][:10])
            out.append({
                "title": event["event_name"] or (label if not parsed else SERVICE_NAME),
                "date": format_timestamp_date(when), "sort": when,
                "url": f"/find/photos/{event['id']}", "count": 0, "ready": event["status"] == "processed",
            })
    for item, event in zip(out, events):
        item["church"] = ", ".join(filter(None, (event.get("church_name"), event.get("church_town"))))
    out.sort(key=lambda e: e["sort"], reverse=True)
    totals: dict[tuple, int] = {}
    for event in out:
        key = (event["title"], event["date"], event["church"])
        totals[key] = totals.get(key, 0) + 1
    seen: dict[tuple, int] = {}
    for event in out:
        key = (event["title"], event["date"], event["church"])
        if totals[key] > 1:
            seen[key] = seen.get(key, 0) + 1
            event["title"] = f"{event['title']} (set {seen[key]})"
    return out


# What organisers see for a Drive folder's status, and the badge's colour.
_FOLDER_STATES = {
    "processed": ("Online", "active"),
    "processing": ("Getting ready", "pending"),
    "paused": ("Paused", "pending"),
    "pending": ("Not started", "pending"),
    "cancelled": ("Stopped", "problem"),
    "error": ("Needs attention", "problem"),
}


def folder_state(status: str, photo_count: int) -> dict:
    empty = status == "processed" and not photo_count
    text, kind = ("No photos found", "problem") if empty else _FOLDER_STATES[status]
    return {"text": text, "kind": kind}


def organiser_photo_list(programs: list[dict], folders: list, busy: set[int], church_names: dict[int, str]) -> list[dict]:
    """Everything an organiser has added, uploads and Drive folders together,
    newest first."""
    out = []
    for p in programs:
        when = p["event_date"] or p["created_at"][:10]
        state = ("Offline", "inactive") if p["status"] != "active" else (
            ("No photos yet", "pending") if not p["photo_count"] else
            ("Getting ready", "pending") if p["id"] in busy else ("Online", "active")
        )
        out.append({
            "title": p["name"], "sort": when, "date": format_timestamp_date(when), "count": p["photo_count"],
            "url": f"/admin/events/programs/{p['id']}", "church": church_names.get(p["church_id"], ""),
            "state": state[0], "kind": state[1],
        })
    for f in folders:
        label = format_service_label(f["label"])
        parsed = parse_date(f["label"])
        when = f["event_date"] or (parsed.isoformat() if parsed else f["date_added"][:10])
        state = folder_state(f["status"], f["photo_count"])
        out.append({
            "title": f["event_name"] or (SERVICE_NAME if parsed else label), "sort": when,
            "date": format_timestamp_date(when), "count": f["photo_count"],
            "url": f"/admin/folders/{f['id']}", "church": church_names.get(f["church_id"], ""),
            "state": state["text"], "kind": state["kind"],
        })
    return sorted(out, key=lambda e: e["sort"], reverse=True)


_ACTIVITY = {
    "program_created": "Event added",
    "program_status_changed": "Event put online or offline",
    "program_deleted": "Event deleted",
    "event_edited": "Details changed",
    "photos_uploaded": "Photos uploaded",
    "folder_added": "Google Drive folder added",
    "folder_process_started": "Started on a folder's photos",
    "folder_deleted": "Google Drive folder deleted",
    "folder_over_limit": "Photos left out, over the limit",
    "watcher_folder_added": "Service added by automatic updates",
    "watcher_auto_recluster": "People grouped by automatic updates",
    "recluster_all": "People grouped again",
    "faces_grouped": "Faces put together as one person",
    "face_moved": "Face moved to another person",
    "photo_removal_asked": "Photo removal asked for",
    "photo_removed": "Photo removed for good",
    "photo_restored": "Photo put back",
    "db_backup_downloaded": "Backup downloaded",
}


def activity_label(action: str) -> str:
    """"church_added" -> "Church added", unless there's a clearer way to say it."""
    return _ACTIVITY.get(action) or action.replace("_", " ").capitalize()
