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
