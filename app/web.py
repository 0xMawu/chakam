"""Things every page needs: templates, one-time messages, links and QR codes,
and the places photos are stored."""
import hashlib
import hmac
import logging
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from fastapi import Request
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates

from app import auth, churches, database, object_storage, plans
from app.labels import activity_label, format_timestamp_date

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(__file__)
_DATA_DIR = Path(BASE_DIR).parent / "data"
THUMB_CACHE_DIR = _DATA_DIR / "thumb_cache"
FACE_THUMB_CACHE_DIR = _DATA_DIR / "face_thumb_cache"
UPLOAD_CACHE_DIR = _DATA_DIR / "upload_cache"

# "thumb" fills the galleries; "large" is for the opened photo.
PHOTO_SIZES = {"thumb": 300, "large": 1600}

# Limits per organiser, so an open sign-up can't fill the server. They don't
# apply to the site owner.
EVENTS_PER_MONTH = int(os.environ.get("EVENTS_PER_MONTH", "30"))
MAX_WAITING_CHURCHES = int(os.environ.get("MAX_WAITING_CHURCHES", "3"))
MAX_NAME_LENGTH = 120

_is_production = bool(os.environ.get("RAILWAY_ENVIRONMENT") or os.environ.get("RAILWAY_PROJECT_ID"))
SESSION_SECRET = os.environ.get("SESSION_SECRET", "dev-only-insecure-secret")

templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))
templates.env.filters["nice_date"] = format_timestamp_date
templates.env.filters["activity"] = activity_label
templates.env.filters["place"] = churches.place_label


def admin_nav(request: Request) -> dict:
    """What the organiser menu shows besides its fixed links."""
    admin_id = auth.get_admin_id(request)
    is_owner = auth.is_site_owner(admin_id)
    return {
        "is_owner": is_owner,
        "waiting": churches.count_waiting() if is_owner else 0,
        "payments": plans.count_waiting_payments() if is_owner else 0,
        "removals": churches.count_removal_requests(admin_id) if admin_id is not None else 0,
        "reminders": plans.reminders(churches.joined(admin_id)) if admin_id is not None else [],
    }


templates.env.globals["admin_nav"] = admin_nav
templates.env.globals["plans"] = plans


def go(url: str, status_code: int = 303) -> RedirectResponse:
    return RedirectResponse(url=url, status_code=status_code)


def flash(request: Request, *, error: str | None = None, success: str | None = None) -> None:
    """A message for the next page. Forms answer with a redirect, so
    refreshing the page afterwards never sends the form a second time."""
    request.session["flash"] = {"error": error, "success": success}


def take_flash(request: Request) -> dict:
    return request.session.pop("flash", None) or {"error": None, "success": None}


def require_church(request: Request) -> RedirectResponse | None:
    """Guard for pages that add photos: signed in, and has set their church."""
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    if not churches.joined(auth.get_admin_id(request)):
        return go("/admin/my-church")
    return None


def public_url(request: Request, path: str) -> str:
    base = os.environ.get("PUBLIC_URL", "").rstrip("/")
    if not base:
        scheme = "https" if _is_production else request.url.scheme
        base = f"{scheme}://{request.headers.get('host', request.url.netloc)}"
    return base + path


def share_details(request: Request, share_code: str) -> dict:
    import segno

    url = public_url(request, f"/e/{share_code}")
    return {"url": url, "qr": segno.make(url, error="m").png_data_uri(scale=10, border=3)}


def drive_proof_code(admin_id: int) -> str:
    """The folder name that shows a Drive folder is this organiser's."""
    digest = hmac.new(SESSION_SECRET.encode(), f"drive-proof:{admin_id}".encode(), hashlib.sha256)
    return f"chakam-{digest.hexdigest()[:8]}"


def drive_folder_problem(folder_id: str, admin_id: int) -> str | None:
    """Why this organiser can't use this Drive folder, or None if they can."""
    from app import drive_client

    if auth.is_site_owner(admin_id):
        return None
    account = database.get_admin_account(admin_id)
    try:
        drive_client.check_folder_access(folder_id, account["email"], drive_proof_code(admin_id))
    except drive_client.DriveAccessError as e:
        return str(e)
    except Exception:
        logger.exception("Couldn't check a Drive folder")
        return "Chakam couldn't reach Google Drive just now. Please try again in a minute."
    return None


def read_event_form(form, admin_id: int, *, consent_needed: bool = True) -> tuple[dict, str | None]:
    """The church, name, date and visibility every set of photos needs.
    Returns what was typed, tidied up, and what's wrong with it, if anything."""
    mine = churches.joined(admin_id)
    values = {
        "name": " ".join((form.get("name") or "").split()),
        "event_date": (form.get("event_date") or "").strip(),
        "visibility": "public" if form.get("visibility") == "public" else "private",
        "church_id": None,
        "consent": bool(form.get("consent")),
    }
    chosen = str(form.get("church_id") or "")
    church = next((c for c in mine if str(c["id"]) == chosen), mine[0] if len(mine) == 1 and not chosen else None)
    if church is None:
        return values, "Choose which church this is for."
    values["church_id"] = church["id"]
    if not values["name"]:
        return values, "Give the event a name."
    if len(values["name"]) > MAX_NAME_LENGTH:
        return values, f"Keep the event name under {MAX_NAME_LENGTH} characters."
    try:
        day = date.fromisoformat(values["event_date"])
    except ValueError:
        return values, "Choose the date the event took place."
    # One day of slack: it can already be tomorrow where the organiser is.
    if day > datetime.now(timezone.utc).date() + timedelta(days=1):
        return values, "That date is in the future. Choose the date the event took place."
    if day.year < 1990:
        return values, "Check the year of that date."
    values["event_date"] = day.isoformat()
    if consent_needed and not values["consent"]:
        return values, "Please confirm that you have permission to share these photos."
    return values, None


def over_event_limit(admin_id: int, church_id: int) -> str | None:
    if plans.enabled():
        return plans.event_problem(church_id, admin_id)
    if auth.is_site_owner(admin_id) or churches.count_recent_events(admin_id) < EVENTS_PER_MONTH:
        return None
    return f"You've added {EVENTS_PER_MONTH} events in the last 30 days, which is the most one account can add."


def photo_cache_key(drive_file_id: str, size: str) -> str:
    safe_id = "".join(c for c in drive_file_id if c.isalnum() or c in "-_")
    return f"{safe_id}.jpg" if size == "thumb" else f"{safe_id}_{size}.jpg"


def delete_stored_images(stored: dict) -> None:
    """Remove every image kept for a deleted folder, event or photo:
    thumbnails, face crops, and (for events) the uploaded originals."""
    for file_id in stored["drive_file_ids"]:
        for size in PHOTO_SIZES:
            object_storage.delete(photo_cache_key(file_id, size), local_dir=THUMB_CACHE_DIR)
    for face_id in stored["face_ids"]:
        object_storage.delete(f"{face_id}.jpg", local_dir=FACE_THUMB_CACHE_DIR)
    for key in stored["storage_keys"]:
        object_storage.delete(key, local_dir=UPLOAD_CACHE_DIR)
