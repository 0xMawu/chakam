"""
Automatic updates: watches organisers' Google Drive folders.

Each organiser can turn this on for one parent folder (the drive_watches
table). Every few minutes this looks inside each of them for subfolders named
"outside", at any depth, adds the new ones to that organiser's church, and
processes them just as if the organiser had pasted the link and pressed
Process. The folder that contains "outside" gives the service date:

    Sunday photos/            <- the watched folder
        2026-12-20/
            outside/          <- found, shown to guests as 20 December 2026

DRIVE_WATCH_INTERVAL_SECONDS sets how often it looks (default 300).
DRIVE_WATCH_FOLDER_ID and DRIVE_WATCH_ADMIN_EMAIL/ID are the older way to set
up a single watched folder; they are copied into the database once.
"""
import logging
import os
import threading
from datetime import datetime, timedelta, timezone

from app import churches, clustering, database, ingest_queue, plans
from app.labels import SERVICE_NAME, format_date, format_service_label, parse_date

logger = logging.getLogger(__name__)

TARGET_FOLDER_NAME = "outside"
INTERVAL_SECONDS = int(os.environ.get("DRIVE_WATCH_INTERVAL_SECONDS", "300"))

_FOLDER_MIME = "application/vnd.google-apps.folder"
# Limits for one check, in case somebody shares their whole Drive.
_MAX_DEPTH = 6
_MAX_FOLDERS = 1000
# How long a folder is checked for photos added after it was first processed.
_RECHECK_DAYS = 14

NEEDS_PLAN = "Paused, because automatic updates are part of the paid plan. They carry on once your church has one."

_check_now = threading.Event()


def check_soon() -> None:
    """Look again now instead of waiting for the next turn."""
    _check_now.set()


def _subfolders(service, folder_id: str):
    page_token = None
    while True:
        response = service.files().list(
            q=f"'{folder_id}' in parents and trashed = false and mimeType = '{_FOLDER_MIME}'",
            spaces="drive",
            fields="nextPageToken, files(id, name)",
            pageToken=page_token,
            pageSize=100,
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        ).execute()
        yield from response.get("files", [])
        page_token = response.get("nextPageToken")
        if not page_token:
            return


def find_service_folders(service, parent_id: str) -> list[dict]:
    """Every subfolder named "outside" (any case), with the name of the
    folder it sits in. Doesn't look inside an "outside" folder."""
    found = []
    waiting = [(parent_id, "", 0)]
    looked_in = 0
    while waiting and looked_in < _MAX_FOLDERS:
        folder_id, name, depth = waiting.pop(0)
        looked_in += 1
        for child in _subfolders(service, folder_id):
            if child["name"].strip().lower() == TARGET_FOLDER_NAME:
                found.append({"id": child["id"], "parent_name": name.strip()})
            elif depth < _MAX_DEPTH:
                waiting.append((child["id"], child["name"], depth + 1))
    return found


def _start_ingestion(folder_id: int) -> None:
    def group_people():
        folder = database.get_folder(folder_id)
        if folder is None or folder["status"] not in ("processed", "error"):
            return
        try:
            summary = clustering.run_clustering(admin_account_id=folder["admin_account_id"])
            database.insert_audit_log_v2(
                action="watcher_auto_recluster",
                detail=f"{folder['label']}: {summary['faces']} faces, {summary['clusters']} people",
                admin_account_id=folder["admin_account_id"],
            )
        except Exception:
            # Selfie matching doesn't need the groups, so guests lose nothing.
            logger.exception("Couldn't group people after folder id=%s", folder_id)

    database.update_folder_status(folder_id, "processing")
    ingest_queue.start_local(folder_id, on_finish=group_people)


def _has_new_photos(folder) -> bool:
    """True when photos were added to a recent folder after it was processed,
    e.g. because it was found halfway through the organiser's upload."""
    from app.drive_client import list_images_in_folder
    from app.ingestion import MAX_PHOTOS_PER_FOLDER

    since = (datetime.now(timezone.utc) - timedelta(days=_RECHECK_DAYS)).strftime("%Y-%m-%d %H:%M:%S")
    if folder["status"] != "processed" or folder["date_added"] < since:
        return False
    limit = plans.photo_limit(folder["church_id"], MAX_PHOTOS_PER_FOLDER)
    return min(len(list_images_in_folder(folder["drive_folder_id"])), limit) > folder["total_count"]


def check_watch(watch: dict) -> None:
    """One look at one organiser's folder. What went wrong, if anything, is
    saved for them to see on their Automatic updates page."""
    from app.drive_client import DriveConfigError, _get_service

    if not plans.has_features(watch["church_id"]):
        churches.record_watch_check(watch["id"], NEEDS_PLAN)
        return
    error = None
    try:
        for found in find_service_folders(_get_service(), watch["parent_folder_id"]):
            existing = database.get_folder_by_drive_id(found["id"])
            if existing is not None:
                if existing["admin_account_id"] == watch["admin_account_id"] and _has_new_photos(existing):
                    _start_ingestion(existing["id"])
                continue
            if database.is_deleted_folder(watch["admin_account_id"], found["id"]):
                continue
            error = plans.event_problem(watch["church_id"], watch["admin_account_id"])
            if error:
                continue
            day = parse_date(found["parent_name"])
            label = format_date(day) if day else format_service_label(found["parent_name"]) or "Church service"
            folder_id = database.add_folder(
                found["id"],
                f"https://drive.google.com/drive/folders/{found['id']}",
                f"{label} (Auto)",
                admin_account_id=watch["admin_account_id"],
                church_id=watch["church_id"],
                event_name=SERVICE_NAME if day else label,
                event_date=day.isoformat() if day else None,
                visibility=watch["visibility"],
            )
            database.insert_audit_log_v2(
                action="watcher_folder_added", detail=label, admin_account_id=watch["admin_account_id"]
            )
            _start_ingestion(folder_id)
    except DriveConfigError:
        logger.exception("Automatic updates: Google Drive isn't set up on the server")
        error = "Chakam's connection to Google Drive isn't set up. Please tell the site owner."
    except Exception as e:
        logger.warning("Automatic updates: watch id=%s failed: %s", watch["id"], e)
        error = "Chakam couldn't open your folder. Check that it's still shared, then press Check now."
    churches.record_watch_check(watch["id"], error)


def _loop() -> None:
    while True:
        _check_now.clear()
        try:
            for watch in churches.enabled_watches():
                check_watch(watch)
        except Exception:
            # One bad round must never end the thread.
            logger.exception("Automatic updates: round failed, trying again later")
        _check_now.wait(INTERVAL_SECONDS)


def _import_old_settings() -> None:
    """Copy the environment-variable setup into the database, once, so that
    turning it off on the page afterwards sticks."""
    parent_id = os.environ.get("DRIVE_WATCH_FOLDER_ID", "").strip()
    if not parent_id or database.get_watcher_state("env_watch_imported"):
        return
    email = os.environ.get("DRIVE_WATCH_ADMIN_EMAIL", "").strip().lower()
    account_id = os.environ.get("DRIVE_WATCH_ADMIN_ID", "").strip()
    with database.get_connection() as conn:
        row = None
        if email:
            row = conn.execute("SELECT id FROM admin_accounts WHERE LOWER(email) = ?", (email,)).fetchone()
        if row is None and account_id.isdigit():
            row = conn.execute("SELECT id FROM admin_accounts WHERE id = ?", (int(account_id),)).fetchone()
        if row is None:
            row = conn.execute("SELECT id FROM admin_accounts ORDER BY id LIMIT 1").fetchone()
    if row is None:
        return
    if churches.get_watch(row["id"]) is None:
        mine = churches.joined(row["id"])
        churches.save_watch(row["id"], mine[0]["id"] if mine else None, parent_id, "public")
    database.set_watcher_state("env_watch_imported", "1")


def start() -> threading.Thread:
    """Called once when the app starts."""
    try:
        _import_old_settings()
    except Exception:
        logger.exception("Automatic updates: couldn't copy the old settings")
    thread = threading.Thread(target=_loop, daemon=True, name="drive-watcher")
    thread.start()
    return thread
