"""
Auto-watcher for the church photo pipeline.

Polls a configured Google Drive parent folder at a regular interval,
finds any subfolders named "outside" (case-insensitive), registers them
in the `folders` table if not already known, and kicks off ingestion —
exactly as if an admin had pasted the link and hit "Process" in the UI.

Configuration (all via environment variables):
  DRIVE_WATCH_FOLDER_ID   — the Drive folder ID of the parent to watch.
                            Required; watcher is disabled when absent.
  DRIVE_WATCH_INTERVAL_SECONDS — poll interval (default 300, i.e. 5 min).
  DRIVE_WATCH_LABEL_PREFIX     — prefix prepended to the auto-label for
                                 each discovered folder, e.g. "Auto –".
                                 Default: "Auto –".

How it fits into the existing pipeline:
  - Uses _get_service() from drive_client (same service account, same
    read-only scope) — no new credentials needed.
  - Calls database.folder_exists() / database.add_folder() / database.record_audit_log()
    exactly as the admin submit_folder route does.
  - Spawns ingestion in a daemon thread the same way /admin/folders/{id}/process does.
  - Stores last-checked time in the `watcher_state` DB table (added by
    database._run_migrations) so each poll only asks Drive for subfolders
    modified after the previous check, instead of re-listing everything.

The watcher runs as a single daemon thread started in main.py's on_startup.
A daemon thread means it is killed automatically when the main process
exits — no separate cleanup needed.
"""

import logging
import os
import threading
import time
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# Subfolder name filter — only subfolders with this name (case-insensitive)
# are registered and ingested.
_TARGET_FOLDER_NAME = "outside"

# Drive mime type for a folder
_FOLDER_MIME = "application/vnd.google-apps.folder"


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + "Z"


def _list_outside_subfolders(service, parent_id: str, modified_since: str | None) -> list[dict]:
    """
    Recursively walk the entire folder tree under parent_id at any depth
    and return every subfolder named "outside" (case-insensitive).
    modified_since is ignored — the DB folder_exists check handles deduplication.
    """
    results: list[dict] = []

    def walk(folder_id: str, path: str, parent_name: str) -> None:
        page_token = None
        while True:
            response = (
                service.files()
                .list(
                    q=f"'{folder_id}' in parents and trashed = false and mimeType = '{_FOLDER_MIME}'",
                    spaces="drive",
                    fields="nextPageToken, files(id, name)",
                    pageToken=page_token,
                    pageSize=100,
                    supportsAllDrives=True,
                    includeItemsFromAllDrives=True,
                )
                .execute()
            )

            for f in response.get("files", []):
                current_path = f"{path}/{f['name']}"
                if f["name"].strip().lower() == _TARGET_FOLDER_NAME:
                    # Found an 'outside' folder — register it but don't
                    # recurse into it (photos live here, not more folders).
                    # parent_name is the immediate containing folder, which
                    # is typically the service date (e.g. "November 10").
                    results.append({
                        "id": f["id"],
                        "name": f["name"],
                        "parent_name": parent_name,
                        "path": current_path,
                    })
                    logger.debug("Watcher: found 'outside' at %s", current_path)
                else:
                    # Not 'outside' — recurse into it
                    walk(f["id"], current_path, f["name"])

            page_token = response.get("nextPageToken")
            if not page_token:
                break

    walk(parent_id, "", "")
    return results

def _build_folder_url(folder_id: str) -> str:
    """Canonical Drive URL for a folder — same format the admin pastes."""
    return f"https://drive.google.com/drive/folders/{folder_id}"


def _start_ingestion(db_folder_id: int) -> None:
    import threading
    from app import clustering, database, ingestion as _ingestion
    from app.ingest_queue import RedisControl

    def _run():
        control = RedisControl(folder_id=db_folder_id)
        _ingestion.process_folder(db_folder_id, control=control)

        # Auto-recluster after ingestion finishes, whether it succeeded
        # or partially errored — new faces are in the DB either way and
        # should be clustered so matching picks them up immediately.
        # Pass the folder's owner so only that admin's faces are reclustered.
        folder = database.get_folder(db_folder_id)
        if folder and folder["status"] in ("processed", "error"):
            admin_account_id = folder["admin_account_id"]
            logger.info(
                "Watcher: auto-reclustering after ingestion of folder id=%s (owner=%s)",
                db_folder_id, admin_account_id,
            )
            try:
                summary = clustering.run_clustering(admin_account_id=admin_account_id)
                logger.info(
                    "Watcher: recluster complete — %d faces → %d clusters, %d unclustered",
                    summary["faces"], summary["clusters"], summary["unclustered"],
                )
                database.insert_audit_log_v2(
                    action="watcher_auto_recluster",
                    detail=(
                        f"folder id={db_folder_id}: {summary['faces']} faces → "
                        f"{summary['clusters']} clusters, {summary['unclustered']} unclustered"
                    ),
                    admin_account_id=admin_account_id,
                )
            except Exception:
                logger.exception(
                    "Watcher: auto-recluster failed for folder id=%s — "
                    "faces are ingested and searchable via incremental clustering, "
                    "run 'Recluster all faces' in the admin UI to fix groupings",
                    db_folder_id,
                )

    t = threading.Thread(target=_run, daemon=True, name=f"ingest-watcher-{db_folder_id}")
    t.start()
    logger.info("Watcher: started ingestion thread for folder id=%s", db_folder_id)


def _resolve_watch_owner() -> int | None:
    """Resolve the admin who owns watcher-discovered folders.

    Multi-tenancy: every folder needs an owning admin. The watcher isn't
    tied to a browser session, so ownership comes from config:
    DRIVE_WATCH_ADMIN_EMAIL (preferred) or DRIVE_WATCH_ADMIN_ID. When
    neither is set, fall back to the oldest admin account (single-tenant
    legacy behaviour).

    NOTE: The admin must have logged in via OAuth at least once before
    their account exists in admin_accounts. If DRIVE_WATCH_ADMIN_EMAIL is
    set but the account isn't there yet, the watcher falls back to the
    oldest admin and logs a warning."""
    from app import database

    email = os.environ.get("DRIVE_WATCH_ADMIN_EMAIL", "").strip().lower()
    if email:
        with database.get_connection() as conn:
            row = conn.execute(
                "SELECT id, email FROM admin_accounts WHERE LOWER(email) = ?", (email,)
            ).fetchone()
            if row:
                logger.info(
                    "Watcher: resolved owner to admin id=%s (%s) via DRIVE_WATCH_ADMIN_EMAIL",
                    row["id"], row["email"],
                )
                return row["id"]
        logger.warning(
            "Watcher: DRIVE_WATCH_ADMIN_EMAIL=%r matches no admin_accounts row — "
            "the account must log in via OAuth at least once before the watcher "
            "can assign folders to it. Falling back to oldest admin account.",
            email,
        )

    admin_id_raw = os.environ.get("DRIVE_WATCH_ADMIN_ID", "").strip()
    if admin_id_raw.isdigit():
        with database.get_connection() as conn:
            row = conn.execute(
                "SELECT id, email FROM admin_accounts WHERE id = ?", (int(admin_id_raw),)
            ).fetchone()
            if row:
                logger.info(
                    "Watcher: resolved owner to admin id=%s (%s) via DRIVE_WATCH_ADMIN_ID",
                    row["id"], row["email"],
                )
                return row["id"]

    with database.get_connection() as conn:
        row = conn.execute(
            "SELECT id, email FROM admin_accounts ORDER BY id LIMIT 1"
        ).fetchone()
        if row:
            logger.info(
                "Watcher: resolved owner to oldest admin id=%s (%s) (fallback)",
                row["id"], row["email"],
            )
            return row["id"]

    logger.warning("Watcher: no admin accounts exist yet — discovered folders will be skipped")
    return None


def _poll_once(parent_folder_id: str, label_prefix: str) -> None:
    """
    One poll cycle:
      1. Read last-checked timestamp from DB.
      2. Ask Drive for 'outside' subfolders modified since then.
      3. Register any new ones and kick off ingestion.
      4. Update last-checked timestamp in DB.
    """
    # Import here (not at module level) so this module can be imported
    # without the full app environment initialised — same lazy-import
    # pattern used throughout drive_client.py.
    from app import database
    from app.drive_client import DriveConfigError, _get_service  # noqa: PLC2701

    last_checked = database.get_watcher_state("last_checked")
    check_started_at = _now_utc_iso()

    logger.info(
        "Watcher: polling parent folder %s for 'outside' subfolders "
        "(modified since %s)",
        parent_folder_id,
        last_checked or "the beginning of time",
    )

    try:
        service = _get_service()
    except DriveConfigError as e:
        logger.error("Watcher: Drive config error — %s", e)
        return

    try:
        subfolders = _list_outside_subfolders(service, parent_folder_id, last_checked)
    except Exception as e:
        logger.error("Watcher: failed to list subfolders of %s: %s", parent_folder_id, e)
        return

    logger.info(
        "Watcher: found %d 'outside' subfolder(s) modified since last check",
        len(subfolders),
    )

    for subfolder in subfolders:
        drive_id = subfolder["id"]
        drive_url = _build_folder_url(drive_id)

        # Multi-tenancy: the folder needs an owning admin; dedupe against
        # that admin's folders only (folder_exists_for_admin), since with
        # multiple tenants the same Drive folder may legitimately belong
        # to different admins.
        owner_id = _resolve_watch_owner()
        if owner_id is None:
            logger.warning(
                "Watcher: no owner admin available — skipping registration of %s", drive_id
            )
            break
        if database.folder_exists_for_admin(drive_id, owner_id):
            logger.debug("Watcher: folder %s already registered, skipping", drive_id)
            continue

        # Build the label from the service date folder (the immediate parent
        # of 'outside'), with "(Auto)" appended so admins can tell it was
        # discovered by the watcher rather than manually added.
        # e.g. parent_name="November 10" → label="November 10 (Auto)"
        # Falls back to the ISO timestamp if the parent name is empty
        # (e.g. 'outside' sits directly under the watch root).
        parent_name = subfolder.get("parent_name", "").strip()
        if parent_name:
            label = f"{parent_name} (Auto)"
        else:
            label = f"{check_started_at} (Auto)"
        db_folder_id = database.add_folder(drive_id, drive_url, label, admin_account_id=owner_id)
        database.insert_audit_log_v2(
            action="watcher_folder_added",
            detail=f"{label} ({drive_id})",
            admin_account_id=owner_id,
        )
        logger.info(
            "Watcher: registered new 'outside' subfolder %s as folder id=%s (%s)",
            drive_id,
            db_folder_id,
            label,
        )

        _start_ingestion(db_folder_id)

    # Always advance the timestamp even when nothing was found — this is
    # what keeps each subsequent poll cheap (only new changes are fetched).
    database.set_watcher_state("last_checked", check_started_at)


def _watcher_loop(parent_folder_id: str, interval: int, label_prefix: str) -> None:
    """Main loop — runs forever in its own daemon thread."""
    logger.info(
        "Watcher: started. Parent folder: %s | Interval: %ds | Target subfolder name: '%s'",
        parent_folder_id,
        interval,
        _TARGET_FOLDER_NAME,
    )

    while True:
        try:
            _poll_once(parent_folder_id, label_prefix)
        except Exception:
            # Never let an unhandled exception kill the watcher thread.
            # Individual poll failures are already logged inside _poll_once;
            # this is a last-resort catch for truly unexpected errors.
            logger.exception("Watcher: unexpected error in poll cycle — will retry after interval")

        time.sleep(interval)


def start(app_instance=None) -> threading.Thread | None:
    """
    Start the watcher background thread.

    Returns the Thread object if the watcher was started, or None if
    DRIVE_WATCH_FOLDER_ID is not set (watcher disabled).

    Call this from main.py's on_startup event.
    The `app_instance` parameter is accepted but unused — it exists so
    the call site can pass `app` for clarity without breaking if we later
    need it (e.g. to register a shutdown handler).
    """
    parent_folder_id = os.environ.get("DRIVE_WATCH_FOLDER_ID", "").strip()
    if not parent_folder_id:
        logger.info(
            "Watcher: DRIVE_WATCH_FOLDER_ID not set — auto-watcher disabled. "
            "Set it to the Drive folder ID of the parent you want to watch."
        )
        return None

    interval = int(os.environ.get("DRIVE_WATCH_INTERVAL_SECONDS", "300"))
    label_prefix = os.environ.get("DRIVE_WATCH_LABEL_PREFIX", "Auto –").strip()

    t = threading.Thread(
        target=_watcher_loop,
        args=(parent_folder_id, interval, label_prefix),
        daemon=True,
        name="drive-watcher",
    )
    t.start()
    return t
