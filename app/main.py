"""
Church Photo Finder — Phases 1-6, plus real-world hardening.

Scope so far (see Section 8 of the spec for the full build order):
  Phase 1 — Admin folder-link intake.
  Phase 2 — Ingestion pipeline (Drive download + face detection/embedding).
  Phase 3 — Clustering (DBSCAN over all face embeddings).
  Phase 4 — Live selfie capture, member-facing. A camera-only page at
    /find that captures a single frame from the browser's live video
    stream (no <input type="file"> anywhere in this flow — hard
    requirement per spec Section 7) and posts it to /find/capture.
  Phase 5 — Matching endpoint (backend). /find/capture detects a face in
    the captured frame, embeds it (reusing face_processing, the same code
    path ingestion uses), and compares it against every current cluster
    centroid (app/matching.py). The photos belonging to the single
    closest cluster are returned if that cluster is within
    MATCH_THRESHOLD — otherwise a "no match" response, same
    precision-over-recall stance as clustering (spec Section 7).
  Phase 6 — Gallery view. Matched photos render as an actual thumbnail
    gallery in find.html rather than plain Drive links, served through
    the signed, short-lived tokens in /find/photo/{token} (see
    app/tokens.py) so the browser never sees a raw, guessable Drive file
    id for a photo it hasn't actually matched.

Hardening added alongside Phase 6, since a publicly-reachable biometric
matching endpoint and an admin panel with a single shared password both
needed more than "it works" before pointing this at real users:
  - Rate limiting (app/security.py) on /find/capture (expensive,
    unauthenticated) and /admin/login (brute-forceable password).
  - Constant-time password comparison on login.
  - /healthz for load balancer / uptime-monitor checks.
  - An audit_log table + /admin/audit recording folder/cluster admin
    actions.
  - /admin/backup for an on-demand, consistency-safe DB snapshot
    download.
  - Indices on faces.cluster_id / faces.photo_id / photos.folder_id so
    the query patterns used throughout database.py don't degrade to full
    table scans as the photo library grows.
"""
from dotenv import load_dotenv
load_dotenv()

import base64
import binascii
import json
import logging
import os
import secrets
import sqlite3
import time
from pathlib import Path

from fastapi import FastAPI, Form, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

from app import auth, clustering, database, drive_watcher, ingest_queue, ingestion, matching, object_storage, oauth, security, tokens
from app.drive_utils import InvalidDriveFolderLink, extract_folder_id
from app.face_processing import ImageDecodeError, detect_faces

logger = logging.getLogger(__name__)

# A single JPEG/PNG frame from a phone camera is comfortably under this;
# anything bigger is either a much higher resolution than needed or not a
# single-frame capture, so it's rejected rather than processed.
MAX_SELFIE_BYTES = 8 * 1024 * 1024

# Plain Drive "view" link for a file id — enough for a member to open/save
# their own matched photo. Doesn't require any extra Drive API scope beyond
# what ingestion already has, since it's just a URL template.
DRIVE_VIEW_URL = "https://drive.google.com/file/d/{file_id}/view"

logging.basicConfig(level=logging.INFO, force=True)

# Phase 7 §9: whether a folder is currently processing/queued, and
# pause/stop signaling, both now live in Redis via app.ingest_queue
# (RedisControl/is_active) instead of the in-memory set + dict that used
# to live here — see ingest_queue.py's module docstring for why.

# Both limiters are in-memory / per-process — see security.RateLimiter's
# docstring for what that means for a multi-instance deployment.
# /find/capture: unauthenticated and runs real face detection per
# request, so it's both the most abuse-prone and the most expensive route
# in the app. /admin/login: a shared password with no per-user lockout,
# so this is the only thing slowing down a brute-force attempt.
FIND_CAPTURE_LIMITER = security.RateLimiter(max_requests=8, window_seconds=5 * 60)
LOGIN_LIMITER = security.RateLimiter(max_requests=10, window_seconds=15 * 60)

BASE_DIR = os.path.dirname(__file__)
THUMB_CACHE_DIR = Path(BASE_DIR).parent / "data" / "thumb_cache"

app = FastAPI(title="Church Photo Finder")

# SESSION_SECRET must be set to a real random value in production (see README).
_is_production = os.environ.get("RAILWAY_ENVIRONMENT") or os.environ.get("RAILWAY_PROJECT_ID")
app.add_middleware(
    SessionMiddleware,
    secret_key=os.environ.get("SESSION_SECRET", "dev-only-insecure-secret"),
    https_only=bool(_is_production),
    same_site="lax",
)

app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))


@app.on_event("startup")
def on_startup():
    # uvicorn --reload re-configures logging on every worker (re)start,
    # which can wipe out the logging.basicConfig() call above (that's why
    # the terminal only ever showed uvicorn's own log lines, never
    # app.ingestion's "Listed N image(s)..."/"Zero images found..." lines,
    # even though process_folder() was running fine and hitting those
    # exact log calls). Re-apply it here so it survives a reload.
    logging.basicConfig(level=logging.INFO, force=True)
    logging.getLogger("app").setLevel(logging.INFO)
    database.init_db()
    # Phase 7 §9: only resets folders with no active RQ job, not every
    # processing/paused row unconditionally (see ingest_queue's docstring
    # for why the old database.reset_stuck_processing_folders() was wrong
    # once ingestion could outlive a web-process restart). If Redis isn't
    # reachable yet at startup, skip reconciliation rather than crashing
    # the whole app over it -- folders will just show their current
    # (possibly stale) status until the next successful startup or a
    # manual retry.
    try:
        ingest_queue.reconcile_stuck_folders()
    except Exception:
        logger.exception("Skipping stuck-folder reconciliation -- couldn't reach Redis.")

    import os as _os_reset; _rf = str(__import__("pathlib").Path(BASE_DIR).parent / "data" / ".data_reset_v1"); _os_reset.path.exists(_rf) or (database.delete_all_folders(), __import__("pathlib").Path(_rf).parent.mkdir(parents=True,exist_ok=True), open(_rf,"w").close(), logger.info("One-time reset done.")); del _os_reset; drive_watcher.start()   # ← add this


@app.get("/", response_class=HTMLResponse)
def root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

@app.get("/healthz")
def healthz():
    """Liveness/readiness check for a load balancer or uptime monitor.
    Also confirms the DB file is actually reachable, not just that the
    process is up — a stuck/corrupt DB should show as unhealthy, not as
    a false "ok"."""
    try:
        with database.get_connection() as conn:
            conn.execute("SELECT 1")
        return JSONResponse({"status": "ok"})
    except Exception as e:
        logger.exception("Health check failed")
        return JSONResponse({"status": "error", "detail": str(e)}, status_code=503)


@app.get("/admin/login", response_class=HTMLResponse)
def oauth_login_page(request: Request):
    if auth.get_admin_id(request) is not None:
        return RedirectResponse(url="/admin", status_code=303)
    return templates.TemplateResponse(
        "admin_login.html",
        {
            "request": request,
            "oauth_error": request.query_params.get("oauth_error"),
        },
    )


@app.post("/admin/login", response_class=HTMLResponse)
def login_submit(request: Request, password: str = Form(...)):
    # The shared-password login is replaced by Google OAuth (task 10).
    # This stub keeps the route registered so existing bookmarks / HTML
    # forms don't 404, but it always redirects to the login page; the
    # password check is gone because auth.ADMIN_PASSWORD no longer exists.
    return RedirectResponse(url="/admin/login", status_code=303)


@app.get("/admin/oauth/start")
def oauth_start(request: Request):
    """Initiate the Google OAuth 2.0 authorization code flow.

    Generates a 32-byte URL-safe CSRF state token, stores it in the
    Starlette session, then redirects the browser to Google's authorization
    endpoint. The state is verified on the callback to prevent CSRF attacks.
    """
    state = secrets.token_urlsafe(32)
    request.session["oauth_state"] = state
    try:
        redirect_url = oauth.build_authorization_url(state)
    except Exception as e:
        logger.warning("oauth_start: failed to build authorization URL: %s", e)
        return RedirectResponse(url="/admin/login?oauth_error=1", status_code=303)
    return RedirectResponse(url=redirect_url, status_code=303)


@app.get("/admin/oauth/callback")
def oauth_callback(request: Request):
    """Handle the Google OAuth 2.0 callback.

    Verifies the CSRF state, exchanges the authorization code for tokens,
    verifies the ID token, upserts the admin account, sets the session, and
    redirects to /admin/track. Any failure (bad state, OAuthError) redirects
    to /admin/login?oauth_error=1.
    """
    # 1. Provider-side error (e.g. user denied consent)
    if request.query_params.get("error"):
        logger.info("oauth_callback: provider returned error=%s", request.query_params["error"])
        return RedirectResponse(url="/admin/login?oauth_error=1", status_code=303)

    # 2. CSRF state check
    code = request.query_params.get("code")
    state = request.query_params.get("state")
    expected_state = request.session.get("oauth_state")

    if not code or not state or state != expected_state:
        logger.warning("oauth_callback: state mismatch (got %r, expected %r)", state, expected_state)
        return RedirectResponse(url="/admin/login?oauth_error=1", status_code=303)

    # 3. Consume the state so it cannot be replayed
    request.session.pop("oauth_state", None)

    # 4. Exchange code → tokens → verify → upsert → set session
    try:
        token_response = oauth.exchange_code(code)
        claims = oauth.verify_id_token(token_response["id_token"], token_response.get("access_token", ""))
        admin_id = database.upsert_admin_account(
            claims["sub"],
            claims["email"],
            claims.get("name", ""),
        )
        auth.set_admin_session(request, admin_id)
    except Exception as e:
        logger.warning("oauth_callback: OAuthError — %s", e)
        return RedirectResponse(url="/admin/login?oauth_error=1", status_code=303)

    return RedirectResponse(url="/admin/track", status_code=303)


@app.post("/admin/logout")
def logout(request: Request):
    auth.clear_admin_session(request)
    return RedirectResponse(url="/admin/login", status_code=303)


# ---------------------------------------------------------------------------
# Track selection (10.6)
# ---------------------------------------------------------------------------

@app.get("/admin/track", response_class=HTMLResponse)
def admin_track_get(request: Request):
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    admin = database.get_admin_account(auth.get_admin_id(request))
    return templates.TemplateResponse(
        "admin_track.html",
        {"request": request, "admin": admin},
    )


@app.post("/admin/track", response_class=HTMLResponse)
async def admin_track_post(request: Request):
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    form = await request.form()
    track = form.get("track", "")
    if track not in ("church", "events"):
        admin = database.get_admin_account(auth.get_admin_id(request))
        return templates.TemplateResponse(
            "admin_track.html",
            {"request": request, "admin": admin, "error": "Please choose a valid track."},
            status_code=400,
        )
    database.set_admin_last_track(auth.get_admin_id(request), track)
    target = "/admin/church" if track == "church" else "/admin/events"
    return RedirectResponse(url=target, status_code=303)


# ---------------------------------------------------------------------------
# Admin folder intake
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Resource ownership helpers (multi-tenancy)
# ---------------------------------------------------------------------------

def _get_folder_or_404(folder_id: int, admin_id: int):
    """Folder row only when it exists AND belongs to admin_id; None
    otherwise (not-found and not-yours are indistinguishable on
    purpose — routes return 404 either way so other admins' resource
    ids can't be enumerated)."""
    folder = database.get_folder(folder_id)
    if folder is None or folder["admin_account_id"] != admin_id:
        return None
    return folder


def _get_program_or_404(program_id: int, admin_id: int):
    """Program row only when it exists AND belongs to admin_id; None
    otherwise, same 404-on-both contract as _get_folder_or_404."""
    program = database.get_program(program_id)
    if program is None or program["admin_account_id"] != admin_id:
        return None
    return program


def _admin_programs(admin_id: int) -> list[dict]:
    """Every program (any status) owned by one admin, newest first —
    the tenant-scoped list for the admin events dashboard."""
    with database.get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM programs WHERE admin_account_id = ? ORDER BY created_at DESC",
            (admin_id,),
        ).fetchall()
        return [dict(r) for r in rows]


@app.get("/admin", response_class=HTMLResponse)
def admin_home(request: Request):
    return RedirectResponse(url="/admin/church", status_code=302)


@app.get("/admin/church", response_class=HTMLResponse)
def admin_church(request: Request):
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    folders = database.list_folders(admin_account_id=auth.get_admin_id(request))
    return templates.TemplateResponse(
        "admin_church.html",
        {
            "request": request,
            "folders": folders,
            "cluster_count": database.count_clusters(admin_account_id=auth.get_admin_id(request)),
            "error": None,
            "success": None,
        },
    )


@app.post("/admin/folders", response_class=HTMLResponse)
def submit_folder(request: Request, drive_link: str = Form(...), label: str = Form(...)):
    redirect = auth.require_admin(request)
    if redirect:
        return redirect

    error = None
    success = None

    label_clean = label.strip()
    if not label_clean:
        error = "Please choose a service date."
    else:
        # The form submits an ISO date (YYYY-MM-DD); format it as a
        # human-readable label matching the watcher's style, e.g.
        # "10 November 2026". Fall back to the raw value if it doesn't
        # parse as a date (handles direct POSTs with a plain text label).
        try:
            from datetime import date as _date
            parsed = _date.fromisoformat(label_clean)
            label_clean = f"{parsed.day} {parsed.strftime('%B %Y')}"
        except ValueError:
            pass  # keep whatever was submitted
        try:
            folder_id = extract_folder_id(drive_link)
            if database.folder_exists_for_admin(folder_id, auth.get_admin_id(request)):
                error = "That folder has already been added."
            else:
                database.add_folder(folder_id, drive_link.strip(), label_clean, admin_account_id=auth.get_admin_id(request))
                database.insert_audit_log_v2(
                    action="folder_added",
                    detail=f"{label_clean} ({folder_id})",
                    admin_account_id=auth.get_admin_id(request),
                )
                success = f"Folder added as \u201c{label_clean}\u201d. Folder ID: {folder_id}"
        except InvalidDriveFolderLink as e:
            error = str(e)

    folders = database.list_folders(admin_account_id=auth.get_admin_id(request))
    return templates.TemplateResponse(
        "admin_church.html",
        {
            "request": request,
            "folders": folders,
            "cluster_count": database.count_clusters(admin_account_id=auth.get_admin_id(request)),
            "error": error,
            "success": success,
        },
    )


# ---------------------------------------------------------------------------
# Ingestion (Phase 2)
# ---------------------------------------------------------------------------

@app.post("/admin/folders/{folder_id}/process", response_class=HTMLResponse)
def process_folder(request: Request, folder_id: int):
    redirect = auth.require_admin(request)
    if redirect:
        return redirect

    error = None
    success = None

    folder = _get_folder_or_404(folder_id, auth.get_admin_id(request))
    if folder is None:
        error = "That folder no longer exists."
    elif folder["status"] == "processing":
        error = f"\u201c{folder['label']}\u201d is already processing."
    else:
        try:
            import threading
            from app import ingestion as _ingestion
            from app.ingest_queue import RedisControl
            def _run():
                control = RedisControl(folder_id=folder_id)
                _ingestion.process_folder(folder_id, control=control)
            t = threading.Thread(target=_run, daemon=True)
            t.start()
        except Exception:
            logger.exception("Couldn't start ingestion for folder id=%s", folder_id)
            error = "Couldn't start processing."
        else:
            database.insert_audit_log_v2(
                action="folder_process_started",
                detail=folder["label"],
                admin_account_id=auth.get_admin_id(request),
            )
            success = f"Started processing \u201c{folder['label']}\u201d."

    folders = database.list_folders(admin_account_id=auth.get_admin_id(request))
    return templates.TemplateResponse(
        "admin_church.html",
        {
            "request": request,
            "folders": folders,
            "cluster_count": database.count_clusters(admin_account_id=auth.get_admin_id(request)),
            "error": error,
            "success": success,
        },
    )


@app.post("/admin/folders/{folder_id}/pause")
def pause_folder(request: Request, folder_id: int):
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    if _get_folder_or_404(folder_id, auth.get_admin_id(request)) is None:
        return JSONResponse({"error": "Not found."}, status_code=404)
    if not ingest_queue.is_active(folder_id):
        return JSONResponse({"error": "That folder isn't currently processing."}, status_code=400)
    ingest_queue.request_pause(folder_id)
    database.update_folder_status(folder_id, "paused")
    return JSONResponse({"status": "paused"})


@app.post("/admin/folders/{folder_id}/resume")
def resume_folder(request: Request, folder_id: int):
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    if _get_folder_or_404(folder_id, auth.get_admin_id(request)) is None:
        return JSONResponse({"error": "Not found."}, status_code=404)
    if not ingest_queue.is_active(folder_id):
        return JSONResponse({"error": "That folder isn't currently processing."}, status_code=400)
    database.update_folder_status(folder_id, "processing")
    ingest_queue.request_resume(folder_id)
    return JSONResponse({"status": "processing"})


@app.post("/admin/folders/{folder_id}/stop")
def stop_folder(request: Request, folder_id: int):
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    if _get_folder_or_404(folder_id, auth.get_admin_id(request)) is None:
        return JSONResponse({"error": "Not found."}, status_code=404)
    if not ingest_queue.is_active(folder_id):
        return JSONResponse({"error": "That folder isn't currently processing."}, status_code=400)
    # request_stop also wakes a currently-paused run so it notices the
    # stop rather than staying blocked on control.paused.wait() forever.
    ingest_queue.request_stop(folder_id)
    return JSONResponse({"status": "stopping"})


@app.get("/admin/folders/{folder_id}/status")
def folder_status(request: Request, folder_id: int):
    """Lightweight JSON polled by the admin page while a folder is
    processing/paused, so the progress bar and status stamp update live
    without a full page reload."""
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    folder = _get_folder_or_404(folder_id, auth.get_admin_id(request))
    if folder is None:
        return JSONResponse({"error": "Not found"}, status_code=404)
    return JSONResponse(
        {
            "status": folder["status"],
            "processed_count": folder["processed_count"],
            "total_count": folder["total_count"],
        }
    )


@app.post("/admin/folders/{folder_id}/delete", response_class=HTMLResponse)
def delete_folder(request: Request, folder_id: int):
    redirect = auth.require_admin(request)
    if redirect:
        # JSON callers (e.g. the member-facing picker's delete button) need a
        # proper 401 rather than a 303 redirect they'd silently follow.
        if "application/json" in request.headers.get("accept", ""):
            return JSONResponse({"error": "Not authenticated."}, status_code=401)
        return redirect

    error = None
    success = None

    folder = _get_folder_or_404(folder_id, auth.get_admin_id(request))
    if folder is None:
        error = "That folder no longer exists."
    elif ingest_queue.is_active(folder_id) or folder["status"] in ("processing", "paused"):
        error = f"Stop processing \u201c{folder['label']}\u201d before deleting it."
    else:
        label = folder["label"]
        database.delete_folder(folder_id)
        database.insert_audit_log_v2(
            action="folder_deleted",
            detail=label,
            admin_account_id=auth.get_admin_id(request),
        )
        success = (
            f"Deleted \u201c{label}\u201d and its photos/faces. "
            f"Run \u201cRecluster all faces\u201d to update people clusters."
        )

    # JSON response for fetch() callers (e.g. the member-facing picker).
    if "application/json" in request.headers.get("accept", ""):
        if error:
            return JSONResponse({"error": error}, status_code=400)
        return JSONResponse({"ok": True})

    folders = database.list_folders(admin_account_id=auth.get_admin_id(request))
    return templates.TemplateResponse(
        "admin_church.html",
        {
            "request": request,
            "folders": folders,
            "cluster_count": database.count_clusters(admin_account_id=auth.get_admin_id(request)),
            "error": error,
            "success": success,
        },
    )


@app.get("/admin/audit", response_class=HTMLResponse)
def admin_audit(request: Request):
    """
    Read-only audit trail of admin actions (folder add/process/delete,
    recluster runs, and manual cluster corrections). Exists so more than
    one admin — or one admin checking their own past changes — can see
    who did what and when, which the single shared-password auth model
    (see app/auth.py) otherwise has no record of on its own beyond
    `actor` always being "admin" for now.
    """
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    return templates.TemplateResponse(
        "admin_audit.html",
        {"request": request, "entries": database.list_audit_log_with_actors()},
    )


@app.get("/admin/backup")
def admin_backup(request: Request):
    """
    Download a consistent snapshot of the SQLite database. Uses sqlite3's
    online backup API (Connection.backup) rather than copying the file
    directly, since a plain file copy taken mid-write (e.g. while
    ingestion or clustering is running) can capture a torn, inconsistent
    snapshot — the backup API produces a correct copy even against a live
    database. This is a manual/on-demand safety net, not a replacement
    for a real scheduled backup job in production (e.g. a cron/systemd
    timer hitting this route, or copying the resulting file to off-box
    storage) — wire one of those up before relying on this alone.
    """
    redirect = auth.require_admin(request)
    if redirect:
        return redirect

    import tempfile
    from datetime import datetime, timezone

    snapshot_path = Path(tempfile.gettempdir()) / f"church_photos_backup_{os.getpid()}.db"
    try:
        source = sqlite3.connect(database.DB_PATH)
        dest = sqlite3.connect(snapshot_path)
        with dest:
            source.backup(dest)
        source.close()
        dest.close()
    except sqlite3.Error as e:
        logger.exception("Database backup failed")
        return JSONResponse({"error": f"Backup failed: {e}"}, status_code=500)

    database.insert_audit_log_v2(
        action="db_backup_downloaded",
        admin_account_id=auth.get_admin_id(request),
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return FileResponse(
        snapshot_path,
        media_type="application/octet-stream",
        filename=f"church_photos_{stamp}.db",
    )


@app.get("/admin/clusters", response_class=HTMLResponse)
def admin_clusters(request: Request):
    """
    Cluster viewer + manual correction tool: lets an admin see who got
    grouped with whom before trusting matching in front of real members,
    and fix mistakes directly rather than only being able to re-run
    clustering from scratch.

    Clusters are grouped by folder and numbered 1, 2, 3... *within each
    folder* (see database.list_clusters_grouped_by_folder) instead of by
    their raw database id, which otherwise climbs forever across every
    "Recluster all faces" run and every new folder processed, and
    quickly stops meaning anything to an admin. A cluster that spans
    several folders (the same person across multiple weeks) gets its own
    number under each folder it appears in.

    Every card — a real multi-face cluster or a single still-unclustered
    "missed match" face — shows one clickable representative thumbnail;
    clicking it expands a lightbox with every photo for that person,
    fetched on demand, plus a control to move that face into a different
    cluster or out to unclustered.
    """
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    folders = database.list_clusters_grouped_by_folder(admin_account_id=auth.get_admin_id(request))
    # Move-dropdown options are derived from the exact same per-folder
    # "Person #" numbers shown on the cards above, so the dropdown never
    # shows a number that disagrees with what the admin is looking at.
    cluster_options = [
        {
            "cluster_id": item["cluster_id"],
            "label": f"{folder['folder_label']} \u00b7 Person #{item['number']}",
        }
        for folder in folders
        for item in folder["cards"]
        if item["type"] == "cluster"
    ]
    return templates.TemplateResponse(
        "clusters.html",
        {
            "request": request,
            "folders": folders,
            "cluster_options_json": json.dumps(cluster_options),
        },
    )


@app.post("/admin/clusters/group")
async def admin_group_faces(request: Request):
    """
    Group two or more selected faces into one brand-new cluster — mainly
    for the "not yet matched" cards: once an admin can see by eye that
    several of them are the same person (often the same person across a
    few different weeks' folders, each only appearing once so far), this
    merges them into a single person in one action instead of needing an
    existing cluster to move each one into individually.

    Works on faces from any current cluster (or none), so it also
    doubles as a quick way to merge two clusters the app split apart —
    select one face from each and group them; their whole clusters don't
    merge automatically, but a full "Recluster all faces" or further
    individual moves can finish that. Every face's old cluster (if any)
    has its centroid recomputed afterward, same as a single-face move,
    and is deleted if the move left it empty.
    """
    redirect = auth.require_admin(request)
    if redirect:
        return redirect

    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid request body."}, status_code=400)

    raw_ids = body.get("face_ids")
    if not isinstance(raw_ids, list) or len(raw_ids) < 2:
        return JSONResponse({"error": "Select at least two faces to group."}, status_code=400)
    try:
        face_ids = [int(f) for f in raw_ids]
    except (TypeError, ValueError):
        return JSONResponse({"error": "face_ids must be integers."}, status_code=400)

    admin_id = auth.get_admin_id(request)
    old_cluster_ids = set()
    for face_id in face_ids:
        # Ownership check: a face not owned by this admin is
        # indistinguishable from a missing one (404, no enumeration).
        face = database.get_face_with_photo(face_id, admin_account_id=admin_id)
        if face is None:
            return JSONResponse({"error": f"Face {face_id} not found."}, status_code=404)
        old_cluster_ids.add(database.get_face_cluster(face_id))

    new_cluster_id = database.create_cluster_from_faces(face_ids, admin_account_id=admin_id)
    clustering.recompute_cluster_centroid(new_cluster_id)

    for old_id in old_cluster_ids:
        if old_id is not None and old_id != new_cluster_id:
            clustering.recompute_cluster_centroid(old_id)

    database.insert_audit_log_v2(
        action="faces_grouped",
        detail=f"faces {face_ids} \u2192 new cluster {new_cluster_id}",
        admin_account_id=auth.get_admin_id(request),
    )
    return JSONResponse({"success": True, "cluster_id": new_cluster_id})


@app.post("/admin/face/{face_id}/cluster")
async def admin_set_face_cluster(request: Request, face_id: int):
    """
    Manually move one face into a different cluster, or out to
    unclustered ("missed match"), per the cluster viewer's per-face move
    control. Body: {"cluster_id": <int>} to move into an existing
    cluster, or {"cluster_id": null} to pull it out of whatever cluster
    it's currently in.

    Both the face's old and new cluster (whichever apply) have their
    centroid recomputed immediately from their remaining/new members, so
    matching reflects the correction right away rather than only after
    the next full "Recluster all faces" run. A cluster left with zero
    members after the move is deleted (see
    clustering.recompute_cluster_centroid).
    """
    redirect = auth.require_admin(request)
    if redirect:
        return redirect

    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid request body."}, status_code=400)

    raw_target = body.get("cluster_id")
    if raw_target in (None, "", "null"):
        target_cluster_id = None
    else:
        try:
            target_cluster_id = int(raw_target)
        except (TypeError, ValueError):
            return JSONResponse({"error": "cluster_id must be an integer or null."}, status_code=400)

    face = database.get_face_with_photo(face_id, admin_account_id=auth.get_admin_id(request))
    if face is None:
        return JSONResponse({"error": "Face not found."}, status_code=404)

    if target_cluster_id is not None and not database.cluster_exists(target_cluster_id, admin_account_id=auth.get_admin_id(request)):
        return JSONResponse({"error": "Target cluster not found."}, status_code=400)

    old_cluster_id = database.get_face_cluster(face_id)
    if old_cluster_id == target_cluster_id:
        return JSONResponse({"success": True, "cluster_id": target_cluster_id, "unchanged": True})

    database.assign_face_cluster(face_id, target_cluster_id)

    if old_cluster_id is not None:
        clustering.recompute_cluster_centroid(old_cluster_id)
    if target_cluster_id is not None:
        clustering.recompute_cluster_centroid(target_cluster_id)

    database.insert_audit_log_v2(
        action="face_moved",
        detail=f"face {face_id}: cluster {old_cluster_id} \u2192 {target_cluster_id}",
        admin_account_id=auth.get_admin_id(request),
    )
    return JSONResponse({"success": True, "cluster_id": target_cluster_id})


@app.get("/admin/clusters/{cluster_id}/faces")
def admin_cluster_faces(request: Request, cluster_id: int):
    """JSON: every face in one cluster, for the cluster viewer's
    expand-on-click lightbox. Fetched only when a card is opened."""
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    admin_id = auth.get_admin_id(request)
    faces = database.list_faces_for_cluster(cluster_id, admin_account_id=admin_id)
    # list_faces_for_cluster returns [] on ownership mismatch; treat
    # a missing/unowned cluster as 404 so other admins' ids can't be
    # confirmed to exist.
    if not faces and not database.cluster_exists(cluster_id, admin_account_id=admin_id):
        return JSONResponse({"error": "Not found."}, status_code=404)
    return JSONResponse({"faces": faces})


@app.get("/admin/unclustered/{face_id}/faces")
def admin_unclustered_face(request: Request, face_id: int):
    """JSON: wraps a single still-unclustered face in the same {faces: [...]}
    shape admin_cluster_faces returns, so the clusters page's lightbox can
    treat a single-photo card exactly like a multi-face cluster card
    without a separate code path in the frontend."""
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    face = database.get_face_with_photo(face_id, admin_account_id=auth.get_admin_id(request))
    if face is None:
        return JSONResponse({"faces": []}, status_code=404)
    return JSONResponse(
        {
            "faces": [
                {
                    "face_id": face["face_id"],
                    "drive_file_id": face["drive_file_id"],
                    "folder_label": face["folder_label"],
                }
            ]
        }
    )


FACE_THUMB_CACHE_DIR = Path(BASE_DIR).parent / "data" / "face_thumb_cache"
UPLOAD_CACHE_DIR = Path(BASE_DIR).parent / "data" / "upload_cache"


@app.get("/admin/face/{face_id}/thumb")
def admin_face_thumbnail(request: Request, face_id: int):
    """
    Streams a thumbnail cropped to one detected face (plus a small margin
    for context), rather than the whole photo. The clusters page shows
    this instead of a whole-photo thumbnail because a cluster's claim is
    "these individual faces look alike" — with more than one person in a
    photo, a whole-photo thumbnail makes it impossible to tell which face
    is the one that actually matched, so an admin eyeballing cluster
    quality ends up judging the wrong thing.

    Crops in the same downscaled coordinate space face_processing.detect_faces
    used to compute the bounding box (MAX_DETECTION_DIMENSION), since that's
    the pixel space the stored (top, right, bottom, left) values are in —
    cropping against the original full-resolution image would cut the
    wrong region for any photo larger than that limit.

    Admin-only, same reasoning as admin_photo_thumbnail. Cached (to
    S3-compatible object storage if configured, else local disk -- see
    app/object_storage.py, Phase 7 §10) by face_id (a face's bounding box
    never changes without a re-ingest, which always creates new face
    rows) so repeat views don't re-download and re-crop.
    """
    redirect = auth.require_admin(request)
    if redirect:
        return redirect

    cache_key = f"{face_id}.jpg"
    cached = object_storage.get(cache_key, local_dir=FACE_THUMB_CACHE_DIR)
    if cached is not None:
        return Response(
            content=cached,
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=604800, immutable"},
        )

    import json
    from io import BytesIO

    from PIL import Image, ImageOps

    from app.drive_client import download_image_bytes
    from app.face_processing import MAX_DETECTION_DIMENSION

    face = database.get_face_with_photo(face_id, admin_account_id=auth.get_admin_id(request))
    if face is None or not face["bounding_box"]:
        # 404 for both missing and not-owned-by-this-admin faces.
        return Response(status_code=404)

    try:
        raw = download_image_bytes(face["drive_file_id"])
        img = Image.open(BytesIO(raw))
        img = ImageOps.exif_transpose(img).convert("RGB")
        if max(img.size) > MAX_DETECTION_DIMENSION:
            img.thumbnail((MAX_DETECTION_DIMENSION, MAX_DETECTION_DIMENSION), Image.LANCZOS)

        top, right, bottom, left = json.loads(face["bounding_box"])
        # Pad ~35% of the face's own size on each side so the crop reads
        # as a recognizable headshot rather than a tight, disorienting box.
        face_h, face_w = bottom - top, right - left
        pad_y, pad_x = int(face_h * 0.35), int(face_w * 0.35)
        crop_box = (
            max(0, left - pad_x),
            max(0, top - pad_y),
            min(img.width, right + pad_x),
            min(img.height, bottom + pad_y),
        )
        crop = img.crop(crop_box)
        crop.thumbnail((220, 220), Image.LANCZOS)

        buf = BytesIO()
        crop.save(buf, format="JPEG", quality=85)
        thumb_bytes = buf.getvalue()

        object_storage.put(cache_key, thumb_bytes, local_dir=FACE_THUMB_CACHE_DIR)

        return Response(
            content=thumb_bytes,
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=604800, immutable"},
        )
    except Exception as e:
        logger.warning("Failed to build face thumbnail for face %s: %s", face_id, e)
        return Response(status_code=404)


def _build_or_get_cached_photo_thumbnail(drive_file_id: str) -> bytes | None:
    """
    Shared by the admin-only whole-photo thumbnail route and the public,
    token-gated gallery route (Phase 6) — both want the exact same
    "download from Drive, downscale to 300px, cache, serve" behavior, and
    keeping one implementation means a caching bug or Drive-error edge
    case only needs fixing once. Returns None (never raises) on any
    failure so both callers can turn that into their own 404 without
    duplicating error handling.

    Caching is via app/object_storage.py (Phase 7 §10): S3-compatible
    object storage if S3_BUCKET is configured, else local disk under
    THUMB_CACHE_DIR exactly as before that module existed.
    """
    safe_id = "".join(c for c in drive_file_id if c.isalnum() or c in "-_")
    cache_key = f"{safe_id}.jpg"

    cached = object_storage.get(cache_key, local_dir=THUMB_CACHE_DIR)
    if cached is not None:
        return cached

    from io import BytesIO

    from PIL import Image

    from app.drive_client import download_image_bytes

    try:
        raw = download_image_bytes(drive_file_id)
        img = Image.open(BytesIO(raw))
        img.thumbnail((300, 300))
        buf = BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=80)
        thumb_bytes = buf.getvalue()

        object_storage.put(cache_key, thumb_bytes, local_dir=THUMB_CACHE_DIR)

        return thumb_bytes
    except Exception as e:
        logger.warning("Failed to load thumbnail for %s: %s", drive_file_id, e)
        return None


@app.get("/admin/photo/{drive_file_id}")
def admin_photo_thumbnail(request: Request, drive_file_id: str):
    """
    Streams a downscaled thumbnail of a Drive photo through our own
    server. Necessary because these Drive files are only ever shared with
    the service account (see drive_client.py's module docstring on folder
    isolation) — a member's or admin's browser has no Drive permission of
    its own to load them directly, so <img src="https://drive.google.com/...">
    would just fail.

    Admin-only (auth.require_admin) since this takes a raw Drive file id
    straight from the URL with no further check — anyone who could guess
    or enumerate ids could otherwise pull any church photo through this
    route. The member-facing /find flow never uses this route; it gets
    signed, short-lived tokens instead (see /find/photo/{token} and
    app/tokens.py) that only ever decode back to a photo that specific
    selfie actually matched.

    Speed: see _build_or_get_cached_photo_thumbnail — resized JPEGs are
    cached to disk by file id, and the response also carries a long-lived
    Cache-Control header so a browser that already loaded a thumbnail
    doesn't refetch it at all.
    """
    redirect = auth.require_admin(request)
    if redirect:
        return redirect

    thumb_bytes = _build_or_get_cached_photo_thumbnail(drive_file_id)
    if thumb_bytes is None:
        return Response(status_code=404)
    return Response(
        content=thumb_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=604800, immutable"},
    )


# ---------------------------------------------------------------------------
# Member-facing live selfie capture (Phase 4)
# ---------------------------------------------------------------------------
# No auth per spec Section 4 ("no auth for the member-facing selfie flow").

@app.get("/find/photo/{token}")
def find_photo(token: str, download: int = 0, filename: str = ""):
    """
    Phase 6: the public, token-gated counterpart to /admin/photo/{id}.
    Serves a photo for the member-facing gallery, but only for a token
    /find/capture actually minted for a photo that specific selfie matched
    — a raw, guessable Drive file id is never exposed to the browser (see
    app/tokens.py for why). An invalid or expired token (tokens live 15
    minutes) gets a plain 404.

    When download=0 (default): returns a 300px thumbnail for fast gallery
    rendering.
    When download=1: returns the full-resolution original so the saved file
    is not a thumbnail. The optional ``filename`` query param sets the
    Content-Disposition filename so the browser saves it with the right name.
    """
    photo_ref = tokens.verify_photo_token(token)
    if photo_ref is None:
        return Response(status_code=404)

    src = photo_ref.get("src", "drive")
    file_id = photo_ref["file_id"]

    if download:
        # Sanitise the caller-supplied filename; fall back to token prefix.
        import re as _re
        safe_filename = _re.sub(r'[^\w\-.]', '_', filename).strip('_') if filename else ""
        if not safe_filename or not safe_filename.endswith('.jpg'):
            safe_filename = f"photo_{token[:8]}.jpg"

        # Full-resolution download — bypass the thumbnail cache entirely.
        try:
            if src == "program":
                image_bytes = object_storage.get(file_id, local_dir=UPLOAD_CACHE_DIR)
                if image_bytes is None:
                    return Response(status_code=404)
            else:
                from app.drive_client import download_image_bytes
                image_bytes = download_image_bytes(file_id)
        except Exception as e:
            logger.warning("find_photo: failed to fetch full-res photo %s: %s", file_id, e)
            return Response(status_code=404)

        return Response(
            content=image_bytes,
            media_type="image/jpeg",
            headers={
                "Cache-Control": "private, no-store",
                "Content-Disposition": f'attachment; filename="{safe_filename}"',
            },
        )

    # Thumbnail path (download=0).
    if src == "program":
        thumb_bytes = object_storage.get(file_id, local_dir=UPLOAD_CACHE_DIR)
        if thumb_bytes is None:
            return Response(status_code=404)
        try:
            from io import BytesIO
            from PIL import Image
            img = Image.open(BytesIO(thumb_bytes))
            img.thumbnail((300, 300))
            buf = BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=80)
            thumb_bytes = buf.getvalue()
        except Exception as e:
            logger.warning("find_photo: failed to downscale program photo %s: %s", file_id, e)
    else:
        thumb_bytes = _build_or_get_cached_photo_thumbnail(file_id)
        if thumb_bytes is None:
            return Response(status_code=404)

    return Response(
        content=thumb_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=60"},
    )


@app.get("/find", response_class=HTMLResponse)
def find_menu(request: Request):
    """Member-facing landing menu: choose Photo Finder or Reaction Finder.
    Kept as a separate page (rather than folding a toggle into one form)
    per the split requested between the two — Photo Finder is live,
    Reaction Finder is a stub pointing at docs/REACTION_FINDER.md until
    it's built."""
    return templates.TemplateResponse("find_menu.html", {"request": request})


@app.get("/find/photos", response_class=HTMLResponse)
def find_photos_page(request: Request):
    folders = database.list_folders()
    # Show all folders that have been processed or are currently processing —
    # pending/error/cancelled folders are excluded since they have no photos yet.
    ready_folders = [f for f in folders if f["status"] in ("processed", "processing", "paused")]
    is_admin = auth.get_admin_id(request) is not None
    return templates.TemplateResponse("find_photos.html", {"request": request, "folders": ready_folders, "is_admin": is_admin})


@app.get("/find/photos/{folder_id}", response_class=HTMLResponse)
def find_photos_scan(request: Request, folder_id: int):
    """Scan page for a specific service folder. Linked from the date picker."""
    folder = database.get_folder(folder_id)
    if folder is None or folder["status"] != "processed":
        return RedirectResponse(url="/find/photos", status_code=302)
    return templates.TemplateResponse("find_photos.html", {
        "request": request,
        "folders": [],           # hides the date picker
        "folder_id": folder_id,  # tells the capture JS which folder to scope
        "folder_label": folder["label"],
        "is_admin": auth.get_admin_id(request) is not None,
    })


@app.get("/find/reactions", response_class=HTMLResponse)
def find_reactions_page(request: Request):
    """Stub page for the not-yet-built Reaction Finder (see
    docs/REACTION_FINDER.md). No capture flow here yet — this exists so
    the menu on /find has somewhere real to link to, and so the page is
    already in place (title, copy, inside-photo slideshow) once the
    feature itself is built."""
    return templates.TemplateResponse("find_reactions.html", {"request": request})


@app.get("/events", response_class=HTMLResponse)
def events_list(request: Request):
    """Public events landing: lists all active programs ordered newest first.
    No auth required — attendees land here to pick their event before
    taking a selfie."""
    programs = database.get_active_programs()
    return templates.TemplateResponse(
        "events.html", {"request": request, "programs": programs}
    )


# ---------------------------------------------------------------------------
# Event program attendee routes (tasks 7.5, 7.7, 7.8)
# ---------------------------------------------------------------------------

@app.get("/events/{program_id}/find", response_class=HTMLResponse)
def event_find(request: Request, program_id: int):
    """Selfie UI scoped to one event program.  Returns 404 when the program
    does not exist or is not active so attendees can't scan into inactive
    events."""
    program = database.get_program(program_id)
    if program is None or program["status"] != "active":
        return Response(status_code=404)
    return templates.TemplateResponse(
        "find_photos.html",
        {
            "request": request,
            "program": program,
            "program_id": program_id,
            "program_name": program["name"],
            "capture_url": f"/events/{program_id}/find/capture",
        },
    )


@app.post("/events/{program_id}/find/capture")
async def event_capture(request: Request, program_id: int):
    """Scoped selfie-capture endpoint for an event program.  Mirrors
    /find/capture exactly, but restricts face matching to photos belonging
    to the requested program and stores result tokens in the session keyed
    by program_id so the results page can read them without re-running the
    match."""
    program = database.get_program(program_id)
    if program is None or program["status"] != "active":
        return JSONResponse({"error": "Program not found."}, status_code=404)

    ip = security.client_ip(request)
    allowed, retry_after = FIND_CAPTURE_LIMITER.check(ip)
    if not allowed:
        logger.warning("events/%s/find/capture rate limit hit for %s", program_id, ip)
        return JSONResponse(
            {
                "status": "rate_limited",
                "message": "Too many attempts — please wait a few minutes and try again.",
            },
            status_code=429,
            headers={"Retry-After": str(int(retry_after) + 1)},
        )

    body = await request.json()
    data_url = body.get("image", "") if isinstance(body, dict) else ""

    if not data_url or "," not in data_url:
        return JSONResponse({"error": "No image received."}, status_code=400)

    header, _, b64_payload = data_url.partition(",")
    if "image/" not in header:
        return JSONResponse({"error": "Expected an image capture."}, status_code=400)

    try:
        raw = base64.b64decode(b64_payload, validate=True)
    except (binascii.Error, ValueError):
        return JSONResponse({"error": "Couldn't read that capture. Try again."}, status_code=400)

    if not raw:
        return JSONResponse({"error": "Empty capture. Try again."}, status_code=400)
    if len(raw) > MAX_SELFIE_BYTES:
        return JSONResponse(
            {"error": "That capture looks too large to be a single frame."},
            status_code=400,
        )

    try:
        faces = detect_faces(raw)
    except ImageDecodeError as e:
        logger.warning("Event selfie capture didn't decode as an image: %s", e)
        return JSONResponse(
            {"error": "Couldn't read that capture. Try again."}, status_code=400
        )

    if not faces:
        return JSONResponse(
            {
                "status": "no_face",
                "message": "Didn't spot a face in that frame — try again with more light, closer to the camera.",
            }
        )
    if len(faces) > 1:
        return JSONResponse(
            {
                "status": "multiple_faces",
                "message": "Looks like more than one face in frame — make sure it's just you, then try again.",
            }
        )

    logger.info(
        "Event capture (program_id=%d, %d bytes), 1 face detected — matching.",
        program_id, len(raw),
    )

    matched = matching.find_matching_photos_scoped(faces[0].embedding, program_id)

    if not matched:
        return JSONResponse(
            {
                "status": "no_match",
                "message": "No matching photos found for this event yet — check back soon.",
            }
        )

    # Store photo refs in session so the results page can build a download
    # token without re-running the match.
    session_refs = [{"file_id": p.storage_key, "src": "program"} for p in matched]
    request.session[f"event_results_{program_id}"] = session_refs

    return JSONResponse(
        {
            "status": "match",
            "message": f"Found {len(matched)} photo(s) of you!",
            "photos": [
                {
                    "thumb_url": f"/find/photo/{tokens.sign_photo_token(p.storage_key, src='program')}",
                    "program_name": program["name"],
                }
                for p in matched
            ],
        }
    )


@app.get("/events/{program_id}/results", response_class=HTMLResponse)
def event_results(request: Request, program_id: int):
    """Results page for an event selfie scan.  Reads signed photo refs from
    the session (written by event_capture) and renders thumbnails plus a
    "Download all" ZIP link."""
    program = database.get_program(program_id)
    if program is None:
        return Response(status_code=404)

    session_refs = request.session.get(f"event_results_{program_id}", [])

    download_url = None
    if session_refs:
        download_token = tokens.sign_download_token(session_refs, context_label=program["name"])
        download_url = f"/download/{download_token}"

    return templates.TemplateResponse(
        "event_results.html",
        {
            "request": request,
            "program": program,
            "photo_tokens": [
                tokens.sign_photo_token(ref["file_id"], src=ref.get("src", "program"))
                for ref in session_refs
            ],
            "download_url": download_url,
        },
    )


@app.get("/download/{token}")
def bulk_download(token: str):
    """
    Streams a ZIP archive of all matched photos referenced by a signed
    download token minted by sign_download_token (see app/tokens.py).

    Token payload: {"refs": [{"file_id": "...", "src": "drive"|"program",
    "storage_key": "..."}], "label": "..."}

    Each ref is fetched from Drive (src="drive") or Object Storage
    (src="program" using the ref's storage_key, or file_id as fallback).
    Photos that cannot be fetched are silently skipped (logged as warnings)
    so a single unavailable photo never breaks the whole download.
    """
    import io
    import re
    import zipfile
    from datetime import date

    from app.drive_client import download_image_bytes

    payload = tokens.verify_download_token(token)
    if not payload:
        return Response(status_code=403)

    refs = payload.get("refs", [])
    label = payload.get("label", "photos")

    # Sanitize label: keep alphanumeric, spaces, hyphens; collapse runs of
    # whitespace to a single underscore so the filename is shell-friendly.
    safe_label = re.sub(r"[^\w\s-]", "", label, flags=re.UNICODE)
    safe_label = re.sub(r"\s+", "_", safe_label.strip()) or "photos"

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, ref in enumerate(refs, 1):
            try:
                src = ref.get("src", "drive")
                if src == "drive":
                    data = download_image_bytes(ref["file_id"])
                else:
                    # Program photo — prefer storage_key; fall back to file_id
                    # (older tokens may carry only file_id for program refs).
                    key = ref.get("storage_key") or ref["file_id"]
                    data = object_storage.get(key, local_dir=UPLOAD_CACHE_DIR)
                    if data is None:
                        raise FileNotFoundError(f"Object not found: {key}")
                zf.writestr(f"{safe_label}_{i:03d}.jpg", data)
            except Exception:
                logger.warning("bulk_download: skipping unavailable photo ref=%s", ref.get("file_id") or ref.get("storage_key"))

    buf.seek(0)
    today = date.today().isoformat()
    filename = f"{safe_label}_{today}.zip"
    return Response(
        content=buf.read(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/find/download")
async def find_download(request: Request):
    """
    Mints a signed bulk-download token for a list of photo tokens that
    /find/capture already issued. Accepts:

        {"tokens": ["tok1", "tok2", ...], "label": "Church Photos"}

    Each photo token is verified (invalid/expired tokens are silently
    skipped so a stale token in the list doesn't block the whole download),
    and the resulting photo refs are signed into a download token the
    browser can pass to /download/{token}.

    Returns {"download_url": "/download/<download_token>"}, or a 400 if
    no valid photo refs could be extracted from the supplied tokens.
    """
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid request body."}, status_code=400)

    raw_tokens = body.get("tokens") if isinstance(body, dict) else None
    label = (body.get("label") or "Church Photos") if isinstance(body, dict) else "Church Photos"

    if not isinstance(raw_tokens, list) or not raw_tokens:
        return JSONResponse({"error": "No tokens provided."}, status_code=400)

    photo_refs = []
    for tok in raw_tokens:
        ref = tokens.verify_photo_token(tok)
        if ref is not None:
            photo_refs.append(ref)

    if not photo_refs:
        return JSONResponse({"error": "No valid photo tokens found."}, status_code=400)

    download_token = tokens.sign_download_token(photo_refs, context_label=label)
    return JSONResponse({"download_url": f"/download/{download_token}"})


@app.post("/find/capture")
async def find_capture(request: Request):
    """
    Phase 5: receives one captured video frame from the /find page,
    validates it (same checks as the Phase 4 stub), then runs real
    matching: detect a face in the frame, embed it, compare against every
    current cluster centroid, and return the matched photos (if any).

    Body: {"image": "data:image/jpeg;base64,...."}

    Nothing about the selfie — not the image bytes, not the embedding — is
    written to the DB or disk anywhere in this path. `raw` and the
    embedding derived from it only ever live in this request's memory.

    Rate-limited per client IP (see security.RateLimiter): this is the
    one unauthenticated route that runs real, non-trivial face-detection
    work, so it's the obvious target for either abuse (hammering it to
    find out who's in the photo library) or simple resource exhaustion.
    """
    ip = security.client_ip(request)
    allowed, retry_after = FIND_CAPTURE_LIMITER.check(ip)
    if not allowed:
        logger.warning("find/capture rate limit hit for %s", ip)
        return JSONResponse(
            {
                "status": "rate_limited",
                "message": "Too many attempts — please wait a few minutes and try again.",
            },
            status_code=429,
            headers={"Retry-After": str(int(retry_after) + 1)},
        )

    body = await request.json()
    data_url = body.get("image", "") if isinstance(body, dict) else ""
    folder_id_raw = body.get("folder_id") if isinstance(body, dict) else None
    try:
        folder_id = int(folder_id_raw) if folder_id_raw is not None else None
    except (TypeError, ValueError):
        folder_id = None

    if not data_url or "," not in data_url:
        return JSONResponse({"error": "No image received."}, status_code=400)

    header, _, b64_payload = data_url.partition(",")
    if "image/" not in header:
        return JSONResponse({"error": "Expected an image capture."}, status_code=400)

    try:
        raw = base64.b64decode(b64_payload, validate=True)
    except (binascii.Error, ValueError):
        return JSONResponse({"error": "Couldn't read that capture. Try again."}, status_code=400)

    if not raw:
        return JSONResponse({"error": "Empty capture. Try again."}, status_code=400)
    if len(raw) > MAX_SELFIE_BYTES:
        return JSONResponse(
            {"error": "That capture looks too large to be a single frame."},
            status_code=400,
        )

    try:
        faces = detect_faces(raw)
    except ImageDecodeError as e:
        logger.warning("Selfie capture didn't decode as an image: %s", e)
        return JSONResponse(
            {"error": "Couldn't read that capture. Try again."}, status_code=400
        )

    if not faces:
        return JSONResponse(
            {
                "status": "no_face",
                "message": "Didn't spot a face in that frame — try again with more light, closer to the camera.",
            }
        )
    if len(faces) > 1:
        # Ambiguous which face is "you" — ask for a retake rather than
        # guessing (e.g. picking the largest box), consistent with
        # favoring precision over recall per spec Section 7.
        return JSONResponse(
            {
                "status": "multiple_faces",
                "message": "Looks like more than one face in frame — make sure it's just you, then try again.",
            }
        )

    logger.info("Received selfie capture (%d bytes), 1 face detected — matching.", len(raw))

    matched_photos = (
        matching.find_matching_photos_by_folder(faces[0].embedding, folder_id)
        if folder_id is not None
        else matching.find_matching_photos(faces[0].embedding)
    )

    if not matched_photos:
        return JSONResponse(
            {
                "status": "no_match",
                "message": "No matching photos found yet. New weeks get added regularly — check back soon.",
            }
        )

    return JSONResponse(
        {
            "status": "match",
            "message": f"Found {len(matched_photos)} photo(s) of you!",
            "photos": [
                {
                    # Phase 6: an actual thumbnail the gallery can render
                    # inline, via a token scoped to this one matched photo
                    # rather than the raw Drive file id (see /find/photo).
                    "thumb_url": f"/find/photo/{tokens.sign_photo_token(p.drive_file_id)}",
                    "drive_view_url": DRIVE_VIEW_URL.format(file_id=p.drive_file_id),
                    "folder_label": p.folder_label,
                }
                for p in matched_photos
            ],
        }
    )


# ---------------------------------------------------------------------------
# Clustering (Phase 3)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Admin events dashboard and program management (tasks 12.1-12.4, 13.1)
# ---------------------------------------------------------------------------

@app.get("/admin/events", response_class=HTMLResponse)
def admin_events_dashboard(request: Request):
    """Event admin dashboard: lists all programs with name, status, photo
    count, and created date. Linked from the admin nav header."""
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    programs = database.get_active_programs()
    # Also fetch this admin's programs (active and inactive).
    all_programs = _admin_programs(auth.get_admin_id(request))
    return templates.TemplateResponse(
        "admin_events.html",
        {
            "request": request,
            "programs": all_programs,
            "error": None,
            "success": None,
        },
    )


@app.get("/admin/events/programs/new", response_class=HTMLResponse)
def new_program_form(request: Request):
    """Form to create a new event program."""
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    return templates.TemplateResponse(
        "admin_events.html",
        {
            "request": request,
            "programs": _admin_programs(auth.get_admin_id(request)),
            "show_new_form": True,
            "error": None,
            "success": None,
        },
    )


@app.post("/admin/events/programs/new", response_class=HTMLResponse)
async def create_program(request: Request):
    """Create a new event program, then redirect to its detail page."""
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    admin_id = auth.get_admin_id(request)
    form = await request.form()
    name = (form.get("name") or "").strip()
    if not name:
        return templates.TemplateResponse(
            "admin_events.html",
            {
                "request": request,
                "programs": _admin_programs(admin_id),
                "show_new_form": True,
                "error": "Program name is required.",
                "success": None,
            },
            status_code=400,
        )
    program_id = database.insert_program(name, admin_account_id=admin_id)
    database.insert_audit_log_v2(
        action="program_created",
        detail=name,
        admin_account_id=admin_id,
    )
    if request.headers.get("x-requested-with") == "XMLHttpRequest": return JSONResponse({"accepted": accepted, "skipped": skipped})
    return RedirectResponse(url=f"/admin/events/programs/{program_id}", status_code=303)


@app.get("/admin/events/programs/{program_id}", response_class=HTMLResponse)
def program_detail(request: Request, program_id: int):
    """Program detail page: photo count, status toggle, and photo upload widget."""
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    program = _get_program_or_404(program_id, auth.get_admin_id(request))
    if program is None:
        return Response(status_code=404)
    flash_error = request.session.pop(f"program_{program_id}_error", None)
    flash_success = request.session.pop(f"program_{program_id}_success", None)
    return templates.TemplateResponse(
        "admin_program_detail.html",
        {
            "request": request,
            "program": program,
            "error": flash_error,
            "success": flash_success,
        },
    )


@app.post("/admin/events/programs/{program_id}/toggle")
def toggle_program_status(request: Request, program_id: int):
    """Flip a program's status between active and inactive."""
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    admin_id = auth.get_admin_id(request)
    program = _get_program_or_404(program_id, admin_id)
    if program is None:
        return Response(status_code=404)
    new_status = "inactive" if program["status"] == "active" else "active"
    database.set_program_status(program_id, new_status)
    database.insert_audit_log_v2(
        action="program_status_changed",
        detail=f"{program['name']} \u2192 {new_status}",
        admin_account_id=admin_id,
    )
    if request.headers.get("x-requested-with") == "XMLHttpRequest": return JSONResponse({"accepted": accepted, "skipped": skipped})
    return RedirectResponse(url=f"/admin/events/programs/{program_id}", status_code=303)


@app.post("/admin/events/programs/{program_id}/delete")
def delete_program(request: Request, program_id: int):
    redirect = auth.require_admin(request)
    if redirect: return redirect
    admin_id = auth.get_admin_id(request)
    program = _get_program_or_404(program_id, admin_id)
    if program is None: return Response(status_code=404)
    import shutil
    upload_dir = UPLOAD_CACHE_DIR / f"programs/{program_id}"
    if upload_dir.exists(): shutil.rmtree(upload_dir, ignore_errors=True)
    with database.get_connection() as conn:
        conn.execute("DELETE FROM faces WHERE photo_id IN (SELECT id FROM photos WHERE program_id=?)", (program_id,))
        conn.execute("DELETE FROM photos WHERE program_id=?", (program_id,))
        conn.execute("DELETE FROM programs WHERE id=?", (program_id,))
        conn.commit()
    database.insert_audit_log_v2(action="program_deleted", detail=program["name"], admin_account_id=admin_id)
    return RedirectResponse(url="/admin/events", status_code=303)


MAX_PHOTO_SIZE = int(os.environ.get("MAX_PHOTO_SIZE_BYTES", 10 * 1024 * 1024))
MAX_PHOTOS_PER_PROGRAM = int(os.environ.get("MAX_PHOTOS_PER_PROGRAM", 1000))


@app.post("/admin/events/programs/{program_id}/upload")
async def upload_photos(request: Request, program_id: int):
    """Upload photos to an event program. Runs face detection on each
    file and stores it in Object Storage, then inserts photo and face
    rows. Rejects the entire batch before writing if the program is
    already at or near its photo cap; individual files over the size
    limit are skipped while the rest proceed."""
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    admin_id = auth.get_admin_id(request)

    program = _get_program_or_404(program_id, admin_id)
    if program is None:
        return Response(status_code=404)

    import uuid as _uuid

    form = await request.form()
    files = form.getlist("photos")

    # Reject the entire batch if uploading would exceed the cap.
    if program["photo_count"] + len(files) > MAX_PHOTOS_PER_PROGRAM:
        return JSONResponse(
            {
                "error": (
                    f"Upload would exceed the {MAX_PHOTOS_PER_PROGRAM}-photo limit. "
                    f"Current count: {program['photo_count']}."
                )
            },
            status_code=400,
        )

    accepted = 0
    skipped = 0
    errors: list[str] = []

    for upload in files:
        filename = getattr(upload, "filename", None) or "photo.jpg"
        try:
            data = await upload.read()
        except Exception as e:
            logger.warning("upload_photos: failed to read file %s: %s", filename, e)
            errors.append(f"{filename}: could not read file")
            skipped += 1
            continue

        if len(data) > MAX_PHOTO_SIZE:
            limit_mb = MAX_PHOTO_SIZE // (1024 * 1024)
            msg = f"{filename}: exceeds {limit_mb} MB limit"
            logger.warning("upload_photos: %s", msg)
            errors.append(msg)
            skipped += 1
            continue

        content_type = getattr(upload, "content_type", None) or "image/jpeg"

        # Build a unique storage key for this program photo.
        safe_name = "".join(c for c in filename if c.isalnum() or c in "-_.")
        storage_key = f"programs/{program_id}/{_uuid.uuid4().hex}_{safe_name}"

        # Persist to Object Storage (local disk fallback when S3_BUCKET unset).
        object_storage.put(storage_key, data, local_dir=UPLOAD_CACHE_DIR, content_type=content_type)

        # Insert photo row.
        photo_id = database.insert_program_photo(program_id=program_id, storage_key=storage_key)

        # Run face detection; ImageDecodeError means the bytes aren't a
        # valid image — still accepted as a photo record, just no face rows.
        try:
            from app.face_processing import embedding_to_blob
            detected = detect_faces(data)
            for face in detected:
                import json as _json
                database.add_face(
                    photo_id=photo_id,
                    embedding=embedding_to_blob(face.embedding),
                    bounding_box=_json.dumps(list(face.bounding_box)),
                )
        except ImageDecodeError:
            logger.warning("upload_photos: face detection failed for %s — not an image?", filename)
        except Exception as e:
            logger.warning("upload_photos: face detection error for %s: %s", filename, e)

        database.increment_photo_count(program_id)
        accepted += 1

    database.insert_audit_log_v2(
        action="photos_uploaded",
        detail=f"program={program_id} accepted={accepted} skipped={skipped}",
        admin_account_id=admin_id,
    )

    if errors:
        request.session[f"program_{program_id}_error"] = (
            f"Uploaded {accepted} photo(s). "
            f"{skipped} skipped: {'; '.join(errors[:5])}"
            + (" (and more)" if len(errors) > 5 else "")
        )
    else:
        request.session[f"program_{program_id}_success"] = (
            f"Uploaded {accepted} photo(s) successfully."
        )
    if request.headers.get("x-requested-with") == "XMLHttpRequest": return JSONResponse({"accepted": accepted, "skipped": skipped})
    return RedirectResponse(url=f"/admin/events/programs/{program_id}", status_code=303)


# ---------------------------------------------------------------------------
# Clustering (Phase 3)
# ---------------------------------------------------------------------------

@app.post("/admin/cluster", response_class=HTMLResponse)
def recluster(request: Request):
    redirect = auth.require_admin(request)
    if redirect:
        return redirect

    error = None
    success = None
    try:
        summary = clustering.run_clustering(admin_account_id=auth.get_admin_id(request))
        database.insert_audit_log_v2(
            action="recluster_all",
            detail=f"{summary['faces']} faces \u2192 {summary['clusters']} clusters, {summary['unclustered']} unclustered",
            admin_account_id=auth.get_admin_id(request),
        )
        success = (
            f"Reclustered {summary['faces']} faces into {summary['clusters']} "
            f"people ({summary['unclustered']} not yet grouped)."
        )
    except Exception as e:
        logging.getLogger(__name__).exception("Clustering failed")
        error = f"Clustering failed: {e}"

    folders = database.list_folders(admin_account_id=auth.get_admin_id(request))
    return templates.TemplateResponse(
        "admin_church.html",
        {
            "request": request,
            "folders": folders,
            "cluster_count": database.count_clusters(admin_account_id=auth.get_admin_id(request)),
            "error": error,
            "success": success,
        },
    )
