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
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, Form, Query, Request
from fastapi.responses import (
    FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from starlette.middleware.sessions import SessionMiddleware

from app import (
    auth, branding, church_routes, churches, clustering, database, drive_watcher, event_faces, images, ingest_queue,
    matching, object_storage, oauth, plan_routes, plans, reports, security, tokens, web,
)
from app.drive_utils import InvalidDriveFolderLink, extract_folder_id
from app.face_processing import ImageDecodeError, detect_faces
from app.labels import (
    SERVICE_NAME, folder_state, format_date, format_service_label, format_timestamp_date, guest_event_list,
    organiser_photo_list, parse_date,
)
from app.web import FACE_THUMB_CACHE_DIR, PHOTO_SIZES, THUMB_CACHE_DIR, UPLOAD_CACHE_DIR, templates

logger = logging.getLogger(__name__)

# A single JPEG/PNG frame from a phone camera is comfortably under this;
# anything bigger is either a much higher resolution than needed or not a
# single-frame capture, so it's rejected rather than processed.
MAX_SELFIE_BYTES = 8 * 1024 * 1024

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
#
# Selfie scans are limited per device, because a whole congregation can
# share one Wi-Fi address. The much higher per-network cap still stops
# someone from getting round that by clearing cookies.
FIND_CAPTURE_LIMITER = security.RateLimiter(max_requests=8, window_seconds=5 * 60)
FIND_NETWORK_LIMITER = security.RateLimiter(
    max_requests=int(os.environ.get("SCANS_PER_NETWORK", "200")), window_seconds=5 * 60
)
LOGIN_LIMITER = security.RateLimiter(max_requests=10, window_seconds=15 * 60)

BASE_DIR = os.path.dirname(__file__)

app = FastAPI(title="Church Photo Finder")

# SESSION_SECRET must be set to a real random value in production (see README).
_is_production = os.environ.get("RAILWAY_ENVIRONMENT") or os.environ.get("RAILWAY_PROJECT_ID")
app.add_middleware(
    SessionMiddleware,
    secret_key=web.SESSION_SECRET,
    https_only=bool(_is_production),
    same_site="lax",
)

app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
app.include_router(church_routes.router)
app.include_router(plan_routes.router)


def _mark_device(request: Request) -> None:
    """Give this browser a random id in its signed cookie, for rate limiting."""
    if "device_id" not in request.session:
        request.session["device_id"] = secrets.token_urlsafe(9)


def _check_scan_limits(request: Request) -> tuple[bool, float]:
    """Returns (allowed, retry_after_seconds) for one selfie scan."""
    ip = security.client_ip(request)
    device_id = request.session.get("device_id")
    # No device id means the scan page was never opened (e.g. a script), so
    # those requests share the small allowance for their address.
    allowed, retry_after = FIND_CAPTURE_LIMITER.check(f"device:{device_id}" if device_id else f"ip:{ip}")
    if not allowed:
        return allowed, retry_after
    return FIND_NETWORK_LIMITER.check(ip)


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

    event_faces.retry_unread_once()
    event_faces.wake(UPLOAD_CACHE_DIR)  # finish photos a restart interrupted
    drive_watcher.start()


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    """Browsers look here on pages that can't name an icon, such as errors."""
    return FileResponse(os.path.join(BASE_DIR, "static", "favicon.ico"), headers={"Cache-Control": "public, max-age=86400"})


@app.get("/", response_class=HTMLResponse)
def root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# ---------------------------------------------------------------------------
# Help and policies: open to everyone, with the organiser menu when signed in
# ---------------------------------------------------------------------------

def _info_page(request: Request, template: str, **context):
    signed_in = auth.get_admin_id(request) is not None
    return templates.TemplateResponse(template, {"request": request, "signed_in": signed_in, **context})


@app.get("/privacy", response_class=HTMLResponse)
def privacy_page(request: Request):
    return _info_page(request, "privacy.html")


@app.get("/terms", response_class=HTMLResponse)
def terms_page(request: Request):
    return _info_page(request, "terms.html")


@app.get("/faq", response_class=HTMLResponse)
def faq_page(request: Request):
    """The limits shown here come from the settings, so the answers stay true."""
    from app import drive_client, ingestion

    return _info_page(
        request,
        "faq.html",
        check_minutes=max(1, round(drive_watcher.INTERVAL_SECONDS / 60)),
        max_folder_photos=plans.photo_limit(None, ingestion.MAX_PHOTOS_PER_FOLDER),
        max_event_photos=plans.photo_limit(None, MAX_PHOTOS_PER_PROGRAM),
        max_photo_mb=MAX_PHOTO_SIZE // (1024 * 1024),
        events_per_month=web.EVENTS_PER_MONTH,
        share_address=drive_client.share_address() if auth.get_admin_id(request) is not None else None,
    )


@app.get("/faqs")
def faqs_redirect():
    return web.go("/faq", 301)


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
    except Exception:
        logger.exception("Health check failed")
        return JSONResponse({"status": "error"}, status_code=503)


@app.get("/admin/login", response_class=HTMLResponse)
def oauth_login_page(request: Request):
    if auth.is_signed_in_admin(request):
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
    redirects to the organiser pages. Any failure (bad state, OAuthError) redirects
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
        if str(claims.get("email_verified")).lower() != "true":
            logger.warning("oauth_callback: refused a Google account with an unverified email")
            return RedirectResponse(url="/admin/login?oauth_error=unverified", status_code=303)
        admin_id = database.upsert_admin_account(
            claims["sub"],
            claims["email"],
            claims.get("name", ""),
        )
        auth.set_admin_session(request, admin_id)
    except Exception as e:
        logger.warning("oauth_callback: OAuthError — %s", e)
        return RedirectResponse(url="/admin/login?oauth_error=1", status_code=303)

    # First time here: they set their church before anything else.
    return web.go("/admin/photos" if churches.joined(admin_id) else "/admin/my-church")


@app.post("/admin/logout")
def logout(request: Request):
    auth.clear_admin_session(request)
    return RedirectResponse(url="/admin/login", status_code=303)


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


# ---------------------------------------------------------------------------
# Organisers: everything they've added, and one form to add more
# ---------------------------------------------------------------------------

@app.get("/admin")
@app.get("/admin/track")
@app.get("/admin/church")
@app.get("/admin/events")
def admin_home():
    """The first is where signing in leads; the others are older addresses."""
    return web.go("/admin/photos", 302)


@app.get("/admin/events/programs/new")
def old_new_event():
    return web.go("/admin/add", 302)


@app.get("/admin/photos", response_class=HTMLResponse)
def your_photos(request: Request):
    redirect = web.require_church(request)
    if redirect:
        return redirect
    admin_id = auth.get_admin_id(request)
    mine = churches.joined(admin_id)
    return templates.TemplateResponse(
        "admin_photos.html",
        {
            "request": request,
            "photos": organiser_photo_list(
                database.list_admin_programs(admin_id),
                database.list_folders(admin_account_id=admin_id),
                event_faces.programs_in_progress(),
                # The church's name only helps people who have several.
                {c["id"]: c["name"] for c in mine} if len(mine) > 1 else {},
            ),
            **web.take_flash(request),
        },
    )


def _today() -> str:
    """The latest date the event form's calendar offers."""
    from datetime import datetime, timedelta, timezone

    return (datetime.now(timezone.utc) + timedelta(days=1)).date().isoformat()


def _add_page(
    request: Request, *, values: dict | None = None, error: str | None = None,
    duplicate: dict | None = None, status_code: int = 200,
):
    from app import drive_client

    message = web.take_flash(request)
    return templates.TemplateResponse(
        "admin_add.html",
        {
            "request": request,
            "churches": churches.joined(auth.get_admin_id(request)),
            "values": values or {},
            "duplicate": duplicate,
            "today": _today(),
            "share_address": drive_client.share_address(),
            "error": error or message["error"],
            "success": message["success"],
        },
        status_code=status_code,
    )


@app.get("/admin/add", response_class=HTMLResponse)
def add_photos_form(request: Request):
    return web.require_church(request) or _add_page(request)


@app.post("/admin/add", response_class=HTMLResponse)
async def add_photos(request: Request):
    redirect = web.require_church(request)
    if redirect:
        return redirect
    form = await request.form()
    return await run_in_threadpool(_add_photos, request, form)


def _add_photos(request: Request, form):
    """Create an event to upload photos to, or link a Google Drive folder."""
    admin_id = auth.get_admin_id(request)
    values, error = web.read_event_form(form, admin_id)
    values["source"] = "drive" if form.get("source") == "drive" else "device"
    values["drive_link"] = (form.get("drive_link") or "").strip()
    error = error or web.over_event_limit(admin_id, values["church_id"])
    drive_folder_id = None
    if not error and values["source"] == "drive":
        drive_folder_id, error = _check_drive_link(values, admin_id)
    if error:
        return _add_page(request, values=values, error=error, status_code=400)
    if not form.get("create_anyway"):
        duplicate = churches.find_same_event(values["church_id"], values["name"], values["event_date"])
        if duplicate:
            duplicate["mine"] = duplicate["admin_account_id"] == admin_id
            return _add_page(request, values=values, duplicate=duplicate, status_code=409)

    if drive_folder_id:
        return _add_folder(request, admin_id, values, drive_folder_id)
    program_id = database.insert_program(
        values["name"], admin_account_id=admin_id, church_id=values["church_id"],
        event_date=values["event_date"], visibility=values["visibility"],
    )
    database.insert_audit_log_v2(action="program_created", detail=values["name"], admin_account_id=admin_id)
    return web.go(f"/admin/events/programs/{program_id}")


def _check_drive_link(values: dict, admin_id: int) -> tuple[str | None, str | None]:
    """(Drive folder id, None) for a link this organiser may add, or
    (None, what's wrong with it)."""
    try:
        drive_folder_id = extract_folder_id(values["drive_link"])
    except InvalidDriveFolderLink as e:
        return None, str(e)
    if database.folder_exists_for_admin(drive_folder_id, admin_id):
        return None, "You've already added that folder."
    if database.folder_exists(drive_folder_id):
        # Shown to the site owner as a sign of the same church twice.
        database.record_drive_folder(values["church_id"], drive_folder_id)
        return None, "Someone else has already added that folder."
    problem = web.drive_folder_problem(drive_folder_id, admin_id)
    return (None, problem) if problem else (drive_folder_id, None)


def _add_folder(request: Request, admin_id: int, values: dict, drive_folder_id: str):
    label = format_date(parse_date(values["event_date"]))
    folder_id = database.add_folder(
        drive_folder_id, values["drive_link"], label, admin_account_id=admin_id, church_id=values["church_id"],
        event_name=values["name"], event_date=values["event_date"], visibility=values["visibility"],
    )
    database.allow_folder_again(admin_id, drive_folder_id)
    database.insert_audit_log_v2(
        action="folder_added", detail=f"{values['name']}, {label} ({drive_folder_id})", admin_account_id=admin_id
    )
    if not _start_processing(folder_id):
        web.flash(request, error="The folder was added, but Chakam couldn't start on its photos. Please try again.")
    return web.go(f"/admin/folders/{folder_id}")


def _start_processing(folder_id: int) -> bool:
    """Go through a Drive folder's photos in the background."""
    try:
        # Set before the thread starts, so the page that comes back
        # already shows the progress bar and Pause/Stop buttons.
        database.update_folder_status(folder_id, "processing")
        ingest_queue.start_local(folder_id)
    except Exception:
        logger.exception("Couldn't start ingestion for folder id=%s", folder_id)
        database.update_folder_status(folder_id, "error")
        return False
    return True


# ---------------------------------------------------------------------------
# Ingestion (Phase 2)
# ---------------------------------------------------------------------------

@app.post("/admin/folders/{folder_id}/process")
def process_folder(request: Request, folder_id: int):
    redirect = web.require_church(request)
    if redirect:
        return redirect
    admin_id = auth.get_admin_id(request)
    folder = _get_folder_or_404(folder_id, admin_id)
    if folder is None:
        web.flash(request, error="Those photos no longer exist.")
        return web.go("/admin/photos")
    # A paused run is still there, and a second one would work against it.
    if folder["status"] not in ("processing", "paused"):
        if _start_processing(folder_id):
            database.insert_audit_log_v2(
                action="folder_process_started", detail=folder["label"], admin_account_id=admin_id
            )
        else:
            web.flash(request, error="Chakam couldn't start on these photos. Please try again.")
    return web.go(f"/admin/folders/{folder_id}")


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
            "failed_count": folder["failed_count"],
        }
    )


@app.post("/admin/folders/{folder_id}/delete")
def delete_folder(request: Request, folder_id: int):
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    admin_id = auth.get_admin_id(request)
    folder = _get_folder_or_404(folder_id, admin_id)
    if folder is None:
        web.flash(request, error="Those photos no longer exist.")
        return web.go("/admin/photos")
    if ingest_queue.is_active(folder_id) or folder["status"] in ("processing", "paused"):
        web.flash(request, error="Chakam is still going through these photos. Stop that first, then delete them.")
        return web.go(f"/admin/folders/{folder_id}")
    stored = database.stored_files_for(folder_id=folder_id)
    database.delete_folder(folder_id)
    web.delete_stored_images(stored)
    database.insert_audit_log_v2(action="folder_deleted", detail=folder["label"], admin_account_id=admin_id)
    web.flash(request, success=f"{folder['event_name'] or folder['label']} was deleted.")
    return web.go("/admin/photos")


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
        {"request": request, "entries": database.list_audit_log_with_actors(auth.get_admin_id(request))},
    )


@app.get("/admin/backup")
def admin_backup(request: Request):
    """Download this organiser's own data as a SQLite file. It holds nobody
    else's folders, events or faces, and works the same on either database.
    It doesn't include the photos themselves."""
    redirect = auth.require_admin(request)
    if redirect:
        return redirect

    import tempfile
    from datetime import datetime, timezone

    fd, tmp_name = tempfile.mkstemp(prefix="church_photos_backup_", suffix=".db")
    os.close(fd)
    snapshot_path = Path(tmp_name)
    try:
        database.export_admin_backup(auth.get_admin_id(request), snapshot_path)
    except Exception:
        logger.exception("Database backup failed")
        snapshot_path.unlink(missing_ok=True)
        return JSONResponse({"error": "Backup failed. Please try again."}, status_code=500)

    database.insert_audit_log_v2(
        action="db_backup_downloaded",
        admin_account_id=auth.get_admin_id(request),
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return FileResponse(
        snapshot_path,
        media_type="application/octet-stream",
        filename=f"church_photos_{stamp}.db",
        background=BackgroundTask(snapshot_path.unlink, missing_ok=True),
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
    "Group again" run and every new folder processed, and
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
            **web.take_flash(request),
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




# Kept by the organiser's own browser only, never by a shared cache, and asked
# for again after a day so a sign-out or a new account doesn't keep old faces.
_ADMIN_IMAGE_CACHE = {"Cache-Control": "private, max-age=86400", "Vary": "Cookie"}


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

    # Checked before looking at saved crops: face ids are easy to guess, and a
    # saved crop must be just as private as a new one.
    face = database.get_face_with_photo(face_id, admin_account_id=auth.get_admin_id(request))
    if face is None:
        return Response(status_code=404)

    cache_key = f"{face_id}.jpg"
    cached = object_storage.get(cache_key, local_dir=FACE_THUMB_CACHE_DIR)
    if cached is not None:
        return Response(content=cached, media_type="image/jpeg", headers=_ADMIN_IMAGE_CACHE)

    import json
    from io import BytesIO

    from PIL import Image

    from app.drive_client import download_image_bytes
    from app.face_processing import MAX_DETECTION_DIMENSION

    if not face["bounding_box"]:
        return Response(status_code=404)

    try:
        raw = download_image_bytes(face["drive_file_id"])
        img = images.open_photo(raw, MAX_DETECTION_DIMENSION)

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
            headers=_ADMIN_IMAGE_CACHE,
        )
    except Exception as e:
        logger.warning("Failed to build face thumbnail for face %s: %s", face_id, e)
        return Response(status_code=404)




# How many photos are fetched and resized at once. A page of results asks for
# dozens together, and opening them all at the same time can use up the
# server's memory, so the rest wait their turn.
_PHOTO_SLOTS = threading.BoundedSemaphore(int(os.environ.get("PHOTOS_AT_ONCE", "4")))


def _resize_photo(raw: bytes, size: str) -> bytes:
    from io import BytesIO

    buf = BytesIO()
    images.open_photo(raw, PHOTO_SIZES[size], small_read=True).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def _build_or_get_cached_photo_thumbnail(drive_file_id: str, size: str = "thumb") -> bytes | None:
    """
    Shared by the admin-only whole-photo thumbnail route and the public,
    token-gated gallery route (Phase 6) — both want the exact same
    "download from Drive, downscale, cache, serve" behavior, and
    keeping one implementation means a caching bug or Drive-error edge
    case only needs fixing once. Returns None (never raises) on any
    failure so both callers can turn that into their own 404 without
    duplicating error handling.

    Caching is via app/object_storage.py (Phase 7 §10): S3-compatible
    object storage if S3_BUCKET is configured, else local disk under
    THUMB_CACHE_DIR exactly as before that module existed.
    """
    cache_key = web.photo_cache_key(drive_file_id, size)

    cached = object_storage.get(cache_key, local_dir=THUMB_CACHE_DIR)
    if cached is not None:
        return cached

    from app.drive_client import download_image_bytes

    try:
        with _PHOTO_SLOTS:
            thumb_bytes = _resize_photo(download_image_bytes(drive_file_id), size)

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

    Only for the organiser whose folder the photo is in; anyone else gets
    "not found". The member-facing /find flow never uses this route; it gets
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

    if not database.admin_owns_photo(drive_file_id, auth.get_admin_id(request)):
        return Response(status_code=404)

    thumb_bytes = _build_or_get_cached_photo_thumbnail(drive_file_id)
    if thumb_bytes is None:
        return Response(status_code=404)
    return Response(
        content=thumb_bytes,
        media_type="image/jpeg",
        headers=_ADMIN_IMAGE_CACHE,
    )


@app.get("/admin/removals/{request_id}/photo")
def removal_photo(request: Request, request_id: int):
    """The photo a guest asked to have removed, for its organiser to see."""
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    asked = next(
        (r for r in churches.removal_requests(auth.get_admin_id(request)) if r["id"] == request_id), None
    )
    if asked is None:
        return Response(status_code=404)
    thumb_bytes = _guest_image(asked["drive_file_id"], "program" if asked["storage_key"] else "drive", "large")
    if thumb_bytes is None:
        return Response(status_code=404)
    return Response(content=thumb_bytes, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})


def _guest_image(file_id: str, src: str, size: str) -> bytes | None:
    """A resized photo, from Drive or from our own storage."""
    if src != "program":
        return _build_or_get_cached_photo_thumbnail(file_id, size)
    with _PHOTO_SLOTS:
        original = object_storage.get(file_id, local_dir=UPLOAD_CACHE_DIR)
        if original is None:
            logger.warning("Event photo %s isn't in storage", file_id)
            return None
        try:
            return _resize_photo(original, size)
        except Exception as e:
            logger.warning("Couldn't resize event photo %s: %s", file_id, e)
            return original


# ---------------------------------------------------------------------------
# Member-facing live selfie capture (Phase 4)
# ---------------------------------------------------------------------------
# No auth per spec Section 4 ("no auth for the member-facing selfie flow").

@app.get("/find/photo/{token}")
def find_photo(request: Request, token: str, download: int = 0, filename: str = "", size: str = "thumb"):
    """
    Phase 6: the public, token-gated counterpart to /admin/photo/{id}.
    Serves a photo for the member-facing gallery, but only for a token
    /find/capture actually minted for a photo that specific selfie matched
    — a raw, guessable Drive file id is never exposed to the browser (see
    app/tokens.py for why). An invalid or expired token (tokens live 2
    hours) gets a plain 404.

    When download=0 (default): returns a 300px thumbnail for fast gallery
    rendering, or a 1600px version with size=large for the opened photo.
    When download=1: returns the photo at full size, as a JPEG, so the saved
    file is not a thumbnail and opens everywhere. The optional ``filename`` query param sets the
    Content-Disposition filename so the browser saves it with the right name.
    """
    photo_ref = tokens.verify_photo_token(token)
    if photo_ref is None:
        return Response(status_code=404)

    src = photo_ref.get("src", "drive")
    file_id = photo_ref["file_id"]
    if churches.hidden_files([file_id]):
        return Response(status_code=404)

    if download:
        # Sanitise the caller-supplied filename; fall back to token prefix.
        import re as _re
        safe_filename = _re.sub(r'[^\w\-.]', '_', filename).strip('_') if filename else ""
        if not safe_filename or not safe_filename.endswith('.jpg'):
            safe_filename = f"photo_{token[:8]}.jpg"

        # Full-resolution download — bypass the thumbnail cache entirely.
        try:
            with _PHOTO_SLOTS:
                if src == "program":
                    image_bytes = object_storage.get(file_id, local_dir=UPLOAD_CACHE_DIR)
                    if image_bytes is None:
                        return Response(status_code=404)
                else:
                    from app.drive_client import download_image_bytes
                    image_bytes = download_image_bytes(file_id)
                image_bytes = images.to_jpeg(image_bytes)
        except Exception as e:
            logger.warning("find_photo: failed to fetch full-res photo %s: %s", file_id, e)
            return Response(status_code=404)

        reports.count_saved(request, [file_id])
        return Response(
            content=image_bytes,
            media_type="image/jpeg",
            headers={
                "Cache-Control": "private, no-store",
                "Content-Disposition": f'attachment; filename="{safe_filename}"',
            },
        )

    # Gallery thumbnail or opened photo (download=0).
    if size not in PHOTO_SIZES:
        size = "thumb"
    thumb_bytes = _guest_image(file_id, src, size)
    if thumb_bytes is None:
        return Response(status_code=404)

    return Response(
        content=thumb_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=60"},
    )


REMOVAL_LIMITER = security.RateLimiter(max_requests=20, window_seconds=10 * 60)


@app.post("/find/photo/{token}/remove")
def ask_photo_removal(request: Request, token: str):
    """A guest asks for a photo of them to be taken down. Only someone whose
    selfie matched it has a token, so it's hidden straight away; its
    organiser then removes it for good or puts it back."""
    allowed, _ = REMOVAL_LIMITER.check(security.client_ip(request))
    if not allowed:
        return JSONResponse({"error": "Too many requests. Please wait a few minutes and try again."}, status_code=429)
    photo_ref = tokens.verify_photo_token(token)
    if photo_ref is None:
        return JSONResponse({"error": "This photo link has expired. Take a new selfie and try again."}, status_code=410)
    organiser_id = churches.hide_photo(photo_ref["file_id"])
    if organiser_id is not None:
        database.insert_audit_log_v2(
            action="photo_removal_asked", detail="A guest asked for a photo to be removed",
            actor="guest", admin_account_id=organiser_id,
        )
    return JSONResponse({"ok": True})


# ---------------------------------------------------------------------------
# Guests: choose a region, a church, then an event
# ---------------------------------------------------------------------------

_REMEMBERED_CODES = 10


def _can_open(request: Request, event: dict) -> bool:
    """Whether this visitor may open an event or service. Ids in addresses are
    easy to guess, so private ones also need the share link, which leaves its
    code in the visitor's session."""
    if event["share_code"] in request.session.get("codes", []):
        return True
    if auth.get_admin_id(request) is not None and event["admin_account_id"] == auth.get_admin_id(request):
        return True
    if event["visibility"] != "public":
        return False
    if event["church_id"] is None:
        return True
    church = churches.get(event["church_id"])
    return church is not None and church["status"] == "approved"


def _open_program(request: Request, program_id: int) -> dict | None:
    program = database.get_program(program_id)
    if program is None or program["status"] != "active" or not _can_open(request, program):
        return None
    return program


def _open_folder(request: Request, folder_id: int) -> dict | None:
    folder = database.get_folder(folder_id)
    if folder is None or folder["status"] != "processed" or not _can_open(request, dict(folder)):
        return None
    return dict(folder)


def _brand(event: dict) -> dict | None:
    """The logo and colour of an event's church, if it has its own."""
    return branding.for_church(churches.get(event["church_id"])) if event["church_id"] else None


def _back_to_church(event: dict) -> str:
    church = churches.get(event["church_id"]) if event["church_id"] else None
    return f"/church/{church['id']}" if church and church["status"] == "approved" else "/find"


# How many events, or churches matching a search, are listed before "Show more".
_LISTED_FIRST = 10


def _by_region(found: list[dict]) -> list[tuple[str, int]]:
    """Each region with churches in it and how many, for guests to pick from.
    Empty if any church has no region, as it couldn't be reached that way."""
    counts: dict[str, int] = {}
    for church in found:
        if not church["region"]:
            return []
        counts[church["region"]] = counts.get(church["region"], 0) + 1
    return sorted(counts.items())


def _by_town(found: list[dict]) -> list[tuple[str, list[dict]]]:
    """Churches under their towns. "spintex" and "Spintex" are one town."""
    towns: dict[str, tuple[str, list[dict]]] = {}
    for church in found:
        towns.setdefault(church["town"].strip().lower(), (church["town"].strip(), []))[1].append(church)
    return [towns[key] for key in sorted(towns)]


@app.get("/find", response_class=HTMLResponse)
def find_page(
    request: Request, country: str | None = None, region: str | None = None, q: str = "", by: str = "",
    show_all: str = Query("", alias="all"),
):
    """Where guests start: one search, with churches and events listed
    separately. The last place chosen is remembered on their device."""
    remembered = request.session.get("place") or {}
    if country is None:
        country, region = remembered.get("country", churches.DEFAULT_COUNTRY), remembered.get("region", "")
    if country not in churches.places():
        country = churches.DEFAULT_COUNTRY
    if region not in churches.regions(country):
        region = ""
    request.session["place"] = {"country": country, "region": region}

    my_church = churches.get(request.session["church_id"]) if request.session.get("church_id") else None
    if my_church and my_church["status"] != "approved":
        my_church = None
    search = q[:100].strip()
    by = asked_for = "event" if by == "event" else "church"
    found = churches.list_public(country, region, search)
    events = churches.search_events(country, region, search)
    elsewhere = bool(search) and not found and not events
    if elsewhere:
        found, events = churches.list_public(search=search), churches.search_events(search=search)
    # A search that only matches the other kind goes straight to it.
    if search and not (events if by == "event" else found) and (events or found):
        by = "church" if by == "event" else "event"
    listed = guest_event_list(events)
    # Without a search, churches are grouped by place instead of all listed.
    browsing = by == "church" and not search
    region_groups = _by_region(found) if browsing and not region else []
    if len(region_groups) == 1:  # nothing to pick from, so go straight to its towns
        region_groups = []
    town_groups = _by_town(found) if browsing and not region_groups else []
    rows = [] if browsing else listed if by == "event" else found
    shown = rows if show_all else rows[:_LISTED_FIRST]
    urls = {event["url"] for event in listed}
    return templates.TemplateResponse(
        "find_menu.html",
        {
            "request": request,
            "by": by,
            "asked_for": asked_for,
            "countries": churches.countries(),
            "country": country,
            "country_name": churches.country_name(country),
            "regions": churches.regions(country),
            "region": region,
            "search": search,
            "my_church": my_church,
            "region_groups": region_groups,
            "town_groups": town_groups,
            "churches": shown if by == "church" else [],
            "events": shown if by == "event" else [],
            "church_total": len(found),
            "event_total": len(listed),
            "more": len(rows) - len(shown),
            "elsewhere": elsewhere,
            # Older services that don't belong to a church can't be searched for.
            "unassigned": [] if search or by == "church" else [
                e for e in guest_event_list(churches.public_events(None)) if e["url"] not in urls
            ],
        },
    )


@app.get("/church/{church_id}", response_class=HTMLResponse)
def church_page(request: Request, church_id: int):
    """A church's public events and services."""
    church = churches.get(church_id)
    if church is None or church["status"] != "approved":
        return _event_unavailable(request)
    request.session["church_id"] = church_id
    return templates.TemplateResponse(
        "events.html",
        {
            "request": request,
            "church": church,
            "events": guest_event_list(churches.public_events(church_id)),
            "brand": branding.for_church(church),
        },
    )


@app.get("/e/{share_code}")
def open_share_link(request: Request, share_code: str):
    """The link or QR code an organiser shares. Opens private events too."""
    found = churches.find_by_share_code(share_code)
    if found is None:
        return _event_unavailable(request)
    kind, event = found
    if event["status"] != ("active" if kind == "program" else "processed"):
        return _event_unavailable(request)
    codes = [c for c in request.session.get("codes", []) if c != share_code]
    request.session["codes"] = [share_code, *codes][:_REMEMBERED_CODES]
    if event["church_id"]:
        request.session["church_id"] = event["church_id"]
    return web.go(f"/events/{event['id']}/find" if kind == "program" else f"/find/photos/{event['id']}")


@app.get("/find/photos")
def find_photos_page():
    return web.go("/find", 302)


@app.get("/find/photos/{folder_id}", response_class=HTMLResponse)
def find_photos_scan(request: Request, folder_id: int):
    """Scan page for one service, linked from its church's page."""
    folder = _open_folder(request, folder_id)
    if folder is None:
        return _event_unavailable(request)
    _mark_device(request)
    return templates.TemplateResponse("find_photos.html", {
        "request": request,
        "folder_id": folder_id,  # tells the capture JS which folder to scope
        "event_label": _event_label(*_folder_title(folder)),
        "capture_url": "/find/capture",
        "back_url": _back_to_church(folder),
        "brand": _brand(folder),
    })


def _folder_title(folder: dict) -> tuple[str, str]:
    """A service's name and its date."""
    day = format_timestamp_date(folder["event_date"]) or format_service_label(folder["label"])
    return folder["event_name"] or SERVICE_NAME, day


def _event_label(name: str, day: str) -> str:
    return name if day in ("", name) else f"{name}, {day}"


@app.get("/find/photos/{folder_id}/results", response_class=HTMLResponse)
def folder_results(request: Request, folder_id: int):
    """Results page for one service, like event_results."""
    folder = _open_folder(request, folder_id)
    if folder is None:
        return _event_unavailable(request)
    file_ids = database.get_folder_file_ids(folder_id, _found_photos(request, f"folder_{folder_id}"))
    name, day = _folder_title(folder)
    return _results_page(
        request, folder, name, day, f"/find/photos/{folder_id}",
        [tokens.sign_photo_token(file_id) for file_id in file_ids],
    )


def _remember_found(request: Request, key: str, photo_ids: list[int]) -> None:
    """Keep the matches for the results page. The session is a cookie with a
    4 KB limit, so only photo ids are kept, and only for the latest search."""
    for old in [k for k in request.session if k.startswith("event_results_")]:
        del request.session[old]
    request.session[f"event_results_{key}"] = photo_ids


def _found_photos(request: Request, key: str) -> list[int]:
    # Older cookies hold dicts instead of ids; those just need a new scan.
    return [i for i in request.session.get(f"event_results_{key}", []) if isinstance(i, int)]


def _results_page(request: Request, event: dict, name: str, day: str, find_url: str, photo_tokens: list[str]):
    return templates.TemplateResponse(
        "event_results.html",
        {
            "request": request,
            "event_name": name,
            "event_label": _event_label(name, day),
            "find_url": find_url,
            "back_url": _back_to_church(event),
            "brand": _brand(event),
            "photo_tokens": photo_tokens,
            "link_lifetime": tokens.LINK_LIFETIME_SECONDS,
        },
    )


@app.get("/find/reactions", response_class=HTMLResponse)
def find_reactions_page(request: Request):
    """Stub page for the not-yet-built Reaction Finder (see
    docs/REACTION_FINDER.md). No capture flow here yet — this exists so
    the menu on /find has somewhere real to link to, and so the page is
    already in place (title, copy, inside-photo slideshow) once the
    feature itself is built."""
    return templates.TemplateResponse("find_reactions.html", {"request": request})


@app.get("/events")
def events_list():
    return web.go("/find", 302)


# ---------------------------------------------------------------------------
# Event program attendee routes (tasks 7.5, 7.7, 7.8)
# ---------------------------------------------------------------------------

async def _json_body(request: Request) -> dict:
    try:
        body = await request.json()
    except Exception:
        return {}
    return body if isinstance(body, dict) else {}


async def _read_selfie(request: Request, body: dict):
    """(face embedding, None) for a usable selfie, or (None, response) saying
    what to do instead. The picture only ever lives in memory."""
    allowed, retry_after = _check_scan_limits(request)
    if not allowed:
        logger.warning("Selfie rate limit hit for %s", security.client_ip(request))
        return None, JSONResponse(
            {
                "status": "rate_limited",
                "message": "Too many attempts. Please wait a few minutes and try again.",
            },
            status_code=429,
            headers={"Retry-After": str(int(retry_after) + 1)},
        )

    def refuse(message: str):
        return None, JSONResponse({"error": message}, status_code=400)

    data_url = body.get("image")
    if not isinstance(data_url, str) or "," not in data_url:
        return refuse("No image received.")
    header, _, b64_payload = data_url.partition(",")
    if "image/" not in header:
        return refuse("Expected an image capture.")
    try:
        raw = base64.b64decode(b64_payload, validate=True)
    except (binascii.Error, ValueError):
        return refuse("Couldn't read that capture. Try again.")
    if not raw:
        return refuse("Empty capture. Try again.")
    if len(raw) > MAX_SELFIE_BYTES:
        return refuse("That capture looks too large to be a single frame.")

    try:
        # In a worker thread, so one scan doesn't freeze the site for everyone.
        faces = await run_in_threadpool(detect_faces, raw)
    except ImageDecodeError as e:
        logger.warning("Selfie capture didn't decode as an image: %s", e)
        return refuse("Couldn't read that capture. Try again.")

    if not faces:
        return None, JSONResponse({
            "status": "no_face",
            "message": "Didn't spot a face in that frame. Try again with more light, closer to the camera.",
        })
    if len(faces) > 1:
        # Ask for a retake rather than guess which face is the guest's.
        return None, JSONResponse({
            "status": "multiple_faces",
            "message": "Looks like more than one face in frame. Make sure it's just you, then try again.",
        })
    return faces[0].embedding, None


_NO_MATCH = "We didn't find you in these photos. Try again in brighter light, looking straight at the camera."


def _event_unavailable(request: Request):
    return templates.TemplateResponse("event_unavailable.html", {"request": request}, status_code=404)


@app.get("/events/{program_id}/find", response_class=HTMLResponse)
def event_find(request: Request, program_id: int):
    """Selfie UI scoped to one event program.  Shows a "not available" page (404) when the program
    does not exist or is not active so attendees can't scan into inactive
    events."""
    program = _open_program(request, program_id)
    if program is None:
        return _event_unavailable(request)
    _mark_device(request)
    return templates.TemplateResponse(
        "find_photos.html",
        {
            "request": request,
            "event_label": _event_label(program["name"], format_timestamp_date(program["event_date"])),
            "capture_url": f"/events/{program_id}/find/capture",
            "back_url": _back_to_church(program),
            "brand": _brand(program),
        },
    )


@app.post("/events/{program_id}/find/capture")
async def event_capture(request: Request, program_id: int):
    """Scoped selfie-capture endpoint for an event program.  Mirrors
    /find/capture exactly, but restricts face matching to photos belonging
    to the requested program and stores result tokens in the session keyed
    by program_id so the results page can read them without re-running the
    match."""
    program = _open_program(request, program_id)
    if program is None:
        return JSONResponse({"error": "This event isn't available any more."}, status_code=404)

    embedding, refusal = await _read_selfie(request, await _json_body(request))
    if refusal:
        return refusal
    matched = await run_in_threadpool(matching.find_matching_photos_scoped, embedding, program_id)
    await run_in_threadpool(reports.count_search, request, "program", program_id, bool(matched))

    if not matched:
        return JSONResponse(
            {
                "status": "no_match",
                "message": _NO_MATCH,
            }
        )
    _remember_found(request, str(program_id), [p.photo_id for p in matched])
    return JSONResponse({"status": "match", "results_url": f"/events/{program_id}/results"})


@app.get("/events/{program_id}/results", response_class=HTMLResponse)
def event_results(request: Request, program_id: int):
    """Results page for an event selfie scan. Reads the matched photo ids
    from the session (written by event_capture) and renders the gallery."""
    program = _open_program(request, program_id)
    if program is None:
        return _event_unavailable(request)

    storage_keys = database.get_program_storage_keys(program_id, _found_photos(request, str(program_id)))
    return _results_page(
        request, program, program["name"], format_timestamp_date(program["event_date"]), f"/events/{program_id}/find",
        [tokens.sign_photo_token(key, src="program") for key in storage_keys],
    )


@app.get("/download/{token}")
def bulk_download(request: Request, token: str):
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
    payload = tokens.verify_download_token(token)
    if not payload:
        return Response(status_code=403)
    return _zip_response(request, payload.get("refs", []), payload.get("label", "photos"))


class _ZipSink:
    """Write-only target for zipfile that hands bytes over as they come."""

    def __init__(self):
        self._chunks: list[bytes] = []

    def write(self, data) -> int:
        self._chunks.append(bytes(data))
        return len(data)

    def flush(self) -> None:
        pass

    def take(self) -> bytes:
        data = b"".join(self._chunks)
        self._chunks.clear()
        return data


def _zip_stream(refs: list[dict], base_name: str):
    """Yields a ZIP one photo at a time, so a big download starts right
    away and never holds more than one photo in memory."""
    import zipfile

    sink = _ZipSink()
    missing = 0
    # Photos are already compressed, so they're stored as they are.
    with zipfile.ZipFile(sink, "w", zipfile.ZIP_STORED) as zf:
        for i, ref in enumerate(refs, 1):
            try:
                if ref.get("src", "drive") == "drive":
                    from app.drive_client import download_image_bytes

                    data = download_image_bytes(ref["file_id"])
                else:
                    data = object_storage.get(
                        ref.get("storage_key") or ref["file_id"], local_dir=UPLOAD_CACHE_DIR
                    )
                    if data is None:
                        raise FileNotFoundError("photo not in storage")
                data = images.to_jpeg(data)
            except Exception as e:
                missing += 1
                logger.warning("ZIP download: skipping unavailable photo: %s", e)
                continue
            zf.writestr(f"{base_name}_{i:03d}.jpg", data)
            yield sink.take()
        if missing:
            zf.writestr(
                "MISSING_PHOTOS.txt",
                f"{missing} of {len(refs)} photo(s) couldn't be fetched. Please try again later.\n",
            )
    yield sink.take()


def _zip_response(request: Request, refs: list[dict], label: str) -> StreamingResponse:
    hidden = churches.hidden_files([r["file_id"] for r in refs])
    refs = [r for r in refs if r["file_id"] not in hidden]
    reports.count_saved(request, [r["file_id"] for r in refs])
    import re

    # ASCII only: the name goes into an HTTP header.
    base_name = re.sub(r"[^A-Za-z0-9\s-]", "", label)
    base_name = re.sub(r"\s+", "_", base_name.strip()) or "photos"
    return StreamingResponse(
        _zip_stream(refs, base_name),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{base_name}.zip"',
            "Cache-Control": "private, no-store",
        },
    )


@app.post("/find/download.zip")
def find_download_zip(request: Request, photo_tokens: str = Form(...), label: str = Form("photos")):
    """"Download all" on the results pages. A form post (not a link), since
    a few hundred signed tokens are too long for a URL. Only photos whose
    token is still valid are included."""
    refs = [tokens.verify_photo_token(t) for t in photo_tokens.split()[: matching.MAX_MATCHED_PHOTOS]]
    refs = [r for r in refs if r is not None]
    if not refs:
        return Response("These download links have expired. Please scan again.", status_code=410)
    return _zip_response(request, refs, label)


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
    face in the chosen service, and return the matched photos (if any).

    Body: {"image": "data:image/jpeg;base64,....", "folder_id": 12}

    Nothing about the selfie — not the image bytes, not the embedding — is
    written to the DB or disk anywhere in this path. `raw` and the
    embedding derived from it only ever live in this request's memory.

    Rate-limited per device and per network (see _check_scan_limits): this is the
    one unauthenticated route that runs real, non-trivial face-detection
    work, so it's the obvious target for either abuse (hammering it to
    find out who's in the photo library) or simple resource exhaustion.
    """
    body = await _json_body(request)
    try:
        folder_id = int(body.get("folder_id"))
    except (TypeError, ValueError):
        folder_id = None
    # Always one service: a search across every church isn't possible.
    if folder_id is None or _open_folder(request, folder_id) is None:
        return JSONResponse({"error": "These photos aren't available any more."}, status_code=404)

    embedding, refusal = await _read_selfie(request, body)
    if refusal:
        return refusal
    matched_photos = await run_in_threadpool(matching.find_matching_photos_by_folder, embedding, folder_id)
    await run_in_threadpool(reports.count_search, request, "folder", folder_id, bool(matched_photos))

    if not matched_photos:
        return JSONResponse(
            {
                "status": "no_match",
                "message": _NO_MATCH,
            }
        )
    _remember_found(request, f"folder_{folder_id}", [p.photo_id for p in matched_photos])
    return JSONResponse({"status": "match", "results_url": f"/find/photos/{folder_id}/results"})


# ---------------------------------------------------------------------------
# One event or service (tasks 12.1-12.4, 13.1)
# ---------------------------------------------------------------------------

async def _save_event(request: Request, kind: str, event: dict, page: str):
    """Change an event's or service's name, date or who can find it."""
    admin_id = auth.get_admin_id(request)
    form = dict(await request.form())
    if event["church_id"] in {c["id"] for c in churches.joined(admin_id)}:
        form.setdefault("church_id", event["church_id"])
    values, error = web.read_event_form(form, admin_id, consent_needed=False)
    if error:
        web.flash(request, error=error)
    else:
        churches.update_event(
            kind, event["id"], values["name"], values["event_date"], values["visibility"],
            label=format_date(parse_date(values["event_date"])),
        )
        database.insert_audit_log_v2(
            action="event_edited", detail=f"{values['name']} ({values['visibility']})", admin_account_id=admin_id
        )
        web.flash(request, success="Saved.")
    return web.go(page)


@app.get("/admin/folders/{folder_id}", response_class=HTMLResponse)
def folder_detail(request: Request, folder_id: int):
    """One service: how far its photos have got, its share link and its details."""
    redirect = web.require_church(request)
    if redirect:
        return redirect
    folder = _get_folder_or_404(folder_id, auth.get_admin_id(request))
    if folder is None:
        return Response(status_code=404)
    parsed = parse_date(folder["label"])
    photo_count = database.count_photos_for_folder(folder_id)
    name, day = _folder_title(dict(folder))
    return templates.TemplateResponse(
        "admin_folder_detail.html",
        {
            "request": request,
            "folder": folder,
            "folder_name": name,
            "day": day,
            "state": folder_state(folder["status"], photo_count),
            "photo_count": photo_count,
            "church": churches.get(folder["church_id"]) if folder["church_id"] else None,
            "event_date": folder["event_date"] or (parsed.isoformat() if parsed else ""),
            "today": _today(),
            "share": web.share_details(request, folder["share_code"]),
            **web.take_flash(request),
        },
    )


@app.post("/admin/folders/{folder_id}/edit")
async def edit_folder(request: Request, folder_id: int):
    redirect = web.require_church(request)
    if redirect:
        return redirect
    folder = _get_folder_or_404(folder_id, auth.get_admin_id(request))
    if folder is None:
        return Response(status_code=404)
    return await _save_event(request, "folder", dict(folder), f"/admin/folders/{folder_id}")


@app.post("/admin/events/programs/{program_id}/edit")
async def edit_program(request: Request, program_id: int):
    redirect = web.require_church(request)
    if redirect:
        return redirect
    program = _get_program_or_404(program_id, auth.get_admin_id(request))
    if program is None:
        return Response(status_code=404)
    return await _save_event(request, "program", program, f"/admin/events/programs/{program_id}")


@app.get("/admin/events/programs/{program_id}", response_class=HTMLResponse)
def program_detail(request: Request, program_id: int):
    """Program detail page: photo count, status toggle, and photo upload widget."""
    redirect = web.require_church(request)
    if redirect:
        return redirect
    program = _get_program_or_404(program_id, auth.get_admin_id(request))
    if program is None:
        return Response(status_code=404)
    return templates.TemplateResponse(
        "admin_program_detail.html",
        {
            "request": request,
            "program": program,
            "church": churches.get(program["church_id"]) if program["church_id"] else None,
            "today": _today(),
            "share": web.share_details(request, program["share_code"]),
            "progress": event_faces.progress(program_id),
            "max_photos": plans.photo_limit(program["church_id"], MAX_PHOTOS_PER_PROGRAM),
            "max_photo_mb": MAX_PHOTO_SIZE // (1024 * 1024),
            "photo_extensions": ",".join(images.PHOTO_EXTENSIONS),
            **web.take_flash(request),
        },
    )


@app.get("/admin/events/programs/{program_id}/status")
def program_status(request: Request, program_id: int):
    """How far face detection has got, for the event page's progress bar."""
    if not auth.is_signed_in_admin(request):
        return JSONResponse({"error": "Please sign in again."}, status_code=401)
    if _get_program_or_404(program_id, auth.get_admin_id(request)) is None:
        return JSONResponse({"error": "Not found."}, status_code=404)
    return JSONResponse(event_faces.progress(program_id))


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
        detail=f"{program['name']} is {'online' if new_status == 'active' else 'offline'}",
        admin_account_id=admin_id,
    )
    return RedirectResponse(url=f"/admin/events/programs/{program_id}", status_code=303)


@app.post("/admin/events/programs/{program_id}/delete")
def delete_program(request: Request, program_id: int):
    redirect = auth.require_admin(request)
    if redirect: return redirect
    admin_id = auth.get_admin_id(request)
    program = _get_program_or_404(program_id, admin_id)
    if program is None: return Response(status_code=404)
    stored = database.stored_files_for(program_id=program_id)
    database.delete_program(program_id)
    web.delete_stored_images(stored)
    database.insert_audit_log_v2(action="program_deleted", detail=program["name"], admin_account_id=admin_id)
    web.flash(request, success=f"{program['name']} was deleted.")
    return web.go("/admin/photos")


MAX_PHOTO_SIZE = int(os.environ.get("MAX_PHOTO_SIZE_BYTES", 10 * 1024 * 1024))
MAX_PHOTOS_PER_PROGRAM = int(os.environ.get("MAX_PHOTOS_PER_PROGRAM", 1000))


@app.post("/admin/events/programs/{program_id}/upload")
async def upload_photos(request: Request, program_id: int):
    """Store a batch of photos for an event. The page sends them a few at a
    time; finding faces happens afterwards, in event_faces."""
    if not auth.is_signed_in_admin(request):
        return JSONResponse({"error": "You've been signed out. Sign in again, then upload."}, status_code=401)
    admin_id = auth.get_admin_id(request)
    program = _get_program_or_404(program_id, admin_id)
    if program is None:
        return JSONResponse({"error": "That event no longer exists."}, status_code=404)
    if program["church_id"] not in {c["id"] for c in churches.joined(admin_id)}:
        return JSONResponse({"error": "You no longer have access to this event's church."}, status_code=403)

    form = await request.form()
    files = [f for f in form.getlist("photos") if getattr(f, "filename", None)]
    if not files:
        return JSONResponse({"error": "No photos were received."}, status_code=400)
    limit = plans.photo_limit(program["church_id"], MAX_PHOTOS_PER_PROGRAM)
    room = limit - program["photo_count"]
    if len(files) > room:
        return JSONResponse(
            {"error": f"An event can hold {limit:,} photos, and this one has room for {max(0, room)} more."},
            status_code=400,
        )

    if plans.storage_full(program["church_id"]):
        return JSONResponse(
            {"error": "Your church has used all its storage. Delete an event you no longer need, "
                      "or open Your plan from the menu for more."},
            status_code=400,
        )

    accepted, errors = 0, []
    for upload in files:
        problem = await run_in_threadpool(_store_event_photo, program_id, upload)
        if problem:
            errors.append(f"{upload.filename}: {problem}")
        else:
            accepted += 1
    if accepted:
        event_faces.wake(UPLOAD_CACHE_DIR)
        database.insert_audit_log_v2(
            action="photos_uploaded", detail=f"{program['name']}: {accepted} photo(s)", admin_account_id=admin_id
        )
    return JSONResponse({"accepted": accepted, "skipped": len(errors), "errors": errors})


def _store_event_photo(program_id: int, upload) -> str | None:
    """Save one uploaded photo. Returns why it was skipped, if it was."""
    data = upload.file.read(MAX_PHOTO_SIZE + 1)
    if len(data) > MAX_PHOTO_SIZE:
        return f"bigger than {MAX_PHOTO_SIZE // (1024 * 1024)} MB"
    # Judged by what's in the file, since browsers don't recognise every
    # format. Kept as a JPEG, so it's quick to show and opens for every guest.
    try:
        data = images.to_jpeg(data)
    except Exception as e:
        logger.info("Couldn't read an uploaded file for program id=%s: %s", program_id, e)
        return "not a photo Chakam can read"
    safe_name = "".join(c for c in Path(upload.filename).stem if c.isalnum() or c in "-_")[-80:]
    storage_key = f"programs/{program_id}/{uuid.uuid4().hex}_{safe_name}.jpg"
    try:
        if not object_storage.put(storage_key, data, local_dir=UPLOAD_CACHE_DIR, content_type="image/jpeg"):
            return "couldn't be saved, please try again"
        database.insert_program_photo(
            program_id=program_id, storage_key=storage_key, faces_status="pending", size_bytes=len(data)
        )
        database.increment_photo_count(program_id)
    except Exception:
        logger.exception("Couldn't store an uploaded photo for program id=%s", program_id)
        object_storage.delete(storage_key, local_dir=UPLOAD_CACHE_DIR)
        return "couldn't be saved, please try again"
    return None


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
            f"Done. People grouped: {summary['clusters']}. Faces that only appear once: {summary['unclustered']}."
        )
    except Exception:
        logger.exception("Clustering failed")
        error = "Grouping people didn't work. Please try again."

    web.flash(request, error=error, success=success)
    return web.go("/admin/clusters")
