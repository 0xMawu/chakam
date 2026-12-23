"""Organiser pages about churches (setting yours up, who can use it, automatic
updates, removal requests) and the site owner's page for all churches."""
import logging

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from app import auth, churches, database, drive_watcher, ingest_queue, web
from app.drive_utils import InvalidDriveFolderLink, extract_folder_id

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# My church
# ---------------------------------------------------------------------------

def _my_church_page(request: Request, values: dict | None = None, error: str | None = None, status_code: int = 200):
    admin_id = auth.get_admin_id(request)
    mine = churches.memberships(admin_id)
    for church in mine:
        manages = church["member_status"] == "approved" and church["role"] == "manager"
        church["people"] = churches.members(church["id"]) if manages else []
    message = web.take_flash(request)
    country = (values or {}).get("country") or (mine[0]["country"] if mine else churches.DEFAULT_COUNTRY)
    return web.templates.TemplateResponse(
        "admin_my_church.html",
        {
            "request": request,
            "churches": mine,
            "values": values or {},
            "countries": churches.countries(),
            "country": country,
            "regions": churches.regions(country),
            "error": error or message["error"],
            "success": message["success"],
        },
        status_code=status_code,
    )


def _read_church_form(form) -> tuple[dict, str | None]:
    values = {k: " ".join((form.get(k) or "").split()) for k in ("name", "town", "region", "country")}
    if len(churches.name_key(values["name"])) < 2:
        return values, "Type your church's name."
    if not values["town"]:
        return values, "Type the town or area your church is in."
    if max(len(values["name"]), len(values["town"])) > web.MAX_NAME_LENGTH:
        return values, f"Keep the name and town under {web.MAX_NAME_LENGTH} characters each."
    if values["country"] not in churches.places():
        return values, "Choose a country."
    regions = churches.regions(values["country"])
    if regions and values["region"] not in regions:
        return values, "Choose the region your church is in."
    if not regions:
        values["region"] = ""
    return values, None


@router.get("/admin/my-church", response_class=HTMLResponse)
def my_church(request: Request):
    return auth.require_admin(request) or _my_church_page(request)


@router.get("/admin/my-church/similar")
def similar_churches(request: Request, name: str = "", country: str = "", region: str = ""):
    """Suggestions while a church's name is being typed."""
    if not auth.is_signed_in_admin(request):
        return JSONResponse({"error": "Please sign in again."}, status_code=401)
    mine = {c["id"] for c in churches.memberships(auth.get_admin_id(request))}
    found = churches.find_similar(name[: web.MAX_NAME_LENGTH], country, region)
    return JSONResponse({"churches": [
        {"id": c["id"], "name": c["name"], "place": churches.place_label(c), "mine": c["id"] in mine} for c in found
    ]})


@router.post("/admin/my-church", response_class=HTMLResponse)
async def add_church(request: Request):
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    admin_id = auth.get_admin_id(request)
    values, error = _read_church_form(await request.form())
    if error:
        return _my_church_page(request, values, error, 400)
    same = churches.find_same(values["name"], values["town"], values["country"])
    if same:
        return _my_church_page(
            request, values,
            f"{same['name']} in {same['town']} is already on Chakam. Choose it from the suggestions to join it.", 400,
        )
    is_owner = auth.is_site_owner(admin_id)
    if not is_owner and churches.count_pending_by(admin_id) >= web.MAX_WAITING_CHURCHES:
        return _my_church_page(
            request, values,
            f"You already have {web.MAX_WAITING_CHURCHES} churches waiting for approval. "
            "You can add another once one is approved.", 400,
        )
    first = not churches.joined(admin_id)
    church_id = churches.create(**values, admin_id=admin_id, approved=is_owner)
    database.insert_audit_log_v2(action="church_added", detail=values["name"], admin_account_id=admin_id)
    web.flash(
        request,
        success=f"{values['name']} is set as your church."
        + ("" if is_owner else " You can add photos and share links now. Guests will find it in the public list once it's approved."),
    )
    return web.go("/admin/track" if first else f"/admin/my-church#church-{church_id}")


@router.post("/admin/my-church/{church_id}/join")
def join_church(request: Request, church_id: int):
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    church = churches.get(church_id)
    if church is None:
        web.flash(request, error="That church is no longer on Chakam.")
    else:
        admin_id = auth.get_admin_id(request)
        churches.ask_to_join(church_id, admin_id)
        database.insert_audit_log_v2(action="church_join_asked", detail=church["name"], admin_account_id=admin_id)
        web.flash(request, success=f"Your request was sent. A manager of {church['name']} needs to accept it.")
    return web.go("/admin/my-church")


@router.post("/admin/my-church/{church_id}/leave")
def cancel_request(request: Request, church_id: int):
    """Take back a request that hasn't been accepted yet."""
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    admin_id = auth.get_admin_id(request)
    waiting = next((m for m in churches.members(church_id)
                    if m["admin_account_id"] == admin_id and m["status"] == "pending"), None)
    if waiting:
        churches.remove_member(church_id, waiting["id"])
        web.flash(request, success="Your request was cancelled.")
    return web.go("/admin/my-church")


@router.post("/admin/my-church/{church_id}/edit", response_class=HTMLResponse)
async def edit_church(request: Request, church_id: int):
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    admin_id = auth.get_admin_id(request)
    before = churches.get(church_id)
    is_owner = auth.is_site_owner(admin_id)
    if before is None or not (is_owner or churches.is_manager(church_id, admin_id)):
        return Response(status_code=404)
    values, error = _read_church_form(await request.form())
    same = None if error else churches.find_same(values["name"], values["town"], values["country"])
    if same and same["id"] != church_id:
        error = f"{same['name']} in {same['town']} is already on Chakam."
    # Otherwise an approved church could be renamed to pose as another one.
    if not error and before["status"] == "approved" and not is_owner and values["name"] != before["name"]:
        error = "An approved church's name can only be changed by the site owner. You can change its town and region."
    if error:
        web.flash(request, error=error)
    else:
        churches.update(church_id, **values)
        database.insert_audit_log_v2(action="church_edited", detail=values["name"], admin_account_id=admin_id)
        web.flash(request, success="Church details saved.")
    return web.go("/admin/my-church")


@router.post("/admin/my-church/{church_id}/people/{member_id}/{action}")
def change_member(request: Request, church_id: int, member_id: int, action: str):
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    admin_id = auth.get_admin_id(request)
    if action not in ("accept", "remove") or not churches.is_manager(church_id, admin_id):
        return Response(status_code=404)
    person = next((m for m in churches.members(church_id) if m["id"] == member_id), None)
    done = person is not None and (
        churches.approve_member(church_id, member_id) if action == "accept" else churches.remove_member(church_id, member_id)
    )
    if done:
        database.insert_audit_log_v2(
            action="church_person_accepted" if action == "accept" else "church_person_removed",
            detail=person["email"], admin_account_id=admin_id,
        )
        web.flash(request, success=f"{person['email']} {'can now add photos' if action == 'accept' else 'no longer has access'}.")
    else:
        web.flash(request, error="That didn't change anything. The request may already have been answered.")
    return web.go("/admin/my-church")


# ---------------------------------------------------------------------------
# Automatic updates
# ---------------------------------------------------------------------------

def _updates_page(request: Request, values: dict | None = None, error: str | None = None, status_code: int = 200):
    from app import drive_client

    admin_id = auth.get_admin_id(request)
    message = web.take_flash(request)
    return web.templates.TemplateResponse(
        "admin_updates.html",
        {
            "request": request,
            "watch": churches.get_watch(admin_id),
            "churches": churches.joined(admin_id),
            "values": values or {},
            "share_address": drive_client.share_address(),
            "proof_code": web.drive_proof_code(admin_id),
            "minutes": max(1, round(drive_watcher.INTERVAL_SECONDS / 60)),
            "error": error or message["error"],
            "success": message["success"],
        },
        status_code=status_code,
    )


@router.get("/admin/updates", response_class=HTMLResponse)
def automatic_updates(request: Request):
    return web.require_church(request) or _updates_page(request)


def _save_updates(request: Request, form):
    admin_id = auth.get_admin_id(request)
    mine = churches.joined(admin_id)
    values = {
        "drive_link": (form.get("drive_link") or "").strip(),
        "visibility": "public" if form.get("visibility") == "public" else "private",
        "church_id": str(form.get("church_id") or (mine[0]["id"] if len(mine) == 1 else "")),
    }
    church = next((c for c in mine if str(c["id"]) == values["church_id"]), None)
    if church is None:
        return _updates_page(request, values, "Choose which church these photos are for.", 400)
    if not form.get("consent"):
        return _updates_page(request, values, "Please confirm that you have permission to share these photos.", 400)
    try:
        folder_id = extract_folder_id(values["drive_link"])
    except InvalidDriveFolderLink as e:
        return _updates_page(request, values, str(e), 400)
    problem = web.drive_folder_problem(folder_id, admin_id)
    if problem:
        return _updates_page(request, values, problem, 400)
    churches.save_watch(admin_id, church["id"], folder_id, values["visibility"])
    database.insert_audit_log_v2(action="automatic_updates_on", detail=church["name"], admin_account_id=admin_id)
    drive_watcher.check_soon()
    web.flash(request, success="Automatic updates are on. Chakam is looking through your folder now.")
    return web.go("/admin/updates")


@router.post("/admin/updates", response_class=HTMLResponse)
async def save_automatic_updates(request: Request):
    from starlette.concurrency import run_in_threadpool

    redirect = web.require_church(request)
    if redirect:
        return redirect
    form = await request.form()
    return await run_in_threadpool(_save_updates, request, form)


@router.post("/admin/updates/{action}")
def change_automatic_updates(request: Request, action: str):
    redirect = web.require_church(request)
    if redirect:
        return redirect
    admin_id = auth.get_admin_id(request)
    if action not in ("on", "off", "check") or churches.get_watch(admin_id) is None:
        return Response(status_code=404)
    if action != "check":
        churches.set_watch_enabled(admin_id, action == "on")
        database.insert_audit_log_v2(action=f"automatic_updates_{action}", admin_account_id=admin_id)
    if action != "off":
        drive_watcher.check_soon()
    web.flash(request, success={
        "on": "Automatic updates are on.",
        "off": "Automatic updates are off. Photos already added stay where they are.",
        "check": "Checking your folder now. New services show up under Church photos.",
    }[action])
    return web.go("/admin/updates")


# ---------------------------------------------------------------------------
# Removal requests
# ---------------------------------------------------------------------------

@router.get("/admin/removals", response_class=HTMLResponse)
def removals(request: Request):
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    return web.templates.TemplateResponse(
        "admin_removals.html",
        {
            "request": request,
            "requests": churches.removal_requests(auth.get_admin_id(request)),
            **web.take_flash(request),
        },
    )


@router.post("/admin/removals/{request_id}/{action}")
def answer_removal(request: Request, request_id: int, action: str):
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    admin_id = auth.get_admin_id(request)
    asked = next((r for r in churches.removal_requests(admin_id) if r["id"] == request_id), None)
    if asked is None or action not in ("remove", "restore"):
        web.flash(request, error="That request has already been answered.")
        return web.go("/admin/removals")
    if action == "restore":
        churches.restore_photo(asked["photo_id"])
        web.flash(request, success="The photo is back. Guests can find it again.")
    else:
        stored = database.stored_files_for(photo_id=asked["photo_id"])
        churches.remove_photo(asked["photo_id"])
        web.delete_stored_images(stored)
        web.flash(request, success="The photo was removed for good.")
    database.insert_audit_log_v2(action=f"photo_{action}d", detail=asked["event_name"], admin_account_id=admin_id)
    return web.go("/admin/removals")


# ---------------------------------------------------------------------------
# All churches: only the site owner. Everyone else gets "not found", so the
# page doesn't even reveal that it exists.
# ---------------------------------------------------------------------------

def _owner_only(request: Request):
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    return None if auth.is_site_owner(auth.get_admin_id(request)) else Response(status_code=404)


@router.get("/admin/churches", response_class=HTMLResponse)
def all_churches(request: Request, country: str = "", region: str = ""):
    refused = _owner_only(request)
    if refused:
        return refused
    everything = churches.list_all()
    used = {c["country"] for c in everything}
    shown = [c for c in everything if (not country or c["country"] == country) and (not region or c["region"] == region)]
    for church in shown:
        likely = churches.find_similar(church["name"], church["country"], church["region"], exclude_id=church["id"])
        likely_ids = [c["id"] for c in likely]
        others = [c for c in everything if c["id"] != church["id"] and c["id"] not in likely_ids]
        church["likely_same"] = likely
        church["merge_choices"] = likely + sorted(others, key=lambda c: c["name"].lower())
    return web.templates.TemplateResponse(
        "admin_churches.html",
        {
            "request": request,
            "churches": shown,
            "total": len(everything),
            "waiting": sum(c["status"] == "pending" for c in everything),
            "countries": [c for c in churches.countries() if c[0] in used],
            "country": country,
            "region": region,
            "regions": sorted({c["region"] for c in everything if c["region"] and (not country or c["country"] == country)}),
            **web.take_flash(request),
        },
    )


@router.post("/admin/churches/{church_id}/approve")
def approve_church(request: Request, church_id: int):
    refused = _owner_only(request)
    if refused:
        return refused
    church = churches.get(church_id)
    if church is None:
        web.flash(request, error="That church no longer exists.")
    else:
        churches.approve(church_id)
        _log(request, "church_approved", church["name"])
        web.flash(request, success=f"{church['name']} is approved and in the public list.")
    return web.go("/admin/churches")


@router.post("/admin/churches/{church_id}/merge")
async def merge_church(request: Request, church_id: int):
    refused = _owner_only(request)
    if refused:
        return refused
    into = str((await request.form()).get("into") or "")
    source, target = churches.get(church_id), churches.get(int(into)) if into.isdigit() else None
    if source is None or target is None or source["id"] == target["id"]:
        web.flash(request, error="Choose a different church to merge into.")
    else:
        churches.merge(source["id"], target["id"])
        _log(request, "church_merged", f"{source['name']} into {target['name']}")
        web.flash(request, success=f"{source['name']} was merged into {target['name']}. Its photos and people moved with it.")
    return web.go("/admin/churches")


@router.post("/admin/churches/{church_id}/delete")
async def delete_church(request: Request, church_id: int):
    refused = _owner_only(request)
    if refused:
        return refused
    typed = " ".join(str((await request.form()).get("confirm_name") or "").split())
    church = churches.get(church_id)
    if church is None:
        web.flash(request, error="That church no longer exists.")
        return web.go("/admin/churches")
    if typed.lower() != church["name"].lower():
        web.flash(request, error=f"Nothing was deleted. Type the name exactly ({church['name']}) to confirm.")
        return web.go("/admin/churches")

    from starlette.concurrency import run_in_threadpool

    error = await run_in_threadpool(_delete_church, church)
    if error:
        web.flash(request, error=error)
    else:
        _log(request, "church_deleted", church["name"])
        web.flash(request, success=f"{church['name']} and all its photos were deleted.")
    return web.go("/admin/churches")


def _delete_church(church: dict) -> str | None:
    programs, folders = churches.contents(church["id"])
    busy = [f for f in folders if ingest_queue.is_active(f["id"])]
    if busy:
        for folder in busy:
            ingest_queue.request_stop(folder["id"])
        return f"{church['name']} was still processing photos. That's being stopped now, so try again in a minute."
    for program in programs:
        stored = database.stored_files_for(program_id=program["id"])
        database.delete_program(program["id"])
        web.delete_stored_images(stored)
    for folder in folders:
        stored = database.stored_files_for(folder_id=folder["id"])
        database.delete_folder(folder["id"])
        web.delete_stored_images(stored)
    churches.delete_empty(church["id"])
    return None


def _log(request: Request, action: str, detail: str) -> None:
    database.insert_audit_log_v2(action=action, detail=detail, admin_account_id=auth.get_admin_id(request))
