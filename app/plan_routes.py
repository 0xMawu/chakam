"""Plans, payments, event reports and printable posters."""
from datetime import date
from typing import Literal

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, Response

from app import auth, branding, churches, database, plans, reports, web
from app.labels import format_date, format_service_label, format_timestamp_date

router = APIRouter()


# ---------------------------------------------------------------------------
# Your plan
# ---------------------------------------------------------------------------

@router.get("/admin/plan", response_class=HTMLResponse)
def your_plan(request: Request):
    redirect = web.require_church(request)
    if redirect:
        return redirect
    admin_id = auth.get_admin_id(request)
    mine = churches.joined(admin_id)
    for church in mine:
        church["plan"] = plans.summary(church)
        church["payment"] = plans.latest_payment(church["id"])
    return web.templates.TemplateResponse(
        "admin_plan.html",
        {
            "request": request,
            "churches": mine,
            "limits": plans.settings(),
            "prices": plans.on_sale() if plans.enabled() else {},
            "admin_id": admin_id,
            **web.take_flash(request),
        },
    )


@router.post("/admin/plan/pay")
def pay(
    request: Request, church_id: int = Form(...), period: str = Form(""),
    transaction_id: str = Form(""), sent_from: str = Form(""),
):
    """An organiser says they've sent the money. The site owner checks."""
    redirect = web.require_church(request)
    if redirect:
        return redirect
    admin_id = auth.get_admin_id(request)
    church = next((c for c in churches.joined(admin_id) if c["id"] == church_id), None)
    reference, number = plans.clean_transaction_id(transaction_id), plans.clean_number(sent_from)
    latest = plans.latest_payment(church_id) if church else None
    error = None
    if church is None or not plans.enabled() or period not in plans.on_sale():
        error = "Choose a plan from this page."
    elif latest and latest["status"] == "waiting":
        error = f"{church['name']} already has a payment waiting to be confirmed."
    elif reference is None:
        error = "Check the transaction ID. It's the letters or numbers in the message your network sent you."
    elif number is None:
        error = "Enter the mobile money number you paid from, such as 024 123 4567."
    elif not plans.add_payment(church, admin_id, period, reference, number):
        error = "That transaction ID has already been used. Check it, or contact us if it's yours."
    if error:
        web.flash(request, error=error)
    else:
        web.flash(request, success="Thank you. Your plan starts once we've found your payment. You'll see it on this page.")
    return web.go("/admin/plan")


@router.post("/admin/plan/payments/{payment_id}/withdraw")
def withdraw_payment(request: Request, payment_id: int):
    """Take back a payment with a mistake in it, to send it in again."""
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    payment = plans.get_payment(payment_id)
    if payment is None or payment["admin_account_id"] != auth.get_admin_id(request):
        return Response(status_code=404)
    plans.close_payment(payment_id, "withdrawn")
    return web.go("/admin/plan")


# ---------------------------------------------------------------------------
# Event reports
# ---------------------------------------------------------------------------

@router.get("/admin/reports", response_class=HTMLResponse)
def event_reports(request: Request):
    """Managers see every event of their church; others see their own."""
    redirect = web.require_church(request)
    if redirect:
        return redirect
    admin_id = auth.get_admin_id(request)
    mine = churches.joined(admin_id)
    for church in mine:
        church["open"] = plans.has_features(church["id"])
        church["events"] = (
            reports.for_church(church["id"], None if church["role"] == "manager" else admin_id) if church["open"] else []
        )
        church["totals"] = reports.totals(church["events"])
    return web.templates.TemplateResponse(
        "admin_reports.html", {"request": request, "churches": mine, **web.take_flash(request)}
    )


# ---------------------------------------------------------------------------
# Printable posters
# ---------------------------------------------------------------------------

def _poster(request: Request, event: dict | None, name: str, day: str, back: str):
    if event is None or event["admin_account_id"] != auth.get_admin_id(request):
        return Response(status_code=404)
    if not plans.has_features(event["church_id"]):
        web.flash(request, error="Printable posters are part of the paid plan.")
        return web.go(back)
    church = churches.get(event["church_id"]) if event["church_id"] else None
    return web.templates.TemplateResponse(
        "admin_poster.html",
        {
            "request": request, "name": name, "day": day, "back": back, "church": church,
            "brand": branding.for_church(church), "share": web.share_details(request, event["share_code"]),
        },
    )


@router.get("/admin/events/programs/{program_id}/poster", response_class=HTMLResponse)
def program_poster(request: Request, program_id: int):
    redirect = web.require_church(request)
    if redirect:
        return redirect
    program = database.get_program(program_id)
    day = format_timestamp_date(program["event_date"] or program["created_at"]) if program else ""
    return _poster(request, program, program["name"] if program else "", day, f"/admin/events/programs/{program_id}")


@router.get("/admin/folders/{folder_id}/poster", response_class=HTMLResponse)
def folder_poster(request: Request, folder_id: int):
    redirect = web.require_church(request)
    if redirect:
        return redirect
    row = database.get_folder(folder_id)
    folder = dict(row) if row else None
    name = day = ""
    if folder:
        day = format_timestamp_date(folder["event_date"]) or format_service_label(folder["label"])
        name = folder["event_name"] or "Church service"
        if name == day:
            day = ""
    return _poster(request, folder, name, day, f"/admin/folders/{folder_id}")


# ---------------------------------------------------------------------------
# Payments and prices: only the site owner
# ---------------------------------------------------------------------------

def _owner_only(request: Request):
    redirect = auth.require_admin(request)
    if redirect:
        return redirect
    return None if auth.is_site_owner(auth.get_admin_id(request)) else Response(status_code=404)


@router.get("/admin/payments", response_class=HTMLResponse)
def payments_page(request: Request):
    refused = _owner_only(request)
    if refused:
        return refused
    return web.templates.TemplateResponse(
        "admin_payments.html",
        {
            "request": request,
            "limits": plans.settings(),
            "payments": plans.list_payments(),
            "this_month": plans.received_this_month(),
            "waiting": plans.waiting_payments(),
            **web.take_flash(request),
        },
    )


@router.post("/admin/payments/settings")
async def save_plan_settings(request: Request):
    refused = _owner_only(request)
    if refused:
        return refused
    values, error = plans.read_settings_form(await request.form())
    if error:
        web.flash(request, error=error)
    else:
        plans.save_settings(values)
        database.insert_audit_log_v2(
            action="plan_settings_changed",
            detail=f"{plans.money(values['month_price'])} a month, {plans.money(values['year_price'])} a year",
            admin_account_id=auth.get_admin_id(request),
        )
        web.flash(request, success="Saved. " + (
            "Churches see these prices now." if plans.enabled() else "Plans are off, so nothing is limited or charged yet."
        ))
    return web.go("/admin/payments")


@router.post("/admin/payments/{payment_id}/{answer}")
def answer_payment(request: Request, payment_id: int, answer: Literal["received", "not-found"]):
    refused = _owner_only(request)
    if refused:
        return refused
    payment = plans.get_payment(payment_id)
    if payment is None:
        web.flash(request, error="That payment is no longer here.")
    elif answer == "received" and plans.confirm_payment(payment):
        web.flash(request, success=f"Confirmed. {payment['church_name']} has {plans.PERIODS[payment['period']]} more on the paid plan.")
    elif answer == "not-found" and plans.close_payment(payment_id, "rejected"):
        database.insert_audit_log_v2(
            action="payment_not_found", detail=f"{payment['church_name']}: {payment['reference']}",
            admin_account_id=auth.get_admin_id(request),
        )
        web.flash(request, success=f"{payment['church_name']} will see that you couldn't find it, and can send it in again.")
    else:
        web.flash(request, error="That payment was already dealt with.")
    return web.go("/admin/payments")


@router.post("/admin/churches/{church_id}/plan")
def set_plan(request: Request, church_id: int, until: str = Form("")):
    """Give a church a plan, change when it ends, or (left empty) end it."""
    refused = _owner_only(request)
    if refused:
        return refused
    church = churches.get(church_id)
    if church is None:
        web.flash(request, error="That church no longer exists.")
        return web.go("/admin/churches")
    try:
        day = date.fromisoformat(until.strip()) if until.strip() else None
    except ValueError:
        web.flash(request, error="Choose the plan's last day from the calendar.")
        return web.go("/admin/churches")
    plans.set_paid_until(church_id, day.isoformat() if day else None)
    said = f"has a paid plan until {format_date(day)}" if day else "is on the free plan"
    database.insert_audit_log_v2(
        action="plan_changed", detail=f"{church['name']} {said}", admin_account_id=auth.get_admin_id(request)
    )
    web.flash(request, success=f"{church['name']} {said}.")
    return web.go("/admin/churches")
