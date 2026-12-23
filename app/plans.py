"""
Free and paid plans.

A plan belongs to a church, not to the person who signed in, and is bought a
month or a year at a time. What counts as free is written down in event_uses
the moment an event is added, so deleting an event or signing in with another
Google account doesn't give a church more.

Nothing is limited or charged until the site owner has set a price and the
mobile money number churches pay to (see enabled()). Those and the limits are
kept in the database, where the site owner changes them on the Payments page.
"""
import calendar
import json
import re
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation

from app import auth, database

_SETTINGS_KEY = "plan_settings"
GB = 1024 ** 3

# Prices are in pesewas (100 to a cedi), and 0 means "not on sale".
DEFAULTS = {
    "month_price": 0,
    "year_price": 0,
    "free_events": 3,
    "free_photos": 500,
    "free_storage_gb": 2,
    "paid_events": 30,
    "paid_photos": 3000,
    "paid_storage_gb": 50,
}
NETWORKS = ("MTN MoMo", "Telecel Cash", "AT Money")
PERIODS = {"month": "1 month", "year": "1 year"}

# How long before the end of a plan organisers are reminded to renew.
REMIND_DAYS = 14


# ---------------------------------------------------------------------------
# Prices and limits
# ---------------------------------------------------------------------------

def settings() -> dict:
    saved = database.get_watcher_state(_SETTINGS_KEY)
    return {**DEFAULTS, "pay_number": "", "pay_name": "", "pay_network": "", **(json.loads(saved) if saved else {})}


def read_settings_form(form) -> tuple[dict, str | None]:
    """What the site owner typed on the Payments page, and what's wrong with it."""
    values = {}
    for name in DEFAULTS:
        typed = str(form.get(name) or "0").replace(",", "").strip()
        is_price = name.endswith("_price")
        try:
            number = Decimal(typed)
            if not number.is_finite() or number < 0 or number > 1_000_000:
                raise InvalidOperation
            if number != round(number, 2 if is_price else 0):
                raise InvalidOperation
        except InvalidOperation:
            return settings(), f"\u201c{typed[:20]}\u201d isn't a number Chakam can use there."
        values[name] = int(number * 100) if is_price else int(number)
    if not all(values[n] for n in DEFAULTS if not n.endswith("_price")):
        return settings(), "Every limit needs to be at least 1."
    number, name = str(form.get("pay_number") or "").strip(), " ".join(str(form.get("pay_name") or "").split())[:80]
    values["pay_number"], values["pay_name"] = clean_number(number) or "", name
    if number and not values["pay_number"]:
        return settings(), "That mobile money number doesn't look right. Type it like 024 123 4567."
    if bool(number) != bool(name):
        return settings(), "Fill in both the mobile money number and the name on the wallet."
    network = str(form.get("pay_network") or "")
    values["pay_network"] = network if network in NETWORKS else NETWORKS[0]
    return values, None


def save_settings(values: dict) -> None:
    database.set_watcher_state(_SETTINGS_KEY, json.dumps(values))


def on_sale() -> dict[str, int]:
    """{"month": 5000, "year": 50000}, leaving out anything without a price."""
    current = settings()
    return {period: current[f"{period}_price"] for period in PERIODS if current[f"{period}_price"]}


def enabled() -> bool:
    """Whether plans are on. Until then every church has every feature."""
    return bool(on_sale()) and bool(settings()["pay_number"])


def show_number(number: str) -> str:
    return f"{number[:3]} {number[3:6]} {number[6:]}"


def money(pesewas: int) -> str:
    cedis = Decimal(pesewas) / 100
    return f"GHS {cedis:,.0f}" if cedis == int(cedis) else f"GHS {cedis:,.2f}"


# ---------------------------------------------------------------------------
# Who is on which plan
# ---------------------------------------------------------------------------

def today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _owner_church_ids() -> set[int]:
    """The site owner's own churches never pay."""
    with database.get_connection() as conn:
        return {r[0] for r in conn.execute(
            "SELECT m.church_id FROM church_members m JOIN admin_accounts a ON a.id = m.admin_account_id "
            "WHERE m.role = 'manager' AND m.status = 'approved' AND LOWER(a.email) = ?",
            (auth.site_owner_email(),),
        ).fetchall()}


def paid_churches() -> set[int]:
    with database.get_connection() as conn:
        paid = {r[0] for r in conn.execute("SELECT id FROM churches WHERE paid_until >= ?", (today(),)).fetchall()}
    return paid | _owner_church_ids()


def is_paid(church_id: int | None) -> bool:
    return church_id is not None and church_id in paid_churches()


def has_features(church_id: int | None) -> bool:
    """Automatic updates, branding, posters and reports."""
    return not enabled() or is_paid(church_id)


def add_period(start: str, period: str) -> str:
    """The date one month or year later. 31 January plus a month is 28 February."""
    day = date.fromisoformat(start)
    months = day.month - 1 + (12 if period == "year" else 1)
    year, month = day.year + months // 12, months % 12 + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1])).isoformat()


# ---------------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------------

def _count_uses(where: str, params: tuple) -> int:
    with database.get_connection() as conn:
        return conn.execute(f"SELECT COUNT(*) AS n FROM event_uses WHERE {where}", params).fetchone()["n"]


def free_used(church_id: int) -> int:
    """Free events and services a church has added, deleted ones included."""
    return _count_uses("church_id = ? AND free = 1", (church_id,))


def _free_used_by(admin_id: int) -> int:
    """The same for one person, across every church that isn't paying."""
    with database.get_connection() as conn:
        rows = conn.execute(
            "SELECT church_id, COUNT(*) AS n FROM event_uses WHERE admin_account_id = ? AND free = 1 GROUP BY church_id",
            (admin_id,),
        ).fetchall()
    paid = paid_churches()
    return sum(r["n"] for r in rows if r["church_id"] not in paid)


def recent_events(church_id: int) -> int:
    since = (datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%d %H:%M:%S")
    return _count_uses("church_id = ? AND created_at >= ?", (church_id, since))


def event_problem(church_id: int, admin_id: int) -> str | None:
    """Why this church can't have another event or service, or None."""
    if not enabled() or auth.is_site_owner(admin_id):
        return None
    limits = settings()
    if is_paid(church_id):
        if recent_events(church_id) < limits["paid_events"]:
            return None
        return f"Your church has added {limits['paid_events']} events and services in the last 30 days, the most its plan allows."
    free = limits["free_events"]
    if free_used(church_id) >= free:
        return (f"Your church has used its {free} free events and services. "
                "Deleting one doesn't free up a place. Open Your plan from the menu to add more.")
    if _free_used_by(admin_id) >= free:
        return (f"You've used your {free} free events and services at another church. "
                "Open Your plan from the menu to add more here.")
    return None


def photo_limit(church_id: int | None, otherwise: int) -> int:
    """The most photos one event or service can hold."""
    if not enabled():
        return otherwise
    return settings()["paid_photos" if is_paid(church_id) else "free_photos"]


def storage_used(church_id: int) -> int:
    """Bytes of uploaded photos. Photos in Google Drive don't use any."""
    with database.get_connection() as conn:
        return int(conn.execute(
            "SELECT COALESCE(SUM(ph.size_bytes), 0) AS n FROM photos ph "
            "JOIN programs p ON p.id = ph.program_id WHERE p.church_id = ?", (church_id,),
        ).fetchone()["n"])


def storage_limit(church_id: int | None) -> int:
    return settings()["paid_storage_gb" if is_paid(church_id) else "free_storage_gb"] * GB


def storage_full(church_id: int | None) -> bool:
    return enabled() and church_id is not None and storage_used(church_id) >= storage_limit(church_id)


def summary(church: dict) -> dict:
    """Everything the Your plan page says about one church."""
    limits, paid = settings(), is_paid(church["id"])
    until = church["paid_until"]
    return {
        "paid": paid,
        "own": church["id"] in _owner_church_ids(),
        "until": until if paid else None,
        "ended": until if until and not paid else None,
        "days_left": (date.fromisoformat(until) - date.fromisoformat(today())).days if paid and until else None,
        "events": recent_events(church["id"]) if paid else free_used(church["id"]),
        "event_limit": limits["paid_events" if paid else "free_events"],
        "photo_limit": limits["paid_photos" if paid else "free_photos"],
        "storage": storage_used(church["id"]) / GB,
        "storage_limit": storage_limit(church["id"]) // GB,
    }


def reminders(mine: list[dict]) -> list[str]:
    """Plans that end soon or have just ended, for the organiser's pages."""
    if not enabled():
        return []
    owner_churches, now, notes = _owner_church_ids(), date.fromisoformat(today()), []
    for church in mine:
        if not church["paid_until"] or church["id"] in owner_churches:
            continue
        days = (date.fromisoformat(church["paid_until"]) - now).days
        if 0 <= days <= REMIND_DAYS:
            when = "today" if days == 0 else "tomorrow" if days == 1 else f"in {days} days"
            notes.append(f"{church['name']}'s plan ends {when}.")
        elif -REMIND_DAYS <= days < 0:
            notes.append(f"{church['name']}'s plan has ended. Its photos are still online.")
    return notes


# ---------------------------------------------------------------------------
# Payments
#
# Churches send mobile money straight to the site owner, from any network, and
# type in the transaction ID. The site owner looks for it in their own wallet
# and confirms it, which starts the plan. To let a payment company do that
# part later, have it call add_payment() and then confirm_payment().
# ---------------------------------------------------------------------------

def clean_transaction_id(typed: str) -> str | None:
    """Capitals and no spaces, so one ID can't be typed two ways."""
    cleaned = re.sub(r"[\s.\-]", "", typed or "").upper()
    return cleaned if re.fullmatch(r"[A-Z0-9]{6,40}", cleaned) and re.search(r"\d", cleaned) else None


def clean_number(typed: str) -> str | None:
    """A Ghanaian mobile number as 0241234567, or None."""
    match = re.fullmatch(r"(?:00233|2330?|0)?([235]\d{8})", re.sub(r"\D", "", typed or ""))
    return "0" + match.group(1) if match else None


def add_payment(church: dict, admin_id: int, period: str, transaction_id: str, sent_from: str) -> bool:
    """Record what an organiser says they sent. False if that transaction ID
    is already waiting or was already used. One the site owner turned down,
    or the organiser took back, can be sent in again."""
    with database.get_connection() as conn:
        added = conn.execute(
            """
            INSERT INTO payments (reference, church_id, church_name, admin_account_id, period, amount, sent_from, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'waiting')
            ON CONFLICT (reference) DO UPDATE SET
                church_id = excluded.church_id, church_name = excluded.church_name,
                admin_account_id = excluded.admin_account_id, period = excluded.period, amount = excluded.amount,
                sent_from = excluded.sent_from, status = 'waiting', created_at = datetime('now')
            WHERE payments.status IN ('rejected', 'withdrawn')
            """,
            (transaction_id, church["id"], church["name"], admin_id, period, on_sale()[period], sent_from),
        ).rowcount
        conn.commit()
    return added == 1


def _payments(where: str, params: tuple = (), limit: int = 200) -> list[dict]:
    with database.get_connection() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT p.*, a.email FROM payments p LEFT JOIN admin_accounts a ON a.id = p.admin_account_id "
            f"WHERE {where} ORDER BY p.created_at DESC, p.id DESC LIMIT ?", (*params, limit),
        ).fetchall()]


def get_payment(payment_id: int) -> dict | None:
    return next(iter(_payments("p.id = ?", (payment_id,))), None)


def waiting_payments() -> list[dict]:
    """For the site owner to look for in their wallet."""
    return _payments("p.status = 'waiting'")


def count_waiting_payments() -> int:
    with database.get_connection() as conn:
        return conn.execute("SELECT COUNT(*) AS n FROM payments WHERE status = 'waiting'").fetchone()["n"]


def latest_payment(church_id: int) -> dict | None:
    """The church's payment that is waiting or was turned down, unless
    something newer replaced it."""
    latest = next(iter(_payments("p.church_id = ? AND p.status <> 'withdrawn'", (church_id,), 1)), None)
    return latest if latest and latest["status"] in ("waiting", "rejected") else None


def close_payment(payment_id: int, status: str) -> bool:
    """Turn down ("rejected") or take back ("withdrawn") a waiting payment."""
    with database.get_connection() as conn:
        closed = conn.execute(
            "UPDATE payments SET status = ? WHERE id = ? AND status = 'waiting'", (status, payment_id)
        ).rowcount
        conn.commit()
    return closed == 1


def confirm_payment(payment: dict) -> bool:
    """The money arrived: extend the plan. Safe to press twice."""
    with database.get_connection() as conn:
        first = conn.execute(
            "UPDATE payments SET status = 'paid', paid_at = datetime('now') WHERE id = ? AND status = 'waiting'",
            (payment["id"],),
        ).rowcount
        if not first:
            return False
        # Read again: the church may have been merged in the meantime.
        church_id = conn.execute("SELECT church_id FROM payments WHERE id = ?", (payment["id"],)).fetchone()["church_id"]
        if church_id is not None:
            # Holds the row, so two payments at once both count.
            conn.execute("UPDATE churches SET paid_until = paid_until WHERE id = ?", (church_id,))
            church = conn.execute("SELECT paid_until FROM churches WHERE id = ?", (church_id,)).fetchone()
            start = max(today(), church["paid_until"] or "")
            conn.execute(
                "UPDATE churches SET paid_until = ? WHERE id = ?", (add_period(start, payment["period"]), church_id)
            )
        conn.commit()
    database.insert_audit_log_v2(
        action="plan_paid", detail=f"{payment['church_name']}: {PERIODS[payment['period']]}, {money(payment['amount'])}",
        admin_account_id=payment["admin_account_id"],
    )
    return True


def set_paid_until(church_id: int, until: str | None) -> None:
    with database.get_connection() as conn:
        conn.execute("UPDATE churches SET paid_until = ? WHERE id = ?", (until, church_id))
        conn.commit()


def list_payments() -> list[dict]:
    """Money received, for the site owner."""
    return _payments("p.status = 'paid'")


def received_this_month() -> int:
    with database.get_connection() as conn:
        return int(conn.execute(
            "SELECT COALESCE(SUM(amount), 0) AS n FROM payments WHERE status = 'paid' AND paid_at >= ?",
            (today()[:8] + "01",),
        ).fetchone()["n"])
