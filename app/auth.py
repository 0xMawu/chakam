"""
OAuth-based session guard for /admin/* routes.

Anyone with a verified Google account can sign in and run their own church;
what they can see is limited to what they own. The signed Starlette session cookie now stores an integer
admin_account_id that maps to a row in the admin_accounts table.
"""

import os

from fastapi import Request
from fastapi.responses import RedirectResponse

from app import database

SESSION_KEY = "admin_account_id"

def site_owner_email() -> str:
    """The one account that can approve, merge and delete churches."""
    return os.environ.get("SITE_OWNER_EMAIL", "").strip().lower() or "folcphography@gmail.com"


def is_site_owner(admin_id: int | None) -> bool:
    account = database.get_admin_account(admin_id) if admin_id is not None else None
    return account is not None and account["email"].strip().lower() == site_owner_email()


def get_admin_id(request: Request) -> int | None:
    """Return the admin_account_id from the signed session cookie.

    Returns the integer id if present and valid, or None if the session is
    absent, the key is missing, or the stored value cannot be converted to
    an integer (e.g. a stale session carrying the old boolean value).
    """
    value = request.session.get(SESSION_KEY)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def set_admin_session(request: Request, admin_id: int) -> None:
    """Write the admin_account_id into the signed session cookie."""
    request.session[SESSION_KEY] = admin_id


def clear_admin_session(request: Request) -> None:
    """Remove the admin session key (or clear the whole session)."""
    request.session.pop(SESSION_KEY, None)


def require_admin(request: Request) -> RedirectResponse | None:
    """Guard for every /admin/* route.

    Returns a 302 RedirectResponse to /admin/login when no valid integer
    session is present, or None to let the caller proceed.
    """
    if not is_signed_in_admin(request):
        clear_admin_session(request)
        return RedirectResponse(url="/admin/login", status_code=302)
    return None


def is_signed_in_admin(request: Request) -> bool:
    """The session belongs to an account that still exists."""
    admin_id = get_admin_id(request)
    return admin_id is not None and database.get_admin_account(admin_id) is not None
