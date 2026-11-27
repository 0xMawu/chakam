"""
OAuth-based session guard for /admin/* routes.

Replaces the old shared-password auth (ADMIN_PASSWORD / is_authed / log_in /
log_out).  The signed Starlette session cookie now stores an integer
admin_account_id that maps to a row in the admin_accounts table.
"""

from fastapi import Request
from fastapi.responses import RedirectResponse

SESSION_KEY = "admin_account_id"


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
    if get_admin_id(request) is None:
        return RedirectResponse(url="/admin/login", status_code=302)
    return None
