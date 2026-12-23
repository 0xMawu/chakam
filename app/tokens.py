"""
Short-lived signed tokens standing in for a Drive file id on the
member-facing gallery (Phase 6). GET /find/photo/{token} is deliberately
NOT just GET /find/photo/{drive_file_id}: an admin-style route that takes
a raw file id would let anyone who guesses/enumerates ids pull any
church photo through the server, with no relationship to having actually
taken a matching selfie. Instead, /find/capture mints one of these tokens
per matched photo and only that token (not the underlying id) goes to
the browser; the token expires quickly and only ever decodes back to the
specific file id it was issued for.

Reuses itsdangerous (already a dependency via Starlette's session
middleware) rather than adding a new one, and reuses SESSION_SECRET so
there's only one secret to manage/rotate.
"""
import os

from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

_SECRET = os.environ.get("SESSION_SECRET", "dev-only-insecure-secret")
_SALT = "find-photo-gallery"
_DOWNLOAD_SALT = "bulk-download-gallery"

# Long enough to cover an admin/member actually browsing the results of a
# single /find visit, short enough that a token that leaked (e.g. via a
# shared screenshot URL) doesn't stay valid for long.
_MAX_AGE_SECONDS = 2 * 60 * 60

# Download tokens are valid for 2 hours — enough time to initiate a ZIP
# download after navigating the results page.
_DOWNLOAD_MAX_AGE_SECONDS = 2 * 60 * 60

# Shown to the results pages so they can say when links have expired.
LINK_LIFETIME_SECONDS = _MAX_AGE_SECONDS

_serializer = URLSafeTimedSerializer(_SECRET, salt=_SALT)
_download_serializer = URLSafeTimedSerializer(_SECRET, salt=_DOWNLOAD_SALT)


def sign_photo_token(drive_file_id: str, src: str = "drive") -> str:
    """Sign a short-lived token for a single photo.

    ``src`` identifies where the photo lives: ``"drive"`` for the existing
    Google Drive library, ``"program"`` for event-upload Object Storage.
    """
    return _serializer.dumps({"file_id": drive_file_id, "src": src})


def verify_photo_token(token: str) -> dict | None:
    """Return ``{"file_id": ..., "src": ...}`` if the token is valid and
    unexpired, else ``None``.

    Old tokens (issued before the ``src`` field was added) contained only the
    raw ``drive_file_id`` string; those are silently upgraded to
    ``{"file_id": ..., "src": "drive"}`` for backward compatibility.

    Never raises — every caller treats an invalid token as "not found",
    not a 500.
    """
    try:
        payload = _serializer.loads(token, max_age=_MAX_AGE_SECONDS)
    except (BadSignature, SignatureExpired):
        return None

    # Backward-compatibility: pre-src tokens stored just the file-id string.
    if isinstance(payload, str):
        return {"file_id": payload, "src": "drive"}

    # Ensure src is present even if somehow omitted in a newer token.
    payload.setdefault("src", "drive")
    return payload


# ---------------------------------------------------------------------------
# Bulk-download tokens
# ---------------------------------------------------------------------------


def sign_download_token(photo_refs: list, context_label: str) -> str:
    """Sign a 2-hour token authorising a ZIP download of ``photo_refs``.

    ``photo_refs`` is a list of dicts, each with at least ``file_id`` and
    ``src`` keys, e.g. ``[{"file_id": "abc123", "src": "drive"}, ...]``.

    ``context_label`` is embedded in the ZIP filename (e.g. program name +
    date).
    """
    payload = {"refs": photo_refs, "label": context_label}
    return _download_serializer.dumps(payload)


def verify_download_token(token: str) -> dict | None:
    """Return ``{"refs": [...], "label": "..."}`` if the token is valid and
    unexpired, else ``None``.

    Never raises.
    """
    try:
        return _download_serializer.loads(token, max_age=_DOWNLOAD_MAX_AGE_SECONDS)
    except (BadSignature, SignatureExpired):
        return None
