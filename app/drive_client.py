"""
Google Drive read access, scoped per spec Section 7 ("Drive API scope"):
only ever reads folders the admin has explicitly approved (folder IDs
already sitting in the `folders` table). This module never lists or
walks anything else — there is intentionally no "list everything" or
"list parent" method. The actual access boundary is enforced by Google's
own sharing model: the service account has zero visibility into any
Drive folder until an admin shares that specific folder with it (see
README, "Google Drive API setup").

Auth: a service account JSON key, path given by GOOGLE_SERVICE_ACCOUNT_FILE.
Requires: google-api-python-client, google-auth.
"""
import io
import logging
import os
import socket
from dataclasses import dataclass

from app.images import PHOTO_EXTENSIONS, RAW_EXTENSIONS

logger = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

# The googleapiclient/httplib2 stack has NO default timeout — a stalled
# network call (flaky wifi, a proxy or antivirus silently swallowing
# traffic, an expired/misconfigured credential that hangs instead of
# failing) hangs forever with zero error output, which looks exactly like
# ingestion being "stuck" with no log lines at all. This sets a global
# socket timeout so any such call fails loudly instead.
socket.setdefaulttimeout(30)

# Drive calls some camera files plain data, so those are told by their name.
# Google Docs, videos and so on in the same folder are silently skipped.
_PLAIN_DATA = "application/octet-stream"
_NOT_PHOTOS = {"image/svg+xml", "image/x-icon", "image/vnd.microsoft.icon"}


class DriveConfigError(RuntimeError):
    """Raised when the service account credentials are missing/invalid."""


@dataclass
class DriveImage:
    file_id: str
    name: str
    mime_type: str


def _get_service():
    """
    Imports the Google API client lazily (rather than at module load) so
    the rest of the app — including Phases 1 and 3, and even just booting
    the server — doesn't require google-api-python-client/google-auth to
    be installed. It's only needed once ingestion actually runs.

    Credentials are loaded from one of two sources (checked in order):
    1. GOOGLE_SERVICE_ACCOUNT_CREDENTIALS — the full service account JSON
       as a string (useful for Railway/Render/Heroku where you can't upload
       files but can set env vars).
    2. GOOGLE_SERVICE_ACCOUNT_FILE — path to a local JSON key file (the
       original method, still works for local dev).
    """
    import json
    from google.oauth2 import service_account
    from googleapiclient.discovery import build

    credentials = None

    # Try inline JSON string first (Railway / cloud hosting)
    inline_json = os.environ.get("GOOGLE_SERVICE_ACCOUNT_CREDENTIALS")
    if inline_json:
        try:
            info = json.loads(inline_json)
            credentials = service_account.Credentials.from_service_account_info(
                info, scopes=SCOPES
            )
        except (ValueError, KeyError) as e:
            raise DriveConfigError(
                f"GOOGLE_SERVICE_ACCOUNT_CREDENTIALS is set but could not be "
                f"parsed as a valid service account JSON: {e}"
            ) from e

    # Fall back to file path (local dev)
    if credentials is None:
        key_path = os.environ.get("GOOGLE_SERVICE_ACCOUNT_FILE")
        if not key_path or not os.path.isfile(key_path):
            raise DriveConfigError(
                "Neither GOOGLE_SERVICE_ACCOUNT_CREDENTIALS nor "
                "GOOGLE_SERVICE_ACCOUNT_FILE is set (or the file path doesn't "
                "exist). See README > Google Drive API setup."
            )
        try:
            credentials = service_account.Credentials.from_service_account_file(
                key_path, scopes=SCOPES
            )
        except (ValueError, OSError) as e:
            raise DriveConfigError(f"Could not load service account credentials: {e}") from e

    logger.debug("Building Drive service client")
    return build("drive", "v3", credentials=credentials, cache_discovery=False)


class DriveAccessError(RuntimeError):
    """A folder can't be used; the message is written for the organiser."""


def share_address() -> str:
    """The address organisers share their Drive folder with."""
    return os.environ.get("DRIVE_SHARE_EMAIL", "chakam@chakam-516006.iam.gserviceaccount.com")


def check_folder_access(folder_id: str, admin_email: str, code: str) -> None:
    """Make sure a pasted folder is shared with us and really belongs to the
    person pasting it. Every organiser shares with the same address, so
    without this anyone with a link to another church's folder could load
    its photos. Raises DriveAccessError with what to do next."""
    service = _get_service()
    try:
        info = service.files().get(
            fileId=folder_id, fields="id, mimeType, trashed, owners(emailAddress)", supportsAllDrives=True
        ).execute()
    except Exception as e:
        if getattr(getattr(e, "resp", None), "status", None) in (403, 404, "403", "404"):
            raise DriveAccessError(
                f"Chakam can't open that folder. Share it with {share_address()} as a Viewer, then try again."
            ) from e
        raise
    if info.get("mimeType") != "application/vnd.google-apps.folder" or info.get("trashed"):
        raise DriveAccessError("That link isn't a Google Drive folder.")
    owners = {o.get("emailAddress", "").lower() for o in info.get("owners", [])}
    if admin_email.lower() in owners:
        return
    # Someone else's folder, or a shared drive: ask for proof they can edit it.
    proof = service.files().list(
        q=f"'{folder_id}' in parents and trashed = false and name = '{code}'",
        fields="files(id)", pageSize=1, supportsAllDrives=True, includeItemsFromAllDrives=True,
    ).execute()
    if not proof.get("files"):
        raise DriveAccessError(
            f"That folder belongs to a different Google account. To show it's yours to share, create an "
            f"empty folder named {code} inside it, then try again. You can delete it afterwards."
        )


def list_images_in_folder(folder_id: str) -> list[DriveImage]:
    """
    List image files directly inside `folder_id`.

    Deliberately does NOT recurse into subfolders and does NOT accept a
    "list everything" mode — the only folder ID this function ever touches
    is the one explicitly passed in by the ingestion pipeline, which in
    turn only ever pulls IDs out of the `folders` table (see Section 7).
    """
    service = _get_service()
    images: list[DriveImage] = []
    page_token = None
    query = (
        f"'{folder_id}' in parents and trashed = false "
        f"and (mimeType contains 'image/' or mimeType = '{_PLAIN_DATA}')"
    )

    while True:
        response = (
            service.files()
            .list(
                q=query,
                spaces="drive",
                fields="nextPageToken, files(id, name, mimeType)",
                pageToken=page_token,
                pageSize=100,
                # Without these two flags, files.list silently returns zero
                # results for folders that live in a Shared Drive (a Team
                # Drive) — even with correct sharing/permissions and no
                # error raised. Harmless to set for a personal "My Drive"
                # folder too, so always pass them.
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute()
        )
        for f in response.get("files", []):
            if f["mimeType"] in _NOT_PHOTOS:
                continue
            if f["mimeType"] == _PLAIN_DATA and not f["name"].lower().endswith(PHOTO_EXTENSIONS):
                continue
            images.append(DriveImage(file_id=f["id"], name=f["name"], mime_type=f["mimeType"]))
        page_token = response.get("nextPageToken")
        if not page_token:
            break

    return _without_raw_twins(images)


def _without_raw_twins(images: list[DriveImage]) -> list[DriveImage]:
    """Cameras often save each shot twice, as IMG_1.CR2 and IMG_1.JPG. Keeps
    the ordinary one, so guests don't see every photo twice."""
    def split(image):
        return os.path.splitext(image.name.lower())

    finished = {split(i)[0] for i in images if split(i)[1] not in RAW_EXTENSIONS}
    return [i for i in images if split(i)[1] not in RAW_EXTENSIONS or split(i)[0] not in finished]


def download_image_bytes(file_id: str) -> bytes:
    """Download a single file's raw bytes into memory. No local copy is kept."""
    from googleapiclient.http import MediaIoBaseDownload

    logger.info("Starting download of Drive file %s", file_id)
    service = _get_service()
    request = service.files().get_media(fileId=file_id, supportsAllDrives=True)
    buffer = io.BytesIO()
    downloader = MediaIoBaseDownload(buffer, request)
    done = False
    while not done:
        _, done = downloader.next_chunk()
    logger.info("Finished download of Drive file %s (%d bytes)", file_id, buffer.tell())
    return buffer.getvalue()
