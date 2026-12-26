"""
Finds the faces in photos uploaded to events.

Uploading only stores a photo and marks it "pending". One background thread
then works through every pending photo, oldest first, so an upload never
waits on face detection. Pending photos are in the database, so a restart
picks up where it left off.
"""
import json
import logging
import threading

from app import database, object_storage
from app.face_processing import detect_faces, embedding_to_blob

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_running = False


def retry_unread_once() -> None:
    """Photos that failed before Chakam could read every format get one more
    try, the first time this version starts."""
    done = "retried_unread_photos"
    if database.get_watcher_state(done):
        return
    with database.get_connection() as conn:
        conn.execute("UPDATE photos SET faces_status = 'pending' WHERE faces_status = 'failed'")
        conn.commit()
    database.set_watcher_state(done, "yes")


def wake(upload_dir) -> None:
    """Start working through pending photos, unless that's already happening."""
    global _running
    with _lock:
        if _running:
            return
        _running = True
    threading.Thread(target=_work, args=(upload_dir,), daemon=True, name="event-faces").start()


def _next_pending() -> dict | None:
    with database.get_connection() as conn:
        row = conn.execute(
            "SELECT id, storage_key FROM photos WHERE faces_status = 'pending' ORDER BY id LIMIT 1"
        ).fetchone()
        return dict(row) if row else None


def _work(upload_dir) -> None:
    global _running
    while True:
        try:
            photo = _next_pending()
        except Exception:
            logger.exception("Couldn't read the list of photos waiting for face detection")
            with _lock:
                _running = False
            return
        if photo is None:
            with _lock:
                # Checked again inside the lock: a photo uploaded just now
                # would otherwise be missed by both this thread and wake().
                if _next_pending() is None:
                    _running = False
                    return
            continue
        _process(photo, upload_dir)


def _process(photo: dict, upload_dir) -> None:
    status, faces = "done", []
    try:
        data = object_storage.get(photo["storage_key"], local_dir=upload_dir)
        if data is None:
            raise FileNotFoundError("photo not in storage")
        faces = detect_faces(data)
    except Exception as e:
        logger.warning("No faces read from event photo id=%s: %s", photo["id"], e)
        status = "failed"
    with database.get_connection() as conn:
        # Nothing to do if the photo or its event was deleted meanwhile.
        updated = conn.execute(
            "UPDATE photos SET faces_status = ? WHERE id = ? AND faces_status = 'pending'", (status, photo["id"])
        ).rowcount
        if updated:
            for face in faces:
                conn.execute(
                    "INSERT INTO faces (photo_id, embedding, bounding_box) VALUES (?, ?, ?)",
                    (photo["id"], embedding_to_blob(face.embedding), json.dumps(list(face.bounding_box))),
                )
        conn.commit()


def programs_in_progress() -> set[int]:
    """Events with photos still waiting for face detection."""
    with database.get_connection() as conn:
        rows = conn.execute(
            "SELECT DISTINCT program_id FROM photos WHERE faces_status = 'pending' AND program_id IS NOT NULL"
        ).fetchall()
    return {r["program_id"] for r in rows}


def progress(program_id: int) -> dict:
    """{"total", "pending", "failed"} photo counts for one event."""
    with database.get_connection() as conn:
        rows = conn.execute(
            "SELECT faces_status, COUNT(*) AS n FROM photos WHERE program_id = ? GROUP BY faces_status",
            (program_id,),
        ).fetchall()
    counts = {r["faces_status"]: r["n"] for r in rows}
    return {
        "total": sum(counts.values()),
        "pending": counts.get("pending", 0),
        "failed": counts.get("failed", 0),
    }
