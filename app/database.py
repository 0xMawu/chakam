"""
Database access for CHAKAM: folders, photos, faces, people groups, events,
accounts and the audit log. Church tables are read and written in churches.py.

Runs on SQLite by default, or on Postgres (e.g. Neon) when DATABASE_URL is
set; see db_backend.py.
"""
import logging
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from app import db_backend

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "data" / "church_photos.db"
DB_ERRORS = db_backend.error_types()

SCHEMA = """
CREATE TABLE IF NOT EXISTS folders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    drive_folder_id TEXT NOT NULL UNIQUE,
    drive_folder_url TEXT NOT NULL,
    label TEXT NOT NULL,
    date_added TEXT NOT NULL DEFAULT (datetime('now')),
    status TEXT NOT NULL DEFAULT 'pending',  -- pending | processing | paused | processed | error | cancelled
    processed_count INTEGER NOT NULL DEFAULT 0,
    total_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS photos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    drive_file_id TEXT NOT NULL UNIQUE,
    folder_id INTEGER,  -- NULL for program-upload photos (program_id IS NOT NULL)
    date_added TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (folder_id) REFERENCES folders(id)
);

-- Per-account Google identity and attributed audit log.
-- Defined before clusters so the FK reference resolves on fresh DBs.
CREATE TABLE IF NOT EXISTS admin_accounts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    google_sub TEXT NOT NULL UNIQUE,
    email TEXT NOT NULL,
    display_name TEXT,
    last_track TEXT DEFAULT 'church',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS clusters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    centroid_embedding BLOB,
    face_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
    -- admin_account_id added by _run_migrations for existing DBs
);

CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_id INTEGER NOT NULL,
    embedding BLOB NOT NULL,
    bounding_box TEXT,  -- JSON-encoded [top, right, bottom, left]
    cluster_id INTEGER,
    FOREIGN KEY (photo_id) REFERENCES photos(id),
    FOREIGN KEY (cluster_id) REFERENCES clusters(id)
);

-- Who did what, for accountability once more than one admin touches
-- cluster corrections/folder management.
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    actor TEXT NOT NULL DEFAULT 'admin',
    action TEXT NOT NULL,
    detail TEXT
);

-- Every one of these mirrors a query pattern already used throughout
-- this file (faces by cluster, faces by photo, photos by folder); with
-- no index, each of those degrades to a full table scan as the library
-- grows past a season or two of weekly photos.
CREATE INDEX IF NOT EXISTS idx_faces_cluster_id ON faces(cluster_id);
CREATE INDEX IF NOT EXISTS idx_faces_photo_id ON faces(photo_id);
CREATE INDEX IF NOT EXISTS idx_photos_folder_id ON photos(folder_id);

CREATE TABLE IF NOT EXISTS watcher_state (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Event programs: named collections of uploaded photos, each with an
-- active/inactive status gate and a denormalised photo_count for fast
-- listing without a JOIN.
CREATE TABLE IF NOT EXISTS programs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    admin_account_id INTEGER REFERENCES admin_accounts(id),
    status TEXT NOT NULL DEFAULT 'active',
    photo_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_programs_status ON programs(status);
CREATE INDEX IF NOT EXISTS idx_programs_created_at ON programs(created_at DESC);

-- A church is added by the first person who needs it. It works straight away
-- through share links, and is listed publicly once the site owner approves it.
CREATE TABLE IF NOT EXISTS churches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    name_key TEXT NOT NULL,  -- simplified name, for finding duplicates
    town TEXT NOT NULL,
    region TEXT NOT NULL DEFAULT '',
    country TEXT NOT NULL,  -- two-letter code
    status TEXT NOT NULL DEFAULT 'pending',  -- pending | approved
    created_by INTEGER REFERENCES admin_accounts(id),
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_churches_place ON churches(country, region);

CREATE TABLE IF NOT EXISTS church_members (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    church_id INTEGER NOT NULL REFERENCES churches(id),
    admin_account_id INTEGER NOT NULL REFERENCES admin_accounts(id),
    role TEXT NOT NULL DEFAULT 'member',  -- manager | member
    status TEXT NOT NULL DEFAULT 'pending',  -- pending | approved
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (church_id, admin_account_id)
);

-- "Automatic updates": one watched Drive folder per organiser.
CREATE TABLE IF NOT EXISTS drive_watches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    admin_account_id INTEGER NOT NULL UNIQUE REFERENCES admin_accounts(id),
    church_id INTEGER REFERENCES churches(id),
    parent_folder_id TEXT NOT NULL,
    visibility TEXT NOT NULL DEFAULT 'private',
    enabled INTEGER NOT NULL DEFAULT 1,
    last_checked TEXT,
    last_error TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- A guest asked for a photo to be taken down. The photo is hidden at once;
-- the organiser then removes it for good or puts it back.
CREATE TABLE IF NOT EXISTS removal_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_id INTEGER NOT NULL REFERENCES photos(id),
    status TEXT NOT NULL DEFAULT 'open',  -- open | removed | restored
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_removal_requests_photo ON removal_requests(photo_id);

-- Drive folders an organiser deleted from Chakam, so automatic updates don't
-- add them again. Pasting the folder's link, or "Allow again", clears this.
CREATE TABLE IF NOT EXISTS deleted_folders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    admin_account_id INTEGER NOT NULL REFERENCES admin_accounts(id),
    drive_folder_id TEXT NOT NULL,
    name TEXT NOT NULL DEFAULT '',
    deleted_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (admin_account_id, drive_folder_id)
);

-- Drive photos that were hidden at a guest's request when their folder was
-- deleted. They're never added again, even if the folder is.
CREATE TABLE IF NOT EXISTS removed_photos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    drive_file_id TEXT NOT NULL UNIQUE,
    admin_account_id INTEGER REFERENCES admin_accounts(id),
    removed_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- One row for every event or service ever added, kept after it's deleted, so
-- deleting can't win back a free place. See plans.py.
CREATE TABLE IF NOT EXISTS event_uses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,  -- program | folder
    event_id INTEGER NOT NULL,
    church_id INTEGER REFERENCES churches(id),
    admin_account_id INTEGER REFERENCES admin_accounts(id),
    free INTEGER NOT NULL DEFAULT 1,  -- 0 when added on a paid plan
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (kind, event_id)
);
CREATE INDEX IF NOT EXISTS idx_event_uses_church ON event_uses(church_id);
CREATE INDEX IF NOT EXISTS idx_event_uses_admin ON event_uses(admin_account_id);

-- Totals for event reports. Nothing here says who searched. See reports.py.
CREATE TABLE IF NOT EXISTS event_stats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    event_id INTEGER NOT NULL,
    searches INTEGER NOT NULL DEFAULT 0,
    people_searched INTEGER NOT NULL DEFAULT 0,
    people_found INTEGER NOT NULL DEFAULT 0,
    photos_saved INTEGER NOT NULL DEFAULT 0,
    people_saved INTEGER NOT NULL DEFAULT 0,
    UNIQUE (kind, event_id)
);

-- Mobile money sent to the site owner. reference is the network's transaction
-- ID, so each one counts once. The church's name is kept for the records, in
-- case the church is deleted later.
CREATE TABLE IF NOT EXISTS payments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reference TEXT NOT NULL UNIQUE,
    church_id INTEGER REFERENCES churches(id),
    church_name TEXT NOT NULL,
    admin_account_id INTEGER REFERENCES admin_accounts(id),
    period TEXT NOT NULL,  -- month | year
    amount INTEGER NOT NULL,  -- in pesewas
    sent_from TEXT NOT NULL DEFAULT '',  -- the number that paid
    status TEXT NOT NULL DEFAULT 'waiting',  -- waiting | paid | rejected | withdrawn
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    paid_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_payments_church ON payments(church_id);

-- Every Drive folder a church has added, watched, or tried to add. Two
-- churches with the same one are probably the same church.
CREATE TABLE IF NOT EXISTS church_drive_folders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    church_id INTEGER NOT NULL REFERENCES churches(id),
    drive_folder_id TEXT NOT NULL,
    UNIQUE (church_id, drive_folder_id)
);
"""


def init_db() -> None:
    if not db_backend.USE_POSTGRES:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with get_connection() as conn:
        _create_schema(conn)
        _seed_admin(conn)
    if db_backend.USE_POSTGRES:
        import_sqlite_if_empty()


def _create_schema(conn) -> None:
    conn.executescript(SCHEMA)
    conn.commit()
    if isinstance(conn, sqlite3.Connection):
        _run_migrations(conn)
    _add_later_columns(conn)
    conn.commit()


def _column_names(conn, table: str) -> set[str]:
    if isinstance(conn, sqlite3.Connection):
        return {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    return {
        row[0]
        for row in conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = ?",
            (table,),
        ).fetchall()
    }


# Columns added after a table's first release, on either database. Events and
# folders that already exist stay public, as they were; new ones say which.
_LATER_COLUMNS = {
    "folders": {
        "failed_count": "INTEGER NOT NULL DEFAULT 0",
        "admin_account_id": "INTEGER REFERENCES admin_accounts(id)",
        "church_id": "INTEGER REFERENCES churches(id)",
        "event_name": "TEXT NOT NULL DEFAULT ''",
        "event_date": "TEXT",
        "visibility": "TEXT NOT NULL DEFAULT 'public'",
        "share_code": "TEXT",
        "left_out": "INTEGER NOT NULL DEFAULT 0",  # photos over the plan's limit
    },
    "churches": {
        "phone": "TEXT NOT NULL DEFAULT ''",
        "paid_until": "TEXT",  # the last day of a paid plan
        "logo_key": "TEXT",
        "brand_colour": "TEXT",
    },
    "payments": {"sent_from": "TEXT NOT NULL DEFAULT ''"},
    "photos": {
        "program_id": "INTEGER REFERENCES programs(id)",
        "storage_key": "TEXT",
        "hidden": "INTEGER NOT NULL DEFAULT 0",
        "faces_status": "TEXT NOT NULL DEFAULT 'done'",  # pending | done | failed
        "size_bytes": "INTEGER NOT NULL DEFAULT 0",  # uploads only
    },
    "clusters": {"admin_account_id": "INTEGER REFERENCES admin_accounts(id)"},
    "audit_log": {"admin_account_id": "INTEGER REFERENCES admin_accounts(id)"},
    "programs": {
        "church_id": "INTEGER REFERENCES churches(id)",
        "event_date": "TEXT",
        "visibility": "TEXT NOT NULL DEFAULT 'public'",
        "share_code": "TEXT",
        "consent_at": "TEXT",
    },
}


def _add_later_columns(conn) -> None:
    for table, columns in _LATER_COLUMNS.items():
        present = _column_names(conn, table)
        for name, definition in columns.items():
            if name not in present:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
    for statement in (
        "CREATE INDEX IF NOT EXISTS idx_photos_program_id ON photos(program_id)",
        "CREATE INDEX IF NOT EXISTS idx_clusters_admin_account_id ON clusters(admin_account_id)",
        "CREATE INDEX IF NOT EXISTS idx_programs_church_id ON programs(church_id)",
        "CREATE INDEX IF NOT EXISTS idx_folders_church_id ON folders(church_id)",
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_programs_share_code ON programs(share_code)",
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_folders_share_code ON folders(share_code)",
    ):
        conn.execute(statement)
    for table in ("programs", "folders"):
        for row in conn.execute(f"SELECT id FROM {table} WHERE share_code IS NULL").fetchall():
            conn.execute(f"UPDATE {table} SET share_code = ? WHERE id = ?", (new_share_code(), row[0]))
    # Events and services from before plans existed.
    for kind, table, added in (("program", "programs", "created_at"), ("folder", "folders", "date_added")):
        conn.execute(
            f"INSERT INTO event_uses (kind, event_id, church_id, admin_account_id, created_at) "
            f"SELECT '{kind}', id, church_id, admin_account_id, {added} FROM {table} WHERE NOT EXISTS "
            f"(SELECT 1 FROM event_uses u WHERE u.kind = '{kind}' AND u.event_id = {table}.id)"
        )
    conn.execute(
        "INSERT INTO church_drive_folders (church_id, drive_folder_id) "
        "SELECT church_id, drive_folder_id FROM folders WHERE church_id IS NOT NULL "
        "ON CONFLICT (church_id, drive_folder_id) DO NOTHING"
    )


def new_share_code() -> str:
    """The secret part of an event's link: too long to guess."""
    return secrets.token_urlsafe(9)

def _seed_admin(conn) -> None:
    """Ensure the primary admin account always exists.

    Uses a placeholder google_sub so the row is ready for the watcher
    immediately. When folcphography@gmail.com logs in via OAuth,
    upsert_admin_account detects the placeholder and replaces it with
    the real google_sub in-place, keeping the same id so folder ownership
    never changes."""
    existing = conn.execute(
        "SELECT id FROM admin_accounts WHERE LOWER(email) = 'folcphography@gmail.com'"
    ).fetchone()
    if not existing:
        conn.execute(
            "INSERT INTO admin_accounts (google_sub, email, display_name) VALUES (?, ?, ?)",
            ("placeholder_primary", "folcphography@gmail.com", "Folc Photography"),
        )
        conn.commit()


def _run_migrations(conn: sqlite3.Connection) -> None:
    """Lightweight, idempotent ALTER TABLE migrations for columns added
    after initial release. Older DB files created before `processed_count`
    /`total_count` existed just get them added on next startup; a fresh DB
    already has them from SCHEMA, so the ALTER is skipped either way
    without needing a separate migrations table."""
    existing_cols = {row["name"] for row in conn.execute("PRAGMA table_info(folders)").fetchall()}
    if "processed_count" not in existing_cols:
        conn.execute("ALTER TABLE folders ADD COLUMN processed_count INTEGER NOT NULL DEFAULT 0")
    if "total_count" not in existing_cols:
        conn.execute("ALTER TABLE folders ADD COLUMN total_count INTEGER NOT NULL DEFAULT 0")

    # Phase 7 §8.2: incremental clustering needs each cluster's current
    # member count to do a streaming centroid update (new_centroid =
    # (old_centroid * n + new_embedding) / (n + 1)) without re-reading
    # every member on each new face. A DB created before this existed
    # gets the column added and backfilled from the real face counts;
    # a fresh DB already has the column (default 0) from SCHEMA, and the
    # backfill below is a no-op since there are no clusters yet either way.
    cluster_cols = {row["name"] for row in conn.execute("PRAGMA table_info(clusters)").fetchall()}
    if "face_count" not in cluster_cols:
        conn.execute("ALTER TABLE clusters ADD COLUMN face_count INTEGER NOT NULL DEFAULT 0")
        conn.execute(
            """
            UPDATE clusters SET face_count = (
                SELECT COUNT(*) FROM faces WHERE faces.cluster_id = clusters.id
            )
            """
        )

    # event-photo-flow-with-oauth: add program_id and storage_key to
    # photos, and admin_account_id to audit_log. SQLite doesn't support
    # ADD COLUMN IF NOT EXISTS, so we catch OperationalError when the
    # column already exists (idempotent).
    photos_cols = {row["name"] for row in conn.execute("PRAGMA table_info(photos)").fetchall()}
    if "program_id" not in photos_cols:
        try:
            conn.execute("ALTER TABLE photos ADD COLUMN program_id INTEGER REFERENCES programs(id)")
        except sqlite3.OperationalError:
            pass
    if "storage_key" not in photos_cols:
        try:
            conn.execute("ALTER TABLE photos ADD COLUMN storage_key TEXT")
        except sqlite3.OperationalError:
            pass

    # Make photos.folder_id nullable so program-upload photos (which have
    # no Drive folder) can be inserted. SQLite has no ALTER COLUMN, so we
    # do the standard rename-recreate-copy-drop migration — but only when
    # the existing schema still has the NOT NULL constraint (detected by
    # checking the 'notnull' field from PRAGMA table_info).
    folder_id_info = next(
        (r for r in conn.execute("PRAGMA table_info(photos)").fetchall() if r["name"] == "folder_id"),
        None,
    )
    if folder_id_info is not None and folder_id_info["notnull"] == 1:
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS photos_new (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                drive_file_id TEXT NOT NULL UNIQUE,
                folder_id INTEGER,
                date_added TEXT NOT NULL DEFAULT (datetime('now')),
                program_id INTEGER REFERENCES programs(id),
                storage_key TEXT,
                FOREIGN KEY (folder_id) REFERENCES folders(id)
            )
            """
        )
        conn.execute(
            """
            INSERT INTO photos_new (id, drive_file_id, folder_id, date_added, program_id, storage_key)
            SELECT id, drive_file_id, folder_id, date_added,
                   CASE WHEN typeof(program_id) = 'integer' THEN program_id ELSE NULL END,
                   CASE WHEN typeof(storage_key) = 'text' THEN storage_key ELSE NULL END
            FROM photos
            """
        )
        conn.execute("DROP TABLE photos")
        conn.execute("ALTER TABLE photos_new RENAME TO photos")
        conn.execute("PRAGMA foreign_keys = ON")

    audit_cols = {row["name"] for row in conn.execute("PRAGMA table_info(audit_log)").fetchall()}
    if "admin_account_id" not in audit_cols:
        try:
            conn.execute(
                "ALTER TABLE audit_log ADD COLUMN admin_account_id INTEGER "
                "REFERENCES admin_accounts(id)"
            )
        except sqlite3.OperationalError:
            pass

    # Indexes for the new columns — SQLite supports CREATE INDEX IF NOT
    # EXISTS, so these are safe to run on every startup.
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_photos_program_id ON photos(program_id)"
    )

    folder_cols = {row["name"] for row in conn.execute("PRAGMA table_info(folders)").fetchall()}
    if "failed_count" not in folder_cols:
        conn.execute("ALTER TABLE folders ADD COLUMN failed_count INTEGER NOT NULL DEFAULT 0")
    if "admin_account_id" not in folder_cols:
        try:
            conn.execute("ALTER TABLE folders ADD COLUMN admin_account_id INTEGER REFERENCES admin_accounts(id)")
        except Exception:
            pass

    # Multi-tenancy: clusters need an owning admin so one admin's
    # recluster/full pipeline can never touch another admin's clusters.
    # Existing rows get NULL (legacy/shared), which every scoped query
    # below excludes; they're only visible/managed via a full re-run by
    # the admin who owns the faces, at which point they're rebuilt with
    # a real owner.
    cluster_cols = {row["name"] for row in conn.execute("PRAGMA table_info(clusters)").fetchall()}
    if "admin_account_id" not in cluster_cols:
        try:
            conn.execute(
                "ALTER TABLE clusters ADD COLUMN admin_account_id INTEGER "
                "REFERENCES admin_accounts(id)"
            )
        except sqlite3.OperationalError:
            pass
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_clusters_admin_account_id ON clusters(admin_account_id)"
    )

    # Data-isolation cleanup: folders/clusters with admin_account_id = NULL
    # were created by the auto-watcher before multi-tenancy was added. They
    # have no owner and are invisible to every admin. Delete them (and their
    # dependent photos/faces) so they don't silently accumulate.
    null_folder_ids = [
        r[0] for r in conn.execute(
            "SELECT id FROM folders WHERE admin_account_id IS NULL"
        ).fetchall()
    ]
    if null_folder_ids:
        placeholders = ",".join("?" for _ in null_folder_ids)
        conn.execute(
            f"DELETE FROM faces WHERE photo_id IN "
            f"(SELECT id FROM photos WHERE folder_id IN ({placeholders}))",
            null_folder_ids,
        )
        conn.execute(
            f"DELETE FROM photos WHERE folder_id IN ({placeholders})",
            null_folder_ids,
        )
        conn.execute(
            f"DELETE FROM folders WHERE id IN ({placeholders})",
            null_folder_ids,
        )

    # Same for clusters with no owner — orphaned from a pre-tenancy run.
    conn.execute("DELETE FROM faces WHERE cluster_id IN (SELECT id FROM clusters WHERE admin_account_id IS NULL)")
    conn.execute("UPDATE faces SET cluster_id = NULL WHERE cluster_id IN (SELECT id FROM clusters WHERE admin_account_id IS NULL)")
    conn.execute("DELETE FROM clusters WHERE admin_account_id IS NULL")

    conn.commit()


@contextmanager
def get_connection():
    if db_backend.USE_POSTGRES:
        with db_backend.postgres_connection() as conn:
            yield conn
        return
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Moving from SQLite to Postgres
# ---------------------------------------------------------------------------

# Parents before children, so every reference exists by the time it's needed.
_ALL_TABLES = (
    "admin_accounts", "churches", "church_members", "programs", "folders",
    "clusters", "photos", "faces", "audit_log", "watcher_state",
    "drive_watches", "removal_requests", "deleted_folders", "removed_photos",
    "event_uses", "event_stats", "payments", "church_drive_folders",
)


def import_sqlite_if_empty(source_path: Path | None = None) -> dict | None:
    """Copy a SQLite database into an empty Postgres one, keeping every id.

    Runs by itself the first time the app starts with DATABASE_URL set. The
    SQLite file is only read, so removing DATABASE_URL goes back to it. All
    or nothing: if anything fails, Postgres is left empty and this raises.
    Returns rows copied per table, or None when there was nothing to do."""
    source_path = Path(source_path or DB_PATH)
    if not source_path.is_file():
        return None
    with get_connection() as conn:
        for table in ("folders", "programs", "churches", "photos"):
            if conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
                return None
        source = sqlite3.connect(f"{source_path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            existing = {r[0] for r in source.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            if "admin_accounts" not in existing:
                return None
            conn.execute("DELETE FROM audit_log")
            conn.execute("DELETE FROM drive_watches")
            conn.execute("DELETE FROM watcher_state")
            conn.execute("DELETE FROM admin_accounts")  # the row added at startup
            copied = {}
            for table in _ALL_TABLES:
                if table in existing:
                    copied[table] = _copy_table(source, conn, table)
            _add_later_columns(conn)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            source.close()
        _seed_admin(conn)
    logger.info("Copied the SQLite database into Postgres: %s", copied)
    return copied


def _copy_table(source: sqlite3.Connection, conn, table: str) -> int:
    from psycopg2.extras import execute_values

    source_columns = [r[1] for r in source.execute(f"PRAGMA table_info({table})")]
    target_columns = _column_names(conn, table)
    columns = [c for c in source_columns if c in target_columns]
    names = ", ".join(columns)
    rows = source.execute(f"SELECT {names} FROM {table}")
    cursor = conn.raw.cursor()
    count = 0
    while batch := rows.fetchmany(500):
        execute_values(cursor, f"INSERT INTO {table} ({names}) VALUES %s", batch)
        count += len(batch)
    if "id" in columns:
        cursor.execute(
            f"SELECT setval(pg_get_serial_sequence('{table}', 'id'), "
            f"COALESCE((SELECT MAX(id) FROM {table}), 0) + 1, false)"
        )
    return count


def get_watcher_state(key: str) -> str | None:
    """Read one value from the watcher key/value store.
    Returns None when the key has never been written."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT value FROM watcher_state WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else None


def set_watcher_state(key: str, value: str) -> None:
    """Upsert one value in the watcher key/value store."""
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO watcher_state (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
        conn.commit()

def add_folder(
    drive_folder_id: str, drive_folder_url: str, label: str, admin_account_id=None,
    church_id: int | None = None, event_name: str = "", event_date: str | None = None,
    visibility: str = "private",
) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO folders (drive_folder_id, drive_folder_url, label, admin_account_id, "
            "church_id, event_name, event_date, visibility, share_code) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (drive_folder_id, drive_folder_url, label, admin_account_id,
             church_id, event_name, event_date, visibility, new_share_code()),
        )
        _record_use(conn, "folder", cur.lastrowid, church_id, admin_account_id)
        if church_id is not None:
            _record_drive_folder(conn, church_id, drive_folder_id)
        conn.commit()
        return cur.lastrowid


def _record_use(conn, kind: str, event_id: int, church_id: int | None, admin_account_id: int | None) -> None:
    """Note that a church added an event or service, and whether for free."""
    today = datetime.now(timezone.utc).date().isoformat()
    paid = conn.execute("SELECT 1 FROM churches WHERE id = ? AND paid_until >= ?", (church_id, today)).fetchone()
    conn.execute(
        "INSERT INTO event_uses (kind, event_id, church_id, admin_account_id, free) VALUES (?, ?, ?, ?, ?)",
        (kind, event_id, church_id, admin_account_id, 0 if paid else 1),
    )


def _record_drive_folder(conn, church_id: int, drive_folder_id: str) -> None:
    conn.execute(
        "INSERT INTO church_drive_folders (church_id, drive_folder_id) VALUES (?, ?) "
        "ON CONFLICT (church_id, drive_folder_id) DO NOTHING",
        (church_id, drive_folder_id),
    )


def record_drive_folder(church_id: int, drive_folder_id: str) -> None:
    with get_connection() as conn:
        _record_drive_folder(conn, church_id, drive_folder_id)
        conn.commit()


def folder_exists(drive_folder_id: str) -> bool:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM folders WHERE drive_folder_id = ?", (drive_folder_id,)
        ).fetchone()
        return row is not None


def get_folder_by_drive_id(drive_folder_id: str) -> sqlite3.Row | None:
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM folders WHERE drive_folder_id = ?", (drive_folder_id,)
        ).fetchone()


def deleted_folders(admin_account_id: int) -> list[dict]:
    """Services this organiser deleted, which automatic updates leave out."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM deleted_folders WHERE admin_account_id = ? ORDER BY id DESC", (admin_account_id,)
        ).fetchall()
        return [dict(r) for r in rows]


def is_deleted_folder(admin_account_id: int, drive_folder_id: str) -> bool:
    with get_connection() as conn:
        return conn.execute(
            "SELECT 1 FROM deleted_folders WHERE admin_account_id = ? AND drive_folder_id = ?",
            (admin_account_id, drive_folder_id),
        ).fetchone() is not None


def allow_folder_again(admin_account_id: int, drive_folder_id: str) -> bool:
    with get_connection() as conn:
        cleared = conn.execute(
            "DELETE FROM deleted_folders WHERE admin_account_id = ? AND drive_folder_id = ?",
            (admin_account_id, drive_folder_id),
        ).rowcount
        conn.commit()
        return cleared > 0


def folder_exists_for_admin(drive_folder_id: str, admin_account_id: int) -> bool:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM folders WHERE drive_folder_id = ? AND admin_account_id = ?",
            (drive_folder_id, admin_account_id),
        ).fetchone()
        return row is not None


def list_folders(admin_account_id=None) -> list[sqlite3.Row]:
    with get_connection() as conn:
        if admin_account_id is not None:
            return conn.execute(
                """SELECT f.*, COUNT(DISTINCT p.id) AS photo_count, COUNT(fc.id) AS face_count
                FROM folders f LEFT JOIN photos p ON p.folder_id = f.id
                LEFT JOIN faces fc ON fc.photo_id = p.id
                WHERE f.admin_account_id = ?
                GROUP BY f.id ORDER BY f.date_added DESC""",
                (admin_account_id,),
            ).fetchall()
        return conn.execute(
            """SELECT f.*, COUNT(DISTINCT p.id) AS photo_count, COUNT(fc.id) AS face_count
            FROM folders f LEFT JOIN photos p ON p.folder_id = f.id
            LEFT JOIN faces fc ON fc.photo_id = p.id
            GROUP BY f.id ORDER BY f.date_added DESC"""
        ).fetchall()


def get_folder(folder_id: int) -> sqlite3.Row | None:
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM folders WHERE id = ?", (folder_id,)
        ).fetchone()


def update_folder_status(folder_id: int, status: str) -> None:
    with get_connection() as conn:
        conn.execute(
            "UPDATE folders SET status = ? WHERE id = ?", (status, folder_id)
        )
        conn.commit()


def update_folder_progress(folder_id: int, processed_count: int, total_count: int) -> None:
    """Cheap progress counters so the admin UI can poll and show live
    progress/a progress bar during a long ingestion run, instead of the
    page looking frozen until the whole folder finishes."""
    with get_connection() as conn:
        conn.execute(
            "UPDATE folders SET processed_count = ?, total_count = ? WHERE id = ?",
            (processed_count, total_count, folder_id),
        )
        conn.commit()


def update_folder_failed_count(folder_id: int, failed_count: int) -> None:
    """How many photos in the latest run couldn't be downloaded or read."""
    with get_connection() as conn:
        conn.execute(
            "UPDATE folders SET failed_count = ? WHERE id = ?", (failed_count, folder_id)
        )
        conn.commit()


def set_folder_left_out(folder_id: int, left_out: int) -> None:
    """How many of a folder's photos were over the plan's limit."""
    with get_connection() as conn:
        conn.execute("UPDATE folders SET left_out = ? WHERE id = ?", (left_out, folder_id))
        conn.commit()


def reset_stuck_processing_folders() -> None:
    """Deprecated as of Phase 7 §9 — main.py's startup hook now calls
    app.ingest_queue.reconcile_stuck_folders() instead, which only resets
    a folder if there's no active RQ job for it (see that function's
    docstring). This unconditional version is *wrong* now that ingestion
    can legitimately outlive a web-process restart in a separate
    `rq worker` process: it would mark a folder "error" out from under a
    job that's still actually running. Left here only for any existing
    script/test that imports it directly; not called from the app
    anymore."""
    with get_connection() as conn:
        conn.execute(
            "UPDATE folders SET status = 'error' WHERE status IN ('processing', 'paused')"
        )
        conn.commit()


def stored_files_for(
    folder_id: int | None = None, program_id: int | None = None, photo_id: int | None = None
) -> dict:
    """Ids and storage keys behind every image kept for a folder, program or
    photo, read before a delete so the files can be removed with the rows."""
    column, value = next(
        (c, v) for c, v in (("folder_id", folder_id), ("program_id", program_id), ("id", photo_id)) if v is not None
    )
    with get_connection() as conn:
        photos = conn.execute(
            f"SELECT drive_file_id, storage_key FROM photos WHERE {column} = ?", (value,)
        ).fetchall()
        faces = conn.execute(
            f"SELECT id FROM faces WHERE photo_id IN (SELECT id FROM photos WHERE {column} = ?)",
            (value,),
        ).fetchall()
    return {
        "drive_file_ids": [p["drive_file_id"] for p in photos],
        "storage_keys": [p["storage_key"] for p in photos if p["storage_key"]],
        "face_ids": [f["id"] for f in faces],
    }


def get_program_storage_keys(program_id: int, photo_ids: list[int]) -> list[str]:
    """Storage keys for these photos, in the order given. Ids that no
    longer exist or belong to another program are left out."""
    if not photo_ids:
        return []
    marks = ",".join("?" for _ in photo_ids)
    with get_connection() as conn:
        rows = conn.execute(
            f"SELECT id, storage_key FROM photos "
            f"WHERE program_id = ? AND hidden = 0 AND storage_key IS NOT NULL AND id IN ({marks})",
            (program_id, *photo_ids),
        ).fetchall()
    by_id = {r["id"]: r["storage_key"] for r in rows}
    return [by_id[i] for i in photo_ids if i in by_id]


def get_folder_file_ids(folder_id: int, photo_ids: list[int]) -> list[str]:
    """Drive file ids for these photos, in the order given. Ids that no
    longer exist, are hidden or belong to another folder are left out."""
    if not photo_ids:
        return []
    marks = ",".join("?" for _ in photo_ids)
    with get_connection() as conn:
        rows = conn.execute(
            f"SELECT id, drive_file_id FROM photos WHERE folder_id = ? AND hidden = 0 AND id IN ({marks})",
            (folder_id, *photo_ids),
        ).fetchall()
    by_id = {r["id"]: r["drive_file_id"] for r in rows}
    return [by_id[i] for i in photo_ids if i in by_id]


def export_admin_backup(admin_id: int, path: Path) -> None:
    """Write one organiser's own data to a new SQLite file, whichever
    database the app runs on. Nobody else's rows are ever copied."""
    own_photos = (
        "(folder_id IN (SELECT id FROM folders WHERE admin_account_id = ?) "
        "OR program_id IN (SELECT id FROM programs WHERE admin_account_id = ?))"
    )
    own = {
        "admin_accounts": ("id = ?", 1),
        "churches": ("id IN (SELECT church_id FROM church_members WHERE admin_account_id = ? AND status = 'approved')", 1),
        "church_members": ("admin_account_id = ?", 1),
        "programs": ("admin_account_id = ?", 1),
        "folders": ("admin_account_id = ?", 1),
        "clusters": ("admin_account_id = ?", 1),
        "photos": (own_photos, 2),
        "faces": (f"photo_id IN (SELECT id FROM photos WHERE {own_photos})", 2),
        "audit_log": ("admin_account_id = ?", 1),
        "drive_watches": ("admin_account_id = ?", 1),
        "removal_requests": (f"photo_id IN (SELECT id FROM photos WHERE {own_photos})", 2),
        "deleted_folders": ("admin_account_id = ?", 1),
        "removed_photos": ("admin_account_id = ?", 1),
    }
    dest = sqlite3.connect(path)
    dest.row_factory = sqlite3.Row
    try:
        _create_schema(dest)
        with get_connection() as conn:
            for table in _ALL_TABLES:
                if table not in own:
                    continue
                where, uses = own[table]
                # Same order on both sides: a migrated table's columns can be
                # in a different order from a new one's.
                columns = sorted(_column_names(dest, table) & _column_names(conn, table))
                names = ", ".join(columns)
                marks = ", ".join("?" for _ in columns)
                for row in conn.execute(f"SELECT {names} FROM {table} WHERE {where}", (admin_id,) * uses):
                    dest.execute(f"INSERT INTO {table} ({names}) VALUES ({marks})", tuple(row))
        dest.commit()
    finally:
        dest.close()


def _delete_faces(conn, photos_sql: str, params: tuple) -> None:
    """Delete the faces in these photos, and any person left with none."""
    used = [
        row[0] for row in conn.execute(
            f"SELECT DISTINCT cluster_id FROM faces WHERE cluster_id IS NOT NULL AND photo_id IN ({photos_sql})",
            params,
        ).fetchall()
    ]
    conn.execute(f"DELETE FROM faces WHERE photo_id IN ({photos_sql})", params)
    for cluster_id in used:
        conn.execute(
            "DELETE FROM clusters WHERE id = ? "
            "AND NOT EXISTS (SELECT 1 FROM faces WHERE faces.cluster_id = clusters.id)",
            (cluster_id,),
        )


def delete_folder(folder_id: int, keep_out: bool = True) -> None:
    """Delete a folder and everything under it: its photos, the faces
    detected in those photos, and any cluster assignments those faces
    held. Clusters themselves are left alone (a cluster can also contain
    faces from other folders); an admin should re-run "Recluster all
    faces" after a delete so cluster membership/centroids reflect the
    removal. Done as a single transaction so a crash mid-delete can't
    leave photos/faces orphaned from a folder row that no longer exists.

    keep_out remembers the folder, so automatic updates don't add it again.
    Photos guests had removed are always remembered."""
    with get_connection() as conn:
        if keep_out:
            conn.execute(
                "INSERT INTO deleted_folders (admin_account_id, drive_folder_id, name) "
                "SELECT admin_account_id, drive_folder_id, "
                "CASE WHEN event_name IN ('', label) THEN label ELSE event_name || ', ' || label END "
                "FROM folders WHERE id = ? AND admin_account_id IS NOT NULL "
                "ON CONFLICT (admin_account_id, drive_folder_id) DO NOTHING",
                (folder_id,),
            )
        conn.execute(
            "INSERT INTO removed_photos (drive_file_id, admin_account_id) "
            "SELECT p.drive_file_id, f.admin_account_id FROM photos p JOIN folders f ON f.id = p.folder_id "
            "WHERE p.folder_id = ? AND p.hidden = 1 ON CONFLICT (drive_file_id) DO NOTHING",
            (folder_id,),
        )
        _delete_faces(conn, "SELECT id FROM photos WHERE folder_id = ?", (folder_id,))
        conn.execute(
            "DELETE FROM removal_requests WHERE photo_id IN (SELECT id FROM photos WHERE folder_id = ?)",
            (folder_id,),
        )
        conn.execute("DELETE FROM photos WHERE folder_id = ?", (folder_id,))
        conn.execute("DELETE FROM event_stats WHERE kind = 'folder' AND event_id = ?", (folder_id,))
        conn.execute("DELETE FROM folders WHERE id = ?", (folder_id,))
        conn.commit()


def photo_exists(drive_file_id: str) -> bool:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM photos WHERE drive_file_id = ?", (drive_file_id,)
        ).fetchone()
        return row is not None


def known_drive_files(drive_file_ids: list[str]) -> set[str]:
    """Which of these Drive files need nothing done: they already have a
    photo row, or a guest had them removed."""
    found: set[str] = set()
    with get_connection() as conn:
        for start in range(0, len(drive_file_ids), 500):
            chunk = drive_file_ids[start:start + 500]
            marks = ",".join("?" for _ in chunk)
            for table in ("photos", "removed_photos"):
                rows = conn.execute(f"SELECT drive_file_id FROM {table} WHERE drive_file_id IN ({marks})", chunk)
                found.update(r[0] for r in rows.fetchall())
    return found


def add_photo(drive_file_id: str, folder_id: int) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO photos (drive_file_id, folder_id) VALUES (?, ?)",
            (drive_file_id, folder_id),
        )
        conn.commit()
        return cur.lastrowid


def add_face(photo_id: int, embedding: bytes, bounding_box: str) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO faces (photo_id, embedding, bounding_box) VALUES (?, ?, ?)",
            (photo_id, embedding, bounding_box),
        )
        conn.commit()
        return cur.lastrowid


def count_photos_for_folder(folder_id: int) -> int:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM photos WHERE folder_id = ?", (folder_id,)
        ).fetchone()
        return row["n"]


def count_faces_for_folder(folder_id: int) -> int:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM faces f "
            "JOIN photos p ON f.photo_id = p.id "
            "WHERE p.folder_id = ?",
            (folder_id,),
        ).fetchone()
        return row["n"]


# ---------------------------------------------------------------------------
# Clustering (Phase 3)
# ---------------------------------------------------------------------------

def all_faces_with_embeddings(admin_account_id: int | None = None) -> list[sqlite3.Row]:
    """Every face row, for (re)clustering across the whole library.

    With admin_account_id supplied, only faces whose photo belongs to
    that admin — via its Drive folder (folders.admin_account_id) or its
    event program (programs.admin_account_id) — are returned, so one
    admin's "Recluster all faces" only ever rewrites their own tenants'
    data. Without it (legacy/internal callers), every face is returned."""
    with get_connection() as conn:
        if admin_account_id is None:
            return conn.execute(
                "SELECT id, photo_id, embedding, cluster_id FROM faces"
            ).fetchall()
        return conn.execute(
            """
            SELECT fc.id, fc.photo_id, fc.embedding, fc.cluster_id
            FROM faces fc
            JOIN photos p ON p.id = fc.photo_id
            LEFT JOIN folders f ON f.id = p.folder_id
            LEFT JOIN programs pr ON pr.id = p.program_id
            WHERE f.admin_account_id = ? OR pr.admin_account_id = ?
            """,
            (admin_account_id, admin_account_id),
        ).fetchall()


def create_cluster(centroid_embedding: bytes, face_count: int = 0, admin_account_id: int | None = None) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO clusters (centroid_embedding, face_count, admin_account_id) VALUES (?, ?, ?)",
            (centroid_embedding, face_count, admin_account_id),
        )
        conn.commit()
        return cur.lastrowid


def update_cluster_centroid(cluster_id: int, centroid_embedding: bytes, face_count: int | None = None) -> None:
    """Update a cluster's centroid, and optionally its face_count in the
    same write when the caller already knows the new true count (e.g.
    clustering.recompute_cluster_centroid, which reads every member
    anyway). face_count is left untouched when omitted."""
    with get_connection() as conn:
        if face_count is None:
            conn.execute(
                "UPDATE clusters SET centroid_embedding = ? WHERE id = ?",
                (centroid_embedding, cluster_id),
            )
        else:
            conn.execute(
                "UPDATE clusters SET centroid_embedding = ?, face_count = ? WHERE id = ?",
                (centroid_embedding, face_count, cluster_id),
            )
        conn.commit()


def delete_cluster(cluster_id: int) -> None:
    with get_connection() as conn:
        conn.execute("DELETE FROM clusters WHERE id = ?", (cluster_id,))
        conn.commit()


def clear_all_face_cluster_assignments(admin_account_id: int | None = None) -> None:
    """Null out every face's cluster_id. Must be called before deleting
    cluster rows (faces.cluster_id has a foreign key to clusters.id, so
    deleting a still-referenced cluster raises under PRAGMA foreign_keys=ON).

    When admin_account_id is supplied (scoped recluster), only faces
    currently assigned to that admin's own clusters are nulled — other
    admins' clusters and face assignments are left untouched. NULL-owner
    legacy clusters are never cleared by a scoped run."""
    with get_connection() as conn:
        if admin_account_id is None:
            conn.execute("UPDATE faces SET cluster_id = NULL")
        else:
            conn.execute(
                """
                UPDATE faces SET cluster_id = NULL
                WHERE cluster_id IN (
                    SELECT id FROM clusters WHERE admin_account_id = ?
                )
                """,
                (admin_account_id,),
            )
        conn.commit()


def list_cluster_ids(admin_account_id: int | None = None) -> list[int]:
    with get_connection() as conn:
        if admin_account_id is None:
            rows = conn.execute("SELECT id FROM clusters").fetchall()
        else:
            rows = conn.execute(
                "SELECT id FROM clusters WHERE admin_account_id = ?",
                (admin_account_id,),
            ).fetchall()
        return [r["id"] for r in rows]


def record_audit_log(action: str, detail: str = "", actor: str = "admin") -> None:
    """Append one audit trail entry. Best-effort: a logging failure should
    never block the admin action it's describing, so callers don't need
    to wrap this in their own try/except."""
    try:
        with get_connection() as conn:
            conn.execute(
                "INSERT INTO audit_log (actor, action, detail) VALUES (?, ?, ?)",
                (actor, action, detail),
            )
            conn.commit()
    except DB_ERRORS:
        pass


def list_audit_log(limit: int = 200) -> list[sqlite3.Row]:
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()


def list_audit_log_with_actors(admin_account_id: int, limit: int = 500) -> list[dict]:
    """One admin's own audit log entries, enriched with the acting admin's email from
    admin_accounts. Rows from before OAuth have no owner
    (admin_account_id IS NULL), so they aren't shown to anyone."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT a.*, aa.email AS actor_email
            FROM audit_log a
            LEFT JOIN admin_accounts aa ON a.admin_account_id = aa.id
            WHERE a.admin_account_id = ?
            ORDER BY a.created_at DESC
            LIMIT ?
            """,
            (admin_account_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]


def assign_face_cluster(face_id: int, cluster_id: int | None) -> None:
    with get_connection() as conn:
        conn.execute(
            "UPDATE faces SET cluster_id = ? WHERE id = ?", (cluster_id, face_id)
        )
        conn.commit()


def assign_faces_cluster(face_ids: list[int], cluster_id: int | None) -> None:
    """assign_face_cluster for many faces at once."""
    with get_connection() as conn:
        for start in range(0, len(face_ids), 500):
            chunk = face_ids[start:start + 500]
            marks = ",".join("?" for _ in chunk)
            conn.execute(f"UPDATE faces SET cluster_id = ? WHERE id IN ({marks})", (cluster_id, *chunk))
        conn.commit()


def get_face_cluster(face_id: int) -> int | None:
    """The cluster a face currently belongs to (None if unclustered/missing),
    used by the admin move-face endpoint to know what to recompute after a
    manual move."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT cluster_id FROM faces WHERE id = ?", (face_id,)
        ).fetchone()
        return row["cluster_id"] if row else None


def cluster_exists(cluster_id: int, admin_account_id: int | None = None) -> bool:
    """Whether a cluster row exists. When admin_account_id is supplied,
    the cluster must also be owned by that admin — used by the
    move-face endpoint to reject moves into another admin's cluster
    without revealing it exists (caller turns False into a 404)."""
    with get_connection() as conn:
        if admin_account_id is None:
            row = conn.execute(
                "SELECT 1 FROM clusters WHERE id = ?", (cluster_id,)
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT 1 FROM clusters WHERE id = ? AND admin_account_id = ?",
                (cluster_id, admin_account_id),
            ).fetchone()
        return row is not None


def faces_for_cluster_with_embeddings(cluster_id: int) -> list[sqlite3.Row]:
    """Every embedding currently in one cluster, for recomputing its
    centroid after an admin manually moves a face in or out (see
    clustering.recompute_cluster_centroid)."""
    with get_connection() as conn:
        return conn.execute(
            "SELECT embedding FROM faces WHERE cluster_id = ?", (cluster_id,)
        ).fetchall()


def get_cluster_centroid(cluster_id: int) -> bytes | None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT centroid_embedding FROM clusters WHERE id = ?", (cluster_id,)
        ).fetchone()
        return row["centroid_embedding"] if row else None


def count_clusters(admin_account_id: int | None = None) -> int:
    with get_connection() as conn:
        if admin_account_id is None:
            row = conn.execute("SELECT COUNT(*) AS n FROM clusters").fetchone()
        else:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM clusters WHERE admin_account_id = ?",
                (admin_account_id,),
            ).fetchone()
        return row["n"]


# ---------------------------------------------------------------------------
# Matching (Phase 5)
# ---------------------------------------------------------------------------

def all_faces_with_photo_info(program_id: int | None = None, folder_id: int | None = None) -> list[sqlite3.Row]:
    """Every face's embedding plus its originating photo/folder, for the
    Phase 7 §7 k-NN matching path. Matching now searches individual face
    embeddings directly rather than cluster centroids, so — unlike the
    old candidate pool (list_clusters_with_centroid +
    list_unclustered_faces_with_embeddings) — this deliberately ignores
    cluster_id entirely and returns every face regardless of clustering
    state; a face that hasn't been (or was never) clustered can still be
    matched.

    When program_id is supplied, only faces whose photo.program_id equals
    that value are returned — used by find_matching_photos_scoped to keep
    event-program matching isolated from the Drive-backed library and from
    other programs."""
    with get_connection() as conn:
        if program_id is None and folder_id is None:
            return conn.execute(
                """
                SELECT fc.id AS face_id, fc.embedding, p.id AS photo_id,
                       p.drive_file_id, f.label AS folder_label
                FROM faces fc
                JOIN photos p ON p.id = fc.photo_id
                JOIN folders f ON f.id = p.folder_id
                """
            ).fetchall()
        elif folder_id is not None:
            return conn.execute(
                """
                SELECT fc.id AS face_id, fc.embedding, p.id AS photo_id,
                       p.drive_file_id, f.label AS folder_label
                FROM faces fc
                JOIN photos p ON p.id = fc.photo_id
                JOIN folders f ON f.id = p.folder_id
                WHERE p.folder_id = ? AND p.hidden = 0
                """,
                (folder_id,),
            ).fetchall()
        else:
            return conn.execute(
                """
                SELECT fc.id AS face_id, fc.embedding, p.id AS photo_id,
                       p.drive_file_id, p.storage_key, f.label AS folder_label
                FROM faces fc
                JOIN photos p ON p.id = fc.photo_id
                LEFT JOIN folders f ON f.id = p.folder_id
                WHERE p.program_id = ? AND p.hidden = 0
                """,
                (program_id,),
            ).fetchall()


def faces_version(program_id: int | None = None, folder_id: int | None = None) -> tuple:
    """Changes whenever the result of all_faces_with_photo_info would, so
    matching can keep a folder's faces in memory between selfies."""
    column, value = ("folder_id", folder_id) if folder_id is not None else ("program_id", program_id)
    with get_connection() as conn:
        row = conn.execute(
            f"""SELECT COUNT(*) AS n, COALESCE(MAX(fc.id), 0) AS newest, COALESCE(SUM(fc.id), 0) AS total
            FROM faces fc JOIN photos p ON p.id = fc.photo_id
            WHERE p.{column} = ? AND p.hidden = 0""",
            (value,),
        ).fetchone()
        return (row["n"], row["newest"], int(row["total"]))


def list_clusters_with_centroid_and_count(admin_account_id: int | None = None) -> list[sqlite3.Row]:
    """Every cluster with a centroid plus its current face_count, for the
    incremental clustering nearest-centroid fast path (Phase 7 §8.2) —
    the count is needed to do a streaming mean update without re-reading
    every member on each new face.

    When admin_account_id is supplied, only that admin's clusters are
    candidates, so incremental clustering never attaches one tenant's
    new faces to another tenant's person-cluster."""
    with get_connection() as conn:
        if admin_account_id is None:
            return conn.execute(
                "SELECT id, centroid_embedding, face_count FROM clusters "
                "WHERE centroid_embedding IS NOT NULL"
            ).fetchall()
        return conn.execute(
            "SELECT id, centroid_embedding, face_count FROM clusters "
            "WHERE centroid_embedding IS NOT NULL AND admin_account_id = ?",
            (admin_account_id,),
        ).fetchall()


def faces_by_ids_with_embeddings(face_ids: list[int]) -> list[sqlite3.Row]:
    """A specific set of faces (by id) with their embeddings, for
    incremental clustering, which only needs to process the faces just
    added by the latest ingestion batch, not the whole library."""
    if not face_ids:
        return []
    with get_connection() as conn:
        placeholders = ",".join("?" for _ in face_ids)
        return conn.execute(
            f"SELECT id, embedding FROM faces WHERE id IN ({placeholders})",
            face_ids,
        ).fetchall()


def list_clusters_with_centroid() -> list[sqlite3.Row]:
    """Every cluster that actually has a centroid yet (id + embedding blob),
    for comparing a live selfie embedding against. A cluster row is only
    ever created by clustering.run_clustering() with a centroid already
    set, so in practice this is just 'all clusters' — the NOT NULL filter
    is defensive."""
    with get_connection() as conn:
        return conn.execute(
            "SELECT id, centroid_embedding FROM clusters "
            "WHERE centroid_embedding IS NOT NULL"
        ).fetchall()


def get_photos_for_cluster(cluster_id: int, admin_account_id: int | None = None) -> list[sqlite3.Row]:
    """Distinct photos (drive_file_id + originating folder label) that have
    at least one face assigned to this cluster. A person can appear more
    than once in the same photo (rare, but possible), hence DISTINCT.

    When admin_account_id is supplied, the cluster must be owned by that
    admin; an empty list is returned otherwise (ownership failure, caller
    turns it into a 404)."""
    with get_connection() as conn:
        if admin_account_id is not None:
            owner = conn.execute(
                "SELECT admin_account_id FROM clusters WHERE id = ?",
                (cluster_id,),
            ).fetchone()
            if owner is None or owner["admin_account_id"] != admin_account_id:
                return []
        return conn.execute(
            """
            SELECT DISTINCT p.drive_file_id, p.id AS photo_id, f.label AS folder_label
            FROM faces fc
            JOIN photos p ON p.id = fc.photo_id
            JOIN folders f ON f.id = p.folder_id
            WHERE fc.cluster_id = ?
            ORDER BY p.id
            """,
            (cluster_id,),
        ).fetchall()


def list_clusters_summary(admin_account_id: int | None = None) -> list[dict]:
    """
    For the admin cluster viewer: every cluster, how many distinct photos
    and faces it has, and one representative face (face id + drive_file_id
    + bounding_box + folder_label) to render as the card's clickable
    thumbnail. The full set of faces for a cluster is fetched on demand
    (see list_faces_for_cluster) only when that card is expanded, rather
    than loading every member's thumbnail up front for every cluster.

    When admin_account_id is supplied, only clusters owned by that admin
    are returned.

    The representative is per-face, not per-distinct-photo: a cluster's
    identity is "these individual faces look alike," and a whole-photo
    thumbnail can't show that when a photo has multiple people in it —
    cropping to the matched face itself (see /admin/face/{id}/thumb)
    makes the same-person claim actually checkable.
    """
    with get_connection() as conn:
        if admin_account_id is None:
            cluster_rows = conn.execute(
                "SELECT id FROM clusters ORDER BY id"
            ).fetchall()
        else:
            cluster_rows = conn.execute(
                "SELECT id FROM clusters WHERE admin_account_id = ? ORDER BY id",
                (admin_account_id,),
            ).fetchall()

        summaries = []
        for row in cluster_rows:
            cluster_id = row["id"]
            face_count = conn.execute(
                "SELECT COUNT(*) AS n FROM faces WHERE cluster_id = ?",
                (cluster_id,),
            ).fetchone()["n"]
            photo_count = conn.execute(
                """
                SELECT COUNT(DISTINCT p.id) AS n
                FROM faces fc JOIN photos p ON p.id = fc.photo_id
                WHERE fc.cluster_id = ?
                """,
                (cluster_id,),
            ).fetchone()["n"]
            representative = conn.execute(
                """
                SELECT fc.id AS face_id, fc.bounding_box, p.drive_file_id, f.label AS folder_label
                FROM faces fc
                JOIN photos p ON p.id = fc.photo_id
                JOIN folders f ON f.id = p.folder_id
                WHERE fc.cluster_id = ?
                ORDER BY fc.id
                LIMIT 1
                """,
                (cluster_id,),
            ).fetchone()
            summaries.append(
                {
                    "id": cluster_id,
                    "face_count": face_count,
                    "photo_count": photo_count,
                    "representative": dict(representative) if representative else None,
                }
            )
        return summaries


def list_clusters_grouped_by_folder(admin_account_id: int | None = None) -> list[dict]:
    """
    For the admin cluster viewer. Rather than one flat list of clusters
    numbered by their (continuously incrementing, never-reused) database
    id — which grows forever across every "Recluster all faces" run and
    is meaningless to an admin — this groups every face-group by the
    folder(s) it actually has faces in, and numbers them 1, 2, 3... *within
    each folder*, restarting for every folder.

    When admin_account_id is supplied, only folders (and their clusters)
    belonging to that admin are returned.

    A folder's "Person #" numbering is a single sequence covering BOTH
    real multi-face clusters and still-unclustered ("missed match")
    faces together, ordered by first-seen face id — so every person an
    admin can see in a folder, matched or not, gets exactly one number
    and there's only one numbering system to keep in their head. A
    person who appears across several weeks' folders gets their own
    (possibly different) per-folder number under each folder they're in;
    `total_face_count` on a cluster entry says when it has members
    elsewhere too, so that isn't mistaken for the cluster's whole size.
    """
    with get_connection() as conn:
        if admin_account_id is None:
            folders = conn.execute(
                "SELECT id, label FROM folders ORDER BY date_added DESC"
            ).fetchall()
        else:
            folders = conn.execute(
                "SELECT id, label FROM folders WHERE admin_account_id = ? ORDER BY date_added DESC",
                (admin_account_id,),
            ).fetchall()

        # Read once for every folder: one query per person would be slow on a
        # database that isn't on this machine.
        by_folder: dict[int, list] = {}
        totals: dict[int, int] = {}
        for face in conn.execute(
            """
            SELECT fc.id AS face_id, fc.cluster_id, fc.bounding_box, p.drive_file_id, p.folder_id
            FROM faces fc
            JOIN photos p ON p.id = fc.photo_id
            JOIN folders f ON f.id = p.folder_id
            WHERE CAST(? AS INTEGER) IS NULL OR f.admin_account_id = ?
            ORDER BY fc.id
            """,
            (admin_account_id, admin_account_id),
        ).fetchall():
            by_folder.setdefault(face["folder_id"], []).append(face)
            if face["cluster_id"] is not None:
                totals[face["cluster_id"]] = totals.get(face["cluster_id"], 0) + 1

        result = []
        for folder in folders:
            folder_id = folder["id"]

            in_folder = by_folder.get(folder_id, [])
            groups: dict[int, list] = {}
            for face in in_folder:
                if face["cluster_id"] is not None:
                    groups.setdefault(face["cluster_id"], []).append(face)

            # One sequence for grouped and ungrouped faces, in the order they
            # were first seen, so each person has one number in this folder.
            items = []
            numbered: set[int] = set()
            for face in in_folder:
                cluster_id = face["cluster_id"]
                shown = {
                    "face_id": face["face_id"],
                    "bounding_box": face["bounding_box"],
                    "drive_file_id": face["drive_file_id"],
                    "folder_label": folder["label"],
                }
                if cluster_id is None:
                    items.append({"type": "unclustered", "number": len(items) + 1, **shown})
                elif cluster_id not in numbered:
                    numbered.add(cluster_id)
                    items.append({
                        "type": "cluster",
                        "number": len(items) + 1,
                        "cluster_id": cluster_id,
                        "face_count_in_folder": len(groups[cluster_id]),
                        "total_face_count": totals[cluster_id],
                        "representative": shown,
                    })

            result.append({"folder_id": folder_id, "folder_label": folder["label"], "cards": items})
        return result


def create_cluster_from_faces(face_ids: list[int], admin_account_id: int | None = None) -> int:
    """Create a brand-new cluster containing exactly the given faces, for
    the admin "group these into one person" action (mainly for pulling
    several 'not yet matched' faces together once they're visibly the
    same person, without needing an existing cluster to move them into).
    Centroid is left NULL here; the caller recomputes it from the actual
    member embeddings (clustering.recompute_cluster_centroid) right
    after, same as a normal DBSCAN-formed cluster."""
    cluster_id = create_cluster(None, admin_account_id=admin_account_id)
    for face_id in face_ids:
        assign_face_cluster(face_id, cluster_id)
    return cluster_id


def list_faces_for_cluster(cluster_id: int, admin_account_id: int | None = None) -> list[dict]:
    """Every face in one cluster (no limit), for the admin cluster viewer's
    expand-on-click lightbox — fetched only when a card is actually
    opened, so the initial page load stays light regardless of cluster
    size.

    When admin_account_id is supplied, an empty list is returned unless
    the cluster is owned by that admin (resource-level authorization:
    the caller turns that into a 404 rather than revealing another
    admin's cluster contents)."""
    with get_connection() as conn:
        if admin_account_id is not None:
            owner = conn.execute(
                "SELECT admin_account_id FROM clusters WHERE id = ?",
                (cluster_id,),
            ).fetchone()
            if owner is None or owner["admin_account_id"] != admin_account_id:
                return []
        rows = conn.execute(
            """
            SELECT fc.id AS face_id, fc.bounding_box, p.drive_file_id, f.label AS folder_label
            FROM faces fc
            JOIN photos p ON p.id = fc.photo_id
            JOIN folders f ON f.id = p.folder_id
            WHERE fc.cluster_id = ?
            ORDER BY fc.id
            """,
            (cluster_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def list_unclustered_faces(limit: int = 200, admin_account_id: int | None = None) -> list[dict]:
    """Every face DBSCAN left as "noise" (cluster_id IS NULL), each shown
    on the admin cluster viewer as its own single-photo card — most
    commonly a person who only appears in one photo so far (DBSCAN can't
    form a cluster of one given min_samples=2), which is expected and not
    an error, but still worth being able to see rather than just a count.

    When admin_account_id is supplied, only faces from that admin's
    folders are returned."""
    with get_connection() as conn:
        if admin_account_id is None:
            rows = conn.execute(
                """
                SELECT fc.id AS face_id, fc.bounding_box, p.drive_file_id, f.label AS folder_label
                FROM faces fc
                JOIN photos p ON p.id = fc.photo_id
                JOIN folders f ON f.id = p.folder_id
                WHERE fc.cluster_id IS NULL
                ORDER BY fc.id
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT fc.id AS face_id, fc.bounding_box, p.drive_file_id, f.label AS folder_label
                FROM faces fc
                JOIN photos p ON p.id = fc.photo_id
                JOIN folders f ON f.id = p.folder_id
                WHERE fc.cluster_id IS NULL AND f.admin_account_id = ?
                ORDER BY fc.id
                LIMIT ?
                """,
                (admin_account_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]


def list_unclustered_faces_with_embeddings(admin_account_id: int | None = None) -> list[sqlite3.Row]:
    """Faces with no person yet, for incremental clustering to pair a new
    face with. Pass the owner, so one organiser's face can never be grouped
    with (and shown to) another organiser's."""
    with get_connection() as conn:
        return conn.execute(
            """
            SELECT fc.id AS face_id, fc.embedding
            FROM faces fc
            JOIN photos p ON p.id = fc.photo_id
            JOIN folders f ON f.id = p.folder_id
            WHERE fc.cluster_id IS NULL AND f.admin_account_id = ?
            ORDER BY fc.id
            """,
            (admin_account_id,),
        ).fetchall()


def count_unclustered_faces() -> int:
    """Faces detected during ingestion that don't belong to any cluster
    yet — either clustering hasn't been run since they were added, or
    DBSCAN treated them as noise (a face that didn't match closely enough
    with any other face to form/join a cluster). Surfaced in the admin
    cluster viewer so an admin isn't left wondering where those photos
    went."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM faces WHERE cluster_id IS NULL"
        ).fetchone()
        return row["n"]


def admin_owns_photo(drive_file_id: str, admin_account_id: int) -> bool:
    with get_connection() as conn:
        return conn.execute(
            """SELECT 1 FROM photos p LEFT JOIN folders f ON f.id = p.folder_id
            LEFT JOIN programs pr ON pr.id = p.program_id
            WHERE p.drive_file_id = ? AND (f.admin_account_id = ? OR pr.admin_account_id = ?)""",
            (drive_file_id, admin_account_id, admin_account_id),
        ).fetchone() is not None


def get_face_with_photo(face_id: int, admin_account_id: int | None = None) -> sqlite3.Row | None:
    """One face's bounding_box plus its photo's drive_file_id and folder
    label, for cropping a face-only thumbnail (see main.admin_face_thumbnail)
    and for the unclustered-face lightbox endpoint.

    When admin_account_id is supplied, None is returned unless the face
    belongs to a photo in that admin's folder or program — resource-level
    authorization for every face-id-taking route."""
    with get_connection() as conn:
        if admin_account_id is None:
            return conn.execute(
                """
                SELECT fc.id AS face_id, fc.bounding_box, p.drive_file_id, f.label AS folder_label
                FROM faces fc
                JOIN photos p ON p.id = fc.photo_id
                JOIN folders f ON f.id = p.folder_id
                WHERE fc.id = ?
                """,
                (face_id,),
            ).fetchone()
        # Check ownership via the Drive folder OR via an event program.
        return conn.execute(
            """
            SELECT fc.id AS face_id, fc.bounding_box, p.drive_file_id,
                   COALESCE(f.label, pr.name) AS folder_label
            FROM faces fc
            JOIN photos p ON p.id = fc.photo_id
            LEFT JOIN folders f ON f.id = p.folder_id
            LEFT JOIN programs pr ON pr.id = p.program_id
            WHERE fc.id = ?
              AND (f.admin_account_id = ? OR pr.admin_account_id = ?)
            """,
            (face_id, admin_account_id, admin_account_id),
        ).fetchone()


# ---------------------------------------------------------------------------
# Programs (event-photo-flow-with-oauth)
# ---------------------------------------------------------------------------

def get_program(program_id: int) -> dict | None:
    """Single program row or None."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM programs WHERE id = ?", (program_id,)
        ).fetchone()
        return dict(row) if row else None


def list_admin_programs(admin_id: int) -> list[dict]:
    """One organiser's events, whatever their status, newest first."""
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT p.*, c.name AS church_name FROM programs p
            LEFT JOIN churches c ON c.id = p.church_id
            WHERE p.admin_account_id = ? ORDER BY COALESCE(p.event_date, p.created_at) DESC, p.id DESC""",
            (admin_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def insert_program(
    name: str, admin_account_id: int | None = None, church_id: int | None = None,
    event_date: str | None = None, visibility: str = "private",
) -> int:
    """Insert a new event and return its id. The organiser has just confirmed
    they may share these photos, so that moment is recorded too."""
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO programs (name, admin_account_id, church_id, event_date, visibility, share_code, consent_at) "
            "VALUES (?, ?, ?, ?, ?, ?, datetime('now'))",
            (name, admin_account_id, church_id, event_date, visibility, new_share_code()),
        )
        _record_use(conn, "program", cur.lastrowid, church_id, admin_account_id)
        conn.commit()
        return cur.lastrowid


def delete_program(program_id: int) -> None:
    """Delete an event with its photos and faces, in one transaction."""
    photos = "SELECT id FROM photos WHERE program_id = ?"
    with get_connection() as conn:
        _delete_faces(conn, photos, (program_id,))
        conn.execute(f"DELETE FROM removal_requests WHERE photo_id IN ({photos})", (program_id,))
        conn.execute("DELETE FROM photos WHERE program_id = ?", (program_id,))
        conn.execute("DELETE FROM event_stats WHERE kind = 'program' AND event_id = ?", (program_id,))
        conn.execute("DELETE FROM programs WHERE id = ?", (program_id,))
        conn.commit()


def set_program_status(program_id: int, status: str) -> None:
    """Update a program's status (e.g. 'active' ↔ 'inactive')."""
    with get_connection() as conn:
        conn.execute(
            "UPDATE programs SET status = ? WHERE id = ?", (status, program_id)
        )
        conn.commit()


def increment_photo_count(program_id: int) -> None:
    """Increment a program's denormalised photo_count by 1."""
    with get_connection() as conn:
        conn.execute(
            "UPDATE programs SET photo_count = photo_count + 1 WHERE id = ?",
            (program_id,),
        )
        conn.commit()


# ---------------------------------------------------------------------------
# Admin accounts (event-photo-flow-with-oauth)
# ---------------------------------------------------------------------------

def upsert_admin_account(google_sub: str, email: str, display_name: str) -> int:
    """Insert or update an admin_accounts row keyed on google_sub.
    If a placeholder row exists for this email (google_sub starts with
    'placeholder_'), update it in-place with the real google_sub so
    folders already assigned to that email continue to work.
    Returns the row id."""
    with get_connection() as conn:
        # Check if there's a placeholder row for this email — if so, claim it.
        placeholder = conn.execute(
            "SELECT id FROM admin_accounts WHERE LOWER(email) = LOWER(?) AND google_sub LIKE 'placeholder_%'",
            (email,),
        ).fetchone()
        if placeholder:
            conn.execute(
                "UPDATE admin_accounts SET google_sub = ?, display_name = ? WHERE id = ?",
                (google_sub, display_name, placeholder["id"]),
            )
            conn.commit()
            return placeholder["id"]

        conn.execute(
            """
            INSERT INTO admin_accounts (google_sub, email, display_name)
            VALUES (?, ?, ?)
            ON CONFLICT(google_sub) DO UPDATE SET
                email = excluded.email,
                display_name = excluded.display_name
            """,
            (google_sub, email, display_name),
        )
        conn.commit()
        row = conn.execute(
            "SELECT id FROM admin_accounts WHERE google_sub = ?", (google_sub,)
        ).fetchone()
        return row["id"]


def get_admin_account(admin_id: int) -> dict | None:
    """Single admin_accounts row or None."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM admin_accounts WHERE id = ?", (admin_id,)
        ).fetchone()
        return dict(row) if row else None


def set_admin_last_track(admin_id: int, track: str) -> None:
    """Persist the admin's last-selected track ('church' or 'events')."""
    with get_connection() as conn:
        conn.execute(
            "UPDATE admin_accounts SET last_track = ? WHERE id = ?",
            (track, admin_id),
        )
        conn.commit()


# ---------------------------------------------------------------------------
# Program photos (event-photo-flow-with-oauth)
# ---------------------------------------------------------------------------

def insert_program_photo(
    program_id: int,
    storage_key: str,
    file_id: str | None = None,
    faces_status: str = "done",
    size_bytes: int = 0,
) -> int:
    """Insert a photo row for a program upload. drive_file_id is set to
    storage_key when no explicit file_id is supplied (the column has a
    UNIQUE NOT NULL constraint, so it must be non-null; storage_key is
    unique by construction because it embeds a uuid).

    Program photos don't belong to a Drive folder, so folder_id is set to
    NULL. The _run_migrations function ensures that column is nullable for
    databases created before this feature shipped."""
    effective_file_id = file_id if file_id is not None else storage_key
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO photos (drive_file_id, folder_id, program_id, storage_key, faces_status, size_bytes)
            VALUES (?, NULL, ?, ?, ?, ?)
            """,
            (effective_file_id, program_id, storage_key, faces_status, size_bytes),
        )
        conn.commit()
        return cur.lastrowid


# ---------------------------------------------------------------------------
# Audit log v2 (event-photo-flow-with-oauth)
# ---------------------------------------------------------------------------

def insert_audit_log_v2(
    action: str,
    detail: str = "",
    actor: str | None = None,
    admin_account_id: int | None = None,
) -> None:
    """Insert an audit log entry that may carry an admin_account_id FK.
    actor defaults to the admin's email when admin_account_id is provided
    and actor is not explicitly supplied; falls back to 'admin' otherwise.
    Best-effort: a logging failure must never block the action it describes."""
    effective_actor = actor
    if effective_actor is None and admin_account_id is not None:
        acct = get_admin_account(admin_account_id)
        effective_actor = acct["email"] if acct else "admin"
    if effective_actor is None:
        effective_actor = "admin"
    try:
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO audit_log (actor, action, detail, admin_account_id)
                VALUES (?, ?, ?, ?)
                """,
                (effective_actor, action, detail, admin_account_id),
            )
            conn.commit()
    except DB_ERRORS:
        pass
