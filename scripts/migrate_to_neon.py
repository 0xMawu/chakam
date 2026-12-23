"""
Copy a Chakam SQLite database into an empty Neon (Postgres) one by hand.

You usually don't need this: the app copies its own SQLite file the first
time it starts with DATABASE_URL set. Use it to load a backup file instead.

    set DATABASE_URL=postgresql://...            (PowerShell: $env:DATABASE_URL="...")
    python scripts/migrate_to_neon.py path/to/backup.db

The SQLite file is only read, never changed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import database, db_backend  # noqa: E402


def main() -> int:
    if not db_backend.USE_POSTGRES:
        print("Set DATABASE_URL to your Neon connection string first.")
        return 1
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_file():
        print("Usage: python scripts/migrate_to_neon.py path/to/church_photos.db")
        return 1
    # Create the tables without also copying this folder's own database.
    with database.get_connection() as conn:
        database._create_schema(conn)
    copied = database.import_sqlite_if_empty(Path(sys.argv[1]))
    if copied is None:
        print("Nothing was copied: Neon already has data in it, or that file isn't a Chakam database.")
        return 1
    for table, count in copied.items():
        print(f"{table}: {count}")
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
