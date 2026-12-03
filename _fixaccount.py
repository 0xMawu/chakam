"""
Insert folcphography@gmail.com as an admin account if it doesn't exist yet,
using a placeholder google_sub that will be replaced the first time they
log in via OAuth (upsert_admin_account matches on google_sub, so the real
sub will create a new row — we need a unique placeholder that won't collide).

Actually the right approach: insert with a recognisable placeholder sub,
then when they log in OAuth will upsert by google_sub and create a new row.
The watcher will then find the real row by email on the next poll.

So: just insert the row. The watcher matches by email, not google_sub.
When folcphography logs in, upsert_admin_account will INSERT a new row
(different google_sub), but that's fine — the watcher will now find BOTH
rows matching that email and use the first one. We'll make the placeholder
row safe by giving it a unique fake sub.
"""
import sqlite3, secrets

db = sqlite3.connect('data/church_photos.db')
db.row_factory = sqlite3.Row

TARGET_EMAIL = 'folcphography@gmail.com'

existing = db.execute(
    "SELECT id, email, google_sub FROM admin_accounts WHERE LOWER(email) = LOWER(?)",
    (TARGET_EMAIL,)
).fetchone()

if existing:
    print(f"Account already exists: {dict(existing)}")
else:
    placeholder_sub = f"placeholder_{secrets.token_hex(8)}"
    db.execute(
        "INSERT INTO admin_accounts (google_sub, email, display_name) VALUES (?, ?, ?)",
        (placeholder_sub, TARGET_EMAIL, 'Folc Photography')
    )
    db.commit()
    row = db.execute("SELECT id, email, google_sub FROM admin_accounts WHERE LOWER(email) = LOWER(?)", (TARGET_EMAIL,)).fetchone()
    print(f"Created: {dict(row)}")

print("\nAll admin accounts:")
for r in db.execute("SELECT id, email, google_sub FROM admin_accounts"):
    print(dict(r))
