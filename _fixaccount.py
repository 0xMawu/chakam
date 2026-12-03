"""
One-time fix: remove the stale placeholder admin account (id=1, google_sub='sub123')
so that when folcphography@gmail.com logs in via OAuth, a clean account is created
with the real google_sub. Any folders owned by id=1 are re-assigned to id=5
(mkanyawoe@gmail.com) as a safe fallback, since there are currently no folders anyway.
"""
import sqlite3

db = sqlite3.connect('data/church_photos.db')
db.row_factory = sqlite3.Row

stale = db.execute("SELECT id, email, google_sub FROM admin_accounts WHERE google_sub = 'sub123'").fetchone()
if stale:
    print(f"Found stale account: {dict(stale)}")
    # Re-assign any folders owned by this account to id=5 as fallback
    result = db.execute("UPDATE folders SET admin_account_id = 5 WHERE admin_account_id = ?", (stale['id'],))
    print(f"Re-assigned {result.rowcount} folder(s)")
    db.execute("DELETE FROM admin_accounts WHERE id = ?", (stale['id'],))
    db.commit()
    print("Deleted stale account.")
else:
    print("No stale placeholder account found — nothing to do.")

print("\nCurrent admin_accounts:")
for r in db.execute("SELECT id, email, google_sub FROM admin_accounts"):
    print(dict(r))
