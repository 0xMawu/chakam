import sqlite3
c = sqlite3.connect('data/church_photos.db')
c.row_factory = sqlite3.Row
print('=== admin_accounts ===')
for r in c.execute('SELECT id, email, display_name FROM admin_accounts'):
    print(dict(r))
print()
print('=== folders ===')
for r in c.execute('SELECT id, label, status, admin_account_id FROM folders'):
    print(dict(r))
print()
print('=== recent audit_log ===')
for r in c.execute('SELECT id, actor, action, detail, admin_account_id FROM audit_log ORDER BY id DESC LIMIT 10'):
    print(dict(r))
