"""
Churches: who they are, who runs them, and which photos belong to them.

People add their own church, so most of the work here is keeping the list
tidy: names are compared loosely to catch the same church being added twice,
and the site owner can approve, merge and delete.
"""
import difflib
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from app import database
from app.labels import SERVICE_NAME, format_timestamp_date, parse_date

DEFAULT_COUNTRY = "GH"
_PLACES_FILE = Path(__file__).parent / "static" / "places.json"

# How alike two simplified names must be to suggest they're the same church.
_SIMILAR_ENOUGH = 0.72
_SMALL_WORDS = {"the", "of", "and", "in", "for", "a", "de", "la", "le", "du", "des"}


# ---------------------------------------------------------------------------
# Places
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def places() -> dict:
    """{"GH": {"name": "Ghana", "regions": ["Ahafo", ...]}, ...}"""
    return json.loads(_PLACES_FILE.read_text(encoding="utf-8"))


def countries() -> list[tuple[str, str]]:
    return sorted(((code, c["name"]) for code, c in places().items()), key=lambda c: _simplify(c[1]))


def regions(country: str) -> list[str]:
    return places().get(country, {}).get("regions", [])


def country_name(code: str) -> str:
    return places().get(code, {}).get("name", code)


def place_label(church) -> str:
    parts = [church["town"], church["region"], country_name(church["country"])]
    return ", ".join(p for p in parts if p)


# ---------------------------------------------------------------------------
# Comparing names
# ---------------------------------------------------------------------------

def _simplify(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"['\u2019.]", "", text).replace("&", " and ")
    return " ".join(re.sub(r"[^\w]+", " ", text).split())


def name_key(name: str) -> str:
    return " ".join(w for w in _simplify(name).split() if w not in _SMALL_WORDS)


def _initials(key: str) -> str:
    return "".join(w[0] for w in key.split())


def likeness(a: str, b: str) -> float:
    """0 to 1 for two name_key() values. Knows that "ICGC" may be
    "International Central Gospel Church", and that "ICGC Calvary Temple"
    and "Calvary Temple" may be one place."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    a_words, b_words = set(a.split()), set(b.split())
    for short, long in ((a, b), (b, a)):
        first = short.split()[0]
        if len(first) >= 3 and _initials(long).startswith(first):
            return 0.9
        if len(short) >= 4 and f" {short} " in f" {long} ":
            return 0.9
    shared = len(a_words & b_words) / max(len(a_words), len(b_words))
    return max(difflib.SequenceMatcher(None, a, b).ratio(), shared)


# ---------------------------------------------------------------------------
# Reading churches
# ---------------------------------------------------------------------------

def get(church_id: int) -> dict | None:
    with database.get_connection() as conn:
        row = conn.execute("SELECT * FROM churches WHERE id = ?", (church_id,)).fetchone()
        return dict(row) if row else None


def find_similar(name: str, country: str, region: str = "", limit: int = 6, exclude_id: int | None = None) -> list[dict]:
    """Churches in this country that may be the one being typed, best first.
    A region only moves its own churches up: people do pick the wrong one."""
    key = name_key(name)
    if len(key) < 2:
        return []
    with database.get_connection() as conn:
        rows = conn.execute("SELECT * FROM churches WHERE country = ?", (country,)).fetchall()
    scored = []
    for row in rows:
        if row["id"] == exclude_id:
            continue
        score = likeness(key, row["name_key"])
        if row["name_key"].startswith(key):
            score = max(score, 0.95)
        if score >= _SIMILAR_ENOUGH:
            scored.append((score + (0.05 if region and row["region"] == region else 0), dict(row)))
    scored.sort(key=lambda s: (-s[0], s[1]["name"]))
    return [church for _, church in scored[:limit]]


def find_same(name: str, town: str, country: str) -> dict | None:
    """A church with this name in this town already."""
    key, town_key = name_key(name), _simplify(town)
    with database.get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM churches WHERE country = ? AND name_key = ?", (country, key)
        ).fetchall()
    return next((dict(r) for r in rows if _simplify(r["town"]) == town_key), None)


# ---------------------------------------------------------------------------
# Spotting the same church added twice
# ---------------------------------------------------------------------------

# Two churches in one town need less of a likeness to be worth a second look.
_SIMILAR_IN_SAME_TOWN = 0.6


def phone_key(phone: str) -> str:
    """The last nine digits, so 024 123 4567 and +233 24 123 4567 match."""
    return re.sub(r"\D", "", phone or "")[-9:]


def possible_duplicates() -> dict[int, list[dict]]:
    """For every church, the others it may be a copy of and why, for the site
    owner to check before approving it. Only ever a hint: churches do share
    names, and one photographer can work for several."""
    with database.get_connection() as conn:
        everyone = [dict(r) for r in conn.execute("SELECT * FROM churches ORDER BY id").fetchall()]
        folders: dict[int, set[str]] = {}
        for r in conn.execute(
            "SELECT church_id, drive_folder_id FROM church_drive_folders "
            "UNION SELECT church_id, parent_folder_id FROM drive_watches WHERE church_id IS NOT NULL"
        ).fetchall():
            folders.setdefault(r[0], set()).add(r[1])
        managers: dict[int, set[int]] = {}
        for r in conn.execute(
            "SELECT church_id, admin_account_id FROM church_members WHERE role = 'manager' AND status = 'approved'"
        ).fetchall():
            managers.setdefault(r[0], set()).add(r[1])

    found: dict[int, list[dict]] = {c["id"]: [] for c in everyone}
    for i, a in enumerate(everyone):
        for b in everyone[i + 1:]:
            reasons = []
            same_town = _simplify(a["town"]) == _simplify(b["town"])
            alike = likeness(a["name_key"], b["name_key"]) if a["country"] == b["country"] else 0
            if alike >= (_SIMILAR_IN_SAME_TOWN if same_town else _SIMILAR_ENOUGH):
                reasons.append("similar name in the same town" if same_town else "similar name")
            if len(phone_key(a["phone"])) == 9 and phone_key(a["phone"]) == phone_key(b["phone"]):
                reasons.append("same phone number")
            if folders.get(a["id"], set()) & folders.get(b["id"], set()):
                reasons.append("same Drive folder")
            if managers.get(a["id"], set()) & managers.get(b["id"], set()):
                reasons.append("same manager")
            if reasons:
                found[a["id"]].append({**b, "reasons": reasons})
                found[b["id"]].append({**a, "reasons": reasons})
    for others in found.values():
        others.sort(key=lambda c: -len(c["reasons"]))
    return found


def list_public(country: str = "", region: str = "", search: str = "") -> list[dict]:
    """Approved churches for guests, with how many public sets of photos
    each one has ready."""
    where, params = ["c.status = 'approved'"], []
    if country:
        where.append("c.country = ?")
        params.append(country)
    if region:
        where.append("c.region = ?")
        params.append(region)
    with database.get_connection() as conn:
        rows = conn.execute(
            f"""SELECT c.*,
              (SELECT COUNT(*) FROM programs p WHERE p.church_id = c.id
                 AND p.status = 'active' AND p.visibility = 'public')
              + (SELECT COUNT(*) FROM folders f WHERE f.church_id = c.id
                 AND f.status = 'processed' AND f.visibility = 'public') AS event_count
            FROM churches c WHERE {' AND '.join(where)}""",
            params,
        ).fetchall()
    found = [dict(r) for r in rows]
    key = name_key(search)
    if key:
        found = [
            c for c in found
            if key in c["name_key"] or key in _simplify(c["town"]) or likeness(key, c["name_key"]) >= _SIMILAR_ENOUGH
        ]
    return sorted(found, key=lambda c: (_simplify(c["name"]), _simplify(c["town"])))


def public_events(church_id: int | None) -> list[dict]:
    """Everything a guest may open on a church's page, newest first. With
    None: older public photos that don't belong to a church yet."""
    belongs = "church_id = ?" if church_id is not None else "church_id IS NULL"
    params = (church_id,) if church_id is not None else ()
    with database.get_connection() as conn:
        programs = conn.execute(
            f"SELECT * FROM programs WHERE {belongs} AND status = 'active' AND visibility = 'public'", params
        ).fetchall()
        folders = conn.execute(
            f"SELECT * FROM folders WHERE {belongs} AND visibility = 'public' "
            "AND status IN ('processed', 'processing', 'paused')", params
        ).fetchall()
    return [{**dict(p), "kind": "program"} for p in programs] + [{**dict(f), "kind": "folder"} for f in folders]


def search_events(country: str = "", region: str = "", search: str = "") -> list[dict]:
    """Public events at any approved church, for guests who know the event
    but not the church. Every word they typed has to appear in the event's
    name or date, or in its church's name or town. Ordinary church services
    are left out: those are found through the church."""
    place, params = "", []
    if country:
        place += " AND c.country = ?"
        params.append(country)
    if region:
        place += " AND c.region = ?"
        params.append(region)
    listed = f"e.visibility = 'public' AND (e.church_id IS NULL OR (c.status = 'approved'{place}))"
    found = []
    with database.get_connection() as conn:
        for kind, table, ready in (
            ("program", "programs", "e.status = 'active'"),
            ("folder", "folders", "e.status IN ('processed', 'processing', 'paused')"),
        ):
            rows = conn.execute(
                f"""SELECT e.*, c.name AS church_name, c.town AS church_town
                FROM {table} e LEFT JOIN churches c ON c.id = e.church_id
                WHERE {ready} AND {listed}""",
                params,
            ).fetchall()
            found += [{**dict(r), "kind": kind} for r in rows]
    words = _simplify(search).split()
    matches = []
    for event in found:
        name = event["name"] if event["kind"] == "program" else event["event_name"]
        if event["kind"] == "folder" and (not name or _simplify(name) == _simplify(SERVICE_NAME) or parse_date(name)):
            continue
        when = event["event_date"] or (event["created_at"][:10] if event["kind"] == "program" else "")
        text = _simplify(" ".join(filter(None, (
            name, format_timestamp_date(when), event["church_name"], event["church_town"],
        ))))
        if all(word in text for word in words):
            matches.append(event)
    return matches


def find_by_share_code(code: str) -> tuple[str, dict] | None:
    """("program" | "folder", row) for the code in a share link."""
    with database.get_connection() as conn:
        for kind, table in (("program", "programs"), ("folder", "folders")):
            row = conn.execute(f"SELECT * FROM {table} WHERE share_code = ?", (code,)).fetchone()
            if row:
                return kind, dict(row)
    return None


# ---------------------------------------------------------------------------
# Joining and running a church
# ---------------------------------------------------------------------------

def memberships(admin_id: int) -> list[dict]:
    """This person's churches, each with their role and whether they're in."""
    with database.get_connection() as conn:
        rows = conn.execute(
            """SELECT c.*, m.role, m.status AS member_status
            FROM church_members m JOIN churches c ON c.id = m.church_id
            WHERE m.admin_account_id = ? ORDER BY m.id""",
            (admin_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def joined(admin_id: int) -> list[dict]:
    return [c for c in memberships(admin_id) if c["member_status"] == "approved"]


def is_manager(church_id: int, admin_id: int) -> bool:
    with database.get_connection() as conn:
        return conn.execute(
            "SELECT 1 FROM church_members WHERE church_id = ? AND admin_account_id = ? "
            "AND role = 'manager' AND status = 'approved'",
            (church_id, admin_id),
        ).fetchone() is not None


def count_pending_by(admin_id: int) -> int:
    with database.get_connection() as conn:
        return conn.execute(
            "SELECT COUNT(*) AS n FROM churches WHERE created_by = ? AND status = 'pending'", (admin_id,)
        ).fetchone()["n"]


def create(name: str, town: str, region: str, country: str, phone: str, admin_id: int, approved: bool) -> int:
    """Add a church and make this person its manager."""
    with database.get_connection() as conn:
        church_id = conn.execute(
            "INSERT INTO churches (name, name_key, town, region, country, phone, status, created_by) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (name, name_key(name), town, region, country, phone, "approved" if approved else "pending", admin_id),
        ).lastrowid
        conn.execute(
            "INSERT INTO church_members (church_id, admin_account_id, role, status) VALUES (?, ?, 'manager', 'approved')",
            (church_id, admin_id),
        )
        _adopt_unassigned(conn, church_id, admin_id)
        conn.commit()
        return church_id


def update(church_id: int, name: str, town: str, region: str, country: str, phone: str) -> None:
    with database.get_connection() as conn:
        conn.execute(
            "UPDATE churches SET name = ?, name_key = ?, town = ?, region = ?, country = ?, phone = ? WHERE id = ?",
            (name, name_key(name), town, region, country, phone, church_id),
        )
        conn.commit()


def set_logo(church_id: int, logo_key: str | None) -> None:
    with database.get_connection() as conn:
        conn.execute("UPDATE churches SET logo_key = ? WHERE id = ?", (logo_key, church_id))
        conn.commit()


def set_colour(church_id: int, colour: str | None) -> None:
    with database.get_connection() as conn:
        conn.execute("UPDATE churches SET brand_colour = ? WHERE id = ?", (colour, church_id))
        conn.commit()


def ask_to_join(church_id: int, admin_id: int) -> None:
    """Ask a church's managers for access. Asking twice changes nothing."""
    with database.get_connection() as conn:
        conn.execute(
            "INSERT INTO church_members (church_id, admin_account_id) VALUES (?, ?) "
            "ON CONFLICT (church_id, admin_account_id) DO NOTHING",
            (church_id, admin_id),
        )
        conn.commit()


def members(church_id: int) -> list[dict]:
    with database.get_connection() as conn:
        rows = conn.execute(
            """SELECT m.id, m.role, m.status, m.admin_account_id, a.email, a.display_name
            FROM church_members m JOIN admin_accounts a ON a.id = m.admin_account_id
            WHERE m.church_id = ? ORDER BY m.id""",
            (church_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def approve_member(church_id: int, member_id: int) -> bool:
    with database.get_connection() as conn:
        row = conn.execute(
            "SELECT admin_account_id FROM church_members WHERE id = ? AND church_id = ? AND status = 'pending'",
            (member_id, church_id),
        ).fetchone()
        if row is None:
            return False
        conn.execute("UPDATE church_members SET status = 'approved' WHERE id = ?", (member_id,))
        _adopt_unassigned(conn, church_id, row["admin_account_id"])
        conn.commit()
        return True


def remove_member(church_id: int, member_id: int) -> bool:
    """Decline a request or remove someone. Managers can't be removed, so a
    church always keeps someone in charge."""
    with database.get_connection() as conn:
        conn.execute(
            "UPDATE drive_watches SET enabled = 0 WHERE church_id = ? AND admin_account_id = "
            "(SELECT admin_account_id FROM church_members WHERE id = ? AND church_id = ? AND role <> 'manager')",
            (church_id, member_id, church_id),
        )
        removed = conn.execute(
            "DELETE FROM church_members WHERE id = ? AND church_id = ? AND role <> 'manager'",
            (member_id, church_id),
        ).rowcount
        conn.commit()
        return removed > 0


def _adopt_unassigned(conn, church_id: int, admin_id: int) -> None:
    """Photos shared before churches existed move into this person's first one."""
    for table in ("programs", "folders", "drive_watches"):
        conn.execute(
            f"UPDATE {table} SET church_id = ? WHERE admin_account_id = ? AND church_id IS NULL",
            (church_id, admin_id),
        )
    # Their free places move with them, but not those of events long deleted.
    conn.execute(
        "UPDATE event_uses SET church_id = ? WHERE admin_account_id = ? AND church_id IS NULL AND ("
        "(kind = 'program' AND event_id IN (SELECT id FROM programs WHERE church_id = ?)) OR "
        "(kind = 'folder' AND event_id IN (SELECT id FROM folders WHERE church_id = ?)))",
        (church_id, admin_id, church_id, church_id),
    )
    conn.execute(
        "INSERT INTO church_drive_folders (church_id, drive_folder_id) "
        "SELECT church_id, drive_folder_id FROM folders WHERE church_id = ? "
        "ON CONFLICT (church_id, drive_folder_id) DO NOTHING",
        (church_id,),
    )


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

def events_on(church_id: int, event_date: str) -> list[dict]:
    """Every event and service a church already has on one date."""
    found = []
    with database.get_connection() as conn:
        for kind, table, title in (("program", "programs", "name"), ("folder", "folders", "event_name")):
            rows = conn.execute(
                f"""SELECT t.id, t.admin_account_id, t.{title} AS name, a.email
                FROM {table} t LEFT JOIN admin_accounts a ON a.id = t.admin_account_id
                WHERE t.church_id = ? AND t.event_date = ?""",
                (church_id, event_date),
            ).fetchall()
            found += [{**dict(r), "kind": kind} for r in rows]
    return found


def find_same_event(church_id: int, name: str, event_date: str) -> dict | None:
    key = name_key(name)
    return next(
        (e for e in events_on(church_id, event_date) if likeness(key, name_key(e["name"])) >= 0.8), None
    )


def count_recent_events(admin_id: int) -> int:
    """Events and folders this person added in the last 30 days."""
    from datetime import datetime, timedelta, timezone

    since = (datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%d %H:%M:%S")
    with database.get_connection() as conn:
        return conn.execute(
            """SELECT (SELECT COUNT(*) FROM programs WHERE admin_account_id = ? AND created_at >= ?)
                 + (SELECT COUNT(*) FROM folders WHERE admin_account_id = ? AND date_added >= ?) AS n""",
            (admin_id, since, admin_id, since),
        ).fetchone()["n"]


def update_event(kind: str, event_id: int, name: str, event_date: str, visibility: str, label: str = "") -> None:
    with database.get_connection() as conn:
        if kind == "program":
            conn.execute(
                "UPDATE programs SET name = ?, event_date = ?, visibility = ? WHERE id = ?",
                (name, event_date, visibility, event_id),
            )
        else:
            conn.execute(
                "UPDATE folders SET event_name = ?, event_date = ?, visibility = ?, label = ? WHERE id = ?",
                (name, event_date, visibility, label, event_id),
            )
        conn.commit()


# ---------------------------------------------------------------------------
# For the site owner only
# ---------------------------------------------------------------------------

def list_all(country: str = "", region: str = "") -> list[dict]:
    """Every church with its totals and managers; waiting ones first."""
    where, params = ["1 = 1"], []
    if country:
        where.append("c.country = ?")
        params.append(country)
    if region:
        where.append("c.region = ?")
        params.append(region)
    with database.get_connection() as conn:
        rows = [dict(r) for r in conn.execute(
            f"""SELECT c.*,
              (SELECT COUNT(*) FROM programs p WHERE p.church_id = c.id) AS program_count,
              (SELECT COUNT(*) FROM folders f WHERE f.church_id = c.id) AS folder_count,
              (SELECT COUNT(*) FROM photos ph WHERE ph.program_id IN (SELECT id FROM programs WHERE church_id = c.id)
                 OR ph.folder_id IN (SELECT id FROM folders WHERE church_id = c.id)) AS photo_count
            FROM churches c WHERE {' AND '.join(where)}
            ORDER BY CASE c.status WHEN 'pending' THEN 0 ELSE 1 END, c.name""",
            params,
        ).fetchall()]
        managers: dict[int, list[str]] = {}
        for m in conn.execute(
            """SELECT m.church_id, a.email FROM church_members m
            JOIN admin_accounts a ON a.id = m.admin_account_id
            WHERE m.role = 'manager' AND m.status = 'approved' ORDER BY m.id"""
        ).fetchall():
            managers.setdefault(m["church_id"], []).append(m["email"])
    for row in rows:
        row["managers"] = managers.get(row["id"], [])
    return rows


def count_waiting() -> int:
    with database.get_connection() as conn:
        return conn.execute("SELECT COUNT(*) AS n FROM churches WHERE status = 'pending'").fetchone()["n"]


def approve(church_id: int) -> None:
    with database.get_connection() as conn:
        conn.execute("UPDATE churches SET status = 'approved' WHERE id = ?", (church_id,))
        conn.commit()


def merge(from_id: int, into_id: int) -> None:
    """Move everything from one church into another, then remove the first.
    Its people keep their access; they become managers only if the church
    they're moving to has none."""
    with database.get_connection() as conn:
        for table in ("programs", "folders", "drive_watches", "event_uses", "payments"):
            conn.execute(f"UPDATE {table} SET church_id = ? WHERE church_id = ?", (into_id, from_id))
        conn.execute(
            "INSERT INTO church_drive_folders (church_id, drive_folder_id) "
            "SELECT CAST(? AS INTEGER), drive_folder_id FROM church_drive_folders WHERE church_id = ? "
            "ON CONFLICT (church_id, drive_folder_id) DO NOTHING",
            (into_id, from_id),
        )
        conn.execute("DELETE FROM church_drive_folders WHERE church_id = ?", (from_id,))
        # Whichever plan lasts longer carries on.
        plans = conn.execute("SELECT paid_until FROM churches WHERE id IN (?, ?)", (from_id, into_id)).fetchall()
        conn.execute(
            "UPDATE churches SET paid_until = ? WHERE id = ?",
            (max((p["paid_until"] for p in plans if p["paid_until"]), default=None), into_id),
        )
        has_manager = conn.execute(
            "SELECT 1 FROM church_members WHERE church_id = ? AND role = 'manager' AND status = 'approved'",
            (into_id,),
        ).fetchone() is not None
        for m in conn.execute("SELECT * FROM church_members WHERE church_id = ?", (from_id,)).fetchall():
            role = "member" if has_manager else m["role"]
            already = conn.execute(
                "SELECT id, status FROM church_members WHERE church_id = ? AND admin_account_id = ?",
                (into_id, m["admin_account_id"]),
            ).fetchone()
            if already is None:
                conn.execute(
                    "INSERT INTO church_members (church_id, admin_account_id, role, status) VALUES (?, ?, ?, ?)",
                    (into_id, m["admin_account_id"], role, m["status"]),
                )
            elif m["status"] == "approved" and (already["status"] != "approved" or role == "manager"):
                conn.execute(
                    "UPDATE church_members SET status = 'approved', role = ? WHERE id = ?", (role, already["id"])
                )
        conn.execute("DELETE FROM church_members WHERE church_id = ?", (from_id,))
        conn.execute("DELETE FROM churches WHERE id = ?", (from_id,))
        conn.commit()


def contents(church_id: int) -> tuple[list[dict], list[dict]]:
    """(programs, folders) belonging to a church, whoever added them."""
    with database.get_connection() as conn:
        programs = conn.execute("SELECT * FROM programs WHERE church_id = ?", (church_id,)).fetchall()
        folders = conn.execute("SELECT * FROM folders WHERE church_id = ?", (church_id,)).fetchall()
        return [dict(p) for p in programs], [dict(f) for f in folders]


def delete_empty(church_id: int) -> None:
    """Remove a church whose events and folders have already been deleted."""
    with database.get_connection() as conn:
        conn.execute("DELETE FROM drive_watches WHERE church_id = ?", (church_id,))
        conn.execute("DELETE FROM church_drive_folders WHERE church_id = ?", (church_id,))
        for table in ("event_uses", "payments"):
            conn.execute(f"UPDATE {table} SET church_id = NULL WHERE church_id = ?", (church_id,))
        conn.execute("DELETE FROM church_members WHERE church_id = ?", (church_id,))
        conn.execute("DELETE FROM churches WHERE id = ?", (church_id,))
        conn.commit()


# ---------------------------------------------------------------------------
# Photos guests asked to have removed
# ---------------------------------------------------------------------------

def hide_photo(file_id: str) -> int | None:
    """Hide a photo from every guest and tell its organiser. Returns the
    organiser's account id, or None if the photo is gone or already hidden."""
    with database.get_connection() as conn:
        photo = conn.execute(
            """SELECT ph.id, ph.hidden, COALESCE(p.admin_account_id, f.admin_account_id) AS admin_id
            FROM photos ph LEFT JOIN programs p ON p.id = ph.program_id
            LEFT JOIN folders f ON f.id = ph.folder_id WHERE ph.drive_file_id = ?""",
            (file_id,),
        ).fetchone()
        if photo is None or photo["hidden"]:
            return None
        conn.execute("UPDATE photos SET hidden = 1 WHERE id = ?", (photo["id"],))
        conn.execute("INSERT INTO removal_requests (photo_id) VALUES (?)", (photo["id"],))
        conn.commit()
        return photo["admin_id"]


def hidden_files(file_ids: list[str]) -> set[str]:
    if not file_ids:
        return set()
    marks = ",".join("?" for _ in file_ids)
    with database.get_connection() as conn:
        rows = conn.execute(
            f"SELECT drive_file_id FROM photos WHERE hidden = 1 AND drive_file_id IN ({marks})", file_ids
        ).fetchall()
        return {r[0] for r in rows}


_OPEN_REQUESTS = """
    FROM removal_requests r JOIN photos ph ON ph.id = r.photo_id
    LEFT JOIN programs p ON p.id = ph.program_id LEFT JOIN folders f ON f.id = ph.folder_id
    WHERE r.status = 'open' AND COALESCE(p.admin_account_id, f.admin_account_id) = ?
"""


def removal_requests(admin_id: int) -> list[dict]:
    with database.get_connection() as conn:
        rows = conn.execute(
            f"SELECT r.id, r.created_at, r.photo_id, ph.storage_key, ph.drive_file_id, ph.program_id, "
            f"COALESCE(p.name, f.label) AS event_name {_OPEN_REQUESTS} ORDER BY r.id",
            (admin_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def count_removal_requests(admin_id: int) -> int:
    with database.get_connection() as conn:
        return conn.execute(f"SELECT COUNT(*) AS n {_OPEN_REQUESTS}", (admin_id,)).fetchone()["n"]


def restore_photo(photo_id: int) -> None:
    with database.get_connection() as conn:
        conn.execute("UPDATE photos SET hidden = 0 WHERE id = ?", (photo_id,))
        conn.execute("UPDATE removal_requests SET status = 'restored' WHERE photo_id = ? AND status = 'open'", (photo_id,))
        conn.commit()


def remove_photo(photo_id: int) -> None:
    """Take a photo down for good. An uploaded photo's row goes too. A Drive
    photo keeps a hidden, faceless row, or the next update would add it again."""
    with database.get_connection() as conn:
        photo = conn.execute("SELECT program_id FROM photos WHERE id = ?", (photo_id,)).fetchone()
        if photo is None:
            return
        database._delete_faces(conn, "SELECT id FROM photos WHERE id = ?", (photo_id,))
        if photo["program_id"] is not None:
            conn.execute("DELETE FROM removal_requests WHERE photo_id = ?", (photo_id,))
            conn.execute("DELETE FROM photos WHERE id = ?", (photo_id,))
            conn.execute("UPDATE programs SET photo_count = photo_count - 1 WHERE id = ?", (photo["program_id"],))
        else:
            conn.execute(
                "UPDATE removal_requests SET status = 'removed' WHERE photo_id = ? AND status = 'open'", (photo_id,)
            )
        conn.commit()


# ---------------------------------------------------------------------------
# Automatic updates
# ---------------------------------------------------------------------------

def get_watch(admin_id: int) -> dict | None:
    with database.get_connection() as conn:
        row = conn.execute("SELECT * FROM drive_watches WHERE admin_account_id = ?", (admin_id,)).fetchone()
        return dict(row) if row else None


def enabled_watches() -> list[dict]:
    with database.get_connection() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM drive_watches WHERE enabled = 1 ORDER BY id").fetchall()]


def save_watch(admin_id: int, church_id: int | None, parent_folder_id: str, visibility: str) -> None:
    """Turn automatic updates on, or change what they watch."""
    with database.get_connection() as conn:
        conn.execute(
            """INSERT INTO drive_watches (admin_account_id, church_id, parent_folder_id, visibility)
            VALUES (?, ?, ?, ?)
            ON CONFLICT (admin_account_id) DO UPDATE SET church_id = excluded.church_id,
              parent_folder_id = excluded.parent_folder_id, visibility = excluded.visibility,
              enabled = 1, last_checked = NULL, last_error = NULL""",
            (admin_id, church_id, parent_folder_id, visibility),
        )
        conn.commit()


def set_watch_enabled(admin_id: int, enabled: bool) -> None:
    with database.get_connection() as conn:
        conn.execute("UPDATE drive_watches SET enabled = ? WHERE admin_account_id = ?", (int(enabled), admin_id))
        conn.commit()


def record_watch_check(watch_id: int, error: str | None) -> None:
    with database.get_connection() as conn:
        conn.execute(
            "UPDATE drive_watches SET last_checked = datetime('now'), last_error = ? WHERE id = ?", (error, watch_id)
        )
        conn.commit()
