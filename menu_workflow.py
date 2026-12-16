import hashlib
import hmac
import secrets
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


WORKSPACE_DIR = Path(__file__).resolve().parent
DATA_DIR = WORKSPACE_DIR / "data"
DATABASE_PATH = DATA_DIR / "menu_workflow.sqlite3"
IMAGES_DIR = DATA_DIR / "images"
PASSWORD_ITERATIONS = 600_000


def _connect():
    connection = sqlite3.connect(DATABASE_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (IMAGES_DIR / "requests").mkdir(parents=True, exist_ok=True)
    (IMAGES_DIR / "versions").mkdir(parents=True, exist_ok=True)
    (IMAGES_DIR / "staff_saves").mkdir(parents=True, exist_ok=True)

    with closing(_connect()) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                password_iterations INTEGER NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('staff', 'manager')),
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS menu_versions (
                id INTEGER PRIMARY KEY,
                image_path TEXT NOT NULL,
                source_request_id INTEGER NOT NULL UNIQUE,
                approved_by INTEGER NOT NULL REFERENCES users(id),
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS current_menu (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                version_id INTEGER REFERENCES menu_versions(id)
            );

            CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY,
                requester_id INTEGER NOT NULL REFERENCES users(id),
                base_version_id INTEGER REFERENCES menu_versions(id),
                old_image_path TEXT,
                new_image_path TEXT NOT NULL,
                commands TEXT NOT NULL,
                interpreted_rules TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'approved', 'rejected', 'stale')),
                reviewed_by INTEGER REFERENCES users(id),
                reason TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                quota_request INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS staff_edit_quota (
                staff_id INTEGER PRIMARY KEY REFERENCES users(id),
                free_saves_used INTEGER NOT NULL DEFAULT 0
                    CHECK (free_saves_used BETWEEN 0 AND 3),
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS staff_edits (
                id INTEGER PRIMARY KEY,
                staff_id INTEGER NOT NULL REFERENCES users(id),
                base_version_id INTEGER,
                image_path TEXT NOT NULL,
                commands TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS flagged_submissions (
                id INTEGER PRIMARY KEY,
                requester_id INTEGER NOT NULL REFERENCES users(id),
                base_version_id INTEGER,
                image_sha256 TEXT NOT NULL,
                commands TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_at TEXT NOT NULL,
                closed_by INTEGER REFERENCES users(id),
                manager_note TEXT,
                closed_at TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_requests_status_created
            ON requests(status, created_at);
            CREATE INDEX IF NOT EXISTS idx_requests_owner_created
            ON requests(requester_id, created_at);

            INSERT OR IGNORE INTO current_menu(singleton, version_id)
            VALUES (1, NULL);
            """
        )
        request_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(requests)")
        }
        if "quota_request" not in request_columns:
            connection.execute(
                "ALTER TABLE requests ADD COLUMN quota_request INTEGER NOT NULL DEFAULT 0"
            )
        connection.commit()


def create_user(username, password, role):
    username = username.strip()
    if not username:
        raise ValueError("Username cannot be empty.")
    if role not in {"staff", "manager"}:
        raise ValueError("Role must be staff or manager.")

    salt, password_hash, iterations = _new_password_hash(password)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    init_db()
    with closing(_connect()) as connection:
        try:
            cursor = connection.execute(
                """
                INSERT INTO users(
                    username, password_salt, password_hash,
                    password_iterations, role, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    username,
                    salt,
                    password_hash,
                    iterations,
                    role,
                    now,
                ),
            )
            connection.commit()
        except sqlite3.IntegrityError as exc:
            connection.rollback()
            raise ValueError("That username already exists.") from exc
        return cursor.lastrowid


def create_initial_users(
    manager_username,
    manager_password,
    staff_username,
    staff_password,
):
    accounts = (
        (manager_username, manager_password, "manager"),
        (staff_username, staff_password, "staff"),
    )
    normalized_usernames = []
    password_hashes = []
    for username, password, role in accounts:
        if not isinstance(username, str) or not username.strip():
            raise ValueError(f"The initial {role} username cannot be empty.")
        if not isinstance(password, str):
            raise ValueError(f"The initial {role} password is required.")
        normalized_usernames.append(username.strip())
        password_hashes.append(_new_password_hash(password))

    if normalized_usernames[0].casefold() == normalized_usernames[1].casefold():
        raise ValueError("The initial staff and manager usernames must be different.")

    init_db()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(_connect()) as connection:
        connection.execute("BEGIN IMMEDIATE")
        existing_users = connection.execute(
            "SELECT COUNT(*) AS count FROM users"
        ).fetchone()["count"]
        if existing_users:
            connection.rollback()
            return False

        try:
            for (username, _password, role), (salt, password_hash, iterations) in zip(
                accounts,
                password_hashes,
            ):
                connection.execute(
                    """
                    INSERT INTO users(
                        username, password_salt, password_hash,
                        password_iterations, role, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        username.strip(),
                        salt,
                        password_hash,
                        iterations,
                        role,
                        now,
                    ),
                )
            connection.commit()
        except sqlite3.IntegrityError as exc:
            connection.rollback()
            raise ValueError("Could not create the initial accounts.") from exc
    return True


def _new_password_hash(password):
    if len(password) < 12:
        raise ValueError("Passwords must be at least 12 characters.")
    salt = secrets.token_bytes(16)
    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PASSWORD_ITERATIONS,
    )
    return salt.hex(), password_hash.hex(), PASSWORD_ITERATIONS


def _password_matches(password, user):
    candidate_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(user["password_salt"]),
        user["password_iterations"],
    ).hex()
    return hmac.compare_digest(candidate_hash, user["password_hash"])


def authenticate(username, password):
    with closing(_connect()) as connection:
        user = connection.execute(
            """
            SELECT id, username, password_salt, password_hash,
                   password_iterations, role
            FROM users
            WHERE username = ? COLLATE NOCASE
            """,
            (username.strip(),),
        ).fetchone()

    if user is None:
        return None
    if not _password_matches(password, user):
        return None
    return {
        "id": user["id"],
        "username": user["username"],
        "role": user["role"],
    }


def change_password(user_id, current_password, new_password):
    salt, password_hash, iterations = _new_password_hash(new_password)
    with closing(_connect()) as connection:
        connection.execute("BEGIN IMMEDIATE")
        user = connection.execute(
            """
            SELECT password_salt, password_hash, password_iterations
            FROM users WHERE id = ?
            """,
            (user_id,),
        ).fetchone()
        if user is None or not _password_matches(current_password, user):
            connection.rollback()
            raise ValueError("Current password is incorrect.")
        connection.execute(
            """
            UPDATE users
            SET password_salt = ?, password_hash = ?, password_iterations = ?
            WHERE id = ?
            """,
            (salt, password_hash, iterations, user_id),
        )
        connection.commit()


def get_users(manager_id):
    with closing(_connect()) as connection:
        manager = connection.execute(
            "SELECT role FROM users WHERE id = ?",
            (manager_id,),
        ).fetchone()
        if manager is None or manager["role"] != "manager":
            raise PermissionError("Only managers can manage user accounts.")
        users = connection.execute(
            "SELECT id, username, role FROM users ORDER BY username COLLATE NOCASE"
        ).fetchall()
    return [dict(user) for user in users]


def reset_user_password(manager_id, manager_password, target_user_id, new_password):
    salt, password_hash, iterations = _new_password_hash(new_password)
    with closing(_connect()) as connection:
        connection.execute("BEGIN IMMEDIATE")
        manager = connection.execute(
            """
            SELECT role, password_salt, password_hash, password_iterations
            FROM users WHERE id = ?
            """,
            (manager_id,),
        ).fetchone()
        if (
            manager is None
            or manager["role"] != "manager"
            or not _password_matches(manager_password, manager)
        ):
            connection.rollback()
            raise ValueError("Manager password is incorrect.")
        if target_user_id == manager_id:
            connection.rollback()
            raise ValueError("Use Password & Account to change your own password.")
        target = connection.execute(
            "SELECT id FROM users WHERE id = ?",
            (target_user_id,),
        ).fetchone()
        if target is None:
            connection.rollback()
            raise ValueError("That user account no longer exists.")
        connection.execute(
            """
            UPDATE users
            SET password_salt = ?, password_hash = ?, password_iterations = ?
            WHERE id = ?
            """,
            (salt, password_hash, iterations, target_user_id),
        )
        connection.commit()


def user_count():
    with closing(_connect()) as connection:
        row = connection.execute("SELECT COUNT(*) AS count FROM users").fetchone()
        return row["count"]


def _safe_image_path(relative_path):
    if not relative_path:
        return None
    path = (WORKSPACE_DIR / relative_path).resolve()
    image_root = IMAGES_DIR.resolve()
    if path != image_root and image_root not in path.parents:
        raise ValueError("Image path is outside the workspace image folder.")
    return path


def image_file(relative_path):
    path = _safe_image_path(relative_path)
    if path is None:
        raise ValueError("An image path is required.")
    return path


def _save_image(category, image_bytes):
    if category not in {"requests", "versions", "staff_saves"}:
        raise ValueError("Unknown image category.")
    directory = IMAGES_DIR / category
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{uuid.uuid4().hex}.png"
    path.write_bytes(image_bytes)
    return path.relative_to(WORKSPACE_DIR).as_posix()


def get_current_menu():
    with closing(_connect()) as connection:
        row = connection.execute(
            """
            SELECT v.id, v.image_path, v.created_at, u.username AS approved_by
            FROM current_menu c
            LEFT JOIN menu_versions v ON v.id = c.version_id
            LEFT JOIN users u ON u.id = v.approved_by
            WHERE c.singleton = 1
            """
        ).fetchone()
    if row is None or row["id"] is None:
        return None
    return dict(row)


def get_version_history():
    with closing(_connect()) as connection:
        rows = connection.execute(
            """
            SELECT v.id, v.image_path, v.created_at, u.username AS approved_by
            FROM menu_versions v
            JOIN users u ON u.id = v.approved_by
            ORDER BY v.id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_user_requests(user_id):
    with closing(_connect()) as connection:
        rows = connection.execute(
            """
            SELECT id, base_version_id, old_image_path, new_image_path,
                   commands, interpreted_rules, status, reason, created_at
            FROM requests
            WHERE requester_id = ?
            ORDER BY id DESC
            """,
            (user_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_pending_requests():
    with closing(_connect()) as connection:
        rows = connection.execute(
            """
            SELECT r.id, r.base_version_id, r.old_image_path, r.new_image_path,
                   r.commands, r.interpreted_rules, r.created_at, r.quota_request,
                   u.username AS requester
            FROM requests r
            JOIN users u ON u.id = r.requester_id
            WHERE r.status = 'pending'
            ORDER BY r.created_at, r.id
            """
        ).fetchall()
    return [dict(row) for row in rows]


def create_flagged_submission(
    requester_id,
    base_version_id,
    image_sha256,
    commands,
    reason,
):
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(_connect()) as connection:
        cursor = connection.execute(
            """
            INSERT INTO flagged_submissions(
                requester_id, base_version_id, image_sha256, commands, reason,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (requester_id, base_version_id, image_sha256, commands, reason, now),
        )
        connection.commit()
        return cursor.lastrowid


def get_flagged_submissions():
    with closing(_connect()) as connection:
        rows = connection.execute(
            """
            SELECT f.id, f.base_version_id, f.image_sha256, f.commands, f.reason,
                   f.created_at, u.username AS requester
            FROM flagged_submissions f
            JOIN users u ON u.id = f.requester_id
            WHERE f.closed_at IS NULL
            ORDER BY f.created_at, f.id
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_user_flagged_submissions(user_id):
    with closing(_connect()) as connection:
        rows = connection.execute(
            """
            SELECT id, base_version_id, image_sha256, commands, reason,
                   created_at, manager_note, closed_at
            FROM flagged_submissions
            WHERE requester_id = ?
            ORDER BY id DESC
            """,
            (user_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_staff_edit_status(staff_id):
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(_connect()) as connection:
        staff = connection.execute(
            "SELECT role FROM users WHERE id = ?",
            (staff_id,),
        ).fetchone()
        if staff is None or staff["role"] != "staff":
            raise PermissionError("Only staff accounts have private edit quotas.")

        connection.execute(
            """
            INSERT OR IGNORE INTO staff_edit_quota(staff_id, free_saves_used, updated_at)
            VALUES (?, 0, ?)
            """,
            (staff_id, now),
        )
        row = connection.execute(
            "SELECT free_saves_used FROM staff_edit_quota WHERE staff_id = ?",
            (staff_id,),
        ).fetchone()
        pending = connection.execute(
            """
            SELECT id FROM requests
            WHERE requester_id = ? AND quota_request = 1 AND status = 'pending'
            ORDER BY id DESC LIMIT 1
            """,
            (staff_id,),
        ).fetchone()
        connection.commit()

    used = row["free_saves_used"]
    return {
        "free_saves_used": used,
        "free_saves_remaining": 3 - used,
        "pending_request_id": pending["id"] if pending else None,
    }


def save_staff_edit(staff_id, base_version_id, image_bytes, commands):
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    connection = _connect()
    image_path = None
    committed = False
    try:
        connection.execute("BEGIN IMMEDIATE")
        staff = connection.execute(
            "SELECT role FROM users WHERE id = ?",
            (staff_id,),
        ).fetchone()
        if staff is None or staff["role"] != "staff":
            raise PermissionError("Only staff accounts can save private edits.")

        connection.execute(
            """
            INSERT OR IGNORE INTO staff_edit_quota(staff_id, free_saves_used, updated_at)
            VALUES (?, 0, ?)
            """,
            (staff_id, now),
        )
        quota = connection.execute(
            "SELECT free_saves_used FROM staff_edit_quota WHERE staff_id = ?",
            (staff_id,),
        ).fetchone()
        if quota["free_saves_used"] >= 3:
            raise ValueError(
                "Your three private saves are used. Submit this edit for manager approval."
            )

        pending = connection.execute(
            """
            SELECT id FROM requests
            WHERE requester_id = ? AND quota_request = 1 AND status = 'pending'
            LIMIT 1
            """,
            (staff_id,),
        ).fetchone()
        if pending:
            raise ValueError(
                "A manager request is already pending. Wait for the manager's decision."
            )

        image_path = _save_image("staff_saves", image_bytes)
        cursor = connection.execute(
            """
            INSERT INTO staff_edits(
                staff_id, base_version_id, image_path, commands, created_at
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (staff_id, base_version_id, image_path, commands, now),
        )
        used = quota["free_saves_used"] + 1
        connection.execute(
            """
            UPDATE staff_edit_quota
            SET free_saves_used = ?, updated_at = ?
            WHERE staff_id = ?
            """,
            (used, now, staff_id),
        )
        connection.commit()
        committed = True
        return {
            "id": cursor.lastrowid,
            "image_path": image_path,
            "created_at": now,
            "free_saves_used": used,
        }
    finally:
        connection.close()
        if not committed and image_path:
            path = _safe_image_path(image_path)
            if path and path.is_file():
                path.unlink()


def get_user_staff_edits(staff_id):
    with closing(_connect()) as connection:
        rows = connection.execute(
            """
            SELECT id, base_version_id, image_path, commands, created_at
            FROM staff_edits
            WHERE staff_id = ?
            ORDER BY id DESC
            """,
            (staff_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def close_flagged_submission(flag_id, manager_id, manager_note=""):
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(_connect()) as connection:
        manager = connection.execute(
            "SELECT role FROM users WHERE id = ?",
            (manager_id,),
        ).fetchone()
        if manager is None or manager["role"] != "manager":
            raise PermissionError("Only a manager can close a flagged submission.")

        cursor = connection.execute(
            """
            UPDATE flagged_submissions
            SET closed_by = ?, manager_note = ?, closed_at = ?
            WHERE id = ? AND closed_at IS NULL
            """,
            (manager_id, manager_note.strip() or None, now, flag_id),
        )
        connection.commit()
        return cursor.rowcount == 1


def create_request(
    requester_id,
    base_version_id,
    old_image_bytes,
    new_image_bytes,
    commands,
    interpreted_rules,
    quota_request=False,
):
    old_path = _save_image("requests", old_image_bytes) if old_image_bytes else None
    new_path = _save_image("requests", new_image_bytes)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    with closing(_connect()) as connection:
        try:
            if quota_request:
                connection.execute("BEGIN IMMEDIATE")
                staff = connection.execute(
                    "SELECT role FROM users WHERE id = ?",
                    (requester_id,),
                ).fetchone()
                quota = connection.execute(
                    "SELECT free_saves_used FROM staff_edit_quota WHERE staff_id = ?",
                    (requester_id,),
                ).fetchone()
                if staff is None or staff["role"] != "staff":
                    raise PermissionError("Only staff can submit a quota request.")
                if quota is None or quota["free_saves_used"] < 3:
                    raise ValueError(
                        "A manager request is available after three private saves."
                    )
                pending = connection.execute(
                    """
                    SELECT id FROM requests
                    WHERE requester_id = ? AND quota_request = 1 AND status = 'pending'
                    LIMIT 1
                    """,
                    (requester_id,),
                ).fetchone()
                if pending:
                    raise ValueError(
                        "A manager request is already pending for this staff account."
                    )

            cursor = connection.execute(
                """
                INSERT INTO requests(
                    requester_id, base_version_id, old_image_path, new_image_path,
                    commands, interpreted_rules, status, created_at, updated_at,
                    quota_request
                )
                VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)
                """,
                (
                    requester_id,
                    base_version_id,
                    old_path,
                    new_path,
                    commands,
                    interpreted_rules,
                    now,
                    now,
                    int(quota_request),
                ),
            )
            connection.commit()
        except (sqlite3.Error, PermissionError, ValueError):
            connection.rollback()
            for path in (old_path, new_path):
                image_path = _safe_image_path(path)
                if image_path and image_path.exists():
                    image_path.unlink()
            raise
        return cursor.lastrowid


def review_request(request_id, manager_id, decision, reason=""):
    if decision not in {"approve", "reject"}:
        raise ValueError("Decision must be approve or reject.")

    connection = _connect()
    version_path = None
    try:
        connection.execute("BEGIN IMMEDIATE")
        request = connection.execute(
            "SELECT * FROM requests WHERE id = ? AND status = 'pending'",
            (request_id,),
        ).fetchone()
        if request is None:
            connection.rollback()
            return "not_pending"

        if decision == "reject":
            connection.execute(
                """
                UPDATE requests
                SET status = 'rejected', reviewed_by = ?, reason = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    manager_id,
                    reason.strip() or None,
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    request_id,
                ),
            )
            connection.commit()
            return "rejected"

        current = connection.execute(
            "SELECT version_id FROM current_menu WHERE singleton = 1"
        ).fetchone()
        current_version_id = current["version_id"] if current else None
        if current_version_id != request["base_version_id"]:
            connection.execute(
                """
                UPDATE requests
                SET status = 'stale', reviewed_by = ?,
                    reason = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    manager_id,
                    "Current menu changed after submission. Please resubmit."
                    + (f" Manager note: {reason.strip()}" if reason.strip() else ""),
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    request_id,
                ),
            )
            connection.commit()
            return "stale"

        request_image = _safe_image_path(request["new_image_path"])
        if request_image is None or not request_image.is_file():
            raise FileNotFoundError("The submitted request image is missing.")
        version_path = IMAGES_DIR / "versions" / f"{uuid.uuid4().hex}.png"
        version_path.write_bytes(request_image.read_bytes())
        relative_version_path = version_path.relative_to(WORKSPACE_DIR).as_posix()
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        cursor = connection.execute(
            """
            INSERT INTO menu_versions(image_path, source_request_id, approved_by, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (relative_version_path, request_id, manager_id, now),
        )
        version_id = cursor.lastrowid
        connection.execute(
            "UPDATE current_menu SET version_id = ? WHERE singleton = 1",
            (version_id,),
        )
        connection.execute(
            """
            UPDATE requests
            SET status = 'approved', reviewed_by = ?, reason = ?, updated_at = ?
            WHERE id = ?
            """,
            (manager_id, reason.strip() or None, now, request_id),
        )
        if request["quota_request"]:
            connection.execute(
                """
                INSERT OR IGNORE INTO staff_edit_quota(
                    staff_id, free_saves_used, updated_at
                )
                VALUES (?, 0, ?)
                """,
                (request["requester_id"], now),
            )
            connection.execute(
                """
                UPDATE staff_edit_quota
                SET free_saves_used = 0, updated_at = ?
                WHERE staff_id = ?
                """,
                (now, request["requester_id"]),
            )
        connection.commit()
        return "approved"
    except (OSError, sqlite3.Error, ValueError):
        connection.rollback()
        if version_path and version_path.exists():
            version_path.unlink()
        raise
    finally:
        connection.close()
