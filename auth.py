"""Users, sessions and usage accounting for Ideogram Studio (SQLite, stdlib only)."""
import hashlib
import hmac
import secrets
import sqlite3
import threading
import time
from pathlib import Path

DB_PATH = Path(__file__).parent / "studio.db"
SESSION_TTL = 30 * 24 * 3600
_lock = threading.Lock()


def db():
    c = sqlite3.connect(DB_PATH, timeout=15)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA foreign_keys=ON")
    return c


def init():
    with db() as c:
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS users(
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              username TEXT UNIQUE NOT NULL COLLATE NOCASE,
              pw_hash TEXT NOT NULL,
              role TEXT NOT NULL DEFAULT 'user',
              active INTEGER NOT NULL DEFAULT 1,
              created INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions(
              token_hash TEXT PRIMARY KEY,
              user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
              created INTEGER NOT NULL,
              expires INTEGER NOT NULL,
              ip TEXT
            );
            CREATE TABLE IF NOT EXISTS generations(
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              user_id INTEGER NOT NULL REFERENCES users(id),
              ts INTEGER NOT NULL,
              mode TEXT, resolution TEXT, prompt TEXT,
              file TEXT, cost REAL, secs REAL, alpha INTEGER
            );
            CREATE INDEX IF NOT EXISTS gen_user ON generations(user_id, ts);
            CREATE TABLE IF NOT EXISTS failed_logins(
              ip TEXT, username TEXT, ts INTEGER
            );
            CREATE INDEX IF NOT EXISTS fl_ip ON failed_logins(ip, ts);
            """
        )


# ---- passwords -------------------------------------------------------------
def hash_pw(password: str) -> str:
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt$16384$8$1${salt.hex()}${h.hex()}"


def check_pw(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, h = stored.split("$")
        calc = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p), dklen=32)
        return hmac.compare_digest(calc.hex(), h)
    except Exception:
        return False


def gen_password(n: int = 14) -> str:
    # readable alphabet without look-alike characters
    alphabet = "abcdefghjkmnpqrstuvwxyzABCDEFGHJKMNPQRSTUVWXYZ23456789"
    return "".join(secrets.choice(alphabet) for _ in range(n))


# ---- users -----------------------------------------------------------------
def create_user(username: str, password: str, role: str = "user") -> int:
    username = username.strip()
    if not username or len(username) > 32 or not all(ch.isalnum() or ch in "._-" for ch in username):
        raise ValueError("Логін: 1-32 символи, літери/цифри/._-")
    if len(password) < 8:
        raise ValueError("Пароль має бути не коротший за 8 символів")
    if role not in ("admin", "user"):
        raise ValueError("role must be admin|user")
    with _lock, db() as c:
        try:
            cur = c.execute(
                "INSERT INTO users(username,pw_hash,role,created) VALUES(?,?,?,?)",
                (username, hash_pw(password), role, int(time.time())),
            )
        except sqlite3.IntegrityError:
            raise ValueError("Такий логін уже існує")
        return cur.lastrowid


def set_password(username: str, password: str):
    if len(password) < 8:
        raise ValueError("Пароль має бути не коротший за 8 символів")
    with _lock, db() as c:
        cur = c.execute("UPDATE users SET pw_hash=? WHERE username=?", (hash_pw(password), username))
        if cur.rowcount == 0:
            raise ValueError("Користувача не знайдено")
        # sign the user out everywhere
        c.execute("DELETE FROM sessions WHERE user_id=(SELECT id FROM users WHERE username=?)", (username,))


def set_active(username: str, active: bool):
    with _lock, db() as c:
        cur = c.execute("UPDATE users SET active=? WHERE username=?", (1 if active else 0, username))
        if cur.rowcount == 0:
            raise ValueError("Користувача не знайдено")
        if not active:
            c.execute("DELETE FROM sessions WHERE user_id=(SELECT id FROM users WHERE username=?)", (username,))


def get_user_by_name(username: str):
    with db() as c:
        return c.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()


# ---- brute-force guard -----------------------------------------------------
MAX_FAILS, WINDOW = 5, 15 * 60


def too_many_failures(ip: str) -> int:
    """Returns seconds left to wait (0 = allowed)."""
    now = int(time.time())
    with db() as c:
        rows = c.execute(
            "SELECT ts FROM failed_logins WHERE ip=? AND ts>? ORDER BY ts", (ip, now - WINDOW)
        ).fetchall()
    if len(rows) >= MAX_FAILS:
        return max(0, rows[-MAX_FAILS]["ts"] + WINDOW - now)
    return 0


def record_failure(ip: str, username: str):
    with db() as c:
        c.execute("INSERT INTO failed_logins VALUES(?,?,?)", (ip, username[:40], int(time.time())))
        c.execute("DELETE FROM failed_logins WHERE ts<?", (int(time.time()) - 24 * 3600,))


def clear_failures(ip: str):
    with db() as c:
        c.execute("DELETE FROM failed_logins WHERE ip=?", (ip,))


# ---- sessions --------------------------------------------------------------
def _th(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def login(username: str, password: str, ip: str):
    u = get_user_by_name(username.strip())
    # constant-ish time: always run a hash check
    ok = check_pw(password, u["pw_hash"] if u else "scrypt$16384$8$1$00$00")
    if not (u and ok and u["active"]):
        return None
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    with db() as c:
        c.execute(
            "INSERT INTO sessions VALUES(?,?,?,?,?)", (_th(token), u["id"], now, now + SESSION_TTL, ip)
        )
        c.execute("DELETE FROM sessions WHERE expires<?", (now,))
    return token, u


def user_for_token(token: str):
    if not token:
        return None
    with db() as c:
        return c.execute(
            """SELECT u.* FROM sessions s JOIN users u ON u.id=s.user_id
               WHERE s.token_hash=? AND s.expires>? AND u.active=1""",
            (_th(token), int(time.time())),
        ).fetchone()


def logout(token: str):
    with db() as c:
        c.execute("DELETE FROM sessions WHERE token_hash=?", (_th(token),))


# ---- accounting ------------------------------------------------------------
def log_generation(user_id, mode, resolution, prompt, file, cost, secs, alpha):
    with db() as c:
        c.execute(
            "INSERT INTO generations(user_id,ts,mode,resolution,prompt,file,cost,secs,alpha) VALUES(?,?,?,?,?,?,?,?,?)",
            (user_id, int(time.time()), mode, resolution, (prompt or "")[:300], file, cost or 0, secs, 1 if alpha else 0),
        )


def user_history(user_id, limit=60):
    with db() as c:
        return [dict(r) for r in c.execute(
            "SELECT * FROM generations WHERE user_id=? ORDER BY id DESC LIMIT ?", (user_id, limit))]


def user_totals(user_id):
    day0 = int(time.mktime(time.strptime(time.strftime("%Y-%m-%d"), "%Y-%m-%d")))
    with db() as c:
        t = c.execute("SELECT COUNT(*) n, COALESCE(SUM(cost),0) s FROM generations WHERE user_id=?", (user_id,)).fetchone()
        d = c.execute("SELECT COUNT(*) n, COALESCE(SUM(cost),0) s FROM generations WHERE user_id=? AND ts>=?", (user_id, day0)).fetchone()
    return {"n": t["n"], "spent": round(t["s"], 4), "today_n": d["n"], "today_spent": round(d["s"], 4)}


def file_owner(file):
    with db() as c:
        r = c.execute("SELECT user_id FROM generations WHERE file=?", (file,)).fetchone()
    return r["user_id"] if r else None


def admin_stats():
    """Per-user summary: count by mode, photos, total spend, last activity."""
    day0 = int(time.mktime(time.strptime(time.strftime("%Y-%m-%d"), "%Y-%m-%d")))
    with db() as c:
        users = c.execute("SELECT id,username,role,active,created FROM users ORDER BY id").fetchall()
        out = []
        for u in users:
            g = c.execute(
                "SELECT COUNT(*) n, COALESCE(SUM(cost),0) s, MAX(ts) last FROM generations WHERE user_id=?",
                (u["id"],),
            ).fetchone()
            td = c.execute(
                "SELECT COUNT(*) n, COALESCE(SUM(cost),0) s FROM generations WHERE user_id=? AND ts>=?",
                (u["id"], day0),
            ).fetchone()
            modes = {r["mode"]: r["n"] for r in c.execute(
                "SELECT mode, COUNT(*) n FROM generations WHERE user_id=? GROUP BY mode ORDER BY n DESC", (u["id"],))}
            out.append({
                "username": u["username"], "role": u["role"], "active": bool(u["active"]),
                "created": u["created"], "n": g["n"], "spent": round(g["s"], 4), "last": g["last"],
                "today_n": td["n"], "today_spent": round(td["s"], 4), "modes": modes,
            })
        tot = c.execute("SELECT COUNT(*) n, COALESCE(SUM(cost),0) s FROM generations").fetchone()
    return {"users": out, "total_n": tot["n"], "total_spent": round(tot["s"], 4)}


def admin_user_log(username, limit=100):
    with db() as c:
        return [dict(r) for r in c.execute(
            """SELECT g.* FROM generations g JOIN users u ON u.id=g.user_id
               WHERE u.username=? ORDER BY g.id DESC LIMIT ?""", (username, limit))]
