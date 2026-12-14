#!/usr/bin/env python3
"""Admin CLI for Ideogram Studio.

  python3 manage.py init-admin <username>        create the first admin, password -> secrets file (0600)
  python3 manage.py add <username> [--admin]     create a user with a random password (printed once)
  python3 manage.py passwd <username>            reset to a new random password (printed once)
  python3 manage.py disable|enable <username>
  python3 manage.py migrate-legacy <username>    import old history.jsonl under that user
  python3 manage.py stats
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import auth  # noqa: E402

auth.init()
BASE = Path(__file__).parent
SECRETS = BASE / ".admin-credentials"


def main(a):
    if len(a) < 1 or (len(a) < 2 and a[0] != "stats"):
        print(__doc__)
        return
    cmd = a[0]
    name = a[1] if len(a) > 1 else ""
    if cmd == "init-admin":
        if auth.get_user_by_name(name):
            print("already exists")
            return
        pw = auth.gen_password(16)
        auth.create_user(name, pw, "admin")
        fd = os.open(SECRETS, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(f"login: {name}\npassword: {pw}\n")
        print(f"admin '{name}' created; credentials saved to {SECRETS} (0600)")
    elif cmd == "add":
        pw = auth.gen_password()
        auth.create_user(name, pw, "admin" if "--admin" in a else "user")
        print(f"login: {name}\npassword: {pw}")
    elif cmd == "passwd":
        pw = auth.gen_password()
        auth.set_password(name, pw)
        print(f"login: {name}\npassword: {pw}")
    elif cmd in ("disable", "enable"):
        auth.set_active(name, cmd == "enable")
        print("ok")
    elif cmd == "migrate-legacy":
        u = auth.get_user_by_name(name)
        h = BASE / "history.jsonl"
        if not u or not h.exists():
            print("nothing to do")
            return
        n = 0
        for line in h.read_text().splitlines():
            e = json.loads(line)
            for r in e.get("results", []):
                with auth.db() as c:
                    if c.execute("SELECT 1 FROM generations WHERE file=?", (r["file"],)).fetchone():
                        continue
                    c.execute(
                        "INSERT INTO generations(user_id,ts,mode,resolution,prompt,file,cost,secs,alpha) VALUES(?,?,?,?,?,?,?,?,?)",
                        (u["id"], e["ts"], e["mode"], e["resolution"], e.get("prompt", ""), r["file"],
                         e.get("cost") or 0, e.get("secs"), 1 if r.get("alpha") else 0))
                    n += 1
        h.rename(BASE / f"history.jsonl.migrated-{time.strftime('%Y%m%d')}")
        print(f"migrated {n} generations to {name}")
    elif cmd == "stats":
        s = auth.admin_stats()
        for u in s["users"]:
            print(f"{u['username']:16} {u['role']:6} n={u['n']:4} spent=${u['spent']:.4f}")
        print(f"TOTAL n={s['total_n']} ${s['total_spent']:.4f}")
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
