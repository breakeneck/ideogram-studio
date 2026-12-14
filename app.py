"""Ideogram Studio: local mobile-friendly UI over Ideogram 4.6 dev.

Based on Nano Banana Studio (same accounts, history and selection tools).
Run: CUDA_VISIBLE_DEVICES=1 uvicorn app:app --host 0.0.0.0 --port 8766
"""
import asyncio
import base64
import io
import ipaddress
import threading
import time
import uuid
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

import auth
import engine

BASE = Path(__file__).parent
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)
COOKIE = "ids_session"
SEL_MODES = ("sel_edit", "sel_remove")
NEEDS_REF = ("edit", "text", "combine", "style", *SEL_MODES)
MARKED = ("Image 1 is the original photo. Image 2 is the same photo with the target marked in red. "
          "In image 1, {p}. Change only the marked area and do not draw any red markup.")

app = FastAPI(title="Ideogram Studio", docs_url=None, redoc_url=None, openapi_url=None)
auth.init()
threading.Thread(target=engine.load, daemon=True).start()

OPEN_PATHS = {"/login", "/api/login", "/favicon.ico", "/static/login.html", "/static/favicon.svg"}


# The rpi nginx gateway terminates TLS for ideo.iskcon.lutsk.ua; only it (and this host) may set the
# forwarded client IP and scheme. Its vhost overwrites those headers, trusting Cloudflare ranges only.
TRUSTED_PEERS = {"127.0.0.1", "::1", "192.168.88.38"}


def _peer(request: Request) -> str:
    return request.client.host if request.client else "?"


def client_ip(request: Request) -> str:
    if _peer(request) in TRUSTED_PEERS:
        fwd = request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        if fwd:
            return fwd
    return _peer(request)


def is_https(request: Request) -> bool:
    if _peer(request) in TRUSTED_PEERS:
        return request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    return request.url.scheme == "https"


@app.middleware("http")
async def gate(request: Request, call_next):
    path = request.url.path
    request.state.user = None
    # Plain-HTTP login sends the password in clear text: allow it only from this machine and the LAN;
    # anyone coming through the public gateway must be on https://ideo.iskcon.lutsk.ua.
    if path == "/api/login" and not is_https(request) and not ipaddress.ip_address(client_ip(request)).is_private:
        return JSONResponse({"error": "Використовуйте https://ideo.iskcon.lutsk.ua"}, status_code=403)
    tok = request.cookies.get(COOKIE)
    if tok:
        u = auth.user_for_token(tok)
        if u:
            request.state.user = u
    if path not in OPEN_PATHS and request.state.user is None:
        if path.startswith("/api/") or path.startswith("/out/"):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return RedirectResponse("/login", status_code=302)
    # CSRF: state-changing API calls must carry a custom header (cannot be sent cross-site without CORS)
    if request.method in ("POST", "PUT", "PATCH", "DELETE") and path.startswith("/api/") \
            and request.headers.get("x-requested-with") != "nbs":
        return JSONResponse({"error": "bad request"}, status_code=403)
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "same-origin"
    if path.startswith("/out/") or path.startswith("/api/"):
        resp.headers["Cache-Control"] = "private, no-store"
    return resp


def me(request: Request):
    return request.state.user


def need_admin(request: Request):
    u = me(request)
    if not u or u["role"] != "admin":
        raise HTTPException(403, "Лише для адміна")
    return u


class LoginReq(BaseModel):
    username: str
    password: str


@app.get("/login")
def login_page(request: Request):
    if me(request):
        return RedirectResponse("/", status_code=302)
    return FileResponse(BASE / "static" / "login.html", headers={"Cache-Control": "no-store"})


@app.post("/api/login")
def api_login(req: LoginReq, request: Request):
    ip = client_ip(request)
    wait = auth.too_many_failures(ip)
    if wait:
        return JSONResponse({"error": f"Забагато невдалих спроб. Зачекайте {wait // 60 + 1} хв."}, status_code=429)
    res = auth.login(req.username, req.password, ip)
    if not res:
        auth.record_failure(ip, req.username)
        time.sleep(0.6)  # slow down guessing
        return JSONResponse({"error": "Невірний логін або пароль"}, status_code=401)
    token, u = res
    auth.clear_failures(ip)
    r = JSONResponse({"ok": True, "username": u["username"], "role": u["role"]})
    r.set_cookie(COOKIE, token, max_age=auth.SESSION_TTL, httponly=True, samesite="lax",
                 secure=is_https(request), path="/")
    return r


@app.post("/api/logout")
def api_logout(request: Request):
    tok = request.cookies.get(COOKIE)
    if tok:
        auth.logout(tok)
    r = JSONResponse({"ok": True})
    r.delete_cookie(COOKIE, path="/")
    return r


class PwChange(BaseModel):
    old_password: str
    new_password: str


@app.post("/api/me/password")
def change_own_password(body: PwChange, request: Request):
    u = me(request)
    if not auth.check_pw(body.old_password, u["pw_hash"]):
        time.sleep(0.6)
        raise HTTPException(400, "Поточний пароль невірний")
    if body.old_password == body.new_password:
        raise HTTPException(400, "Новий пароль має відрізнятися від поточного")
    try:
        auth.set_password(u["username"], body.new_password)
    except ValueError as e:
        raise HTTPException(400, str(e))
    # set_password signs the user out everywhere; issue a fresh session for this device
    ip = client_ip(request)
    res = auth.login(u["username"], body.new_password, ip)
    r = JSONResponse({"ok": True})
    if res:
        r.set_cookie(COOKIE, res[0], max_age=auth.SESSION_TTL, httponly=True, samesite="lax",
                     secure=is_https(request), path="/")
    return r


@app.get("/api/me")
def api_me(request: Request):
    u = me(request)
    return {"username": u["username"], "role": u["role"]}


class GenReq(BaseModel):
    prompt: str = ""
    caption: str = ""  # ready JSON caption: sent to the model as is
    mode: str = "generate"
    resolution: str = "1K"  # 1K | 2K | 4K
    aspect_ratio: str = "auto"
    refs: list[str] = []  # data: URLs (base64)
    marked: str = ""
    mask: str = ""
    seed: int | None = None
    steps: int = 12
    count: int = 1
    magic: bool = True
    snapback: bool = True


def _decode(data_url: str) -> Image.Image:
    try:
        im = Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1])))
        im.load()
        return im
    except Exception:
        raise HTTPException(400, "Не вдалося прочитати зображення")


def _refs(req: GenReq) -> list:
    urls = list(req.refs[:8])
    if req.mode in SEL_MODES and urls:
        urls = [urls[0], req.marked]
    try:
        cap = engine.MAX_PIXELS if req.resolution == "4K" and ":" in req.aspect_ratio else engine.EDIT_PIXELS
        return [engine.prepare_ref(_decode(u), len(urls), cap) for u in urls]
    except ValueError as e:
        raise HTTPException(400, str(e))


def _instruction(req: GenReq) -> str:
    p = req.prompt.strip()
    if req.mode == "sel_remove":
        p = f"remove the marked object and fill the area with the surrounding background. {p}".strip()
    return MARKED.format(p=p) if req.mode in SEL_MODES else p


def _check(req: GenReq):
    if req.mode not in ("generate", *NEEDS_REF):
        raise HTTPException(400, "unknown mode")
    if req.mode in NEEDS_REF and not req.refs:
        raise HTTPException(400, "Для цього режиму потрібне зображення, завантажте фото.")
    if req.mode == "combine" and len(req.refs) < 2:
        raise HTTPException(400, "Для поєднання потрібно щонайменше два фото.")
    if req.mode in SEL_MODES and not (req.marked and req.mask):
        raise HTTPException(400, "Спершу виділіть об'єкт на фото.")
    if not req.prompt.strip() and not req.caption.strip() and req.mode != "sel_remove":
        raise HTTPException(400, "Опишіть, що зробити (поле промпту порожнє).")


async def _run(fn, *a, **kw):
    try:
        return await asyncio.to_thread(fn, *a, **kw)
    except torch.cuda.OutOfMemoryError as e:
        print("OOM:", e, flush=True)
        raise HTTPException(507, "Не вистачило пам'яті GPU: зменште роздільність або кількість фото.")
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/expand")
async def expand(req: GenReq):
    """Magic prompt only: show the JSON caption so it can be edited before generating."""
    _check(req)
    refs = _refs(req)
    aspect = req.aspect_ratio if ":" in req.aspect_ratio else "1:1"
    return {"caption": await _run(engine.expand, _instruction(req), refs, aspect, req.seed)}


def save_image(im: Image.Image) -> dict:
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.png"
    im.save(OUT / name, "PNG")
    return {"file": name, "url": f"/out/{name}", "size": list(im.size)}


JOBS: dict[str, dict] = {}


@app.post("/api/generate")
async def generate(req: GenReq, request: Request):
    user = me(request)
    _check(req)
    refs = _refs(req)
    for old in [k for k, v in JOBS.items() if time.time() - v["ts"] > 3600]:
        del JOBS[old]
    job = uuid.uuid4().hex
    JOBS[job] = {"ts": time.time(), "user": user["id"]}

    async def run():
        try:
            JOBS[job]["result"] = await _generate(req, user, refs)
        except HTTPException as e:
            JOBS[job]["error"] = str(e.detail)
        except Exception as e:
            print("job failed:", repr(e), flush=True)
            JOBS[job]["error"] = f"{type(e).__name__}: {e}"

    JOBS[job]["task"] = asyncio.create_task(run())
    return {"job": job}


@app.get("/api/job/{job}")
def job_status(job: str, request: Request):
    j = JOBS.get(job)
    if not j or j["user"] != me(request)["id"]:
        raise HTTPException(404, "Задачу не знайдено (можливо, сервіс перезапускався)")
    if "error" in j:
        return {"done": True, "error": j["error"]}
    return {"done": "result" in j, **j.get("result", {})}


async def _generate(req: GenReq, user, refs: list):
    width = height = None
    if not refs:
        aspect = req.aspect_ratio if ":" in req.aspect_ratio else "1:1"
        width, height = engine.size_for(aspect, req.resolution)
    elif req.mode not in SEL_MODES and ":" in req.aspect_ratio:
        width, height = engine.size_for(req.aspect_ratio, req.resolution)
    caption = req.caption.strip()
    t0 = time.time()
    images, used = await _run(
        engine.generate, caption or _instruction(req), refs, width=width, height=height,
        steps=min(max(req.steps, 4), 50), seed=req.seed, count=min(max(req.count, 1), 4),
        magic=req.magic and not caption, snapback=req.snapback)
    results = []
    for im, seed, secs in images:
        if req.mode in SEL_MODES:
            mask = _decode(req.mask)
            im = engine.composite(refs[0], im, mask)
        r = save_image(im)
        r.update(seed=seed, secs=secs)
        auth.log_generation(user["id"], req.mode, f"{r['size'][0]}x{r['size'][1]}",
                            req.prompt or caption, r["file"], 0, secs, False)
        results.append(r)
    return {"results": results, "caption": used if used.lstrip().startswith("{") else "",
            "secs": round(time.time() - t0, 1)}


@app.get("/api/status")
def status():
    return {**engine.state, "gpu": engine.gpu_info()}


@app.get("/api/history")
def history(request: Request, limit: int = 60):
    u = me(request)
    return [{"ts": r["ts"], "mode": r["mode"], "prompt": r["prompt"], "url": f"/out/{r['file']}"}
            for r in auth.user_history(u["id"], min(limit, 200))]


# ---- admin ---------------------------------------------------------------
@app.get("/api/admin/stats")
def admin_stats(request: Request):
    need_admin(request)
    return auth.admin_stats()


@app.get("/api/admin/user/{username}")
def admin_user(username: str, request: Request):
    need_admin(request)
    return [{"ts": r["ts"], "mode": r["mode"], "resolution": r["resolution"], "prompt": r["prompt"], "url": f"/out/{r['file']}", "alpha": bool(r["alpha"])}
            for r in auth.admin_user_log(username)]


class NewUser(BaseModel):
    username: str
    password: str = ""
    role: str = "user"


@app.post("/api/admin/users")
def admin_create_user(body: NewUser, request: Request):
    need_admin(request)
    pw = body.password.strip() or auth.gen_password()
    try:
        auth.create_user(body.username, pw, body.role)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"username": body.username.strip(), "password": pw, "role": body.role}


class PwReset(BaseModel):
    password: str = ""


@app.post("/api/admin/user/{username}/password")
def admin_reset_pw(username: str, body: PwReset, request: Request):
    need_admin(request)
    pw = body.password.strip() or auth.gen_password()
    try:
        auth.set_password(username, pw)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"username": username, "password": pw}


class Active(BaseModel):
    active: bool


@app.post("/api/admin/user/{username}/active")
def admin_active(username: str, body: Active, request: Request):
    adm = need_admin(request)
    if username.lower() == adm["username"].lower() and not body.active:
        raise HTTPException(400, "Не можна вимкнути власний обліковий запис")
    try:
        auth.set_active(username, body.active)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True}


# ---- pages / files ---------------------------------------------------------
@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/out/{name}")
def out_file(name: str, request: Request):
    """Images are private: owner or admin only."""
    if "/" in name or ".." in name:
        raise HTTPException(404)
    u = me(request)
    owner = auth.file_owner(name)
    if owner is None or (u["role"] != "admin" and owner != u["id"]):
        raise HTTPException(404)
    f = OUT / name
    if not f.is_file():
        raise HTTPException(404)
    return FileResponse(f, headers={"Cache-Control": "private, max-age=3600"})


app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
