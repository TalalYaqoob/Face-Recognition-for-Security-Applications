"""app.py - Visage: face enrollment + recognition. One file: the whole app.

On your computer:  python app.py     (live camera on this computer, database = the file faces.db)
Online (Streamlit Cloud): the camera of the visitor's own phone or laptop is used, and the database is the Postgres
database given in the DATABASE_URL secret. It needs model.py, model_best.pt and config.json next to this file.

Inside this file, in order:  1. start-up   2. drawing code (ring, animations)   3. database
                             4. look and feel   5. the five pages   6. navigation
"""
import os
import sys

import streamlit as st
from streamlit import runtime

# ============================================================ 1. start-up
# The colours of the page (this replaces the old .streamlit/config.toml file).
THEME = {"base": "light", "primaryColor": "#B5775A", "backgroundColor": "#FBF8F3",
         "secondaryBackgroundColor": "#F4EDE3", "textColor": "#2B211B"}

if not runtime.exists():          # started with "python app.py": open Streamlit with the light colours
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    cmd = [sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__), "--browser.gatherUsageStats", "false"]
    for _k, _v in THEME.items():
        cmd += [f"--theme.{_k}", _v]
    try:
        raise SystemExit(subprocess.call(cmd, cwd=here, env={**os.environ, "VISAGE_LOCAL": "1"}))
    except KeyboardInterrupt:
        raise SystemExit(0)

# Online (Streamlit Cloud) nobody starts the app with those flags, so the app sets the theme itself. Streamlit reads it
# at the start of every run, so the very first run of a fresh server needs one quick extra run to pick it up.
from streamlit import config as _st_config

_already_light = _st_config.get_option("theme.base") == "light"
for _k, _v in THEME.items():
    _st_config.set_option(f"theme.{_k}", _v)
_st_config.set_option("browser.gatherUsageStats", False)
if not _already_light and not st.session_state.get("_theme_run"):
    st.session_state["_theme_run"] = True
    st.rerun()

import base64
import datetime as dt
import hmac
import html
import io
import json
import math
import random
import re
import tempfile
import threading
import time

import cv2
import numpy as np
import pandas as pd
import streamlit.components.v1 as components
from sqlalchemy import (Column, DateTime, Float, ForeignKey, Integer, LargeBinary, MetaData, String, Table, case,
                        create_engine, delete, event, func, insert, select, text, update)

from model import FaceDetector, align_face, embed, get_device, head_pose, load_model


# ============================================================ 2. drawing code (ring, animations)
S = 640                      # canvas width in pixels
CH = 720                     # canvas height: the space under the ring holds the instruction text
CX, CY = S // 2, 316
R = 226                      # radius of the round camera window
N_TICKS = 72                 # ticks around the ring
SECTORS = 24                 # head directions we track (15 degrees each)

IVORY, CREAM, SAND = (251, 248, 243), (244, 237, 227), (226, 213, 198)
SKIN, TAN, TERRA, COCOA = (233, 201, 179), (212, 168, 140), (181, 119, 90), (90, 67, 54)
SAGE, ROSE, GOLD = (124, 154, 130), (180, 101, 94), (201, 164, 92)

_DISC = None
_FONTS = {}


def _mix(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def sector_of(angle):
    """Angle in radians (0 = right, grows clockwise on screen) -> sector 0..23 (sector 0 is at the top)."""
    return int(((angle + math.pi / 2) % (2 * math.pi)) / (2 * math.pi) * SECTORS) % SECTORS


def sector_angle(s):
    """Centre angle of a sector (same convention as sector_of)."""
    return -math.pi / 2 + (s + 0.5) * 2 * math.pi / SECTORS


def _disc():
    global _DISC
    if _DISC is None:
        m = np.zeros((CH, S), np.float32)
        cv2.circle(m, (CX, CY), R, 1.0, -1, cv2.LINE_AA)
        _DISC = cv2.GaussianBlur(m, (0, 0), 1.2)[..., None]
    return _DISC


def _background():
    img = np.empty((CH, S, 3), np.uint8)
    img[:] = IVORY
    return img


def camera_canvas(frame_rgb, wash=None, wash_alpha=0.0):
    """Round camera window on an ivory page, with a soft warm tone."""
    h, w = frame_rgb.shape[:2]
    s = int(min(h, w) * 0.92)
    y0, x0 = (h - s) // 2, (w - s) // 2
    cam = cv2.resize(frame_rgb[y0:y0 + s, x0:x0 + s], (2 * R, 2 * R), interpolation=cv2.INTER_AREA).astype(np.float32)
    cam = cam * 0.94 + np.array([255, 236, 220], np.float32) * 0.06                # warm tint
    if wash is not None and wash_alpha > 0:
        cam = cam * (1 - wash_alpha) + np.array(wash, np.float32) * wash_alpha
    canvas = _background().astype(np.float32)
    y, x = CY - R, CX - R
    m = _disc()[y:y + 2 * R, x:x + 2 * R]
    canvas[y:y + 2 * R, x:x + 2 * R] = canvas[y:y + 2 * R, x:x + 2 * R] * (1 - m) + cam * m
    return canvas.astype(np.uint8)


def blank_disc_only():
    canvas = _background()
    yy, xx = np.mgrid[0:CH, 0:S]
    d = np.clip(np.sqrt((yy - CY) ** 2 + (xx - CX) ** 2) / R, 0, 1)[..., None]
    disc = (np.array(CREAM, np.float32) * (1 - d) + np.array(SAND, np.float32) * d).astype(np.uint8)
    m = _disc()
    return (canvas * (1 - m) + disc * m).astype(np.uint8)


def blank_canvas(t=0.0):
    """Camera off: a soft disc with a face outline."""
    canvas = blank_disc_only()
    draw_silhouette(canvas, CX, CY + 10, 1.0, TAN, 3)
    return canvas


def draw_silhouette(img, cx, cy, scale, color, thick):
    """Simple line drawing of a head and shoulders."""
    cv2.ellipse(img, (cx, cy - int(30 * scale)), (int(88 * scale), int(112 * scale)), 0, 0, 360, color, thick, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy + int(250 * scale)), (int(190 * scale), int(150 * scale)), 0, 200, 340, color, thick, cv2.LINE_AA)


def draw_ring(canvas, filled=None, t=0.0, wave=False, color_empty=SAND, success=False, tone=None):
    """Ticks around the camera window. `filled` holds one number per sector (0 = empty, 1 = full, in between =
    still filling, so the ring fills smoothly). wave=True makes empty ticks shimmer ('looking for a face')."""
    r0 = R + 14
    for k in range(N_TICKS):
        ang = -math.pi / 2 + 2 * math.pi * k / N_TICKS
        c, s = math.cos(ang), math.sin(ang)
        f = 0.0 if filled is None else float(filled[k * SECTORS // N_TICKS])
        col, length, th = color_empty, 12, 3
        if wave and f < 1:
            g = (math.sin(t * 3.2 - k * 0.28) + 1) / 2
            col = _mix(color_empty, tone or TERRA, g ** 2 * 0.9)
            length = 12 + int(9 * g ** 2)
        if f > 0:
            on = SAGE if success else _mix(TAN, TERRA, k / N_TICKS)
            col, length, th = _mix(col, on, f), int(length + (26 - length) * f), 3 + int(round(2 * f))
        p1 = (int(CX + r0 * c), int(CY + r0 * s))
        p2 = (int(CX + (r0 + length) * c), int(CY + (r0 + length) * s))
        cv2.line(canvas, p1, p2, col, th, cv2.LINE_AA)


def draw_target(canvas, sector, t):
    """A pulsing dot on the ring that shows where to move the head next."""
    a = sector_angle(sector)
    rr = R + 38
    x, y = int(CX + rr * math.cos(a)), int(CY + rr * math.sin(a))
    pulse = (math.sin(t * 5) + 1) / 2
    halo = canvas.copy()
    cv2.circle(halo, (x, y), int(16 + 10 * pulse), TERRA, -1, cv2.LINE_AA)
    cv2.addWeighted(halo, 0.28, canvas, 0.72, 0, canvas)
    cv2.circle(canvas, (x, y), 8, TERRA, -1, cv2.LINE_AA)
    cv2.circle(canvas, (x, y), 8, IVORY, 2, cv2.LINE_AA)


def draw_head_marker(canvas, u, v):
    """A glowing dot that follows the head: centre = looking straight, near the edge = turned far."""
    m = math.hypot(u, v)
    if m < 0.12:
        return
    a = math.atan2(v, u)
    rr = (R - 34) * min(1.0, m / 1.3)
    x, y = int(CX + rr * math.cos(a)), int(CY + rr * math.sin(a))
    halo = canvas.copy()
    cv2.circle(halo, (x, y), 24, IVORY, -1, cv2.LINE_AA)
    cv2.addWeighted(halo, 0.35, canvas, 0.65, 0, canvas)
    cv2.circle(canvas, (x, y), 9, IVORY, -1, cv2.LINE_AA)
    cv2.circle(canvas, (x, y), 9, TERRA, 2, cv2.LINE_AA)


def draw_scan_arc(canvas, t, color=TERRA):
    """A soft arc that rotates just inside the camera window."""
    start = (t * 120) % 360
    overlay = canvas.copy()
    cv2.ellipse(overlay, (CX, CY), (R - 4, R - 4), 0, start, start + 70, color, 6, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0, canvas)


def draw_check(canvas, color=SAGE):
    """A round badge with a check mark, bottom centre of the camera window."""
    cx, cy = CX, CY + R - 30
    cv2.circle(canvas, (cx, cy), 34, IVORY, -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 30, color, -1, cv2.LINE_AA)
    cv2.polylines(canvas, [np.array([[cx - 13, cy + 1], [cx - 3, cy + 11], [cx + 15, cy - 10]], np.int32)],
                  False, (251, 248, 243), 5, cv2.LINE_AA)


def draw_chevrons(canvas, direction, t, color=GOLD):
    """Three moving chevrons beside the ring: turn your head this way."""
    dx = {"left": -1, "right": 1}[direction]
    cx = CX + dx * (R + 56)
    phase = (t * 1.5) % 1.0
    for k in range(3):
        off = (k + phase) * 20 - 20
        x = cx + dx * off
        fade = max(0.2, 1 - abs((k + phase) / 3 - 0.5) * 1.4)
        col = _mix(IVORY, color, fade)
        tip = (int(x + dx * 10), CY)
        a1, a2 = (int(x - dx * 10), CY - 22), (int(x - dx * 10), CY + 22)
        cv2.polylines(canvas, [np.array([a1, tip, a2], np.int32)], False, col, 6, cv2.LINE_AA)


def draw_brackets(canvas, box, color):
    """Soft corner brackets around the face. box is in canvas pixels."""
    x1, y1, x2, y2 = [int(v) for v in box]
    L = max(16, int((x2 - x1) / 5))
    for (x, y, sx, sy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(canvas, (x, y), (x + sx * L, y), color, 3, cv2.LINE_AA)
        cv2.line(canvas, (x, y), (x, y + sy * L), color, 3, cv2.LINE_AA)


def box_to_canvas(box, frame_w, frame_h):
    """Map a face box from camera pixels to canvas pixels (same crop / scale as camera_canvas)."""
    s = int(min(frame_h, frame_w) * 0.92)
    y0, x0 = (frame_h - s) // 2, (frame_w - s) // 2
    k = 2 * R / s
    return [int(CX - R + (box[0] - x0) * k), int(CY - R + (box[1] - y0) * k),
            int(CX - R + (box[2] - x0) * k), int(CY - R + (box[3] - y0) * k)]


def _font(size):
    if size not in _FONTS:
        from PIL import ImageFont
        paths = ["/System/Library/Fonts/Supplemental/Georgia.ttf", "/Library/Fonts/Georgia.ttf",
                 "C:/Windows/Fonts/georgia.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"]
        font = None
        for p in paths:
            try:
                font = ImageFont.truetype(p, size)
                break
            except OSError:
                continue
        if font is None:                                  # no font file on this server: use Pillow's built-in font
            try:
                font = ImageFont.load_default(size)       # Pillow 10.1 or newer: a clean font that can be any size
            except Exception:
                font = ImageFont.load_default()
        _FONTS[size] = font
    return _FONTS[size]


def draw_hint(canvas, text, color=COCOA, size=30):
    """Instruction under the ring, like Face ID. Drawn on the picture so it is readable on any screen."""
    if not text:
        return
    from PIL import Image, ImageDraw
    img = Image.fromarray(canvas)
    d = ImageDraw.Draw(img)
    while size > 16 and d.textlength(text, font=_font(size)) > S - 40:
        size -= 2
    f = _font(size)
    d.text(((S - d.textlength(text, font=f)) / 2, CY + R + 64), text, font=f, fill=color)
    canvas[:] = np.asarray(img)


def _face(canvas, ox, oy, head_k=0.45):
    """A calm line-art face. Features move more than the outline, like a real head turning."""
    hx, hy = int(CX + ox * head_k), int(CY - 8 + oy * head_k)
    fx, fy = int(CX + ox), int(CY - 8 + oy)
    cv2.ellipse(canvas, (hx, hy), (96, 124), 0, 0, 360, SKIN, -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (hx, hy), (96, 124), 0, 0, 360, (212, 168, 140), 3, cv2.LINE_AA)
    for sx in (-36, 36):
        cv2.ellipse(canvas, (fx + sx, fy - 18), (11, 7), 0, 0, 360, (70, 52, 44), -1, cv2.LINE_AA)
    cv2.line(canvas, (fx, fy - 6), (fx - 5, fy + 26), (212, 168, 140), 3, cv2.LINE_AA)
    cv2.line(canvas, (fx - 5, fy + 26), (fx + 7, fy + 28), (212, 168, 140), 3, cv2.LINE_AA)
    cv2.ellipse(canvas, (fx, fy + 58), (24, 10), 0, 10, 170, (181, 119, 90), 3, cv2.LINE_AA)


def render_guide_gif(frames=54, size=320):
    """Animated GIF (bytes): a face moves around while the ring fills. Used on the Enroll screen."""
    from PIL import Image
    out = []
    for i in range(frames + 12):
        p = min(1.0, i / frames)                                   # progress of the circle
        ang = -math.pi / 2 + 2 * math.pi * p
        canvas = blank_disc_only()
        ox, oy = 46 * math.cos(ang), 36 * math.sin(ang)
        if p >= 1:
            ox = oy = 0
        _face(canvas, ox, oy)
        filled = [min(1.0, max(0.0, (p * SECTORS - s))) for s in range(SECTORS)]
        draw_ring(canvas, filled, success=(p >= 1))
        if p < 1:
            draw_target(canvas, sector_of(ang), i / 12)
        out.append(Image.fromarray(cv2.resize(canvas[:S], (size, size), interpolation=cv2.INTER_AREA)))
    buf = io.BytesIO()
    out[0].save(buf, format="GIF", save_all=True, append_images=out[1:], duration=55, loop=0, optimize=True)
    return buf.getvalue()


# ============================================================ 3. database (SQLite on your computer, Postgres online)
# With no DATABASE_URL secret the app uses the local file faces.db (SQLite). With a DATABASE_URL secret (Streamlit Cloud
# > Settings > Secrets) it uses that Postgres database, for example a free Neon database, so people are never lost.
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "faces.db")

_META = MetaData()
_users = Table("users", _META,
               Column("id", Integer, primary_key=True, autoincrement=True), Column("name", String(200), nullable=False),
               Column("created_at", DateTime, nullable=False), Column("photo", LargeBinary))
_emb = Table("embeddings", _META,
             Column("id", Integer, primary_key=True, autoincrement=True),
             Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
             Column("pose", String(20)), Column("vector", LargeBinary, nullable=False))
_logs = Table("logs", _META,
              Column("id", Integer, primary_key=True, autoincrement=True), Column("ts", DateTime, nullable=False),
              Column("user_id", Integer), Column("name", String(200)), Column("score", Float), Column("result", String(30)))


def get_secret(name, default=None):
    """Read a setting from the environment or from Streamlit secrets (never from the code)."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        return st.secrets[name]
    except Exception:
        return default


def _database_url():
    url = get_secret("DATABASE_URL")
    if not url:
        return "sqlite:///" + DB_PATH
    for old in ("postgres://", "postgresql://"):
        if url.startswith(old):
            return "postgresql+psycopg2://" + url[len(old):]
    return url


@st.cache_resource(show_spinner=False)
def _engine():
    url = _database_url()
    if url.startswith("sqlite"):
        eng_ = create_engine(url)

        @event.listens_for(eng_, "connect")
        def _fk_on(conn, _):
            conn.execute("PRAGMA foreign_keys=ON")
        return eng_
    return create_engine(url, pool_pre_ping=True, pool_recycle=280)          # online databases close idle connections


def database_kind():
    return "Postgres (online)" if _database_url().startswith("postgresql") else "SQLite (this computer)"


def _now():
    return dt.datetime.now().replace(microsecond=0)


def _bytes(x):
    return bytes(x) if x is not None else None


def _create_tables():
    """Create the tables once. In Postgres a lock makes two simultaneous visitors wait for each other (without it both
    try to create the same table and one of them crashes)."""
    eng_ = _engine()
    for attempt in range(3):
        try:
            with eng_.begin() as conn:
                if eng_.dialect.name == "postgresql":
                    conn.execute(text("SELECT pg_advisory_xact_lock(727274)"))
                _META.create_all(conn)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(0.5)                       # another visitor created the tables a moment ago: just check again


@st.cache_resource(show_spinner=False)
def _tables_ready():
    _create_tables()
    return True


def db_init():
    _tables_ready()


def db_add_user(name, shots, photo=None):
    """shots = list of (pose, vector); photo = JPEG bytes or None. Returns the new user id."""
    with _engine().begin() as c:
        uid = c.execute(insert(_users).values(name=name, created_at=_now(), photo=photo)).inserted_primary_key[0]
        c.execute(insert(_emb), [{"user_id": uid, "pose": p, "vector": np.asarray(v, np.float32).tobytes()}
                                 for p, v in shots])
    db_gallery.clear()
    return uid


def db_list_users():
    q = (select(_users.c.id, _users.c.name, _users.c.created_at, _users.c.photo, func.count(_emb.c.id).label("samples"))
         .select_from(_users.outerjoin(_emb, _emb.c.user_id == _users.c.id))
         .group_by(_users.c.id).order_by(_users.c.created_at.desc()))
    with _engine().connect() as c:
        rows = c.execute(q).all()
    return [{"id": r.id, "name": r.name, "created_at": r.created_at.strftime("%Y-%m-%d %H:%M:%S"),
             "photo": _bytes(r.photo), "samples": int(r.samples)} for r in rows]


def db_rename_user(uid, name):
    with _engine().begin() as c:
        c.execute(update(_users).where(_users.c.id == uid).values(name=name))
    db_gallery.clear()


def db_delete_user(uid):
    with _engine().begin() as c:
        c.execute(delete(_emb).where(_emb.c.user_id == uid))
        c.execute(delete(_users).where(_users.c.id == uid))
    db_gallery.clear()


@st.cache_data(ttl=60, show_spinner=False)
def db_gallery():
    """All stored embeddings -> (user_ids (N,), names list, vectors (N,512))."""
    q = select(_users.c.id, _users.c.name, _emb.c.vector).select_from(_emb.join(_users, _users.c.id == _emb.c.user_id))
    with _engine().connect() as c:
        rows = c.execute(q).all()
    if not rows:
        return np.zeros(0, int), [], np.zeros((0, 512), np.float32)
    return (np.array([r.id for r in rows]), [r.name for r in rows],
            np.stack([np.frombuffer(_bytes(r.vector), dtype=np.float32) for r in rows]))


def db_add_log(user_id, name, score, result):
    with _engine().begin() as c:
        c.execute(insert(_logs).values(ts=_now(), user_id=user_id, name=name, score=float(score), result=result))


def db_get_logs(start=None, end=None, limit=500):
    q = select(_logs.c.ts, _logs.c.name, _logs.c.score, _logs.c.result)
    if start:
        q = q.where(func.date(_logs.c.ts) >= str(start))
    if end:
        q = q.where(func.date(_logs.c.ts) <= str(end))
    with _engine().connect() as c:
        rows = c.execute(q.order_by(_logs.c.id.desc()).limit(limit)).all()
    return [{"ts": r.ts.strftime("%Y-%m-%d %H:%M:%S"), "name": r.name, "score": r.score, "result": r.result} for r in rows]


def db_clear_logs():
    with _engine().begin() as c:
        c.execute(delete(_logs))


def db_daily_counts(days=14):
    day = func.date(_logs.c.ts)
    q = (select(day.label("day"), func.sum(case((_logs.c.result == "granted", 1), else_=0)).label("granted"),
                func.sum(case((_logs.c.result != "granted", 1), else_=0)).label("denied"))
         .group_by(day).order_by(day.desc()).limit(days))
    with _engine().connect() as c:
        rows = c.execute(q).all()
    return [{"day": str(r.day), "granted": int(r.granted), "denied": int(r.denied)} for r in rows][::-1]


def db_today_stats():
    q = select(func.count(_logs.c.id), func.coalesce(func.sum(case((_logs.c.result == "granted", 1), else_=0)), 0)).where(
        func.date(_logs.c.ts) == str(dt.date.today()))
    with _engine().connect() as c:
        total, granted = c.execute(q).one()
    return {"total": int(total), "granted": int(granted)}


def db_get_photo(uid):
    with _engine().connect() as c:
        r = c.execute(select(_users.c.photo).where(_users.c.id == uid)).first()
    return _bytes(r[0]) if r else None


# ============================================================ 4-6. app
BASE = os.path.dirname(os.path.abspath(__file__))
LOCAL = os.environ.get("VISAGE_LOCAL") == "1"      # True when started with "python app.py" on your own computer
st.set_page_config(page_title="Visage", page_icon="🪞", layout="wide", initial_sidebar_state="collapsed")
db_init()

# ===================================================================== theme
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600;700&family=Manrope:wght@400;500;600;700&display=swap');
:root{--ivory:#FBF8F3;--cream:#F4EDE3;--sand:#E6D8C6;--skin:#E9C9B3;--tan:#D4A88C;--terra:#B5775A;
      --cocoa:#5A4336;--ink:#2B211B;--sage:#7C9A82;--rose:#B4655E;--gold:#C9A45C;}
html, body, .stApp, [class*="css"]{font-family:'Manrope',sans-serif;color:var(--ink);}
.stApp{background:radial-gradient(1100px 520px at 88% -8%,#F3E2D2 0%,transparent 62%),var(--ivory);}
h1,h2,h3,h4,.serif{font-family:'Cormorant Garamond',serif !important;letter-spacing:.2px;color:var(--ink);}
.block-container{padding-top:2rem;max-width:1180px;}
[data-testid="stSidebar"]{background:var(--cream);border-right:1px solid var(--sand);}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu, footer, [data-testid="stAppDeployButton"], [data-testid="stDecoration"]{display:none !important;}

.stButton>button,.stDownloadButton>button,[data-testid^="stBaseButton"]{border-radius:999px !important;font-weight:600;
      letter-spacing:.2px;padding:.55rem 1.5rem;transition:all .2s ease;}
[data-testid="stBaseButton-primary"]{background:linear-gradient(135deg,#C79275,#B5775A) !important;border:none !important;
      color:#fff !important;box-shadow:0 10px 22px -10px rgba(181,119,90,.8);}
[data-testid="stBaseButton-primary"]:hover{transform:translateY(-1px);box-shadow:0 14px 26px -10px rgba(181,119,90,.9);}
[data-testid="stBaseButton-secondary"]{background:#fff !important;border:1px solid var(--sand) !important;color:var(--cocoa) !important;}
[data-testid="stTextInput"] input{border-radius:14px;border:1px solid var(--sand);background:#fff;}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:22px;}

.hero{padding:6px 0 18px 0;margin-bottom:22px;border-bottom:1px solid #E6D8C6;}
.hero .eyebrow{display:none;}
.eyebrow{font-size:.72rem;letter-spacing:.3em;text-transform:uppercase;color:var(--terra);font-weight:700;}
.hero h1{font-size:3.2rem;margin:.15rem 0 .35rem 0;line-height:1.04;}
.hero p{color:var(--cocoa);margin:0;max-width:640px;font-size:1.02rem;line-height:1.6;}
.tile{background:#fff;border:1px solid var(--sand);border-radius:22px;padding:20px 22px;}
.tile .n{font-family:'Cormorant Garamond',serif;font-size:2.9rem;font-weight:600;line-height:1;}
.tile .l{font-size:.72rem;letter-spacing:.16em;text-transform:uppercase;color:#8d7767;margin-top:8px;}
.panel{background:#fff;border:1px solid var(--sand);border-radius:26px;padding:26px 28px;margin-bottom:14px;}
.ptitle{font-family:'Cormorant Garamond',serif;font-size:2.15rem;font-weight:600;line-height:1.1;margin:14px 0 6px 0;}
.psub{color:var(--cocoa);font-size:1rem;line-height:1.55;min-height:3.1em;}
.chip{display:inline-block;padding:5px 14px;border-radius:999px;margin:0 6px 6px 0;font-size:.78rem;font-weight:600;
      letter-spacing:.04em;background:var(--cream);color:#8d7767;}
.chip.now{background:var(--terra);color:#fff;} .chip.done{background:#E3EBE4;color:#566F5B;}
.bar{height:7px;border-radius:99px;background:var(--cream);margin-top:18px;overflow:hidden;}
.bar>div{height:100%;border-radius:99px;background:linear-gradient(90deg,var(--tan),var(--terra));}
.pct{font-size:.78rem;color:#8d7767;margin-top:6px;letter-spacing:.08em;}
.vcard{border-radius:28px;padding:34px 28px;text-align:center;border:1px solid var(--sand);background:#fff;}
.vcard .lab{font-size:.74rem;letter-spacing:.28em;text-transform:uppercase;font-weight:700;}
.vcard .vname{font-family:'Cormorant Garamond',serif;font-size:3.6rem;font-weight:600;line-height:1.05;margin:10px 0 6px 0;word-break:break-word;}
.vcard .vsub{color:var(--cocoa);font-size:.98rem;min-height:1.4em;}
.meter{position:relative;height:7px;border-radius:99px;background:var(--cream);margin:20px auto 0 auto;max-width:300px;}
.meter>div{height:100%;border-radius:99px;}
.meter>i{position:absolute;top:-5px;width:2px;height:17px;background:var(--cocoa);opacity:.55;}
.avatar{width:64px;height:64px;border-radius:50%;display:flex;align-items:center;justify-content:center;margin-bottom:10px;
        font-family:'Cormorant Garamond',serif;font-weight:700;font-size:1.7rem;color:#fff;
        background:linear-gradient(135deg,var(--tan),var(--terra));box-shadow:0 8px 18px -8px rgba(181,119,90,.8);}
.portrait{width:84px;height:84px;border-radius:50%;object-fit:cover;border:3px solid #fff;
          box-shadow:0 8px 18px -8px rgba(90,67,54,.55);margin-bottom:10px;}
.portrait.big{width:120px;height:120px;}
.note{border-radius:18px;padding:15px 20px;margin:8px 0 14px 0;font-size:.96rem;line-height:1.55;
      border:1px solid #E6D8C6;background:#F4EDE3;}
.note.warn{background:#FBF0DC;border-color:#E9D3A5;} .note.error{background:#F8E6E2;border-color:#E6BDB6;}
.note.ok{background:#E8F0E9;border-color:#BFD3C3;}
.note,.note *{color:#2B211B !important;} .note code{background:rgba(90,67,54,.08);padding:1px 6px;border-radius:6px;}
[data-testid="stPopover"] button,[data-testid="stPopoverButton"]{background:#fff !important;border:1px solid #E6D8C6 !important;
      color:#5A4336 !important;} [data-testid="stPopover"] button *{color:#5A4336 !important;}
[data-testid="stPopoverBody"],[data-baseweb="popover"] > div{background:#fff !important;}
[data-testid="stPopoverBody"] *{color:#2B211B !important;}
.step{background:#fff;border:1px solid var(--sand);border-radius:22px;padding:22px;height:100%;}
.step .no{font-family:'Cormorant Garamond',serif;font-size:2.2rem;color:var(--tan);font-weight:600;line-height:1;}
.step b{display:block;margin:6px 0 4px 0;} .step span{color:var(--cocoa);font-size:.93rem;line-height:1.5;}

/* ---- force dark brown text on the light page, even when the Mac is in dark mode ---- */
:root{color-scheme:light;}
.stApp{color:#2B211B !important;}
[data-testid="stHeader"] a,[data-testid="stHeader"] span,[data-testid="stHeader"] p,[data-testid="stHeader"] button,
[data-testid="stHeader"] svg{color:#2B211B !important;fill:#2B211B !important;}
[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li,[data-testid="stMarkdownContainer"] strong,
[data-testid="stMarkdownContainer"] h1,[data-testid="stMarkdownContainer"] h2,[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4,[data-testid="stWidgetLabel"] p,[data-testid="stWidgetLabel"] label,
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p,[data-testid="stSidebar"] *,
label,[data-testid="stMetricValue"],[data-testid="stMetricLabel"]{color:#2B211B !important;}
input,textarea{color:#2B211B !important;-webkit-text-fill-color:#2B211B !important;background:#fff !important;}
[data-baseweb="input"],[data-baseweb="base-input"]{background:#fff !important;}
[data-testid="stAlert"] p,[data-testid="stAlert"] div{color:#2B211B !important;}
.hero p,.psub,.vsub,.step span{color:#5A4336 !important;}
.eyebrow{color:#B5775A !important;}
.hero h1,.hero h1 *{color:#2B211B !important;}
[data-testid="stBaseButton-primary"],[data-testid="stBaseButton-primary"] *{color:#fff !important;}
[data-testid="stBaseButton-secondary"],[data-testid="stBaseButton-secondary"] *{color:#5A4336 !important;}
/* ---- top navigation bar (the sidebar is not used) ---- */
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="collapsedControl"]{display:none !important;}
.brand{font-family:'Cormorant Garamond',serif;font-size:2rem;font-weight:700;line-height:1;margin:0 0 8px 2px;color:#2B211B !important;}
.brand span{font-family:'Manrope',sans-serif;font-size:.68rem;letter-spacing:.28em;text-transform:uppercase;color:#B5775A !important;margin-left:12px;font-weight:700;}
.brand span{display:block;margin:6px 0 0 0;}
.st-key-nav button{min-height:3rem;border-radius:14px !important;}
.st-key-goto{display:none;}
@media (min-width: 900px){
 .st-key-nav{position:fixed;left:0;top:0;bottom:0;width:250px !important;padding:40px 20px;background:#F4EDE3;
             border-right:1px solid #E6D8C6;z-index:999990;overflow-y:auto;}
 .stApp .block-container{margin-left:250px;max-width:calc(100% - 250px);padding-left:3rem;padding-right:3rem;}
 .st-key-nav .brand{margin-bottom:18px;}
}
@media (max-width: 899px){
 .st-key-navrow{flex-direction:row !important;gap:.4rem;}
 .st-key-navrow{flex-wrap:wrap !important;}
 .st-key-navrow>div{flex:1 1 30% !important;min-width:0;}
 .st-key-nav button{padding:.4rem .2rem !important;font-size:.85rem;}
}
/* ---- tablets ---- */
@media (max-width: 1024px){
 .block-container{padding-left:1.4rem;padding-right:1.4rem;max-width:100%;}
 .hero h1{font-size:2.5rem;}
}
/* ---- phones ---- */
@media (max-width: 640px){
 .block-container{padding:1rem .8rem 3rem .8rem;}
 .hero{padding:0 0 12px 0;margin-bottom:14px;} .hero h1{font-size:1.9rem;} .hero p{font-size:.94rem;}
 .tile{padding:14px;border-radius:18px;} .tile .n{font-size:2rem;} .tile .l{font-size:.62rem;}
 .panel{padding:18px;border-radius:20px;} .ptitle{font-size:1.6rem;} .psub{font-size:.95rem;}
 .vcard{padding:22px 16px;border-radius:22px;} .vcard .vname{font-size:2.5rem;}
 .brand{font-size:1.7rem;}
 .st-key-tiles [data-testid="stHorizontalBlock"]{flex-wrap:wrap;}
 .st-key-tiles [data-testid="stColumn"]{min-width:45% !important;flex:1 1 45% !important;}
}
/* ---- finishing touches ---- */
[data-testid^="stBaseButton-primary"],[data-testid^="stBaseButton-primary"] [data-testid="stMarkdownContainer"] p,
[data-testid^="stBaseButton-primary"] span{color:#fff !important;}
[data-testid^="stBaseButton-primary"]{background:linear-gradient(135deg,#C79275,#A9694C) !important;border:none !important;}
[data-testid^="stBaseButton-secondary"]:hover{background:#F8ECE1 !important;border-color:#D4A88C !important;}
.hero{background:linear-gradient(135deg,#F8ECE1,#F2DFCF 60%,#EAD0BB);border:1px solid #EBD9C7;border-radius:28px;padding:30px 36px;}
.hero h1{font-size:2.8rem;}
.panel,[data-testid="stForm"]{background:#fff;border:1px solid #E6D8C6;border-radius:24px;box-shadow:0 18px 40px -28px rgba(90,67,54,.45);}
[data-testid="stImage"] img{border-radius:24px;}
[data-testid="stExpander"] details{background:#fff;border:1px solid #E6D8C6;border-radius:18px;}
@media (min-width: 900px){.st-key-nav{background:linear-gradient(180deg,#F8ECE1,#F4EDE3);} .st-key-nav button{justify-content:flex-start;padding-left:1.2rem !important;}}
@media (max-width: 640px){.hero{padding:20px 18px;border-radius:20px;} .hero h1{font-size:1.9rem;}}
/* ---- phones: menu, instructions and action on one screen ---- */
@media (max-width: 899px){
 .stApp .block-container{padding:2.8rem .7rem 1rem .7rem;}
 .st-key-nav .brand{display:none;}
 .st-key-navrow{flex-wrap:nowrap !important;gap:.3rem !important;}
 .st-key-navrow>div{flex:1 1 0 !important;width:0;min-width:0 !important;}
 .st-key-nav button{min-height:3.1rem;padding:.3rem 0 !important;border-radius:12px !important;}
 .st-key-nav button,.st-key-nav button>div,.st-key-nav button>div>span{flex-direction:column !important;gap:1px !important;}
 .st-key-nav button p{font-size:.68rem !important;line-height:1.1;}
 .hero{background:none;border:none;padding:0;margin:0;}
 .hero h1{font-size:1.55rem !important;margin:0;padding:0;}
 .hero p{display:none;}
 .st-key-idle_art,.st-key-result_art{display:none;}
 iframe[title*="visage_cam"]{width:min(100%,44vh) !important;display:block;margin:0 auto;}
 .panel{padding:12px 14px;margin-bottom:0;border-radius:16px;}
 .ptitle{display:none;}
 .psub{font-size:.85rem;min-height:0;line-height:1.4;}
 .chip{padding:3px 10px;font-size:.7rem;margin-bottom:4px;}
 .bar{margin-top:8px;}
 [data-testid="stForm"]{padding:12px;border-radius:16px;}
 .vcard{padding:14px;} .vcard .vname{font-size:2rem;} .portrait.big{width:80px;height:80px;}
}
</style>
""", unsafe_allow_html=True)


def note_html(text, kind="info"):
    """A soft light box for messages (kind: info, warn, error, ok). Always readable, in any browser theme."""
    t = html.escape(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
    return f'<div class="note {kind}">{t}</div>'


def note(text, kind="info"):
    st.markdown(note_html(text, kind), unsafe_allow_html=True)


def hero(eyebrow, title, text):
    st.markdown(f'<div class="hero"><div class="eyebrow">{html.escape(eyebrow)}</div>'
                f'<h1>{html.escape(title)}</h1><p>{html.escape(text)}</p></div>', unsafe_allow_html=True)


def tile(n, label):
    return f'<div class="tile"><div class="n">{n}</div><div class="l">{html.escape(label)}</div></div>'


# ================================================================ model engine
@st.cache_resource(show_spinner="Loading the face model...")
def load_engine():
    path = os.path.join(BASE, "model_best.pt")
    if not os.path.exists(path):
        return None
    device = get_device()
    model, ckpt = load_model(path, device)
    cfg = {}
    cfg_path = os.path.join(BASE, "config.json")
    if os.path.exists(cfg_path):
        cfg = json.load(open(cfg_path))
    return {"model": model, "device": device, "detector": FaceDetector("cpu"), "cfg": cfg,
            "name": ckpt.get("name", "model")}


@st.cache_resource(show_spinner=False)
def guide_gif():
    return render_guide_gif(frames=54, size=480)


def portrait_jpeg(frame_rgb, box, out=200):
    """Square portrait around the detected face, as JPEG bytes (shown in the People page)."""
    h, w = frame_rgb.shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = int(1.7 * max(box[2] - box[0], box[3] - box[1]))
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    pad = side
    padded = cv2.copyMakeBorder(frame_rgb, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    crop = padded[y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side]
    crop = cv2.resize(crop, (out, out), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes() if ok else None


def img_tag(photo, cls="portrait"):
    return f'<img class="{cls}" src="data:image/jpeg;base64,{base64.b64encode(photo).decode()}">'


def embed_one(eng, crop):
    return embed(eng["model"], crop[None], eng["device"])[0]


# ====================================================================== camera
W, H = 640, 480
CAM_ERROR = ("The camera could not be opened. On a Mac, allow camera access for your terminal in "
             "System Settings > Privacy & Security > Camera, or check that no other app is using the camera.")
NO_MODEL = "`model_best.pt` was not found. Finish the notebook (it saves this file), then reload this page."


def open_cam(idx):
    cap = cv2.VideoCapture(int(idx), cv2.CAP_AVFOUNDATION) if sys.platform == "darwin" else cv2.VideoCapture(int(idx))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    return cap


class CameraWorker:
    """Keeps the picture smooth. One thread only reads the camera. A second thread finds the face and computes its
    embedding (about 10 times a second). The screen loop shows the newest picture at once and never waits for the AI."""

    def __init__(self, idx, engine):
        self.eng, self.cap = engine, open_cam(idx)
        self.ok = self.cap is not None
        self.lock, self._stop, self._threads = threading.Lock(), threading.Event(), []
        self.frame, self.fid, self.res, self.rid = None, 0, None, 0
        self.last_ok, self.error = time.time(), None

    def start(self):
        for fn in (self._grab, self._analyse):
            th = threading.Thread(target=fn, daemon=True)
            th.start()
            self._threads.append(th)

    def _grab(self):
        while not self._stop.is_set():
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.02)
                continue
            rgb = cv2.cvtColor(cv2.resize(cv2.flip(f, 1), (W, H)), cv2.COLOR_BGR2RGB)     # mirrored, like a selfie
            with self.lock:
                self.frame, self.fid, self.last_ok = rgb, self.fid + 1, time.time()

    def _analyse(self):
        seen = -1
        try:
            while not self._stop.is_set():
                with self.lock:
                    f, fid = self.frame, self.fid
                if f is None or fid == seen:
                    time.sleep(0.004)
                    continue
                seen = fid
                res, det = None, self.eng["detector"].detect(f, max_side=320)
                if det is not None:
                    box, pts, _ = det
                    crop = align_face(f, pts)
                    if crop is not None:
                        yaw, pitch = head_pose(pts)
                        res = {"box": box, "yaw": yaw, "pitch": pitch, "emb": embed_one(self.eng, crop), "frame": f}
                with self.lock:
                    self.res, self.rid = res, self.rid + 1
        except Exception as e:                                   # shown to the user by the screen loop
            self.error = repr(e)

    def latest(self):
        with self.lock:
            return self.frame, self.fid, self.res, self.rid

    def stop(self):
        self._stop.set()
        for th in self._threads:
            th.join(timeout=2)
        if self.cap is not None:
            self.cap.release()


def show(placeholder, canvas, width=560):
    """Send one picture to the browser (smaller and JPEG, so frames arrive quickly)."""
    small = cv2.resize(canvas, (width, int(canvas.shape[0] * width / canvas.shape[1])), interpolation=cv2.INTER_AREA)
    placeholder.image(small, output_format="JPEG", width="stretch")


# ================================================================== app state
def new_scan():
    return {"stage": "center", "samples": [], "center_n": 0, "pitches": [], "base_pitch": None,
            "filled": [False] * SECTORS, "hit": [False] * SECTORS, "hold": 0, "last_cap": 0.0,
            "last_s": None, "yaw": 0.0, "pitch": 0.0, "photo": None, "seeded": False}


def new_be():
    """State of the browser-camera enrollment."""
    return {"active": False, "name": "", "step": 0, "tries": 0, "samples": [], "photo": None, "base_pitch": None,
            "side_sign": 0, "filled": [0.0] * SECTORS, "last": None}


def new_br():
    """State of the browser-camera recognition."""
    return {"phase": "front", "tries": 0, "uid": None, "name": "", "score": None, "arr": None, "state": "idle", "sub": ""}


def new_bra():
    """State of the automatic recognition (camera in the browser)."""
    return {"active": False, "result": None}


def new_ws():
    """State of the automatic enrollment (camera in the browser)."""
    return {"S": new_scan(), "seq": -1, "hint": "", "stage": "center", "ring": [0.0] * SECTORS, "target": -1,
            "u": 0.0, "v": 0.0, "face": False, "pct": 0, "done": False}


ss = st.session_state
ss.setdefault("wkey", 0)
ss.setdefault("photo_mode", False)
ss.setdefault("bra", new_bra())
ss.setdefault("ws", new_ws())
ss.setdefault("wr", None)
ss.setdefault("be", new_be())
ss.setdefault("br", new_br())
ss.setdefault("reg_stage", "idle")       # idle | scanning | naming
ss.setdefault("scan", new_scan())
ss.setdefault("live", False)
ss.setdefault("page", "Enroll")

PAGES = [("Enroll", "face"), ("Recognize", "lock_open"), ("People", "group"), ("Activity", "history"), ("About", "info")]


def go(name):
    """Open a page. Also stops any camera that is running."""
    ss.page, ss.live, ss.reg_stage = name, False, "idle"
    ss.be, ss.br, ss.bra, ss.ws, ss.wr = new_be(), new_br(), new_bra(), new_ws(), None
    ss.wkey += 1


def start_scan():
    ss.scan = new_scan()
    ss.reg_stage = "scanning"


def cancel_scan():
    ss.reg_stage = "idle"
    ss.scan = new_scan()


def finish_scan():
    if len(ss.scan["samples"]) >= 6:
        ss.reg_stage = "naming"


def start_live():
    ss.live = True


def stop_live():
    ss.live = False


eng = load_engine()
_cfg = eng["cfg"] if eng else {}
# Starting value: the notebook's 1:N threshold, but never stricter than 0.80, and never below the 1:1 threshold.
default_thr = max(float(_cfg.get("verification_threshold", 0.0)), min(float(_cfg.get("threshold", 0.5)), 0.80))

DEFAULTS = {"thr": round(min(default_thr, 1.0), 2), "cam": 0, "live_check": True, "sens": 1.25, "margin": 0.04,
            "cam_mode": "live" if LOCAL else "browser"}
for _k, _v in DEFAULTS.items():
    ss.setdefault(_k, _v)                     # settings live in session_state so every page can read them
thr, cam_idx, liveness, sens, margin = ss["thr"], ss["cam"], ss["live_check"], ss["sens"], ss["margin"]


# ================================================================ admin gate
def admin_ok():
    """True only after the right ADMIN_PASSWORD was typed."""
    return bool(get_secret("ADMIN_PASSWORD")) and bool(ss.get("admin_ok"))


def admin_logout():
    ss.admin_ok = False


def admin_gate():
    """Private pages (People, Activity). Returns True when the visitor may see them."""
    if admin_ok():
        return True
    if not get_secret("ADMIN_PASSWORD"):
        note(kind="warn", text="This page is locked. Add `ADMIN_PASSWORD` to the app's secrets to unlock it.")
        return False
    note(kind="warn", text="This page is only for the project owner. Enter the admin password to open it.")
    with st.form("admin_form"):
        entered = st.text_input("Admin password", type="password")
        go_ = st.form_submit_button("Unlock", type="primary")
    if go_:
        if hmac.compare_digest(str(entered), str(get_secret("ADMIN_PASSWORD"))):
            ss.admin_ok = True
            st.rerun()
        else:
            note(kind="error", text="Wrong password.")
    return False


# ================================================================ small helpers
def panel_html(title, sub, pct=None, step=0):
    names = ["Center", "Move", "Name"]
    chips = "".join(f'<span class="chip {"done" if i < step else ("now" if i == step else "")}">{i + 1} · {n}</span>'
                    for i, n in enumerate(names))
    bar = (f'<div class="bar"><div style="width:{pct}%"></div></div><div class="pct">{pct}% COMPLETE</div>'
           if pct is not None else "")
    return (f'<div class="panel">{chips}<div class="ptitle">{html.escape(title)}</div>'
            f'<div class="psub">{html.escape(sub)}</div>{bar}</div>')


def direction_words(sector):
    a = sector_angle(sector)
    dx, dy = math.cos(a), math.sin(a)
    parts = []
    if dy < -0.38:
        parts.append("up")
    if dy > 0.38:
        parts.append("down")
    if dx > 0.38:
        parts.append("to the right")
    if dx < -0.38:
        parts.append("to the left")
    return " and ".join(parts) if parts else "around"


CARD = {"idle": ("Waiting", "#8d7767"), "checking": ("Looking", "#B5775A"), "unknown": ("Not recognised", "#B4655E"),
        "liveness": ("One more step", "#B58B3C"), "granted": ("Access granted", "#5E8566")}


def card_html(state, name="", sub="", score=None, thr_=None, photo=None):
    label, color = CARD[state]
    big = html.escape(name) if name else {"idle": "No face yet", "checking": "…", "unknown": "Unknown",
                                          "liveness": "Verifying", "granted": ""}[state]
    meter = ""
    if score is not None and thr_ is not None:
        fill = max(0.0, min(1.0, score)) * 100
        meter = (f'<div class="meter"><div style="width:{fill:.0f}%;background:{color}"></div>'
                 f'<i style="left:{max(0.0, min(1.0, thr_)) * 100:.0f}%"></i></div>')
    pic = img_tag(photo, "portrait big") if (photo and state == "granted") else ""
    return (f'<div class="vcard">{pic}<div class="lab" style="color:{color}">{label}</div>'
            f'<div class="vname">{big}</div><div class="vsub">{html.escape(sub)}</div>{meter}</div>')


# ===================================================================== HOME
def page_about():
    hero("About", "About Visage", "What the app is, how it works and how well it performs.")
    st.markdown("Enroll your face with your camera, then be recognised by name. Only numbers that describe "
                "each face and one small portrait are stored, and enrolled details cannot be edited or deleted.")
    users, today = db_list_users(), db_today_stats()
    st.write("")
    with st.container(key="tiles"):
        c = st.columns(4)
    c[0].markdown(tile(len(users), "People enrolled"), unsafe_allow_html=True)
    c[1].markdown(tile(sum(u["samples"] for u in users), "Face samples"), unsafe_allow_html=True)
    c[2].markdown(tile(today["granted"], "Granted today"), unsafe_allow_html=True)
    c[3].markdown(tile(today["total"] - today["granted"], "Denied today"), unsafe_allow_html=True)
    st.write("")
    st.markdown("### Last 14 days")
    daily = db_daily_counts()
    if daily:
        st.bar_chart(pd.DataFrame(daily).set_index("day")[["granted", "denied"]], color=["#7C9A82", "#C98F85"])
    else:
        note(kind="info", text="Nothing here yet. Enroll someone, then open Recognize.")
    st.write("")
    st.markdown("### How it works")
    s = st.columns(3, gap="medium")
    steps = [("01", "Enroll", "Take a few photos with your camera while you turn your head. On your own computer a live ring guides you instead."),
             ("02", "Recognise", "The camera turns your face into 512 numbers and compares them with everyone enrolled."),
             ("03", "Locked and private", "Once someone is enrolled, nobody can edit or delete them from the app. The people list and the log are for the owner only.")]
    for col, (n, t, d) in zip(s, steps):
        col.markdown(f'<div class="step"><div class="no">{n}</div><b>{t}</b><span>{d}</span></div>', unsafe_allow_html=True)
    if not eng:
        note(kind="warn", text=NO_MODEL)
    show_results()


def show_results():
    st.markdown("### Results")
    cfg = eng["cfg"] if eng else {}
    c = st.columns(3)
    c[0].metric("LFW accuracy", f"{cfg['lfw_accuracy'] * 100:.1f}%" if "lfw_accuracy" in cfg else "-")
    c[1].metric("ROC-AUC", cfg.get("lfw_auc", "-"))
    c[2].metric("Match threshold", DEFAULTS["thr"])
    for title, table, picture in [("Verification", "results_verification.csv", "verification_results.png"),
                                  ("Identification", "results_identification.csv", None),
                                  ("Occlusion", "results_occlusion.csv", None),
                                  ("Model comparison", None, "model_comparison.png"),
                                  ("Training curves", None, "training_curves.png")]:
        files = [os.path.join(BASE, n) for n in (table, picture) if n]
        files = [p for p in files if os.path.exists(p)]
        if files:
            with st.expander(title):
                for p in files:
                    if p.endswith(".csv"):
                        st.dataframe(pd.read_csv(p), hide_index=True, width="stretch")
                    else:
                        st.image(p, width="stretch")
    st.caption(f"Model: {eng['name'] if eng else 'not found'}. Database: {database_kind()}.")


# ================================================================== ENROLL
def page_register():
    hero("Enroll", "Set up a new face", "Place your face in the circle, then slowly move your head in a circle, "
         "just like setting up Face ID on a phone.")
    if ss.get("flash"):
        note(kind="ok", text=ss.pop("flash"))
        st.balloons()
    if not eng:
        note(kind="error", text=NO_MODEL)
        return
    if not use_live():
        if web_auto():
            page_register_auto()
        else:
            page_register_browser()
        return
    S = ss.scan
    left, right = st.columns([1.15, 1], gap="large")
    video = left.empty()
    with right:
        panel_ph = st.empty()
        if ss.reg_stage == "idle":
            st.button("Begin face scan", type="primary", width="stretch", on_click=start_scan)
        elif ss.reg_stage == "scanning":
            b1, b2 = st.columns(2)
            b1.button("Finish now", width="stretch", on_click=finish_scan,
                      disabled=len(S["samples"]) < 6, help="Available after a few angles are captured.")
            b2.button("Cancel", width="stretch", on_click=cancel_scan)

    if ss.reg_stage == "idle":
        video.image(guide_gif(), width="stretch")
        panel_ph.markdown(panel_html("Here is how it works",
                                     "First center your face. Then move your head slowly in a circle, as in the picture, "
                                     "until the whole ring is filled. It takes about 15 seconds. "
                                     "Tip: face a window or lamp, and take off sunglasses and hats.", None, 0),
                          unsafe_allow_html=True)
        return

    if ss.reg_stage == "naming":
        canvas = blank_canvas()
        draw_ring(canvas, [True] * SECTORS, success=True)
        draw_check(canvas)
        video.image(canvas, width="stretch")
        panel_ph.markdown(panel_html("Scan complete", f"{len(S['samples'])} face samples captured. "
                                     "Enter a name to finish.", 100, 2), unsafe_allow_html=True)
        _, names, vecs = db_gallery()
        samples = np.stack([v for _, v in S["samples"]])
        if len(vecs):
            row_best = (vecs @ samples.T).max(1)
            if row_best.max() >= thr:
                note(kind="warn", text=f"This face already looks like **{names[int(np.argmax(row_best))]}** "
                           f"(similarity {row_best.max():.2f}).")
        with right:
            if S["photo"]:
                st.markdown(img_tag(S["photo"]), unsafe_allow_html=True)
            with st.form("save_form", clear_on_submit=True):
                name = st.text_input("Name", placeholder="For example: Talal")
                ok = st.form_submit_button("Save person", type="primary", width="stretch")
            st.button("Discard and start again", on_click=cancel_scan, width="stretch")
        if ok:
            name = name.strip()
            if not name:
                note(kind="error", text="Please type a name.")
            elif name.lower() in [u["name"].lower() for u in db_list_users()]:
                note(kind="error", text="That name is already enrolled. Please use a different name.")
            else:
                db_add_user(name, S["samples"], S["photo"])
                ss.flash = f"{name} is enrolled with {len(S['samples'])} face samples."
                cancel_scan()
                st.rerun()
        return

    # ---------------------------------------------------------- live scanning
    run_enroll_scan(video, panel_ph)


def head_vector(S):
    """Head position as (u, v). Length 1.0 = turned far enough to fill that part of the ring."""
    return S["yaw"] / (0.16 / sens), (S["pitch"] - S["base_pitch"]) / (0.09 / sens)


def enroll_step(S, res, now, spill=1, hold_need=3):
    """Update the scan from the newest camera analysis. Returns (hint, colour of the face brackets)."""
    if res is None:
        S["hold"] = 0
        return ("Position your face inside the circle" if S["stage"] == "center" else "Keep your face in the circle"), TAN
    box = res["box"]
    if not S["seeded"]:                                  # start the smoothing at the real head position, not at zero
        S["yaw"], S["pitch"], S["seeded"] = res["yaw"], res["pitch"], True
    else:
        S["yaw"], S["pitch"] = 0.5 * S["yaw"] + 0.5 * res["yaw"], 0.5 * S["pitch"] + 0.5 * res["pitch"]
    fh, fw = res["frame"].shape[:2]
    size_ok = (box[2] - box[0]) >= 0.20 * fw
    if S["stage"] == "center":
        centered = abs((box[0] + box[2]) / 2 - fw / 2) < 0.22 * fw and abs((box[1] + box[3]) / 2 - fh / 2) < 0.28 * fh
        ok = size_ok and centered and abs(S["yaw"]) < 0.12
        hint = ("Move a little closer" if not size_ok else "Center your face in the circle" if not centered
                else "Look straight at the camera" if abs(S["yaw"]) >= 0.12 else "Perfect, hold still")
        S["hold"] = S["hold"] + 1 if ok else 0
        if ok and S["hold"] >= hold_need and now - S["last_cap"] > 0.4:
            S["samples"].append(("front", res["emb"]))
            if S["photo"] is None:
                S["photo"] = portrait_jpeg(res["frame"], box)
            S["pitches"].append(S["pitch"])
            S["center_n"] += 1
            S["last_cap"] = now
            if S["center_n"] >= 2:
                S["base_pitch"], S["stage"] = float(np.mean(S["pitches"])), "orbit"
        return hint, (SAGE if ok else TAN)
    u, v = head_vector(S)
    col = TAN
    if size_ok and math.hypot(u, v) >= 1.0:
        cur = sector_of(math.atan2(v, u))
        col = SAGE
        if not S["hit"][cur] and now - S["last_cap"] > 0.2:
            S["samples"].append(("orbit", res["emb"]))
            S["hit"][cur], S["last_cap"], S["last_s"] = True, now, cur
            for d in range(-spill, spill + 1):
                S["filled"][(cur + d) % SECTORS] = True
    return ("Move a little closer" if not size_ok else ""), col


SCAN_FPS = 24


def run_enroll_scan(video, panel_ph):
    S = ss.scan
    worker = CameraWorker(cam_idx, eng)
    if not worker.ok:
        panel_ph.markdown(note_html(CAM_ERROR, "error"), unsafe_allow_html=True)
        ss.reg_stage = "idle"
        return
    worker.start()
    anim = [1.0 if f else 0.0 for f in S["filled"]]              # ring fill, eased from 0 to 1 for smooth motion
    sm = {"u": 0.0, "v": 0.0, "box": None, "target": None}
    hint, box_col, last_rid, last_ui = "Position your face inside the circle", TAN, -1, None
    t0 = prev = time.time()
    try:
        while True:
            loop_t = time.time()
            if worker.error or loop_t - worker.last_ok > 3:
                panel_ph.markdown(note_html("The camera stopped sending pictures. " + CAM_ERROR, "error"),
                                  unsafe_allow_html=True)
                ss.reg_stage = "idle"
                return
            frame, _, res, rid = worker.latest()
            if frame is None:
                time.sleep(0.01)
                continue
            t, dt_ = loop_t - t0, min(0.1, loop_t - prev)
            prev = loop_t
            if rid != last_rid:                                   # a new face analysis arrived
                last_rid = rid
                hint, box_col = enroll_step(S, res, loop_t)
                sm["target"] = res["box"] if res is not None else None
            if sum(S["filled"]) >= 22 and sum(S["hit"]) >= 8:
                ss.reg_stage = "naming"
                st.rerun()

            # smooth everything that moves, every frame
            for k in range(SECTORS):
                anim[k] += ((1.0 if S["filled"][k] else 0.0) - anim[k]) * min(1.0, dt_ * 8)
            tb = sm["target"]
            if tb is None:
                sm["box"] = None
            else:
                tb = np.array(tb, float)
                sm["box"] = tb if sm["box"] is None else sm["box"] + (tb - sm["box"]) * min(1.0, dt_ * 12)
            u, v = head_vector(S) if (S["stage"] == "orbit" and sm["box"] is not None) else (0.0, 0.0)
            sm["u"] += (u - sm["u"]) * min(1.0, dt_ * 10)
            sm["v"] += (v - sm["v"]) * min(1.0, dt_ * 10)

            shown, target = hint, None
            if S["stage"] == "orbit":
                start = (S["last_s"] if S["last_s"] is not None else -1) + 1
                target = next(((start + i) % SECTORS for i in range(SECTORS) if not S["filled"][(start + i) % SECTORS]), None)
                if not hint:
                    shown = ("Slowly move your head " + direction_words(target)) if target is not None else "Keep going, nearly there"

            canvas = camera_canvas(frame)
            if S["stage"] == "center":
                draw_ring(canvas, None, t, wave=True)
            else:
                draw_ring(canvas, anim, t)
                if target is not None:
                    draw_target(canvas, target, t)
            if sm["box"] is not None:
                draw_brackets(canvas, box_to_canvas(sm["box"], W, H), box_col)
                if S["stage"] == "orbit":
                    draw_head_marker(canvas, sm["u"], sm["v"])
            draw_hint(canvas, shown)
            show(video, canvas)

            pct = (int(10 * S["center_n"] / 2 + 90 * sum(S["filled"]) / SECTORS) if S["stage"] == "orbit"
                   else int(10 * S["center_n"] / 2))
            ui = (S["stage"], pct, shown)
            if ui != last_ui:
                title = "Center your face" if S["stage"] == "center" else "Move your head slowly"
                panel_ph.markdown(panel_html(title, shown, pct, 0 if S["stage"] == "center" else 1), unsafe_allow_html=True)
                last_ui = ui
            time.sleep(max(0.0, 1.0 / SCAN_FPS - (time.time() - loop_t)))
    finally:
        worker.stop()


# ================================================================ RECOGNIZE
LIVE_YAW = 0.20


def page_recognize():
    hero("Recognize", "Look at the camera", "Your name appears when your face matches an enrolled person.")
    if not eng:
        note(kind="error", text=NO_MODEL)
        return
    ids, names, vecs = db_gallery()
    if len(ids) == 0:
        note(kind="warn", text="Nobody is enrolled yet. Open **Enroll** first.")
        return
    if not use_live():
        if web_auto():
            page_recognize_auto(ids, names, vecs)
        else:
            page_recognize_browser(ids, names, vecs)
        return
    left, right = st.columns([1.15, 1], gap="large")
    video = left.empty()
    with right:
        card_ph = st.empty()
        if ss.live:
            st.button("Stop camera", width="stretch", on_click=stop_live)
        else:
            st.button("Start recognition", type="primary", width="stretch", on_click=start_live)
    if not ss.live:
        video.image(blank_canvas(), width="stretch")
        card_ph.markdown(card_html("idle", sub="Press Start recognition to open the camera."), unsafe_allow_html=True)
        return

    run_recognition(video, card_ph, ids, names, vecs)


def run_recognition(video, card_ph, ids, names, vecs):
    worker = CameraWorker(cam_idx, eng)
    if not worker.ok:
        card_ph.markdown(note_html(CAM_ERROR, "error"), unsafe_allow_html=True)
        ss.live = False
        return
    worker.start()
    groups = {int(u): np.where(ids == u)[0] for u in np.unique(ids)}      # sample positions of each person
    uname = {int(ids[i]): names[i] for i in range(len(ids))}
    recent, challenge, unknown_n = [], None, 0
    granted_until, granted_name, granted_uid, photos = 0.0, "", None, {}
    last_log, last_card, frame_n, last_rid = {}, None, 0, -1
    cur = {"state": "idle", "name": "", "sub": "", "arrow": None, "score": None, "closest": ""}
    sm = {"box": None, "target": None}
    t0 = prev = time.time()

    def log(uid, name, score, result):
        key = (name, result)
        if time.time() - last_log.get(key, 0) > 6:
            db_add_log(uid, name, score, result)
            last_log[key] = time.time()

    try:
        while ss.live:
            loop_t = time.time()
            if worker.error or loop_t - worker.last_ok > 3:
                card_ph.markdown(note_html("The camera stopped sending pictures. " + CAM_ERROR, "error"),
                                 unsafe_allow_html=True)
                ss.live = False
                return
            frame, _, res, rid = worker.latest()
            if frame is None:
                time.sleep(0.01)
                continue
            frame_n += 1
            now, t, dt_ = loop_t, loop_t - t0, min(0.1, loop_t - prev)
            prev = loop_t

            if rid != last_rid:                                   # a new face analysis arrived: decide
                last_rid = rid
                state, name, sub, arrow, score, closest = "idle", "", "", None, None, ""
                if res is not None:
                    sims = vecs @ res["emb"]
                    per = {u: float(np.sort(sims[ix])[-3:].mean()) for u, ix in groups.items()}   # mean of the 3 best samples
                    ranked = sorted(per.items(), key=lambda kv: -kv[1])
                    uid, score = ranked[0]
                    who = closest = uname[uid]
                    second = ranked[1][1] if len(ranked) > 1 else -1.0
                    matched = score >= thr and (score - second) >= margin
                    recent = (recent + [who if matched else None])[-5:]
                    state = "checking"
                    if challenge:
                        state, name, arrow = "liveness", challenge["name"], challenge["dir"]
                        sub = f"Please turn your head {challenge['dir']}"
                        done = res["yaw"] < -LIVE_YAW if challenge["dir"] == "left" else res["yaw"] > LIVE_YAW
                        if done:
                            granted_until, granted_name, granted_uid = now + 3, challenge["name"], challenge["uid"]
                            log(challenge["uid"], challenge["name"], challenge["score"], "granted")
                            challenge, recent = None, []
                        elif now - challenge["t"] > 7:
                            log(challenge["uid"], challenge["name"], challenge["score"], "liveness_failed")
                            challenge, recent = None, []
                    elif matched and recent.count(who) >= 3:
                        unknown_n = 0
                        if liveness:
                            challenge = {"name": who, "uid": uid, "score": score, "t": now,
                                         "dir": random.choice(["left", "right"])}
                        else:
                            granted_until, granted_name, granted_uid = now + 3, who, uid
                            log(uid, who, score, "granted")
                            recent = []
                    elif matched:
                        unknown_n = 0
                    else:
                        unknown_n += 1
                        if unknown_n >= 4:
                            state = "unknown"
                        if unknown_n == 10:
                            log(None, "Unknown", score, "unknown")
                else:
                    recent, unknown_n = [], 0
                    if challenge and now - challenge["t"] > 7:
                        challenge = None
                cur = {"state": state, "name": name, "sub": sub, "arrow": arrow, "score": score, "closest": closest}
                sm["target"] = res["box"] if res is not None else None

            state, name, sub, arrow = cur["state"], cur["name"], cur["sub"], cur["arrow"]
            if now < granted_until:
                state, name, sub = "granted", granted_name, "Welcome back"
                if granted_uid not in photos:
                    photos[granted_uid] = db_get_photo(granted_uid)
            elif state in ("checking", "unknown") and cur["closest"]:
                sub = (f"Closest: {cur['closest']} · match {cur['score']:.2f}, needs {thr:.2f}" if state == "checking"
                       else f"Not recognised. Closest: {cur['closest']} · {cur['score']:.2f}")

            tb = sm["target"]
            if tb is None:
                sm["box"] = None
            else:
                tb = np.array(tb, float)
                sm["box"] = tb if sm["box"] is None else sm["box"] + (tb - sm["box"]) * min(1.0, dt_ * 12)

            if state == "granted":
                canvas = camera_canvas(frame, wash=SAGE, wash_alpha=0.10)
                draw_ring(canvas, [1.0] * SECTORS, success=True)
                draw_check(canvas)
                col, hint = SAGE, f"Welcome, {name}"
            elif state == "unknown":
                canvas = camera_canvas(frame)
                draw_ring(canvas, None, color_empty=(214, 160, 154))
                col, hint = ROSE, "Not recognised"
            elif state == "liveness":
                canvas = camera_canvas(frame)
                draw_ring(canvas, None, t, wave=True, tone=GOLD)
                draw_chevrons(canvas, arrow, t)
                col, hint = GOLD, f"{name}, turn your head {arrow}"
            else:
                canvas = camera_canvas(frame)
                draw_ring(canvas, None, t, wave=True)
                draw_scan_arc(canvas, t)
                col, hint = TAN, ("Looking for you..." if sm["box"] is not None else "Show your face to the camera")
            if sm["box"] is not None:
                draw_brackets(canvas, box_to_canvas(sm["box"], W, H), col)
            draw_hint(canvas, hint)
            show(video, canvas)

            key = (state, name, sub)
            if key != last_card or frame_n % 8 == 0:
                card_ph.markdown(card_html(state, name, sub, cur["score"] if state in ("checking", "unknown") else None, thr,
                                           photos.get(granted_uid) if state == "granted" else None), unsafe_allow_html=True)
                last_card = key
            time.sleep(max(0.0, 1.0 / SCAN_FPS - (time.time() - loop_t)))
    finally:
        worker.stop()


# ======================================================= BROWSER CAMERA (works online, on phones and laptops)
BROWSER_POSES = [("front", "Look straight at the camera"), ("side1", "Turn your head to one side"),
                 ("side2", "Now turn to the other side"), ("up", "Tilt your head up a little"),
                 ("down", "Tilt your head down a little")]


def use_live():
    """The smooth live camera only exists when the app runs on your own computer."""
    return LOCAL and ss.get("cam_mode") == "live"


def decode_photo(file, max_side=640):
    """A photo from the browser camera -> upright RGB array, at most 640 pixels on the long side."""
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(file.getvalue()))).convert("RGB")
    arr = np.asarray(img)
    k = max_side / max(arr.shape[:2])
    if k < 1:
        arr = cv2.resize(arr, (int(arr.shape[1] * k), int(arr.shape[0] * k)), interpolation=cv2.INTER_AREA)
    return arr


def analyse_photo(arr):
    """Find the face in one photo and compute its embedding. Returns None if there is no usable face."""
    det = eng["detector"].detect(arr, max_side=640)
    if det is None:
        return None
    box, pts, _ = det
    crop = align_face(arr, pts)
    if crop is None:
        return None
    yaw, pitch = head_pose(pts)
    return {"box": box, "yaw": yaw, "pitch": pitch, "emb": embed_one(eng, crop), "frame": arr}


def identify(emb, ids, names, vecs):
    """Best enrolled person for one face. A person's score is the mean of their 3 best samples."""
    per = {int(u): float(np.sort(vecs[ids == u] @ emb)[-3:].mean()) for u in np.unique(ids)}
    ranked = sorted(per.items(), key=lambda kv: -kv[1])
    uid, score = ranked[0]
    return uid, names[int(np.where(ids == uid)[0][0])], score, (ranked[1][1] if len(ranked) > 1 else -1.0)


def photo_canvas(arr, filled=None, state="idle", hint=""):
    """The round window with the last photo, the ring and one line of text."""
    canvas = camera_canvas(arr) if arr is not None else blank_canvas()
    if state == "granted":
        draw_ring(canvas, [1.0] * SECTORS, success=True)
        draw_check(canvas)
    elif state in ("unknown", "warn"):
        draw_ring(canvas, None, color_empty=(214, 160, 154))
    else:
        draw_ring(canvas, filled)
    draw_hint(canvas, hint)
    return canvas


def check_pose(B, pose, res, arr):
    """Is this photo good for the requested angle? Returns (ok, message if not ok)."""
    if res is None:
        return False, "We could not see a face. Face the light, hold the camera at eye level and try again."
    if (res["box"][2] - res["box"][0]) < 0.16 * arr.shape[1]:
        return False, "Move a little closer to the camera."
    yaw, pitch = res["yaw"], res["pitch"]
    base = B["base_pitch"] if B["base_pitch"] is not None else 0.5
    if pose == "front":
        return abs(yaw) < 0.15, "Look straight at the camera, then take the photo."
    if pose == "side1":
        return abs(yaw) >= 0.12, "Turn your head a bit more to the side."
    if pose == "side2":
        return (abs(yaw) >= 0.12 and yaw * B["side_sign"] < 0), "Turn to the OTHER side, a little further."
    if pose == "up":
        return pitch < base - 0.04, "Tilt your head up a little more."
    return pitch > base + 0.04, "Tilt your head down a little more."


def be_retake():
    ss.be["tries"] += 1


def be_skip():
    ss.be["step"] += 1
    ss.be["tries"] = 0


def be_finish():
    ss.be["step"] = len(BROWSER_POSES)


def be_cancel():
    ss.be = new_be()


def page_register_browser():
    B, n = ss.be, len(BROWSER_POSES)
    st.button("Back to the automatic camera", on_click=set_photo_mode, args=(False,))
    left, right = st.columns([1.1, 1], gap="large")
    video = left.empty()

    if not B["active"]:                                           # step 0: name and consent
        video.image(guide_gif(), width="stretch")
        with right:
            st.markdown(panel_html("Enroll with your camera",
                                   "You will take 5 quick photos while turning your head: straight, to each side, up and "
                                   "down. Use good light and take off sunglasses and hats.", None, 0), unsafe_allow_html=True)
            with st.form("be_start"):
                name = st.text_input("Your name", placeholder="For example: Talal")
                agree = st.checkbox("I agree that numbers describing my face, and one small portrait, are stored for this "
                                    "project. I am enrolling myself.")
                ok = st.form_submit_button("Start", type="primary", width="stretch")
            if ok:
                name = name.strip()
                if not name:
                    note(kind="error", text="Please type your name.")
                elif name.lower() in [u["name"].lower() for u in db_list_users()]:
                    note(kind="error", text="That name is already enrolled. Please use a different name.")
                elif not agree:
                    note(kind="error", text="Please tick the box to continue.")
                else:
                    ss.be = new_be()
                    ss.be.update(active=True, name=name)
                    st.rerun()
        return

    if B["step"] >= n:                                            # all photos taken: save
        if len(B["samples"]) < 3:
            note(kind="error", text="We need at least 3 good photos. Please start again.")
            st.button("Start again", on_click=be_cancel)
            return
        _, other_names, other_vecs = db_gallery()
        look_alike = ""
        if len(other_vecs):
            sims = other_vecs @ np.stack([v for _, v in B["samples"]]).T
            if sims.max() >= thr:
                look_alike = f" Note: this face looks a lot like {other_names[int(np.argmax(sims.max(1)))]}."
        db_add_user(B["name"], B["samples"], B["photo"])
        ss.flash = f"{B['name']} is enrolled with {len(B['samples'])} photos.{look_alike}"
        ss.be = new_be()
        st.rerun()

    step = B["step"]
    pose, text = BROWSER_POSES[step]
    show(video, photo_canvas(B["last"], B["filled"], "idle", f"Photo {step + 1} of {n}: {text}"))
    with right:
        st.markdown(panel_html(f"Photo {step + 1} of {n}", f"{text}. Then press the camera button below.",
                               int(100 * step / n), 0 if step == 0 else 1), unsafe_allow_html=True)
        shot = st.camera_input("Take a photo", key=f"be_cam_{step}_{B['tries']}", label_visibility="collapsed")
        if shot is not None:
            with st.spinner("Checking your photo..."):
                arr = decode_photo(shot)
                res = analyse_photo(arr)
            ok, msg = check_pose(B, pose, res, arr)
            if ok:
                B["samples"].append((pose, res["emb"]))
                if pose == "front":
                    B["base_pitch"], B["photo"] = res["pitch"], portrait_jpeg(arr, res["box"])
                else:
                    if pose == "side1":
                        B["side_sign"] = 1 if res["yaw"] > 0 else -1
                    u, v = res["yaw"] / 0.16, (res["pitch"] - B["base_pitch"]) / 0.09
                    s0 = sector_of(math.atan2(v, u))
                    for d in range(-2, 3):
                        B["filled"][(s0 + d) % SECTORS] = 1.0
                B["last"], B["step"], B["tries"] = arr, step + 1, 0
                st.rerun()
            show(video, photo_canvas(arr, B["filled"], "warn", "Let's try that again"))
            note(kind="warn", text=msg)
            st.button("Retake this photo", type="primary", on_click=be_retake, width="stretch")
        b1, b2, b3 = st.columns(3)
        b1.button("Skip this angle", on_click=be_skip, width="stretch", disabled=step == 0)
        b2.button("Finish now", on_click=be_finish, width="stretch", disabled=len(B["samples"]) < 3)
        b3.button("Cancel", on_click=be_cancel, width="stretch")


def br_again():
    ss.br = new_br()


def br_retake():
    ss.br["tries"] += 1


def page_recognize_browser(ids, names, vecs):
    B = ss.br
    st.button("Back to the automatic camera", on_click=set_photo_mode, args=(False,))
    left, right = st.columns([1.1, 1], gap="large")
    video = left.empty()

    if B["state"] != "idle":                                      # a result is ready
        ok_ = B["state"] == "granted"
        show(video, photo_canvas(B["arr"], None, "granted" if ok_ else "unknown",
                                 f"Welcome, {B['name']}" if ok_ else "Not recognised"))
        with right:
            if ok_:
                st.markdown(card_html("granted", B["name"], B["sub"], None, None, db_get_photo(B["uid"])), unsafe_allow_html=True)
            else:
                st.markdown(card_html("unknown", "" if B["state"] == "unknown" else "Not verified", B["sub"],
                                      B["score"] if B["state"] == "unknown" else None, thr), unsafe_allow_html=True)
            st.button("Next person" if ok_ else "Try again", type="primary", on_click=br_again, width="stretch")
        return

    phase = B["phase"]
    text = "Look straight at the camera" if phase == "front" else f"Hi {B['name']}! Now turn your head to one side"
    show(video, photo_canvas(B["arr"], None if phase == "front" else [0.5] * SECTORS, "idle", text))
    with right:
        st.markdown(panel_html("Take a photo" if phase == "front" else "One more step",
                               f"{text}. Then press the camera button below.", None, 0), unsafe_allow_html=True)
        shot = st.camera_input("Take a photo", key=f"br_cam_{phase}_{B['tries']}", label_visibility="collapsed")
        if shot is None:
            return
        with st.spinner("Checking your photo..."):
            arr = decode_photo(shot)
            res = analyse_photo(arr)
            uid, who, score, second = identify(res["emb"], ids, names, vecs) if res is not None else (None, "", 0.0, 0.0)
        if res is None:
            note(kind="warn", text="We could not see a face. Face the light, hold the camera at eye level and try again.")
            st.button("Retake", type="primary", on_click=br_retake, width="stretch")
            return
        if phase == "front":
            B["arr"] = arr
            if not (score >= thr and (score - second) >= margin):
                db_add_log(None, "Unknown", score, "unknown")
                B.update(state="unknown", score=score, sub=f"Closest: {who} · {score:.2f}, needs {thr:.2f}")
            elif liveness:
                B.update(phase="turn", uid=uid, name=who, score=score, tries=0)
            else:
                db_add_log(uid, who, score, "granted")
                B.update(state="granted", uid=uid, name=who, score=score, sub="Welcome back")
            st.rerun()
        if abs(res["yaw"]) < 0.12:                                # second photo: head not turned enough
            note(kind="warn", text="Turn your head a little more to the side, then take the photo again.")
            st.button("Retake", type="primary", on_click=br_retake, width="stretch")
            return
        B["arr"] = arr
        if uid == B["uid"] and score >= max(0.0, thr - 0.10):
            db_add_log(B["uid"], B["name"], B["score"], "granted")
            B.update(state="granted", sub="Welcome back")
        else:
            db_add_log(B["uid"], B["name"], B["score"], "liveness_failed")
            B.update(state="failed", score=None, sub="The second photo did not match the first. Please try again.")
        st.rerun()


# ======================================================= AUTOMATIC CAMERA (a small page that runs in the visitor's browser)
# The browser opens the camera, draws the ring and the instructions itself (so the animation is always smooth) and sends
# one picture at a time to this server. The server finds the face, decides what to do next and answers. No video
# connection is needed, so it works on phones and strict networks.
_CAM_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8">
<style>
html,body{margin:0;padding:0;background:transparent;overflow:hidden;}
#wrap{width:100%;position:relative;}
canvas{width:100%;height:auto;display:block;border-radius:24px;background:#FBF8F3;}
#vid{position:absolute;left:0;top:0;width:2px;height:2px;opacity:0.01;pointer-events:none;}
</style></head>
<body>
<div id="wrap"><canvas id="c" width="640" height="720"></canvas><video id="vid" autoplay playsinline muted></video></div>
<script>
(function () {
  var S = 640, CH = 720, CX = 320, CY = 316, R = 226, NT = 72, NS = 24;
  var IVORY = "#FBF8F3", COCOA = "#5A4336";
  var SAND = [226, 213, 198], TAN = [212, 168, 140], TERRA = [181, 119, 90], SAGE = [124, 154, 130],
      ROSE = [180, 101, 94], GOLD = [201, 164, 92];

  var canvas = document.getElementById("c"), ctx = canvas.getContext("2d");
  var vid = document.getElementById("vid"), wrap = document.getElementById("wrap");
  var tmp = document.createElement("canvas"), tctx = tmp.getContext("2d");

  // ---- talking to Streamlit (the standard component messages)
  function post(type, extra) {
    var m = { isStreamlitMessage: true, type: type };
    for (var k in (extra || {})) m[k] = extra[k];
    window.parent.postMessage(m, "*");
  }
  function setValue(v) { post("streamlit:setComponentValue", { value: v, dataType: "json" }); }
  function setHeight() {
    var w = document.documentElement.clientWidth || S;
    post("streamlit:setFrameHeight", { height: Math.ceil(w * CH / S) + 2 });
  }

  // ---- what the server tells us to show
  var A = { mode: "enroll", hint: "", stage: "center", ring: [], target: -1, u: 0, v: 0, face: false,
            done: false, ack: -1, state: "idle", name: "", arrow: "" };
  var fill = []; for (var i = 0; i < NS; i++) fill.push(0);
  var mu = 0, mv = 0;
  var camReady = false, camError = "", seq = -1, awaiting = false, lastSend = 0, sentAt = 0;

  function onRender(args) {
    for (var k in args) A[k] = args[k];
    if (A.ack >= seq) awaiting = false;
    setHeight();
  }
  window.addEventListener("message", function (ev) {
    var d = ev.data;
    if (d && d.type === "streamlit:render") onRender(d.args || {});
  });
  window.addEventListener("resize", setHeight);

  // ---- camera
  function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      camError = "unavailable"; setValue({ error: "unavailable", seq: -2 }); return;
    }
    navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } }, audio: false })
      .then(function (stream) {
        vid.srcObject = stream;
        var p = vid.play(); if (p && p.catch) p.catch(function () {});
        camReady = true;
      })
      .catch(function (e) {
        camError = (e && e.name) ? e.name : "error";
        setValue({ error: camError, seq: -2 });
      });
  }

  // ---- helpers for drawing
  function mix(a, b, t) {
    t = Math.max(0, Math.min(1, t));
    return [Math.round(a[0] + (b[0] - a[0]) * t), Math.round(a[1] + (b[1] - a[1]) * t), Math.round(a[2] + (b[2] - a[2]) * t)];
  }
  function rgb(c, a) { return "rgba(" + c[0] + "," + c[1] + "," + c[2] + "," + (a === undefined ? 1 : a) + ")"; }

  function drawDisc(wash, washAlpha) {
    ctx.save();
    ctx.beginPath(); ctx.arc(CX, CY, R, 0, Math.PI * 2); ctx.clip();
    if (camReady && vid.videoWidth) {
      var vw = vid.videoWidth, vh = vid.videoHeight, s = Math.min(vw, vh) * 0.92;
      ctx.save(); ctx.translate(CX + R, CY - R); ctx.scale(-1, 1);          // mirrored, like a selfie
      try { ctx.drawImage(vid, (vw - s) / 2, (vh - s) / 2, s, s, 0, 0, 2 * R, 2 * R); } catch (e) {}
      ctx.restore();
      ctx.fillStyle = "rgba(255,236,220,0.06)"; ctx.fillRect(CX - R, CY - R, 2 * R, 2 * R);
    } else {
      var g = ctx.createRadialGradient(CX, CY, 10, CX, CY, R);
      g.addColorStop(0, "#F4EDE3"); g.addColorStop(1, "#E6D8C6");
      ctx.fillStyle = g; ctx.fillRect(CX - R, CY - R, 2 * R, 2 * R);
      ctx.strokeStyle = rgb(TAN); ctx.lineWidth = 3;
      ctx.beginPath(); ctx.ellipse(CX, CY - 20, 88, 112, 0, 0, Math.PI * 2); ctx.stroke();
    }
    if (wash) { ctx.fillStyle = rgb(wash, washAlpha); ctx.fillRect(CX - R, CY - R, 2 * R, 2 * R); }
    ctx.restore();
  }

  function drawRing(t, mode, success, emptyColor, tone) {
    var r0 = R + 14;
    ctx.lineCap = "round";
    for (var k = 0; k < NT; k++) {
      var ang = -Math.PI / 2 + 2 * Math.PI * k / NT, c = Math.cos(ang), s = Math.sin(ang);
      var f = fill[Math.floor(k * NS / NT)] || 0;
      var col = emptyColor, len = 12, th = 3;
      if (mode === "wave" && f < 1) {
        var gl = (Math.sin(t * 3.2 - k * 0.28) + 1) / 2;
        col = mix(emptyColor, tone || TERRA, Math.pow(gl, 2) * 0.9);
        len = 12 + Math.round(9 * Math.pow(gl, 2));
      }
      if (f > 0) {
        var on = success ? SAGE : mix(TAN, TERRA, k / NT);
        col = mix(col, on, f); len = Math.round(len + (26 - len) * f); th = 3 + Math.round(2 * f);
      }
      ctx.strokeStyle = rgb(col); ctx.lineWidth = th;
      ctx.beginPath(); ctx.moveTo(CX + r0 * c, CY + r0 * s); ctx.lineTo(CX + (r0 + len) * c, CY + (r0 + len) * s); ctx.stroke();
    }
  }

  function drawTarget(t, sector) {
    var a = -Math.PI / 2 + (sector + 0.5) * 2 * Math.PI / NS, rr = R + 38;
    var x = CX + rr * Math.cos(a), y = CY + rr * Math.sin(a), pulse = (Math.sin(t * 5) + 1) / 2;
    ctx.fillStyle = rgb(TERRA, 0.28); ctx.beginPath(); ctx.arc(x, y, 16 + 10 * pulse, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = rgb(TERRA); ctx.beginPath(); ctx.arc(x, y, 8, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = IVORY; ctx.lineWidth = 2; ctx.stroke();
  }

  function drawMarker(u, v) {
    var m = Math.sqrt(u * u + v * v);
    if (m < 0.12) return;
    var a = Math.atan2(v, u), rr = (R - 34) * Math.min(1, m / 1.3);
    var x = CX + rr * Math.cos(a), y = CY + rr * Math.sin(a);
    ctx.fillStyle = "rgba(251,248,243,0.35)"; ctx.beginPath(); ctx.arc(x, y, 24, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = IVORY; ctx.beginPath(); ctx.arc(x, y, 9, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = rgb(TERRA); ctx.lineWidth = 2; ctx.stroke();
  }

  function drawScanArc(t) {
    var st = (t * 120 % 360) * Math.PI / 180;
    ctx.strokeStyle = rgb(TERRA, 0.55); ctx.lineWidth = 6;
    ctx.beginPath(); ctx.arc(CX, CY, R - 4, st, st + 70 * Math.PI / 180); ctx.stroke();
  }

  function drawCheck() {
    var cx = CX, cy = CY + R - 30;
    ctx.fillStyle = IVORY; ctx.beginPath(); ctx.arc(cx, cy, 34, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = rgb(SAGE); ctx.beginPath(); ctx.arc(cx, cy, 30, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 5; ctx.lineCap = "round"; ctx.lineJoin = "round";
    ctx.beginPath(); ctx.moveTo(cx - 13, cy + 1); ctx.lineTo(cx - 3, cy + 11); ctx.lineTo(cx + 15, cy - 10); ctx.stroke();
  }

  function drawChevrons(t, dir) {
    var dx = dir === "left" ? -1 : 1, cx = CX + dx * (R + 56), phase = (t * 1.5) % 1;
    for (var k = 0; k < 3; k++) {
      var off = (k + phase) * 20 - 20, x = cx + dx * off;
      var fade = Math.max(0.2, 1 - Math.abs((k + phase) / 3 - 0.5) * 1.4);
      ctx.strokeStyle = rgb(mix([251, 248, 243], GOLD, fade)); ctx.lineWidth = 6; ctx.lineCap = "round"; ctx.lineJoin = "round";
      ctx.beginPath(); ctx.moveTo(x - dx * 10, CY - 22); ctx.lineTo(x + dx * 10, CY); ctx.lineTo(x - dx * 10, CY + 22); ctx.stroke();
    }
  }

  function drawHint(text) {
    if (!text) return;
    var size = 30;
    ctx.textAlign = "center"; ctx.fillStyle = COCOA;
    do { ctx.font = size + "px Georgia, 'Times New Roman', serif"; size -= 2; }
    while (ctx.measureText(text).width > S - 40 && size > 16);
    ctx.fillText(text, CX, CY + R + 84);
  }

  // ---- one picture of the animation
  var prevT = 0;
  function draw(t) {
    var dt = Math.min(0.1, t - prevT); prevT = t;
    ctx.fillStyle = IVORY; ctx.fillRect(0, 0, S, CH);

    var enroll = A.mode === "enroll", st = A.state, hint = A.hint || "";
    var success = false, wave = null, tone = TERRA, empty = SAND, wash = null;
    for (var i = 0; i < NS; i++) {
      var target = 0;
      if (enroll) target = (A.ring && A.ring[i]) ? A.ring[i] : 0;
      if (A.done && (enroll || st === "granted")) target = 1;
      fill[i] += (target - fill[i]) * Math.min(1, dt * 8);
    }
    if (enroll) {
      if (A.done) { success = true; hint = "Scan complete"; }
      else if (A.stage === "center") wave = "wave";
    } else {
      if (st === "granted") { success = true; wash = SAGE; }
      else if (st === "unknown") empty = [214, 160, 154];
      else if (st === "liveness") { wave = "wave"; tone = GOLD; }
      else wave = "wave";
    }
    if (!camReady && !camError) hint = "Tap Allow when your browser asks for the camera";
    if (camError) hint = "The camera is blocked. Allow it in your browser, or use photo mode";

    drawDisc(wash, 0.10);
    drawRing(t, wave, success, empty, tone);
    if (enroll && !A.done && A.stage === "orbit" && A.target >= 0) drawTarget(t, A.target);
    if (enroll && !A.done && A.stage === "orbit" && A.face) {
      mu += (A.u - mu) * Math.min(1, dt * 10); mv += (A.v - mv) * Math.min(1, dt * 10);
      drawMarker(mu, mv);
    }
    if (!enroll && (st === "checking" || st === "idle")) drawScanArc(t);
    if (!enroll && st === "liveness" && A.arrow) drawChevrons(t, A.arrow);
    if (success) drawCheck();
    drawHint(hint);
  }

  // ---- send a picture to the server, one at a time
  function maybeSend(nowMs) {
    if (!camReady || A.done || !vid.videoWidth) return;
    if (awaiting && nowMs - sentAt > 12000) awaiting = false;              // the server never answered: try again
    if (awaiting || nowMs - lastSend < 120) return;
    var w = 360, h = Math.round(w * vid.videoHeight / vid.videoWidth);
    tmp.width = w; tmp.height = h;
    try { tctx.drawImage(vid, 0, 0, w, h); } catch (e) { return; }
    seq += 1; awaiting = true; lastSend = nowMs; sentAt = nowMs;
    setValue({ seq: seq, img: tmp.toDataURL("image/jpeg", 0.72), w: w, h: h });
  }

  function loop(ms) {
    window.requestAnimationFrame(loop);
    try { draw(ms / 1000); maybeSend(ms); } catch (e) { /* keep running */ }
  }

  post("streamlit:componentReady", { apiVersion: 1 });
  setHeight();
  startCamera();
  window.requestAnimationFrame(loop);
})();
</script></body></html>
"""
_CAM_DIR = os.path.join(tempfile.gettempdir(), "visage_cam_component")


def _declare_camera():
    os.makedirs(_CAM_DIR, exist_ok=True)
    path = os.path.join(_CAM_DIR, "index.html")
    try:
        same = open(path, encoding="utf-8").read() == _CAM_HTML
    except OSError:
        same = False
    if not same:
        tmp_path = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(_CAM_HTML)
        os.replace(tmp_path, path)
    return components.declare_component("visage_cam", path=_CAM_DIR)


try:
    cam_widget = _declare_camera()
except Exception:                                          # if the camera page cannot be set up, photo mode still works
    cam_widget = None


def web_auto():
    """The automatic camera is used unless the visitor switched to photo mode (or it could not be set up)."""
    return cam_widget is not None and not ss.get("photo_mode")


def set_photo_mode(on):
    ss.photo_mode = on
    ss.be, ss.br, ss.bra, ss.ws, ss.wr = new_be(), new_br(), new_bra(), new_ws(), None
    ss.wkey += 1


def restart_stream():
    ss.be, ss.bra, ss.ws, ss.wr = new_be(), new_bra(), new_ws(), None
    ss.wkey += 1


def start_scan_web():
    ss.bra["active"] = True
    ss.wr = None


def decode_frame(data_url):
    """Picture sent by the browser -> RGB array, mirrored like a selfie."""
    raw = base64.b64decode(data_url.split(",", 1)[1])
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    return None if bgr is None else cv2.cvtColor(cv2.flip(bgr, 1), cv2.COLOR_BGR2RGB)


def analyse_frame(engine, frame):
    """Find the face in one picture and compute its embedding. None if there is no usable face."""
    det = engine["detector"].detect(frame, max_side=320)
    if det is None:
        return None
    box, pts, _ = det
    crop = align_face(frame, pts)
    if crop is None:
        return None
    yaw, pitch = head_pose(pts)
    return {"box": box, "yaw": yaw, "pitch": pitch, "emb": embed_one(engine, crop), "frame": frame}


def web_enroll_step(ws, arr):
    """One new picture during enrollment: update the scan and what the browser should show next."""
    S = ws["S"]
    res = analyse_frame(eng, arr)
    hint, _ = enroll_step(S, res, time.time(), spill=2, hold_need=2)
    target, shown = -1, hint
    if S["stage"] == "orbit":
        start = (S["last_s"] if S["last_s"] is not None else -1) + 1
        t = next(((start + i) % SECTORS for i in range(SECTORS) if not S["filled"][(start + i) % SECTORS]), None)
        target = -1 if t is None else t
        if not shown:
            shown = ("Slowly move your head " + direction_words(t)) if t is not None else "Keep going, nearly there"
    u, v = head_vector(S) if (S["stage"] == "orbit" and res is not None) else (0.0, 0.0)
    pct = (int(10 * S["center_n"] / 2 + 90 * sum(S["filled"]) / SECTORS) if S["stage"] == "orbit"
           else int(10 * S["center_n"] / 2))
    ws.update(hint=shown, stage=S["stage"], ring=[1.0 if f else 0.0 for f in S["filled"]], target=target,
              u=float(u), v=float(v), face=res is not None, pct=min(pct, 99))
    if sum(S["filled"]) >= 17 and sum(S["hit"]) >= 5:
        ws["done"], ws["pct"] = True, 100


def page_register_auto():
    B = ss.be
    left, right = st.columns([1.1, 1], gap="large")
    if not B["active"]:                                           # name and consent first
        left.container(key="idle_art").image(guide_gif(), width="stretch")
        with right:
            st.markdown(panel_html("Enroll with your camera",
                                   "Just look at the camera and slowly move your head in a circle. Photos are taken "
                                   "automatically. Use good light and take off sunglasses and hats.", None, 0),
                        unsafe_allow_html=True)
            with st.form("be_start_auto"):
                name = st.text_input("Your name", placeholder="For example: Talal")
                agree = st.checkbox("I agree that numbers describing my face, and one small portrait, are stored for this "
                                    "project. I am enrolling myself.")
                ok = st.form_submit_button("Start", type="primary", width="stretch")
            if ok:
                name = name.strip()
                if not name:
                    note(kind="error", text="Please type your name.")
                elif name.lower() in [u["name"].lower() for u in db_list_users()]:
                    note(kind="error", text="That name is already enrolled. Please use a different name.")
                elif not agree:
                    note(kind="error", text="Please tick the box to continue.")
                else:
                    ss.be = new_be()
                    ss.be.update(active=True, name=name)
                    ss.ws = new_ws()
                    st.rerun()
            st.button("Camera not working? Use photo mode", on_click=set_photo_mode, args=(True,), width="stretch")
        return

    ws = ss.ws
    val = ss.get(f"vcam_enroll_{ss.wkey}")
    if val and val.get("seq", -1) >= 0 and val["seq"] != ws["seq"] and not ws["done"]:     # a new picture arrived
        ws["seq"] = val["seq"]
        arr = decode_frame(val["img"])
        if arr is not None:
            web_enroll_step(ws, arr)
    with left:
        val = cam_widget(mode="enroll", hint=ws["hint"], stage=ws["stage"], ring=ws["ring"], target=ws["target"],
                         u=ws["u"], v=ws["v"], face=ws["face"], done=ws["done"], ack=ws["seq"],
                         key=f"vcam_enroll_{ss.wkey}", default=None)
    if val and val.get("error"):                                  # the browser could not open the camera
        with right:
            note(kind="error", text="The camera could not be opened. Allow the camera for this site in your browser "
                                    "settings and reload, or use photo mode.")
            st.button("Use photo mode", type="primary", on_click=set_photo_mode, args=(True,), width="stretch")
            st.button("Cancel", on_click=restart_stream, width="stretch")
        return
    with right:
        if ws["seq"] < 0:
            st.markdown(panel_html("Starting the camera", "Tap Allow when your browser asks to use the camera. Your own "
                                   "picture appears in the circle within a few seconds.", None, 0), unsafe_allow_html=True)
        else:
            st.markdown(panel_html("Scan complete" if ws["done"] else ("Center your face" if ws["stage"] == "center"
                                                                      else "Move your head slowly"),
                                   "Saving your details..." if ws["done"] else ws["hint"], ws["pct"],
                                   2 if ws["done"] else (0 if ws["stage"] == "center" else 1)), unsafe_allow_html=True)
        st.button("Cancel", on_click=restart_stream, width="stretch")
        st.button("Camera not working? Use photo mode", on_click=set_photo_mode, args=(True,), width="stretch")

    if ws["done"]:                                                # all angles seen: store the person
        S = ws["S"]
        if len(S["samples"]) < 3:
            note(kind="error", text="We need at least 3 good photos. Please start again.")
            st.button("Start again", on_click=restart_stream)
            return
        _, other_names, other_vecs = db_gallery()
        look_alike = ""
        if len(other_vecs):
            sims = other_vecs @ np.stack([v for _, v in S["samples"]]).T
            if sims.max() >= thr:
                look_alike = f" Note: this face looks a lot like {other_names[int(np.argmax(sims.max(1)))]}."
        db_add_user(B["name"], S["samples"], S["photo"])
        ss.flash = f"{B['name']} is enrolled with {len(S['samples'])} photos.{look_alike}"
        time.sleep(1.4)                                           # let the visitor see the finished ring
        restart_stream()
        st.rerun()


class Recognizer:
    """The decisions of the automatic recognition, picture by picture."""

    def __init__(self, gallery, cfg):
        self.gallery, self.cfg = gallery, cfg
        self.recent, self.challenge, self.unknown_n = [], None, 0
        self.started, self.done, self.result, self.seq = time.time(), False, None, -1
        self.state, self.name, self.arrow, self.closest, self.score, self.face = "idle", "", "", "", None, False
        self.last = None

    def hint(self):
        if self.state == "liveness":
            return f"{self.name}, turn your head {self.arrow}"
        if self.state == "unknown":
            return "Not recognised"
        return "Looking for you..." if self.face else "Show your face to the camera"

    def _finish(self, result):
        self.result, self.done = result, True

    def update(self, res, now):
        ids, names, vecs = self.gallery
        thr_, margin_, live_ = self.cfg["thr"], self.cfg["margin"], self.cfg["liveness"]
        self.face = res is not None
        state, name, arrow, closest, score = "idle", "", "", "", None
        if res is not None:
            uid, who, score, second = identify(res["emb"], ids, names, vecs)
            closest = who
            matched = score >= thr_ and (score - second) >= margin_
            self.recent = (self.recent + [who if matched else None])[-3:]
            state, ch = "checking", self.challenge
            if ch:
                state, name, arrow = "liveness", ch["name"], ch["dir"]
                if (res["yaw"] < -LIVE_YAW) if ch["dir"] == "left" else (res["yaw"] > LIVE_YAW):
                    self._finish({"state": "granted", "uid": ch["uid"], "name": ch["name"], "score": ch["score"]})
                elif now - ch["t"] > 12:
                    self._finish({"state": "failed", "uid": ch["uid"], "name": ch["name"], "score": ch["score"]})
            elif matched and self.recent.count(who) >= 2:
                self.unknown_n = 0
                if live_:
                    self.challenge = {"name": who, "uid": uid, "score": score, "t": now, "dir": random.choice(["left", "right"])}
                else:
                    self._finish({"state": "granted", "uid": uid, "name": who, "score": score})
            elif matched:
                self.unknown_n = 0
            else:
                self.unknown_n += 1
                if self.unknown_n >= 3:
                    state = "unknown"
                if self.unknown_n >= 6:
                    self._finish({"state": "unknown", "uid": None, "name": "", "score": score, "closest": who})
        else:
            self.recent, self.unknown_n = [], 0
            if self.challenge and now - self.challenge["t"] > 12:
                self._finish({"state": "failed", "uid": self.challenge["uid"], "name": self.challenge["name"],
                              "score": self.challenge["score"]})
        if not self.done and now - self.started > 60:
            self._finish({"state": "timeout"})
        self.state, self.name, self.arrow, self.closest, self.score = state, name, arrow, closest, score


def page_recognize_auto(ids, names, vecs):
    R = ss.bra
    left, right = st.columns([1.1, 1], gap="large")
    if R["result"] is not None:                                   # a result is ready
        r = R["result"]
        if r.get("canvas") is not None:
            left.container(key="result_art").image(r["canvas"], output_format="JPEG", width="stretch")
        with right:
            if r["state"] == "granted":
                st.markdown(card_html("granted", r["name"], "Welcome back", None, None, db_get_photo(r["uid"])), unsafe_allow_html=True)
            elif r["state"] == "failed":
                st.markdown(card_html("unknown", "Not verified", "The head turn did not match. Please try again.", None, thr),
                            unsafe_allow_html=True)
            elif r["state"] == "unknown":
                st.markdown(card_html("unknown", "", f"Closest: {r['closest']} · {r['score']:.2f}, needs {thr:.2f}",
                                      r["score"], thr), unsafe_allow_html=True)
            else:
                note(kind="warn", text="We could not see a face in time. Face the light and try again.")
            st.button("Scan again", type="primary", on_click=restart_stream, width="stretch")
        return
    if not R["active"]:
        left.container(key="idle_art").image(blank_canvas(), width="stretch")
        with right:
            st.markdown(panel_html("Ready when you are",
                                   "Press the button, allow the camera, and look at the screen. "
                                   "If you are enrolled, your name appears in a few seconds.", None, 0), unsafe_allow_html=True)
            st.button("Start recognition", type="primary", on_click=start_scan_web, width="stretch")
            st.button("Camera not working? Use photo mode", on_click=set_photo_mode, args=(True,), width="stretch")
        return

    if ss.wr is None:
        ss.wr = Recognizer((ids, names, vecs), {"thr": thr, "margin": margin, "liveness": liveness})
    wr = ss.wr
    val = ss.get(f"vcam_rec_{ss.wkey}")
    if val and val.get("seq", -1) >= 0 and val["seq"] != wr.seq:                            # a new picture arrived
        wr.seq = val["seq"]
        arr = decode_frame(val["img"])
        if arr is not None:
            wr.last = arr
            wr.update(analyse_frame(eng, arr), time.time())
            if wr.done:
                r = dict(wr.result)
                state = "granted" if r["state"] == "granted" else "unknown"
                hint = f"Welcome, {r['name']}" if state == "granted" else "Not recognised"
                r["canvas"] = photo_canvas(arr, None, state, hint)
                if r["state"] == "granted":
                    db_add_log(r["uid"], r["name"], r["score"], "granted")
                elif r["state"] == "failed":
                    db_add_log(r["uid"], r["name"], r["score"], "liveness_failed")
                elif r["state"] == "unknown":
                    db_add_log(None, "Unknown", r["score"], "unknown")
                R["result"], ss.wr = r, None
                st.rerun()

    with left:
        val = cam_widget(mode="recognize", state=wr.state, name=wr.name, arrow=wr.arrow, hint=wr.hint(), face=wr.face,
                         done=False, ack=wr.seq, key=f"vcam_rec_{ss.wkey}", default=None)
    if val and val.get("error"):
        with right:
            note(kind="error", text="The camera could not be opened. Allow the camera for this site in your browser "
                                    "settings and reload, or use photo mode.")
            st.button("Use photo mode", type="primary", on_click=set_photo_mode, args=(True,), width="stretch")
            st.button("Cancel", on_click=restart_stream, width="stretch")
        return
    with right:
        st.markdown(panel_html("Starting the camera" if wr.seq < 0 else "Recognising",
                               "Tap Allow when your browser asks to use the camera. Your own picture appears in the circle "
                               "within a few seconds." if wr.seq < 0 else wr.hint(), None, 0), unsafe_allow_html=True)
        st.button("Cancel", on_click=restart_stream, width="stretch")
        st.button("Camera not working? Use photo mode", on_click=set_photo_mode, args=(True,), width="stretch")


# ==================================================================== PEOPLE
def page_people():
    hero("People", "Enrolled people", "Everyone who has been enrolled.")
    if not admin_gate():
        return
    can_delete = bool(get_secret("ADMIN_PASSWORD")) and bool(ss.get("admin_ok"))      # only a logged-in admin
    if can_delete:
        st.button("Lock admin pages", on_click=admin_logout)
    users = db_list_users()
    if not users:
        note(kind="info", text="Nobody is enrolled yet. Open **Enroll** to add the first person.")
        return
    q = st.text_input("Search", placeholder="Search by name", label_visibility="collapsed")
    users = [u for u in users if q.lower() in u["name"].lower()]
    st.caption(f"{len(users)} people shown")
    cols = st.columns(3, gap="medium")
    for i, u in enumerate(users):
        with cols[i % 3]:
            with st.container(border=True):
                initials = "".join(w[0] for w in u["name"].split()[:2]).upper() or "?"
                if u.get("photo"):
                    st.markdown(img_tag(u["photo"]), unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="avatar">{html.escape(initials)}</div>', unsafe_allow_html=True)
                st.markdown(f"#### {u['name']}")
                st.caption(f"Enrolled {u['created_at'][:10]} at {u['created_at'][11:16]}  ·  {u['samples']} samples")
                if can_delete:
                    with st.popover("Admin: delete", width="stretch"):
                        sure = st.checkbox("Yes, delete this person for good", key=f"ck{u['id']}")
                        if st.button("Delete", key=f"dl{u['id']}", disabled=not sure, width="stretch"):
                            db_delete_user(u["id"])
                            st.rerun()


# ================================================================== ACTIVITY
def page_activity():
    hero("Activity", "Activity log", "Every recognition attempt. Filter by date, result or name.")
    if not admin_gate():
        return
    st.button("Lock admin pages", on_click=admin_logout, key="lock_activity")
    if admin_ok():
        with st.popover("Admin: clear all history", width="stretch"):
            st.caption("This removes every row of the activity log. Enrolled people are not touched.")
            sure_log = st.checkbox("Yes, delete the whole history for good", key="ck_clear_log")
            if st.button("Delete all history", key="btn_clear_log", disabled=not sure_log, width="stretch"):
                db_clear_logs()
                st.rerun()
    today = dt.date.today()
    rng = st.date_input("Date range", value=(today - dt.timedelta(days=7), today))
    start, end = (rng[0], rng[1]) if isinstance(rng, (tuple, list)) and len(rng) == 2 else (rng, rng)
    a, b = st.columns(2)
    result = a.segmented_control("Result", ["All", "Granted", "Denied"], default="All", key="f_result")
    who = b.text_input("Name", placeholder="Search by name", key="f_name").strip().lower()
    logs = [r for r in db_get_logs(start, end)
            if who in (r["name"] or "").lower()
            and (result in (None, "All") or (r["result"] == "granted") == (result == "Granted"))]
    if not logs:
        note(kind="info", text="No records in this range.")
    else:
        df = pd.DataFrame(logs).rename(columns={"ts": "Time", "name": "Name", "score": "Score", "result": "Result"})
        df["Score"] = df["Score"].round(3)
        with st.container(key="tiles"):
            c = st.columns(3)
        c[0].markdown(tile(len(df), "Attempts"), unsafe_allow_html=True)
        c[1].markdown(tile(int((df["Result"] == "granted").sum()), "Granted"), unsafe_allow_html=True)
        c[2].markdown(tile(int((df["Result"] != "granted").sum()), "Denied"), unsafe_allow_html=True)
        st.write("")
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button("Download CSV", df.to_csv(index=False), "activity_log.csv", "text/csv")


# ================================================================== navigation
def nav_bar():
    """One menu only: a sidebar on a computer, a row of buttons at the top on a phone."""
    with st.container(key="nav"):
        st.markdown('<div class="brand">Visage<span>face access</span></div>', unsafe_allow_html=True)
        row = st.container(key="navrow")
        for name, icon in PAGES:
            row.button(name, icon=f":material/{icon}:", key=f"nav_{name}", width="stretch",
                       type="primary" if ss.page == name else "secondary", on_click=go, args=(name,))


nav_bar()
{"Enroll": page_register, "Recognize": page_recognize, "People": page_people, "Activity": page_activity,
 "About": page_about}.get(ss.page, page_register)()