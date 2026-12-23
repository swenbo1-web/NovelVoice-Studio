"""SQLite WAL database layer for NovelVoice Studio."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

from .config import STUDIO_DB

_local = threading.local()

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS books (
    book_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    author TEXT DEFAULT '',
    description TEXT DEFAULT '',
    source_path TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chapters (
    book_id TEXT NOT NULL,
    chapter_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    raw_text TEXT NOT NULL,
    word_count INTEGER NOT NULL DEFAULT 0,
    parse_status TEXT NOT NULL DEFAULT 'pending',
    synth_status TEXT NOT NULL DEFAULT 'pending',
    audio_path TEXT,
    timeline_path TEXT,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (book_id, chapter_id),
    FOREIGN KEY (book_id) REFERENCES books(book_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS characters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    book_id TEXT NOT NULL,
    name TEXT NOT NULL,
    aliases_json TEXT NOT NULL DEFAULT '[]',
    gender TEXT DEFAULT 'unknown',
    age_group TEXT DEFAULT 'adult',
    voice_desc TEXT NOT NULL DEFAULT '',
    ref_audio_path TEXT,
    UNIQUE (book_id, name),
    FOREIGN KEY (book_id) REFERENCES books(book_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    book_id TEXT NOT NULL,
    chapter_id INTEGER NOT NULL,
    p_index INTEGER NOT NULL,
    seg_order INTEGER NOT NULL,
    seg_type TEXT NOT NULL DEFAULT 'narrator',
    speaker TEXT NOT NULL DEFAULT '旁白',
    text TEXT NOT NULL,
    emotion TEXT NOT NULL DEFAULT '平静',
    intensity REAL NOT NULL DEFAULT 0.4,
    emo_vector_json TEXT NOT NULL DEFAULT '[0,0,0,0,0,0,0,0.8]',
    pinyin_notes_json TEXT NOT NULL DEFAULT '{}',
    wav_path TEXT,
    synth_status TEXT NOT NULL DEFAULT 'pending',
    duration_ms INTEGER NOT NULL DEFAULT 0,
    start_ms INTEGER NOT NULL DEFAULT -1,
    end_ms INTEGER NOT NULL DEFAULT -1,
    input_hash TEXT NOT NULL DEFAULT '',
    qc_error TEXT NOT NULL DEFAULT '',
    scene_cue TEXT NOT NULL DEFAULT '',
    scene_id INTEGER NOT NULL DEFAULT 0,
    scene_desc TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (book_id, chapter_id) REFERENCES chapters(book_id, chapter_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_segments_ch ON segments(book_id, chapter_id, seg_order);
CREATE INDEX IF NOT EXISTS idx_chapters_book ON chapters(book_id, chapter_id);
CREATE INDEX IF NOT EXISTS idx_chars_book ON characters(book_id);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    book_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    progress REAL NOT NULL DEFAULT 0.0,
    message TEXT NOT NULL DEFAULT '',
    log_text TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def get_conn() -> sqlite3.Connection:
    conn = getattr(_local, "conn", None)
    if conn is None:
        STUDIO_DB.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(STUDIO_DB), timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        _local.conn = conn
    return conn


@contextmanager
def tx() -> Iterator[sqlite3.Connection]:
    conn = get_conn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def init_db() -> None:
    with tx() as conn:
        conn.executescript(SCHEMA_SQL)
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(segments)").fetchall()}
        if "input_hash" not in cols:
            conn.execute("ALTER TABLE segments ADD COLUMN input_hash TEXT NOT NULL DEFAULT ''")
        if "qc_error" not in cols:
            conn.execute("ALTER TABLE segments ADD COLUMN qc_error TEXT NOT NULL DEFAULT ''")
        if "scene_cue" not in cols:
            conn.execute("ALTER TABLE segments ADD COLUMN scene_cue TEXT NOT NULL DEFAULT ''")
        if "scene_id" not in cols:
            conn.execute("ALTER TABLE segments ADD COLUMN scene_id INTEGER NOT NULL DEFAULT 0")
        if "scene_desc" not in cols:
            conn.execute("ALTER TABLE segments ADD COLUMN scene_desc TEXT NOT NULL DEFAULT ''")


def list_books() -> list[dict[str, Any]]:
    init_db()
    conn = get_conn()
    rows = conn.execute(
        """
        SELECT b.*,
               COUNT(c.chapter_id) AS total_chapters,
               SUM(CASE WHEN c.parse_status = 'done' THEN 1 ELSE 0 END) AS parsed_chapters,
               SUM(CASE WHEN c.synth_status = 'done' THEN 1 ELSE 0 END) AS voiced_chapters,
               COALESCE(SUM(c.word_count), 0) AS total_words
        FROM books b
        LEFT JOIN chapters c ON c.book_id = b.book_id
        GROUP BY b.book_id
        ORDER BY b.updated_at DESC
        """
    ).fetchall()
    return [dict(r) for r in rows]


def get_book(book_id: str) -> dict[str, Any] | None:
    init_db()
    row = get_conn().execute("SELECT * FROM books WHERE book_id = ?", (book_id,)).fetchone()
    return dict(row) if row else None


def get_chapters(book_id: str, include_text: bool = False) -> list[dict[str, Any]]:
    cols = (
        "book_id, chapter_id, title, raw_text, word_count, parse_status, synth_status, audio_path, timeline_path, duration_ms"
        if include_text
        else "book_id, chapter_id, title, word_count, parse_status, synth_status, audio_path, timeline_path, duration_ms"
    )
    rows = get_conn().execute(
        f"SELECT {cols} FROM chapters WHERE book_id = ? ORDER BY chapter_id ASC",
        (book_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_chapter(book_id: str, chapter_id: int) -> dict[str, Any] | None:
    row = get_conn().execute(
        "SELECT * FROM chapters WHERE book_id = ? AND chapter_id = ?",
        (book_id, chapter_id),
    ).fetchone()
    return dict(row) if row else None


def get_characters(book_id: str) -> list[dict[str, Any]]:
    rows = get_conn().execute(
        "SELECT * FROM characters WHERE book_id = ? ORDER BY CASE WHEN name='旁白' THEN 0 ELSE 1 END, id ASC",
        (book_id,),
    ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["aliases"] = json.loads(d.pop("aliases_json") or "[]")
        out.append(d)
    return out


def get_segments(book_id: str, chapter_id: int) -> list[dict[str, Any]]:
    rows = get_conn().execute(
        "SELECT * FROM segments WHERE book_id = ? AND chapter_id = ? ORDER BY seg_order ASC, id ASC",
        (book_id, chapter_id),
    ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["emo_vector"] = json.loads(d.pop("emo_vector_json") or "[0,0,0,0,0,0,0,0.8]")
        d["pinyin_notes"] = json.loads(d.pop("pinyin_notes_json") or "{}")
        out.append(d)
    return out


def create_job(job_id: str, book_id: str, stage: str, message: str = "") -> None:
    ts = now_iso()
    with tx() as conn:
        conn.execute(
            "INSERT INTO jobs(job_id, book_id, stage, status, progress, message, log_text, created_at, updated_at) "
            "VALUES(?, ?, ?, 'running', 0.0, ?, ?, ?, ?)",
            (job_id, book_id, stage, message, f"[{ts}] {message}\n", ts, ts),
        )


def update_job(
    job_id: str,
    status: str | None = None,
    progress: float | None = None,
    message: str | None = None,
    append_log: str | None = None,
) -> None:
    ts = now_iso()
    with tx() as conn:
        row = conn.execute("SELECT status, progress, message, log_text FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if not row:
            return
        new_status = status if status is not None else row["status"]
        new_progress = progress if progress is not None else row["progress"]
        new_msg = message if message is not None else row["message"]
        log_text = row["log_text"]
        if append_log:
            log_text = (log_text + f"[{time.strftime('%H:%M:%S')}] {append_log}\n")[-40000:]
        conn.execute(
            "UPDATE jobs SET status=?, progress=?, message=?, log_text=?, updated_at=? WHERE job_id=?",
            (new_status, new_progress, new_msg, log_text, ts, job_id),
        )


def get_job(job_id: str) -> dict[str, Any] | None:
    row = get_conn().execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
    return dict(row) if row else None


def list_jobs(book_id: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
    init_db()
    if book_id:
        rows = get_conn().execute(
            "SELECT * FROM jobs WHERE book_id = ? ORDER BY created_at DESC LIMIT ?",
            (book_id, limit),
        ).fetchall()
    else:
        rows = get_conn().execute(
            "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def audit_book_characters(book_id: str) -> dict[str, Any]:
    """Audit character/alias/gender/age integrity for a book without mutating DB."""
    from .novel_parser import (
        GENERIC_BLOCKED_ALIASES,
        JUNK_ALIASES,
        _is_voice_desc_fragment,
    )
    from .voice_blueprint import infer_strict_name_gender

    chars = get_characters(book_id)
    canon_by_name = {c["name"]: c["id"] for c in chars}
    alias_owners: dict[str, list[tuple[int, str]]] = {}

    canonical_hijacks: list[tuple[int, str, str, int, str]] = []
    junk_or_generic_aliases: list[tuple[int, str, str, str]] = []
    gender_contradictions: list[tuple[int, str, str, str]] = []
    age_contradictions: list[tuple[int, str, str, str]] = []

    for c in chars:
        cid = int(c["id"])
        cname = str(c["name"] or "")
        gender = str(c.get("gender") or "unknown")
        age_group = str(c.get("age_group") or "adult")
        vdesc = str(c.get("voice_desc") or "")
        aliases = list(c.get("aliases") or [])

        for a in aliases:
            a_str = str(a or "")
            alias_owners.setdefault(a_str, []).append((cid, cname))
            if a_str in canon_by_name and canon_by_name[a_str] != cid:
                canonical_hijacks.append((cid, cname, a_str, int(canon_by_name[a_str]), a_str))
            if a_str == cname:
                junk_or_generic_aliases.append((cid, cname, a_str, "self_alias"))
            elif len(a_str) <= 1:
                junk_or_generic_aliases.append((cid, cname, a_str, "too_short"))
            elif a_str.lower() in JUNK_ALIASES or a_str in JUNK_ALIASES:
                junk_or_generic_aliases.append((cid, cname, a_str, "junk"))
            elif a_str in GENERIC_BLOCKED_ALIASES:
                junk_or_generic_aliases.append((cid, cname, a_str, "generic_blocked"))
            elif a_str.startswith("别名"):
                junk_or_generic_aliases.append((cid, cname, a_str, "alias_prefix"))
            elif _is_voice_desc_fragment(a_str):
                junk_or_generic_aliases.append((cid, cname, a_str, "voice_desc_fragment"))

        if gender == "unknown":
            gender_contradictions.append((cid, cname, gender, "known_male_or_female"))
        else:
            strict_g = infer_strict_name_gender(cname)
            if strict_g in ("male", "female") and strict_g != gender:
                gender_contradictions.append((cid, cname, gender, strict_g))
            elif gender == "male" and any(k in vdesc for k in ("女声", "女性", "少女")):
                gender_contradictions.append((cid, cname, gender, "desc_says_female"))
            elif gender == "female" and any(k in vdesc for k in ("男声", "男性", "大叔")):
                gender_contradictions.append((cid, cname, gender, "desc_says_male"))

        if any(k in cname for k in ("老头", "老爷子", "老太太", "奶奶", "爷爷")) and any(
            k in vdesc for k in ("少年", "青年", "25岁", "24岁", "23岁", "年轻")
        ):
            age_contradictions.append((cid, cname, age_group, vdesc[:40]))
        elif any(k in vdesc for k in ("中长辈", "慈祥", "老年")) and not any(
            k in cname for k in ("妈", "母", "姨", "婆", "奶", "叔", "爸", "父", "老", "长辈")
        ):
            age_contradictions.append((cid, cname, age_group, vdesc[:40]))

    shared_aliases = {a: owners for a, owners in alias_owners.items() if len(owners) > 1}
    total_issues = (
        len(canonical_hijacks)
        + len(shared_aliases)
        + len(junk_or_generic_aliases)
        + len(gender_contradictions)
        + len(age_contradictions)
    )
    return {
        "book_id": book_id,
        "total_chars": len(chars),
        "canonical_hijacks": canonical_hijacks,
        "shared_aliases": shared_aliases,
        "junk_or_generic_aliases": junk_or_generic_aliases,
        "gender_contradictions": gender_contradictions,
        "age_contradictions": age_contradictions,
        "total_issues": total_issues,
    }
