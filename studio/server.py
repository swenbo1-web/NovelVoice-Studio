"""FastAPI server for NovelVoice Studio Web UI + Android LAN Sync API."""
from __future__ import annotations

import json
import shutil
import socket
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import voice_library as vlib
from .config import EXPORTS_DIR, PROJECTS_DIR, STATIC_DIR
from .db import (
    create_job,
    get_book,
    get_chapters,
    get_characters,
    get_job,
    get_segments,
    init_db,
    list_books,
    list_jobs,
    tx,
)
from .importer import import_novel
from .packager import export_abk
from .pipeline import (
    generate_voice_candidates,
    regenerate_character_voice,
    request_cancel_job,
    resynth_single_segment,
    run_chapters_pipeline,
)

init_db()
app = FastAPI(title="NovelVoice Studio", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


# -------------------- Web UI --------------------
@app.get("/", response_class=HTMLResponse)
def index():
    html_path = STATIC_DIR / "index.html"
    if html_path.is_file():
        return HTMLResponse(html_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>NovelVoice Studio</h1><p>UI missing.</p>")


# -------------------- LAN Sync API (Android App) --------------------
@app.get("/api/sync/ping")
def sync_ping():
    return {
        "app": "NovelVoiceStudio",
        "version": "1.0",
        "lan_ip": _get_lan_ip(),
        "port": 7860,
    }


@app.get("/api/sync/books")
def sync_books():
    books = list_books()
    out = []
    for b in books:
        chs = get_chapters(b["book_id"], include_text=False)
        ready = [c["chapter_id"] for c in chs if c["synth_status"] == "done" and c.get("audio_path")]
        out.append(
            {
                "book_id": b["book_id"],
                "title": b["title"],
                "author": b.get("author", ""),
                "total_chapters": b["total_chapters"],
                "ready_audio_chapters": ready,
            }
        )
    return out


@app.get("/api/sync/books/{book_id}/manifest")
def sync_manifest(book_id: str):
    b = get_book(book_id)
    if not b:
        raise HTTPException(404, "Book not found")
    chs = get_chapters(book_id, include_text=False)
    chars = get_characters(book_id)
    return {
        "format_version": 1,
        "book_id": book_id,
        "title": b["title"],
        "author": b.get("author", ""),
        "description": b.get("description", ""),
        "total_chapters": len(chs),
        "characters": [
            {"name": c["name"], "role": "narrator" if c["name"] == "旁白" else "character", "gender": c["gender"], "voice_desc": c["voice_desc"]}
            for c in chars
        ],
        "chapters": [
            {
                "chapter_id": c["chapter_id"],
                "title": c["title"],
                "word_count": c["word_count"],
                "has_audio": c["synth_status"] == "done",
                "duration_ms": c["duration_ms"],
                "text_file": f"chapters/ch_{c['chapter_id']:04d}.json",
                "audio_file": f"chapters/ch_{c['chapter_id']:04d}.m4a" if c["synth_status"] == "done" else None,
            }
            for c in chs
        ],
    }


@app.get("/api/sync/books/{book_id}/abk")
def sync_abk(
    book_id: str,
    chapters: str | None = Query(None, description="Comma-separated chapter IDs"),
    include_text_only: bool = Query(False),
):
    b = get_book(book_id)
    if not b:
        raise HTTPException(404, "Book not found")
    cids = None
    if chapters:
        cids = [int(x.strip()) for x in chapters.split(",") if x.strip().isdigit()]
    tmp_path = EXPORTS_DIR / f"_sync_{book_id}_{uuid.uuid4().hex[:6]}.abk"
    out = export_abk(book_id, chapter_ids=cids, include_text_only=include_text_only, out_path=tmp_path)
    return FileResponse(str(out), media_type="application/octet-stream", filename=f"{b['title']}.abk")


# -------------------- Studio Management API --------------------
@app.get("/api/books")
def api_books():
    return list_books()


@app.post("/api/books/import-path")
def api_import_path(payload: dict[str, Any]):
    path = payload.get("path", "")
    if not path or not Path(path).is_file():
        raise HTTPException(400, f"File not found: {path}")
    return import_novel(path, payload.get("title"), payload.get("author"))


@app.post("/api/books/import-upload")
async def api_import_upload(file: UploadFile = File(...), title: str = Form(""), author: str = Form("")):
    suffix = Path(file.filename or "novel.txt").suffix or ".txt"
    uploads_dir = PROJECTS_DIR / "_uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    dst = uploads_dir / f"{uuid.uuid4().hex[:8]}{suffix}"
    with open(dst, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return import_novel(dst, title or None, author or None)


@app.get("/api/books/{book_id}/chapters")
def api_chapters(book_id: str, limit: int = 200, offset: int = 0):
    all_ch = get_chapters(book_id, include_text=False)
    return {"total": len(all_ch), "items": all_ch[offset : offset + limit]}


@app.get("/api/books/{book_id}/characters")
def api_characters(book_id: str):
    chars = get_characters(book_id)
    with tx() as conn:
        rows = conn.execute(
            "SELECT speaker, COUNT(*) AS cnt, "
            "SUM(CASE WHEN synth_status IN ('done','wav_ready') THEN 1 ELSE 0 END) AS voiced "
            "FROM segments WHERE book_id=? GROUP BY speaker",
            (book_id,),
        ).fetchall()
    seg_total = {r["speaker"]: int(r["cnt"]) for r in rows}
    seg_voiced = {r["speaker"]: int(r["voiced"] or 0) for r in rows}
    for c in chars:
        rp = c.get("ref_audio_path")
        c["seg_count"] = seg_total.get(c["name"], 0)
        c["voiced_seg_count"] = seg_voiced.get(c["name"], 0)
        c["audio_mtime"] = Path(rp).stat().st_mtime if (rp and Path(rp).is_file()) else 0.0
    return chars


@app.get("/api/characters/{char_id}/audio")
def api_char_audio(char_id: int, book_id: str):
    for c in get_characters(book_id):
        if c["id"] == char_id and c.get("ref_audio_path") and Path(c["ref_audio_path"]).is_file():
            return FileResponse(c["ref_audio_path"], media_type="audio/wav")
    raise HTTPException(404, "Reference audio not found")


class CharUpdateReq(BaseModel):
    voice_desc: str | None = None
    gender: str | None = None


@app.put("/api/books/{book_id}/characters/{char_id}")
def api_update_character(book_id: str, char_id: int, req: CharUpdateReq):
    sets: list[str] = []
    params: list[Any] = []
    if req.voice_desc is not None:
        sets.append("voice_desc=?")
        params.append(req.voice_desc.strip())
    if req.gender is not None and req.gender in ("male", "female", "unknown"):
        sets.append("gender=?")
        params.append(req.gender)
    if not sets:
        raise HTTPException(400, "No fields to update")
    params.extend([char_id, book_id])
    with tx() as conn:
        cur = conn.execute(f"UPDATE characters SET {', '.join(sets)} WHERE id=? AND book_id=?", params)
        if cur.rowcount == 0:
            raise HTTPException(404, "Character not found")
    return {"ok": True, "char_id": char_id, "voice_desc": req.voice_desc, "gender": req.gender}


class VoiceRegenReq(BaseModel):
    voice_desc: str | None = None
    gender: str | None = None
    direct_prompt: bool = True


@app.post("/api/books/{book_id}/characters/{char_id}/regen")
def api_regen_voice(book_id: str, char_id: int, req: VoiceRegenReq):
    return regenerate_character_voice(
        book_id,
        char_id,
        req.voice_desc,
        gender=req.gender,
        direct_prompt=req.direct_prompt,
    )


@app.post("/api/books/{book_id}/characters/{char_id}/upload-voice")
async def api_upload_voice(book_id: str, char_id: int, file: UploadFile = File(...)):
    vdir = PROJECTS_DIR / book_id / "voices"
    vdir.mkdir(parents=True, exist_ok=True)
    suffix = Path(file.filename or "ref.wav").suffix or ".wav"
    with tempfile.TemporaryDirectory() as td:
        raw_src = Path(td) / f"upload{suffix}"
        with open(raw_src, "wb") as f:
            shutil.copyfileobj(file.file, f)
        dst = vdir / f"char_{char_id:04d}.wav"
        vlib.normalize_to_wav24k(raw_src, dst)
    with tx() as conn:
        conn.execute("UPDATE characters SET ref_audio_path=? WHERE id=? AND book_id=?", (str(dst), char_id, book_id))
    return {"ok": True, "ref_audio_path": str(dst)}


class CandReq(BaseModel):
    voice_desc: str | None = None
    gender: str | None = None
    count: int = 3
    direct_prompt: bool = True


@app.post("/api/books/{book_id}/characters/{char_id}/candidates")
def api_gen_candidates(book_id: str, char_id: int, req: CandReq):
    res = generate_voice_candidates(
        book_id,
        char_id,
        req.voice_desc,
        count=req.count,
        gender=req.gender,
        direct_prompt=req.direct_prompt,
    )
    return {"ok": True, **res}


@app.get("/api/books/{book_id}/characters/{char_id}/candidate-audio/{filename}")
def api_candidate_audio(book_id: str, char_id: int, filename: str):
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(400, "Invalid filename")
    p = PROJECTS_DIR / book_id / "voices" / filename
    if not p.is_file():
        raise HTTPException(404, "Candidate audio not found")
    return FileResponse(str(p), media_type="audio/wav")


@app.post("/api/books/{book_id}/characters/{char_id}/select-candidate")
def api_select_candidate(book_id: str, char_id: int, payload: dict[str, Any]):
    filename = str(payload.get("filename", "")).strip()
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(400, "Invalid filename")
    vdir = PROJECTS_DIR / book_id / "voices"
    src = vdir / filename
    if not src.is_file():
        raise HTTPException(404, "Candidate file not found")
    dst = vdir / f"char_{char_id:04d}.wav"
    shutil.copy2(src, dst)
    with tx() as conn:
        conn.execute("UPDATE characters SET ref_audio_path=? WHERE id=? AND book_id=?", (str(dst), char_id, book_id))
    return {"ok": True, "ref_audio_path": str(dst)}


# -------------------- Global Reusable Voice Library --------------------
@app.get("/api/voice-library")
def api_voice_lib_list():
    return vlib.list_library()


@app.get("/api/voice-library/{vid}/audio")
def api_voice_lib_audio(vid: str):
    entry = vlib.get_entry(vid)
    if not entry:
        raise HTTPException(404, "Voice library entry not found")
    return FileResponse(entry["wav_path"], media_type="audio/wav")


@app.post("/api/voice-library/save-from-char")
def api_voice_lib_save_from_char(payload: dict[str, Any]):
    book_id = str(payload.get("book_id", "")).strip()
    char_id = int(payload.get("char_id", 0))
    label = payload.get("label")
    tags = payload.get("tags") if isinstance(payload.get("tags"), list) else []
    try:
        return vlib.save_from_character(book_id, char_id, label=label, tags=tags)
    except Exception as e:
        raise HTTPException(400, str(e))


@app.post("/api/voice-library/upload")
async def api_voice_lib_upload(
    file: UploadFile = File(...),
    label: str = Form("自定义真人干音"),
    gender: str = Form("unknown"),
    voice_desc: str = Form(""),
):
    suffix = Path(file.filename or "ref.wav").suffix or ".wav"
    with tempfile.TemporaryDirectory() as td:
        raw_src = Path(td) / f"upload{suffix}"
        with open(raw_src, "wb") as f:
            shutil.copyfileobj(file.file, f)
        return vlib.add_uploaded_voice(raw_src, label=label, gender=gender, voice_desc=voice_desc)


@app.post("/api/books/{book_id}/characters/{char_id}/apply-library/{vid}")
def api_apply_library_voice(book_id: str, char_id: int, vid: str):
    try:
        path = vlib.apply_to_character(book_id, char_id, vid)
        return {"ok": True, "ref_audio_path": path}
    except Exception as e:
        raise HTTPException(400, str(e))


@app.delete("/api/voice-library/{vid}")
def api_voice_lib_delete(vid: str):
    ok = vlib.delete_entry(vid)
    if not ok:
        raise HTTPException(404, "Entry not found")
    return {"ok": True}


@app.get("/api/books/{book_id}/chapters/{chapter_id}/segments")
def api_segments(book_id: str, chapter_id: int):
    return get_segments(book_id, chapter_id)


@app.get("/api/books/{book_id}/chapters/{chapter_id}/audio")
def api_chapter_audio(book_id: str, chapter_id: int):
    chs = [c for c in get_chapters(book_id) if c["chapter_id"] == chapter_id]
    if chs and chs[0].get("audio_path") and Path(chs[0]["audio_path"]).is_file():
        return FileResponse(chs[0]["audio_path"], media_type="audio/mp4")
    raise HTTPException(404, "Chapter audio not found")


@app.get("/api/segments/{seg_id}/audio")
def api_seg_audio(seg_id: int, book_id: str, chapter_id: int):
    for s in get_segments(book_id, chapter_id):
        if s["id"] == seg_id and s.get("wav_path") and Path(s["wav_path"]).is_file():
            return FileResponse(s["wav_path"], media_type="audio/wav")
    raise HTTPException(404, "Segment audio not found")


class SegUpdateReq(BaseModel):
    text: str | None = None
    speaker: str | None = None
    emotion: str | None = None
    seg_type: str | None = None
    emo_vector: list[float] | None = None


@app.put("/api/segments/{seg_id}")
def api_update_segment(seg_id: int, req: SegUpdateReq):
    updates = []
    params: list[Any] = []
    if req.text is not None:
        updates.append("text=?")
        params.append(req.text)
    if req.speaker is not None:
        updates.append("speaker=?")
        params.append(req.speaker)
    if req.emotion is not None:
        updates.append("emotion=?")
        params.append(req.emotion)
    if req.seg_type is not None:
        updates.append("seg_type=?")
        params.append(req.seg_type)
    if req.emo_vector is not None and len(req.emo_vector) == 8:
        updates.append("emo_vector_json=?")
        params.append(json.dumps(req.emo_vector))
    if updates:
        params.append(seg_id)
        with tx() as conn:
            conn.execute(f"UPDATE segments SET {', '.join(updates)} WHERE id=?", params)
    return {"ok": True}


@app.post("/api/books/{book_id}/chapters/{chapter_id}/segments/{seg_id}/resynth")
def api_resynth_seg(book_id: str, chapter_id: int, seg_id: int):
    return resynth_single_segment(book_id, chapter_id, seg_id)


class RunPipelineReq(BaseModel):
    start_chapter: int = 1
    end_chapter: int = 1
    do_parse: bool = True
    do_voices: bool = True
    do_synth: bool = True
    force_reparse: bool = False


@app.post("/api/books/{book_id}/produce")
def api_produce(book_id: str, req: RunPipelineReq):
    cids = list(range(req.start_chapter, req.end_chapter + 1))
    job_id = uuid.uuid4().hex[:12]
    create_job(job_id, book_id, "pipeline", f"Queued chapters {req.start_chapter}-{req.end_chapter}")

    def _bg():
        try:
            run_chapters_pipeline(
                book_id,
                cids,
                job_id=job_id,
                do_parse=req.do_parse,
                do_voices=req.do_voices,
                do_synth=req.do_synth,
                force_reparse=req.force_reparse,
            )
        except Exception:
            pass

    threading.Thread(target=_bg, daemon=True).start()
    return {"job_id": job_id, "chapters": cids}


@app.get("/api/jobs")
def api_jobs(book_id: str | None = None):
    return list_jobs(book_id)


@app.get("/api/jobs/{job_id}")
def api_job(job_id: str):
    j = get_job(job_id)
    if not j:
        raise HTTPException(404, "Job not found")
    return j


@app.post("/api/jobs/cancel-active")
def api_cancel_active_job():
    return request_cancel_job(None)


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str):
    return request_cancel_job(job_id)


class ExportReq(BaseModel):
    start_chapter: int | None = None
    end_chapter: int | None = None
    include_text_only: bool = True


@app.post("/api/books/{book_id}/export-abk")
def api_export_abk(book_id: str, req: ExportReq):
    cids = None
    if req.start_chapter is not None and req.end_chapter is not None:
        cids = list(range(req.start_chapter, req.end_chapter + 1))
    out = export_abk(book_id, chapter_ids=cids, include_text_only=req.include_text_only)
    return {
        "ok": True,
        "path": str(out),
        "size_mb": round(out.stat().st_size / 1e6, 2),
        "filename": out.name,
    }


@app.get("/api/exports/{filename}")
def api_download_export(filename: str):
    p = EXPORTS_DIR / filename
    if not p.is_file():
        raise HTTPException(404, "File not found")
    return FileResponse(str(p), media_type="application/octet-stream", filename=filename)


def main():
    import uvicorn

    lan = _get_lan_ip()
    print("=" * 60)
    print(f"NovelVoice Studio Web UI : http://127.0.0.1:7860")
    print(f"Android LAN Sync URL     : http://{lan}:7860")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()
