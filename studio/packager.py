""".abk offline read-along package exporter (supports full & incremental chapter packs)."""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Any

from .audio_post import build_text_only_chapter_json
from .config import EXPORTS_DIR, PROJECTS_DIR
from .db import get_book, get_chapters, get_characters, now_iso


def _safe_filename(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*]+', "_", name).strip() or "book"


def export_abk(
    book_id: str,
    chapter_ids: list[int] | None = None,
    include_text_only: bool = True,
    out_path: str | Path | None = None,
) -> Path:
    """Create a compliant .abk ZIP archive for NovelVoice Reader Android app.

    - Full book + voiced chapters: chapter_ids=None, include_text_only=True
    - Incremental audio pack: chapter_ids=[1, 2], include_text_only=False
    """
    book = get_book(book_id)
    if not book:
        raise ValueError(f"Book not found: {book_id}")

    all_chapters = get_chapters(book_id, include_text=False)
    total_book_chapters = len(all_chapters)

    if chapter_ids is not None:
        id_set = set(chapter_ids)
        selected = [c for c in all_chapters if c["chapter_id"] in id_set]
        is_incremental = len(selected) < total_book_chapters
    else:
        selected = [c for c in all_chapters if include_text_only or c["synth_status"] == "done"]
        is_incremental = not include_text_only

    if not include_text_only:
        selected = [c for c in selected if c["synth_status"] == "done" and c.get("audio_path") and Path(c["audio_path"]).is_file()]

    chars = [
        {
            "name": c["name"],
            "role": "narrator" if c["name"] == "旁白" else "character",
            "gender": c.get("gender", "unknown"),
            "voice_desc": c.get("voice_desc", ""),
        }
        for c in get_characters(book_id)
    ]

    if out_path is None:
        safe = _safe_filename(book["title"])
        tag = f"inc_{len(selected)}ch" if is_incremental else "full"
        out_path = EXPORTS_DIR / f"{safe}_{tag}.abk"
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    manifest_chapters: list[dict[str, Any]] = []

    with zipfile.ZipFile(str(out_file), "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for ch in selected:
            cid = ch["chapter_id"]
            stem = f"ch_{cid:04d}"
            json_arc = f"chapters/{stem}.json"
            has_audio = (
                ch["synth_status"] == "done"
                and ch.get("audio_path")
                and Path(ch["audio_path"]).is_file()
                and ch.get("timeline_path")
                and Path(ch["timeline_path"]).is_file()
            )
            if has_audio:
                audio_arc = f"chapters/{stem}.m4a"
                zf.write(ch["timeline_path"], arcname=json_arc)
                # Store m4a uncompressed (already AAC compressed -> faster!)
                zf.write(ch["audio_path"], arcname=audio_arc, compress_type=zipfile.ZIP_STORED)
                manifest_chapters.append(
                    {
                        "chapter_id": cid,
                        "title": ch["title"],
                        "word_count": ch["word_count"],
                        "has_audio": True,
                        "duration_ms": ch["duration_ms"],
                        "text_file": json_arc,
                        "audio_file": audio_arc,
                    }
                )
            elif include_text_only:
                tj = build_text_only_chapter_json(book_id, cid)
                zf.writestr(json_arc, json.dumps(tj, ensure_ascii=False))
                manifest_chapters.append(
                    {
                        "chapter_id": cid,
                        "title": ch["title"],
                        "word_count": ch["word_count"],
                        "has_audio": False,
                        "duration_ms": 0,
                        "text_file": json_arc,
                        "audio_file": None,
                    }
                )

        manifest = {
            "format_version": 1,
            "book_id": book_id,
            "title": book["title"],
            "author": book.get("author", ""),
            "description": book.get("description", ""),
            "exported_at": now_iso(),
            "is_incremental": is_incremental,
            "total_chapters": total_book_chapters,
            "characters": chars,
            "chapters": manifest_chapters,
        }
        zf.writestr("book.json", json.dumps(manifest, ensure_ascii=False, indent=2))

    return out_file
