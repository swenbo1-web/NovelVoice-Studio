"""Global reusable voice library stored under `<ROOT_DIR>/voice_library/`."""
from __future__ import annotations

import json
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

from .config import FFMPEG, VOICE_LIBRARY_DIR
from .db import get_characters, now_iso, tx

LIB_JSON = VOICE_LIBRARY_DIR / "library.json"


def _load() -> list[dict[str, Any]]:
    VOICE_LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    if not LIB_JSON.is_file():
        return []
    try:
        data = json.loads(LIB_JSON.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save(items: list[dict[str, Any]]) -> None:
    VOICE_LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    LIB_JSON.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize_to_wav24k(src_path: str | Path, dst_wav: str | Path) -> Path:
    dst = Path(dst_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [FFMPEG, "-y", "-i", str(src_path), "-ac", "1", "-ar", "24000", "-sample_fmt", "s16", str(dst)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return dst


def list_library() -> list[dict[str, Any]]:
    items = _load()
    return [it for it in items if Path(it.get("wav_path", "")).is_file()]


def get_entry(vid: str) -> dict[str, Any] | None:
    for it in list_library():
        if it["id"] == vid:
            return it
    return None


def save_from_character(
    book_id: str,
    char_id: int,
    label: str | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    target = None
    for c in get_characters(book_id):
        if c["id"] == char_id:
            target = c
            break
    if not target or not target.get("ref_audio_path") or not Path(target["ref_audio_path"]).is_file():
        raise ValueError("该角色尚未生成有效参考干音，无法收藏。")

    vid = f"v_{uuid.uuid4().hex[:8]}"
    dst = VOICE_LIBRARY_DIR / f"{vid}.wav"
    shutil.copy2(target["ref_audio_path"], dst)
    entry = {
        "id": vid,
        "label": (label or target["name"]).strip(),
        "gender": target.get("gender", "unknown"),
        "age_group": target.get("age_group", "adult"),
        "voice_desc": target.get("voice_desc", ""),
        "tags": tags or [],
        "source": f"book:{book_id}/char:{target['name']}",
        "wav_path": str(dst),
        "created_at": now_iso(),
    }
    items = _load()
    items.insert(0, entry)
    _save(items)
    return entry


def add_uploaded_voice(
    src_path: str | Path,
    label: str,
    gender: str = "unknown",
    voice_desc: str = "",
    tags: list[str] | None = None,
) -> dict[str, Any]:
    vid = f"v_{uuid.uuid4().hex[:8]}"
    dst = VOICE_LIBRARY_DIR / f"{vid}.wav"
    normalize_to_wav24k(src_path, dst)
    entry = {
        "id": vid,
        "label": (label or "自定义真人干音").strip(),
        "gender": gender or "unknown",
        "age_group": "adult",
        "voice_desc": (voice_desc or "本地上传自定义真人参考干音").strip(),
        "tags": tags or ["自定义真人"],
        "source": "upload",
        "wav_path": str(dst),
        "created_at": now_iso(),
    }
    items = _load()
    items.insert(0, entry)
    _save(items)
    return entry


def apply_to_character(book_id: str, char_id: int, vid: str) -> str:
    from .config import PROJECTS_DIR

    entry = get_entry(vid)
    if not entry:
        raise ValueError("全局音色库中未找到该条目。")
    vdir = PROJECTS_DIR / book_id / "voices"
    vdir.mkdir(parents=True, exist_ok=True)
    dst = vdir / f"char_{char_id:04d}.wav"
    shutil.copy2(entry["wav_path"], dst)
    with tx() as conn:
        conn.execute(
            "UPDATE characters SET ref_audio_path=?, voice_desc=CASE WHEN ?!='' THEN ? ELSE voice_desc END WHERE id=? AND book_id=?",
            (str(dst), entry.get("voice_desc", ""), entry.get("voice_desc", ""), char_id, book_id),
        )
    return str(dst)


def delete_entry(vid: str) -> bool:
    items = _load()
    kept = []
    removed = False
    for it in items:
        if it["id"] == vid:
            removed = True
            p = Path(it.get("wav_path", ""))
            if p.is_file():
                try:
                    p.unlink()
                except Exception:
                    pass
        else:
            kept.append(it)
    if removed:
        _save(kept)
    return removed
