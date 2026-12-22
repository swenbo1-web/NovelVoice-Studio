"""Novel importer supporting TXT (UTF-8/GB18030/GBK/UTF-16) and EPUB."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from .chapter_splitter import split_txt_chapters
from .config import DEFAULT_NARRATOR_VOICE_DESC, PROJECTS_DIR
from .db import get_book, get_chapters, init_db, now_iso, tx


def decode_text_bytes(raw: bytes) -> str:
    encodings = ("utf-16",) if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-8-sig", "gb18030", "gbk", "utf-16")
    for enc in encodings:
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("gb18030", errors="replace")


def _read_epub_chapters(epub_path: Path) -> tuple[str, str, str, list[tuple[str, str]]]:
    import ebooklib
    from bs4 import BeautifulSoup
    from ebooklib import epub

    book = epub.read_epub(str(epub_path))
    titles = book.get_metadata("DC", "title")
    creators = book.get_metadata("DC", "creator")
    descs = book.get_metadata("DC", "description")
    title = titles[0][0] if titles else epub_path.stem
    author = creators[0][0] if creators else ""
    desc = descs[0][0] if descs else ""

    chapters: list[tuple[str, str]] = []
    idx = 1
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_content(), "html.parser")
        heading = soup.find(["h1", "h2", "h3"])
        ch_title = heading.get_text(" ", strip=True) if heading else f"第{idx}章"
        if heading:
            heading.decompose()
        paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        paras = [p for p in paras if p]
        if not paras:
            raw_txt = soup.get_text("\n", strip=True)
            paras = [l.strip() for l in raw_txt.split("\n") if l.strip()]
        if paras:
            chapters.append((ch_title[:80], "\n".join(paras)))
            idx += 1
    return title, author, desc, chapters


def make_book_id(title: str, author: str) -> str:
    key = f"{title.strip()}|{author.strip()}".encode("utf-8")
    return hashlib.sha1(key).hexdigest()[:16]


def import_novel(
    file_path: str | Path,
    title_override: str | None = None,
    author_override: str | None = None,
) -> dict[str, Any]:
    """Import a TXT or EPUB novel into SQLite (fast batch insert)."""
    init_db()
    path = Path(file_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Novel file not found: {path}")

    ext = path.suffix.lower()
    if ext == ".epub":
        title, author, desc, chapters = _read_epub_chapters(path)
    else:
        raw = path.read_bytes()
        text = decode_text_bytes(raw)
        title, author, desc, chapters = split_txt_chapters(text, path.stem)

    if title_override:
        title = title_override.strip()
    if author_override is not None and author_override.strip():
        author = author_override.strip()

    book_id = make_book_id(title, author)
    existing = get_book(book_id)
    if existing and ext != ".epub":
        # The UPSERT below intentionally preserves previous synthesis work.
        # If boundaries moved, that work cannot follow the new numeric IDs.
        def shifted(key: str) -> bool:
            return any(
                row["chapter_id"] > len(chapters)
                or chapters[row["chapter_id"] - 1][1] != row["raw_text"]
                for row in get_chapters(key, include_text=True)
            )

        if shifted(book_id):
            title += "（重新分章）"
            book_id = make_book_id(title, author)
            existing = get_book(book_id)
            if existing and shifted(book_id):
                raise ValueError("目录与已有副本不同，请指定新书名，避免错配配音")
    ts = now_iso()

    proj_dir = PROJECTS_DIR / book_id
    for sub in ("voices", "segments", "chapters", "exports"):
        (proj_dir / sub).mkdir(parents=True, exist_ok=True)

    with tx() as conn:
        conn.execute(
            """
            INSERT INTO books(book_id, title, author, description, source_path, created_at, updated_at)
            VALUES(?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(book_id) DO UPDATE SET
                title=excluded.title,
                author=excluded.author,
                description=excluded.description,
                source_path=excluded.source_path,
                updated_at=excluded.updated_at
            """,
            (book_id, title, author, desc, str(path), ts, ts),
        )

        # Ensure default narrator character exists
        conn.execute(
            """
            INSERT INTO characters(book_id, name, aliases_json, gender, age_group, voice_desc)
            VALUES(?, '旁白', '["叙述者", "作者"]', 'male', 'adult', ?)
            ON CONFLICT(book_id, name) DO NOTHING
            """,
            (book_id, DEFAULT_NARRATOR_VOICE_DESC),
        )

        # Batch insert chapters (preserve existing parse/synth progress on re-import)
        rows = []
        for idx, (ch_title, body) in enumerate(chapters, start=1):
            wc = len(re.sub(r"\s+", "", body))
            rows.append((book_id, idx, ch_title, body, wc))

        conn.executemany(
            """
            INSERT INTO chapters(book_id, chapter_id, title, raw_text, word_count)
            VALUES(?, ?, ?, ?, ?)
            ON CONFLICT(book_id, chapter_id) DO UPDATE SET
                title=excluded.title,
                word_count=excluded.word_count
            """,
            rows,
        )

    total_words = sum(len(re.sub(r"\s+", "", b)) for _, b in chapters)
    return {
        "book_id": book_id,
        "title": title,
        "author": author,
        "description": desc,
        "total_chapters": len(chapters),
        "total_words": total_words,
        "reimported": existing is not None,
    }
