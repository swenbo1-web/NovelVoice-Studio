"""TXT chapter recognition. Keep the rules in sync with Android's TxtChapterSplitter."""
from __future__ import annotations

import re
from collections import Counter

_NUM = r"[0-9〇○零一二三四五六七八九十百千万萬两兩壹贰叁肆伍陆柒捌玖拾佰仟]{1,12}"
_PREFIX = r"^[#*=\-—【\[（(《· ]{0,8}(?:(?:正文|章节目录|作品正文)[:\- ]*)?"
_NAMED = re.compile(
    _PREFIX + rf"(?:第\s*{_NUM}\s*章|第\s*{_NUM}\s*[节節回卷集部话話篇幕](?=$|[\s:、.·\-—】\])]|第)"
    rf"|chapter\s*[0-9]{{1,7}}\b|(?:序章?|序言|楔子|尾声|番外|后记|终章)(?:{_NUM})?(?=$|[\s:、.·\-—】\])]))",
    re.I,
)
_BRACKET = re.compile(r"^(?:正文\s*)?[【\[]\s*(?:第\s*)?[0-9]{3,7}\s*[】\]]")
_NUMBERED = re.compile(_PREFIX + r"([0-9]{1,7}|[〇零一二三四五六七八九十百千万两]{1,9})(?=$|[\s、:】\])章]|\.(?!\d))")
_SUFFIX_PREFIX = re.compile(_PREFIX + rf"(?:第\s*{_NUM}|[0-9]{{1,7}}|chapter\s*\d)", re.I)
_TITLE = re.compile(r"^《(.+?)》$")
_AUTHOR = re.compile(r"^作者\s*[:：]\s*(.+)$")
_DESC = re.compile(r"^(文案|简介)\s*[:：]\s*(.*)$")
_FOLD = str.maketrans(
    "".join(map(chr, range(0xFF01, 0xFF5F))) + "\u3000\xa0",
    "".join(map(chr, range(0x21, 0x7F))) + "  ",
    "\ufeff\u200b\u200c\u200d\u2060",
)


def _ordinal(token: str) -> int:
    if token.isdigit():
        return int(token)
    value = digit = 0
    for c in token.replace("两", "二").replace("〇", "零"):
        if c in "十百千万":
            value += (digit or 1) * (10 ** ("十百千万".index(c) + 1))
            digit = 0
        else:
            digit = digit * 10 + "零一二三四五六七八九".index(c)
    return value + digit


def _headings(lines: list[str]) -> dict[int, str]:
    # A recurring " - book - author" is a boundary even if the ordinal is
    # missing a unit or is out of order. Never use the ordinal as a unique ID.
    suffixes: Counter[str] = Counter()
    possible = {}
    heads = {}
    numbered: list[tuple[int, int]] = []
    for i, raw in enumerate(lines):
        if len(raw) > 160:
            continue
        s = raw.translate(_FOLD).strip()
        if not s:
            continue
        if " - " in raw:
            pieces = raw.rsplit(" - ", 2)
            if len(pieces) == 3 and all(x.strip() for x in pieces) and _SUFFIX_PREFIX.match(s):
                suffix = " - ".join(pieces[1:])
                possible[i] = (pieces[0].strip(), suffix)
                suffixes[suffix] += 1
        if len(s) > 96:
            continue
        if (_NAMED.match(s) or _BRACKET.match(s)) and not s.endswith(("。", "；", ";", "。”")):
            heads[i] = raw
        elif len(s) <= 50 and (m := _NUMBERED.match(s)) and not s.endswith(("。", "；", ";")):
            numbered.append((i, _ordinal(m[1])))

    # Bare numbers are ambiguous. Require three ordered headings with prose
    # between them, so a date, a numbered list or a table of contents won't split.
    for (a, x), (b, y), (c, z) in zip(numbered, numbered[1:], numbered[2:]):
        if y == x + 1 and z == y + 1 and b > a + 1 and c > b + 1:
            for i in (a, b, c):
                heads[i] = lines[i]

    tagged = {i: title for i, (title, suffix) in possible.items() if suffixes[suffix] >= 3}
    heads.update(tagged)
    for i in tagged:
        # The first line inside an exported chapter sometimes repeats a
        # different edition's heading. Keep it as text, never as a boundary.
        if i + 1 not in tagged:
            heads.pop(i + 1, None)
    return heads


def split_txt_chapters(text: str, fallback_title: str) -> tuple[str, str, str, list[tuple[str, str]]]:
    lines = [s for line in text.splitlines() if (s := line.strip("\ufeff").strip())]
    heads = _headings(lines)
    title, author = fallback_title, ""
    desc = []
    in_desc = False
    start = 0
    for i, s in enumerate(lines[:min(60, min(heads, default=len(lines)))]):
        if (m := _TITLE.match(s)) and title == fallback_title:
            title = m[1].strip()
        elif (m := _AUTHOR.match(s)) and not author:
            author = m[1].strip()
        elif heads and (m := _DESC.match(s)):
            in_desc = True
            if m[2]:
                desc.append(m[2])
        elif s.startswith(("作者自定义标签", "内容标签", "搜索关键字")):
            in_desc = False
        elif in_desc:
            desc.append(s)
        else:
            break  # never discard unrecognized text preceding a late first match
        start = i + 1

    chapters = []
    current = "序章"
    for i in sorted(heads):
        if i > start:
            chapters.append((current, "\n".join(lines[start:i])))
        current, start = heads[i], i + 1
    if start < len(lines):
        chapters.append((current, "\n".join(lines[start:])))
    if not chapters and lines:
        chapters.append(("第1节", "\n".join(lines)))
    return title, author, "\n".join(desc).strip(), chapters
