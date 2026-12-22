"""Deterministic polyphone & per-book proper-noun pronunciation guard for IndexTTS-2.5.

Uses pure stdlib so both `app-venv` and `index-tts/.venv` can import it safely.
All replacements emit IndexTTS-2.5 native `<字|PINYIN>` tags using unambiguous ASCII pinyin.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

TAG_SPLIT_RE = re.compile(r"(<[^|>\n]+\|[^>\n]+>)")

# Unambiguous Mandarin multi-character words prone to polyphone errors in multilingual tokenizers.
BUILTIN_POLYPHONE_RULES: dict[str, str] = {
    "看守所": "<看|KAN1>守所",
    "偿还": "偿<还|HUAN2>",
    "归还": "归<还|HUAN2>",
    "还钱": "<还|HUAN2>钱",
    "还给": "<还|HUAN2>给",
    "还清": "<还|HUAN2>清",
    "还款": "<还|HUAN2>款",
    "答应": "答<应|YING5>",
    "应聘": "<应|YING4>聘",
    "行家": "<行|HANG2>家",
    "银行": "银<行|HANG2>",
    "行业": "<行|HANG2>业",
    "重来": "<重|CHONG2>来",
    "重新": "<重|CHONG2>新",
    "重复": "<重|CHONG2>复",
    "着急": "<着|ZHAO2>急",
    "睡着": "睡<着|ZHAO2>",
    "着迷": "<着|ZHAO2>迷",
    "便宜": "<便|PIAN2>宜",
    "会计": "<会|KUAI4>计",
    "处理": "<处|CHU3>理",
    "相处": "相<处|CHU3>",
    "调侃": "<调|TIAO2>侃",
    "调查": "<调|DIAO4>查",
    "暴露": "暴<露|LU4>",
    "露面": "<露|LOU4>面",
    "倒霉": "<倒|DAO3>霉",
    "没收": "<没|MO4>收",
    "宁可": "<宁|NING4>可",
    "宁愿": "<宁|NING4>愿",
    "挣扎": "<挣|ZHENG1>扎",
    "挣钱": "<挣|ZHENG4>钱",
    "出差": "出<差|CHAI1>",
    "差不多": "<差|CHA4>不多",
    "差错": "<差|CHA1>错",
    "长大": "<长|ZHANG3>大",
    "长辈": "<长|ZHANG3>辈",
    "成长": "成<长|ZHANG3>",
    "背影": "<背|BEI4>影",
    "背后": "<背|BEI4>后",
    "干活": "<干|GAN4>活",
    "能干": "能<干|GAN4>",
    "得亏": "<得|DEI3>亏",
    "血本": "<血|XUE4>本",
    "血液": "<血|XUE4>液",
    "吐血": "吐<血|XIE3>",
    "数落": "<数|SHU3>落",
    "数不清": "<数|SHU3>不清",
    "乐意": "<乐|LE4>意",
    "藏匿": "<藏|CANG2>匿",
    "西藏": "西<藏|ZANG4>",
    "散步": "<散|SAN4>步",
    "松散": "松<散|SAN3>",
    "强迫": "<强|QIANG3>迫",
    "勉强": "勉<强|QIANG3>",
    "倔强": "倔<强|JIANG4>",
    "好客": "<好|HAO4>客",
    "好奇": "<好|HAO4>奇",
    "爱好": "爱<好|HAO4>",
    "省心": "<省|SHENG3>心",
    "反省": "反<省|XING3>",
    "抽空": "抽<空|KONG4>",
    "有空": "有<空|KONG4>",
    "奔波": "<奔|BEN1>波",
    "投奔": "投<奔|BEN4>",
    "单薄": "<单|DAN1><薄|BO2>",
    "盛饭": "<盛|CHENG2>饭",
    "盛大": "<盛|SHENG4>大",
    "提供": "提<供|GONG1>",
    "称职": "<称|CHEN4>职",
    "称呼": "<称|CHENG1>呼",
    "闷闷不乐": "<闷|MEN4><闷|MEN4>不乐",
    "落魄": "<落|LUO4>魄",
    "丢三落四": "丢三<落|LA4>四",
    "记载": "记<载|ZAI3>",
    "禁不住": "<禁|JIN1>不住",
    "禁止": "<禁|JIN4>止",
    "打量": "打<量|LIANG5>",
    "校对": "<校|JIAO4>对",
    "当场": "<当|DANG1>场",
    "上当": "上<当|DANG4>",
    "恰当": "恰<当|DANG4>",
}


def load_book_pronunciation(book_pron_json: str | Path | None) -> dict[str, str]:
    """Load optional per-book pronunciation overrides from JSON."""
    if not book_pron_json:
        return {}
    p = Path(book_pron_json)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, str] = {}
    for k, v in data.items():
        ks = str(k or "").strip()
        vs = str(v or "").strip()
        if ks and vs:
            out[ks] = vs
    return out


def apply_pronunciation_guards(text: str, book_rules: dict[str, str] | None = None) -> str:
    """Apply builtin polyphone rules + per-book overrides without double-tagging existing `<字|PY>` spans."""
    if not text:
        return text
    merged = dict(BUILTIN_POLYPHONE_RULES)
    if book_rules:
        merged.update(book_rules)
    if not merged:
        return text

    # Replace longest phrases first; split around existing <字|PINYIN> tags on every pass
    # so newly inserted tags or pre-existing LLM/user tags are never re-matched.
    sorted_items = sorted(merged.items(), key=lambda kv: len(kv[0]), reverse=True)
    for word, repl in sorted_items:
        if word not in text:
            continue
        parts = TAG_SPLIT_RE.split(text)
        changed = False
        for i in range(0, len(parts), 2):
            if word in parts[i]:
                parts[i] = parts[i].replace(word, repl)
                changed = True
        if changed:
            text = "".join(parts)
    return text
