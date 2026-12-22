"""10-Emotion Natural Urban TV-Drama Reference Bank for IndexTTS-2.5.

Tuned for grounded, real-life conversational delivery (NO radio-drama/stage yelling!).
Stored under `studio/emo_bank/*.wav`. Users can also drop in real human clips.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

from .config import EMO_BANK_DIR, QWENTTS_MODEL_DIR, QWENTTS_PYTHON, STUDIO_DIR

EMO_FILE_MAP: dict[str, str] = {
    "愤怒": "angry.wav",
    "冷峻": "cold.wav",
    "调侃": "tease.wav",
    "悲伤": "sad.wav",
    "惊讶": "surprised.wav",
    "紧张": "tense.wav",
    "温柔": "gentle.wav",
    "开心": "happy.wav",
    "厌恶": "disgusted.wav",
    "忧郁": "melancholic.wav",
}

EMO_ACTING_SPECS: list[dict[str, str]] = [
    {
        "emotion": "愤怒",
        "file": "angry.wav",
        "gender": "male",
        "voice_desc": "一位30岁左右现代都市男性在日常争执中的真实说话声，中音区略微发紧，语气压着火气、不耐烦且直接，语速稍快但克制真实，像电视剧里吵架的同期生活原声，不嘶吼不端腔。",
        "sample_text": "行了你别说了，这事儿我早就忍你很久了，真当人没脾气是吧？",
    },
    {
        "emotion": "冷峻",
        "file": "cold.wav",
        "gender": "male",
        "voice_desc": "一位29岁左右现代都市男性的平静疏离说话声，中低音区干净克制，语速适中偏慢、语气冷淡干脆不带多余起伏，像现实里冷静提分手的对话原声，自然真实不朗诵。",
        "sample_text": "行，既然你都想好了，那就照你说的办，签完字各自过各自的。",
    },
    {
        "emotion": "调侃",
        "file": "tease.wav",
        "gender": "male",
        "voice_desc": "一位26岁左右现代都市男性和熟人开玩笑的松弛说话声，中高音区轻松自然，尾音带一点笑意和打趣，语速轻快口语化，像平时朋友间逗乐聊天一样自然，不浮夸。",
        "sample_text": "哟，行啊你，这才几天没见就这么硬气了？那待会儿可别反过来找我帮忙啊。",
    },
    {
        "emotion": "悲伤",
        "file": "sad.wav",
        "gender": "female",
        "voice_desc": "一位26岁左右现代都市女性失落难过时的真实低语声，中音区轻柔微哑，停顿自然略带疲惫与委屈，情绪克制真实不嚎啕不哭腔，像电视剧深夜安静对话的同期原声。",
        "sample_text": "原来在你心里，我一直都是这么想的啊……算了，我也累了，不想再争了。",
    },
    {
        "emotion": "惊讶",
        "file": "surprised.wav",
        "gender": "female",
        "voice_desc": "一位25岁左右现代都市女性听到意外消息时的自然说话声，中高音区起音略抬高、语气带着真实的诧异与疑惑，语速稍快但口语自然，像日常聊天里不敢相信时的反应。",
        "sample_text": "真的假的？这么大的事你怎么现在才跟我说啊，我还以为早就定下来了呢。",
    },
    {
        "emotion": "紧张",
        "file": "tense.wav",
        "gender": "male",
        "voice_desc": "一位27岁左右现代都市男性赶时间催促的真实说话声，中偏高音区微紧、语速偏快紧凑、吐字干脆利落，透着日常焦急感但不歇斯底里，像现实生活里催人出门一样自然。",
        "sample_text": "快点快点，别磨蹭了，人马上就过来了，先把东西收一下再说。",
    },
    {
        "emotion": "温柔",
        "file": "gentle.wav",
        "gender": "female",
        "voice_desc": "一位26岁左右现代都市女性安静安慰朋友时的真实说话声，中音区柔和温暖、带轻微呼吸感，语速舒缓自然不矫揉造作，像面对面轻声聊天的同期生活原声。",
        "sample_text": "没事的，别想那么多了。先好好休息一晚上，有什么事明天咱们再慢慢商量。",
    },
    {
        "emotion": "开心",
        "file": "happy.wav",
        "gender": "female",
        "voice_desc": "一位24岁左右现代都市女性遇到好事时的自然开心说话声，中高音区清亮松弛、语气里带真诚笑意，语速轻快自然不尖叫，像朋友报喜聊天的日常原声。",
        "sample_text": "太好了，总算成了！我就知道你肯定没问题，走，晚上我请你吃顿好的。",
    },
    {
        "emotion": "厌恶",
        "file": "disgusted.wav",
        "gender": "female",
        "voice_desc": "一位27岁左右现代都市女性感到敷衍反感时的真实冷淡说话声，中音区略带不屑和无语感，语调自然下压克制不尖刻，像生活里直接戳穿对方的对话原声。",
        "sample_text": "行了吧，少拿那套话来敷衍我，听着都觉得没意思，真够让人反胃的。",
    },
    {
        "emotion": "忧郁",
        "file": "melancholic.wav",
        "gender": "male",
        "voice_desc": "一位31岁左右现代都市男性略带感慨无奈的随性说话声，中低音区放松微哑、句首轻叹自然，语速舒缓平实不煽情，像深夜和老友喝茶感叹时的同期原声。",
        "sample_text": "唉，绕了这么一大圈，最后还是回到老样子。有些事错过了，也就真回不去了。",
    },
]


def get_emo_bank_wav(emotion: str, bank_dir: Path | str | None = None) -> str | None:
    d = Path(bank_dir) if bank_dir else EMO_BANK_DIR
    fn = EMO_FILE_MAP.get((emotion or "").strip())
    if not fn:
        return None
    p = d / fn
    return str(p) if p.is_file() and p.stat().st_size > 8000 else None


def list_emo_bank_status() -> list[dict[str, Any]]:
    EMO_BANK_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for spec in EMO_ACTING_SPECS:
        p = EMO_BANK_DIR / spec["file"]
        out.append({
            "emotion": spec["emotion"],
            "file": spec["file"],
            "path": str(p),
            "ready": p.is_file() and p.stat().st_size > 8000,
            "size_kb": round(p.stat().st_size / 1024, 1) if p.is_file() else 0.0,
        })
    return out


def build_emo_bank(force: bool = False, log_fn: Callable[[str], None] | None = None) -> list[dict[str, Any]]:
    """Generate all missing (or forced) 10 natural urban-drama reference WAVs in one VoiceDesign load."""
    log = log_fn or (lambda m: print(f"[EmoBank] {m}", flush=True))
    EMO_BANK_DIR.mkdir(parents=True, exist_ok=True)
    tasks = []
    for idx, spec in enumerate(EMO_ACTING_SPECS, start=1):
        out_wav = EMO_BANK_DIR / spec["file"]
        if not force and out_wav.is_file() and out_wav.stat().st_size > 8000:
            continue
        tasks.append({
            "char_id": idx,
            "name": f"情绪_{spec['emotion']}",
            "gender": spec["gender"],
            "age_group": "young",
            "voice_desc": spec["voice_desc"],
            "sample_text": spec["sample_text"],
            "out_wav": str(out_wav),
            "skip_acoustic_guard": True,
        })

    if not tasks:
        log("All 10 emotion reference WAVs already exist.")
        return list_emo_bank_status()

    log(f"Generating {len(tasks)} natural urban-drama reference clip(s) into {EMO_BANK_DIR}...")
    worker = str(STUDIO_DIR / "voice_worker.py")
    with tempfile.TemporaryDirectory() as td:
        in_json = Path(td) / "emo_tasks.json"
        out_json = Path(td) / "emo_results.json"
        in_json.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
        proc = subprocess.Popen(
            [QWENTTS_PYTHON, worker, "--model-dir", QWENTTS_MODEL_DIR, "--tasks-json", str(in_json), "--out-json", str(out_json)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.rstrip("\r\n")
            if s:
                log(s)
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"emo_bank build failed with exit code {proc.returncode}")
    return list_emo_bank_status()
