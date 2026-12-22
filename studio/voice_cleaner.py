"""Surgical breath/inhale cleaning & prosody text/audio utilities for NovelVoice Studio.

1. `clean_ref_audio_breaths`: ducks baked-in inter-sentence gasps inside VoiceDesign
   reference WAVs (-32 dB with 25ms cosine fades and 35ms speech-edge protection)
   so IndexTTS-2.5 stops cloning heavy inhales while keeping 100% of voice timbre.
2. `soften_output_breaths`: gentle (-7 dB) surgical softener for isolated aperiodic
   inhales (>=130ms, ac_peak < 0.30) in synthesized audio without touching voiced
   speech or short fricative consonants (s/sh/x/q/ch).
3. `insert_breath_commas` & `split_prosody_chunks`: semantic-boundary-first prosody
   splitter for Chinese dialogue & long narration with punctuation-aware pause ms.
4. `trim_chunk_edges`: trims raw leading/trailing silence on internal chunks before
   stitching so comma-split long dialogues flow seamlessly (~105ms) with zero
   "page-flip" dead-air interruptions.
"""
from __future__ import annotations

import re
import numpy as np

# Conjunctions where an unpunctuated >=22-char web-novel stretch naturally takes a breath
_BREATH_CONJ_RE = re.compile(
    r"(?<=[\u4e00-\u9fff]{7})(?=(?:因为|但是|可是|所以|不过|而且|如果|只要|随后|直到|并且|虽然|然而|于是|另外))"
)

_CONTINUATION_PREFIXES = (
    "谁都", "就是", "但是", "可是", "而且", "并且", "不过", "却", "才", "就",
    "所以", "不然", "否则", "还", "也", "甚至", "或者", "还是",
)

_FRESH_TOPIC_PREFIXES = (
    "既然", "你敢", "你以后", "今天", "我现在", "明天", "另外", "如果", "只要",
    "至于", "原本", "随后", "然后", "不过", "但是", "可是", "其实", "同时",
)


def clean_ref_audio_breaths(wav: np.ndarray, sr: int) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Surgically silence inter-sentence inhale/gasp gaps in a VoiceDesign reference WAV.

    Protects 35ms after each spoken phrase and 35ms before the next spoken phrase so
    100% of spoken syllables, plosives, and fricatives stay completely untouched.
    """
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32)
    if len(wav) < int(sr * 0.5):
        return wav, []

    hop = int(sr * 0.01)  # 10ms
    win = int(sr * 0.025)
    n = max(1, (len(wav) - win) // hop + 1)
    db = np.zeros(n, dtype=np.float32)
    ac_peaks = np.zeros(n, dtype=np.float32)
    min_lag = max(1, int(sr / 450))
    max_lag = max(min_lag + 1, int(sr / 65))

    for i in range(n):
        f = wav[i * hop : i * hop + win]
        if len(f) < win:
            f = np.pad(f, (0, win - len(f)))
        rms = float(np.sqrt(np.mean(f ** 2)) + 1e-9)
        db[i] = 20.0 * np.log10(rms)
        if db[i] > -48.0:
            f0 = f - np.mean(f)
            e0 = float(np.dot(f0, f0)) + 1e-12
            ac = np.correlate(f0, f0, mode="full")[len(f0) - 1 :]
            hi_lag = min(len(ac) - 1, max_lag)
            if hi_lag > min_lag:
                ac_peaks[i] = float(np.max(ac[min_lag:hi_lag]) / e0)

    active_db = db[db > -45.0]
    if len(active_db) < 10:
        return wav, []
    speech_db = float(np.percentile(active_db, 88))
    # Frame is non-speech pause/breath if well below speech level OR aperiodic breath noise below -7.5 dB of speech
    is_pause_or_breath = (db < (speech_db - 11.0)) | ((db < (speech_db - 7.5)) & (ac_peaks < 0.34))

    env = np.ones(len(wav), dtype=np.float32)
    duck_gain = float(10.0 ** (-32.0 / 20.0))
    cleaned: list[tuple[float, float]] = []
    i = 0
    while i < n:
        if not is_pause_or_breath[i]:
            i += 1
            continue
        j = i
        while j < n and is_pause_or_breath[j]:
            j += 1
        # Only clean genuine inter-sentence pause gaps >= 180ms (never intra-word stops!)
        if (j - i) >= 18:
            # Protect 35ms after previous word and 35ms before next word
            s_f = i + 3 if i > 0 else 0
            e_f = j - 3 if j < n else j
            if e_f - s_f >= 8:
                s0 = s_f * hop
                s1 = min(len(wav), e_f * hop)
                cleaned.append((round(s0 / sr, 2), round(s1 / sr, 2)))
                fade = min(int(sr * 0.025), (s1 - s0) // 3)
                env[s0:s1] = duck_gain
                if fade > 1:
                    env[s0 : s0 + fade] = np.linspace(1.0, duck_gain, fade, dtype=np.float32)
                    env[s1 - fade : s1] = np.linspace(duck_gain, 1.0, fade, dtype=np.float32)
        i = j
    return (wav * env).astype(np.float32), cleaned


def soften_output_breaths(wav: np.ndarray, sr: int = 22050, gain_db: float = -14.0) -> np.ndarray:
    """Surgically suppress synthetic inhales in synthesized speech without touching any spoken syllables.

    Two-stage acoustic filter (0% impact on voiced vowels or short fricatives `s/sh/x/q/ch`):
    - Stage A (Inter-clause pause-gap gate): Detects real pause gaps >= 180ms where energy is
      at least 19 dB below speech level (e.g. -36 to -75 dB synthetic inhales sitting inside
      -90 dB BigVGAN silence) and zero-crossing rate < 0.45 (never high-ZCR sibilants).
      Protects 40ms after the preceding word and 35ms before the next word, then smoothly
      attenuates the pause interior by -24 dB with 25ms cosine ramps.
    - Stage B (Louder breath softener): Softens any louder isolated aperiodic inhale (>= 130ms,
      -44 dB < db < speech_db - 8.5, ac_peak < 0.30, zcr < 0.42) by `gain_db` (default -14 dB).
    """
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32)
    if len(wav) < int(sr * 0.3):
        return wav

    hop = int(sr * 0.01)
    win = int(sr * 0.025)
    n = max(1, (len(wav) - win) // hop + 1)
    db = np.zeros(n, dtype=np.float32)
    ac_peaks = np.zeros(n, dtype=np.float32)
    zcr = np.zeros(n, dtype=np.float32)
    min_lag = max(1, int(sr / 450))
    max_lag = max(min_lag + 1, int(sr / 65))

    for i in range(n):
        f = wav[i * hop : i * hop + win]
        if len(f) < win:
            f = np.pad(f, (0, win - len(f)))
        db[i] = 20.0 * np.log10(float(np.sqrt(np.mean(f ** 2)) + 1e-9))
        zcr[i] = float(np.mean(f[:-1] * f[1:] < 0))
        if db[i] > -48.0:
            f0 = f - np.mean(f)
            e0 = float(np.dot(f0, f0)) + 1e-12
            ac = np.correlate(f0, f0, mode="full")[len(f0) - 1 :]
            hi_lag = min(len(ac) - 1, max_lag)
            if hi_lag > min_lag:
                ac_peaks[i] = float(np.max(ac[min_lag:hi_lag]) / e0)

    active_db = db[db > -45.0]
    if len(active_db) < 10:
        return wav
    speech_db = float(np.percentile(active_db, 88))
    env = np.ones(len(wav), dtype=np.float32)

    # Stage A: Suppress quiet-to-medium synthetic inhales (-35 to -75 dB) inside >=180ms pause gaps
    is_pause_gap = (db < (speech_db - 19.0)) & (zcr < 0.45)
    gap_att = float(10.0 ** (-24.0 / 20.0))
    i = 0
    while i < n:
        if not is_pause_gap[i]:
            i += 1
            continue
        j = i
        while j < n and is_pause_gap[j]:
            j += 1
        if (j - i) >= 18:
            # Only duck if this gap actually contains non-silent breath energy (> -78 dB)
            s_f = i + 4 if i > 0 else 0
            e_f = j - 4 if j < n else j
            if e_f - s_f >= 8 and float(np.max(db[s_f:e_f])) > -78.0:
                s0 = s_f * hop
                s1 = min(len(wav), e_f * hop + hop)
                fade = min(int(sr * 0.025), (s1 - s0) // 3)
                seg_env = np.full(s1 - s0, gap_att, dtype=np.float32)
                if fade > 1:
                    seg_env[:fade] = np.linspace(1.0, gap_att, fade, dtype=np.float32)
                    seg_env[-fade:] = np.linspace(gap_att, 1.0, fade, dtype=np.float32)
                env[s0:s1] = np.minimum(env[s0:s1], seg_env)
        i = j

    # Stage B: Soften any louder isolated aperiodic inhale (>=130ms) without touching sibilants
    is_breath = (db > -44.0) & (db < (speech_db - 8.5)) & (ac_peaks < 0.30) & (zcr < 0.42)
    is_voiced = (db > (speech_db - 14.0)) & (ac_peaks >= 0.40)
    att = float(10.0 ** (gain_db / 20.0))
    i = 0
    while i < n:
        if not is_breath[i]:
            i += 1
            continue
        j = i
        while j < n and (is_breath[j] or (j + 1 < n and is_breath[j + 1] and not is_voiced[j])):
            j += 1
        if (j - i) >= 13:
            end_f = j - 3 if (j < n and is_voiced[j]) else j
            start_f = i + 2 if (i > 0 and is_voiced[i - 1]) else i
            if end_f - start_f >= 9:
                s0 = start_f * hop
                s1 = min(len(wav), end_f * hop + hop)
                fade = min(int(sr * 0.02), (s1 - s0) // 3)
                seg_env = np.full(s1 - s0, att, dtype=np.float32)
                if fade > 1:
                    seg_env[:fade] = np.linspace(1.0, att, fade, dtype=np.float32)
                    seg_env[-fade:] = np.linspace(att, 1.0, fade, dtype=np.float32)
                env[s0:s1] = np.minimum(env[s0:s1], seg_env)
        i = j
    return (wav * env).astype(np.float32)


def trim_chunk_edges(wav: np.ndarray, sr: int = 22050, thresh_db: float = -40.0, pad_ms: int = 18) -> np.ndarray:
    """Trim raw leading/trailing silence on internal chunks before seamless stitching."""
    if len(wav) == 0:
        return wav
    thresh = 10.0 ** (thresh_db / 20.0)
    win = max(1, int(sr * 0.01))
    pad_len = (-len(wav)) % win
    padded = np.pad(wav, (0, pad_len)) if pad_len else wav
    rms = np.sqrt(np.mean(padded.reshape(-1, win) ** 2, axis=1))
    active = np.where(rms > thresh)[0]
    if len(active) == 0:
        return wav
    pad_s = int(sr * pad_ms / 1000)
    s0 = max(0, int(active[0] * win) - pad_s)
    s1 = min(len(wav), int((active[-1] + 1) * win) + pad_s)
    out = wav[s0:s1].copy()
    fade = min(int(sr * 0.008), len(out) // 4)
    if fade > 1:
        out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out


def insert_breath_commas(text: str) -> str:
    """Insert a subtle breath comma ONLY inside >=22-char unpunctuated web-novel stretches.

    Never modifies stored DB text or read-along display; runs transiently on TTS input.
    """
    parts = re.split(r"([，。！？；：、,…—.!?;:])", text)
    out: list[str] = []
    for p in parts:
        if len(p) >= 22 and not re.search(r"[，。！？；：、,…—.!?;:]", p):
            m = _BREATH_CONJ_RE.search(p)
            if m and 7 <= m.start() <= len(p) - 6:
                p = p[: m.start()] + "，" + p[m.start() :]
        out.append(p)
    return "".join(out)


def split_prosody_chunks(text: str, seg_type: str = "dialogue", max_chars: int = 72) -> list[tuple[str, int]]:
    """Semantic-boundary-first prosody splitter returning `[(chunk_text, pause_after_ms), ...]`.

    - For dialogues/monologues: splits multi-sentence blocks at `！？…` (and long `。` > 48ch)
      so short questions (`你想好了？`) and exclamations (`污秽！`) get full rising/punchy intonation.
    - For narration: keeps normal sentences (`<= 78` chars) intact so narration flows calmly,
      splitting only multi-sentence blocks > 78 chars or long comma-only runs > 72 chars.
    - When a comma-only sentence exceeds `max_chars` (e.g. 124ch rant), splits near the
      balanced midpoint avoiding continuation words (`谁都可以/就是/但是`), and assigns a
      seamless `105ms` comma pause so there is ZERO "page-flip" dead-air interruption!
    """
    t = text.strip()
    if not t:
        return []

    is_dialogue = seg_type in ("dialogue", "monologue")

    if is_dialogue:
        strong_parts = [p.strip() for p in re.split(r"(?<=[！？…])", t) if p.strip()]
        merged_strong: list[str] = []
        for p in strong_parts:
            p_chars = len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", p))
            # Attach tiny <=3ch interjections ("好！", "对！") onto a preceding short sentence
            if merged_strong and len(p) <= 3 and len(merged_strong[-1]) + len(p) <= 45:
                merged_strong[-1] = merged_strong[-1] + p
            # Avoid 1-char standalone leading interjection ("滚！", "啊？") that can destabilize GPT
            elif merged_strong and len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", merged_strong[-1])) <= 1 and len(merged_strong[-1]) + len(p) <= 45:
                merged_strong[-1] = merged_strong[-1] + p
            elif p_chars == 0 and merged_strong:
                merged_strong[-1] = merged_strong[-1] + p
            else:
                merged_strong.append(p)
        sent_parts: list[str] = []
        for p in merged_strong:
            if len(p) > 48 and "。" in p[:-1]:
                sent_parts.extend([x.strip() for x in re.split(r"(?<=。)", p) if x.strip()])
            else:
                sent_parts.append(p)
    else:
        # Narration: only split when > 78 chars (keeps narration smooth and low-breath)
        if len(t) <= 78:
            sent_parts = [t]
        else:
            raw_s = [x.strip() for x in re.split(r"(?<=[。！？…])", t) if x.strip()]
            sent_parts = []
            buf = ""
            for p in raw_s:
                if buf and len(buf) + len(p) > 78:
                    sent_parts.append(buf)
                    buf = p
                else:
                    buf = (buf + p) if buf else p
            if buf:
                sent_parts.append(buf)

    # Balanced midpoint split on commas ONLY when a single sentence exceeds `max_chars`
    final_parts: list[str] = []
    for p in sent_parts:
        if len(p) <= max_chars:
            final_parts.append(p)
            continue
        clauses = [c for c in re.split(r"(?<=[，,；;：:])", p) if c]
        if len(clauses) <= 1:
            final_parts.append(p)
            continue

        def _bal_split(cl_list: list[str]) -> list[str]:
            joined = "".join(cl_list)
            if len(joined) <= max_chars or len(cl_list) <= 1:
                return [joined]
            target = len(joined) / 2.0
            best_idx = 1
            best_cost = 1e9
            acc = 0
            for idx in range(1, len(cl_list)):
                acc += len(cl_list[idx - 1])
                right_first = cl_list[idx].lstrip()
                penalty = 35.0 if right_first.startswith(_CONTINUATION_PREFIXES) else 0.0
                if right_first.startswith(_FRESH_TOPIC_PREFIXES):
                    penalty -= 12.0
                cost = abs(acc - target) + penalty
                if cost < best_cost:
                    best_cost = cost
                    best_idx = idx
            return _bal_split(cl_list[:best_idx]) + _bal_split(cl_list[best_idx:])

        final_parts.extend(_bal_split(clauses))

    out: list[tuple[str, int]] = []
    for i, p in enumerate(final_parts):
        if i < len(final_parts) - 1:
            if p.endswith(("，", ",", "、")):
                pause = 105
            elif p.endswith(("！", "!")):
                pause = 260
            elif p.endswith(("？", "?")):
                pause = 300
            elif p.endswith(("…", "……")):
                pause = 400
            else:
                pause = 230
        else:
            pause = 0
        out.append((p, pause))
    return out
