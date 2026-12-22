"""Pure CPU chapter audio assembler with exact sample-accurate read-along timeline.

Pipeline per chapter:
1. Trim leading/trailing near-silence (with 25ms pad + 10ms fade)
2. Subtle FFmpeg reverb on monologue segments
3. Resample to 24000 Hz mono float32 & gentle RMS balancing
4. Insert semantic pauses (same speaker 150ms / speaker change 300ms / new paragraph 600ms)
5. Record exact sample-accurate start_ms & end_ms for every segment
6. Normalize loudness via FFmpeg EBU R128 (-16 LUFS) & encode AAC 96k .m4a
7. Verify duration with ffprobe, write ch_XXXX.json, update SQLite
"""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from .config import (
    AAC_BITRATE,
    CHANGE_SPEAKER_PAUSE_MS,
    FFMPEG,
    FFPROBE,
    MONOLOGUE_REVERB_ENABLED,
    PARAGRAPH_PAUSE_MS,
    PROJECTS_DIR,
    SAME_SPEAKER_PAUSE_MS,
    SCENE_CHANGE_PAUSE_MS,
    TARGET_SR,
)
from .db import get_chapter, get_segments, tx


def _trim_silence(wav: np.ndarray, sr: int, thresh_db: float = -42.0, pad_ms: int = 25) -> np.ndarray:
    if len(wav) == 0:
        return wav
    thresh = 10 ** (thresh_db / 20.0)
    win = max(1, int(sr * 0.01))
    # Frame RMS
    pad_len = (-len(wav)) % win
    padded = np.pad(wav, (0, pad_len)) if pad_len else wav
    frames = padded.reshape(-1, win)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    active = np.where(rms > thresh)[0]
    if len(active) == 0:
        return wav[: min(len(wav), int(sr * 0.3))]
    pad_samples = int(sr * pad_ms / 1000)
    start = max(0, int(active[0] * win) - pad_samples)
    end = min(len(wav), int((active[-1] + 1) * win) + pad_samples)
    out = wav[start:end].copy()
    # Apply 10ms fade-in/out to prevent clicks
    fade = min(int(sr * 0.01), len(out) // 4)
    if fade > 1:
        out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out


def _resample_hq(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """High-fidelity sinc anti-aliased resampling via FFmpeg (zero metallic aliasing, no extra deps)."""
    if src_sr == dst_sr or len(wav) == 0:
        return wav
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "in.wav"
        out_p = Path(td) / "out.wav"
        sf.write(str(in_p), wav.astype(np.float32), int(src_sr), subtype="FLOAT")
        res = subprocess.run(
            [
                FFMPEG,
                "-y",
                "-i",
                str(in_p),
                "-af",
                f"aresample={int(dst_sr)}:filter_type=kaiser:cutoff=0.95",
                "-ac",
                "1",
                "-c:a",
                "pcm_f32le",
                str(out_p),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode == 0 and out_p.is_file():
            data, _ = sf.read(str(out_p), dtype="float32")
            return data.mean(axis=1) if data.ndim > 1 else data
    # Last-resort fallback only if FFmpeg fails
    n_out = max(1, int(round(len(wav) * dst_sr / src_sr)))
    x_old = np.linspace(0.0, 1.0, len(wav), dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    return np.interp(x_new, x_old, wav).astype(np.float32)


def _resample_linear(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    return _resample_hq(wav, src_sr, dst_sr)


def _apply_monologue_fx(wav: np.ndarray, sr: int) -> np.ndarray:
    """Apply subtle echo/reverb + highpass so inner monologue sounds distinct."""
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "in.wav"
        out_p = Path(td) / "out.wav"
        sf.write(str(in_p), wav, sr)
        cmd = [
            FFMPEG,
            "-y",
            "-i",
            str(in_p),
            "-af",
            "highpass=f=120,aecho=0.82:0.72:38:0.22",
            "-ar",
            str(sr),
            "-ac",
            "1",
            str(out_p),
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if res.returncode == 0 and out_p.is_file():
            data, _ = sf.read(str(out_p), dtype="float32")
            return data.mean(axis=1) if data.ndim > 1 else data
    return wav


def _rms_balance(wav: np.ndarray, target_rms: float = 0.11, max_gain: float = 3.5) -> np.ndarray:
    rms = float(np.sqrt(np.mean(wav ** 2))) if len(wav) else 0.0
    if rms < 0.003:
        return wav
    gain = min(max_gain, target_rms / rms)
    out = wav * gain
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.95:
        out = out * (0.95 / peak)
    return out.astype(np.float32)


def _probe_duration_ms(path: Path) -> int:
    res = subprocess.run(
        [
            FFPROBE,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        return int(round(float(res.stdout.strip()) * 1000))
    except Exception:
        return 0


def build_chapter_audio_and_timeline(
    book_id: str,
    chapter_id: int,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Assemble all synthesized segments of a chapter into .m4a + exact ch_XXXX.json."""
    log = log_fn or (lambda m: print(f"[AudioPost] {m}", flush=True))
    ch = get_chapter(book_id, chapter_id)
    if not ch:
        raise ValueError(f"Chapter not found: {book_id}/{chapter_id}")
    segs = get_segments(book_id, chapter_id)
    if not segs:
        raise ValueError(f"Chapter {chapter_id} has no parsed segments.")

    ch_dir = PROJECTS_DIR / book_id / "chapters"
    ch_dir.mkdir(parents=True, exist_ok=True)
    stem = f"ch_{chapter_id:04d}"
    out_m4a = ch_dir / f"{stem}.m4a"
    out_json = ch_dir / f"{stem}.json"

    chunks: list[np.ndarray] = []
    cursor_samples = 0
    prev_p: int | None = None
    prev_spk: str | None = None
    prev_scene: int | None = None

    paragraphs_map: dict[int, list[dict[str, Any]]] = {}
    seg_updates: list[tuple[int, int, int, int]] = []

    for seg in segs:
        wav_path = seg.get("wav_path")
        if not wav_path or not Path(wav_path).is_file():
            raise FileNotFoundError(f"Missing segment WAV for seg_id={seg['id']}: {wav_path}")

        cur_scene = int(seg.get("scene_id", 0) or 0)
        # Insert semantic pause before this segment (scene-change pause takes priority)
        if prev_p is not None:
            if prev_scene is not None and prev_scene > 0 and cur_scene > 0 and cur_scene != prev_scene:
                pause_ms = SCENE_CHANGE_PAUSE_MS
            elif seg["p_index"] != prev_p:
                pause_ms = PARAGRAPH_PAUSE_MS
            elif seg["speaker"] != prev_spk:
                pause_ms = CHANGE_SPEAKER_PAUSE_MS
            else:
                pause_ms = SAME_SPEAKER_PAUSE_MS
            pause_samples = int(TARGET_SR * pause_ms / 1000)
            chunks.append(np.zeros(pause_samples, dtype=np.float32))
            cursor_samples += pause_samples

        data, sr = sf.read(wav_path, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        data = _trim_silence(data, sr)
        data = _resample_hq(data, sr, TARGET_SR)
        if MONOLOGUE_REVERB_ENABLED and seg["seg_type"] == "monologue":
            data = _apply_monologue_fx(data, TARGET_SR)
        data = _rms_balance(data)

        start_ms = int(round(cursor_samples * 1000 / TARGET_SR))
        cursor_samples += len(data)
        end_ms = int(round(cursor_samples * 1000 / TARGET_SR))
        dur_ms = max(1, end_ms - start_ms)

        chunks.append(data)
        prev_p = seg["p_index"]
        prev_spk = seg["speaker"]
        prev_scene = cur_scene

        seg_updates.append((dur_ms, start_ms, end_ms, seg["id"]))
        paragraphs_map.setdefault(seg["p_index"], []).append(
            {
                "seg_id": seg["id"],
                "type": seg["seg_type"],
                "speaker": seg["speaker"],
                "emotion": seg["emotion"],
                "scene_id": cur_scene,
                "scene_desc": seg.get("scene_desc", "") or "",
                "scene_cue": seg.get("scene_cue", "") or "",
                "text": seg["text"],
                "start_ms": start_ms,
                "end_ms": end_ms,
            }
        )

    # Small trailing tail silence
    tail_samples = int(TARGET_SR * 0.4)
    chunks.append(np.zeros(tail_samples, dtype=np.float32))
    full_wav = np.concatenate(chunks)

    with tempfile.TemporaryDirectory() as td:
        master_wav = Path(td) / f"{stem}_master.wav"
        sf.write(str(master_wav), full_wav, TARGET_SR)
        # EBU R128 loudness normalization + AAC encode
        cmd = [
            FFMPEG,
            "-y",
            "-i",
            str(master_wav),
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-c:a",
            "aac",
            "-b:a",
            AAC_BITRATE,
            "-ar",
            str(TARGET_SR),
            "-ac",
            "1",
            "-movflags",
            "+faststart",
            str(out_m4a),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg encode failed for ch {chapter_id}:\n{res.stdout[-800:]}")

    final_dur_ms = _probe_duration_ms(out_m4a)
    if final_dur_ms <= 0:
        final_dur_ms = int(round(len(full_wav) * 1000 / TARGET_SR))

    # Ensure monotonic end_ms <= final_dur_ms
    paragraphs = []
    for p_idx in sorted(paragraphs_map.keys()):
        p_segs = paragraphs_map[p_idx]
        for s in p_segs:
            if s["end_ms"] > final_dur_ms:
                s["end_ms"] = final_dur_ms
            if s["start_ms"] >= s["end_ms"]:
                s["start_ms"] = max(0, s["end_ms"] - 10)
        paragraphs.append({"p_index": p_idx, "segments": p_segs})

    timeline = {
        "chapter_id": chapter_id,
        "title": ch["title"],
        "has_audio": True,
        "audio_file": f"chapters/{stem}.m4a",
        "duration_ms": final_dur_ms,
        "paragraphs": paragraphs,
    }
    out_json.write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")

    with tx() as conn:
        conn.executemany(
            "UPDATE segments SET duration_ms=?, start_ms=?, end_ms=?, synth_status='done' WHERE id=?",
            [(d, min(st, final_dur_ms), min(en, final_dur_ms), sid) for d, st, en, sid in seg_updates],
        )
        conn.execute(
            "UPDATE chapters SET synth_status='done', audio_path=?, timeline_path=?, duration_ms=? "
            "WHERE book_id=? AND chapter_id=?",
            (str(out_m4a), str(out_json), final_dur_ms, book_id, chapter_id),
        )

    log(f"Chapter {chapter_id} assembled: {out_m4a.name} ({final_dur_ms/1000:.1f}s, {len(segs)} segs)")
    return {
        "chapter_id": chapter_id,
        "audio_path": str(out_m4a),
        "timeline_path": str(out_json),
        "duration_ms": final_dur_ms,
        "segments": len(segs),
    }


def build_text_only_chapter_json(book_id: str, chapter_id: int) -> dict[str, Any]:
    """Generate a text-only ch_XXXX.json directly from chapter raw_text (fast for 987 chapters)."""
    ch = get_chapter(book_id, chapter_id)
    if not ch:
        raise ValueError(f"Chapter not found: {book_id}/{chapter_id}")
    segs = get_segments(book_id, chapter_id)
    paragraphs: list[dict[str, Any]] = []
    if segs:
        pmap: dict[int, list[dict[str, Any]]] = {}
        for s in segs:
            pmap.setdefault(s["p_index"], []).append(
                {
                    "seg_id": s["id"],
                    "type": s["seg_type"],
                    "speaker": s["speaker"],
                    "emotion": s["emotion"],
                    "scene_id": int(s.get("scene_id", 0) or 0),
                    "scene_desc": s.get("scene_desc", "") or "",
                    "scene_cue": s.get("scene_cue", "") or "",
                    "text": s["text"],
                    "start_ms": -1,
                    "end_ms": -1,
                }
            )
        for p_idx in sorted(pmap.keys()):
            paragraphs.append({"p_index": p_idx, "segments": pmap[p_idx]})
    else:
        paras = [p.strip() for p in ch["raw_text"].split("\n") if p.strip()]
        seg_id = chapter_id * 10000
        for p_idx, p_txt in enumerate(paras):
            seg_id += 1
            paragraphs.append(
                {
                    "p_index": p_idx,
                    "segments": [
                        {
                            "seg_id": seg_id,
                            "type": "narrator",
                            "speaker": "旁白",
                            "emotion": "平静",
                            "text": p_txt,
                            "start_ms": -1,
                            "end_ms": -1,
                        }
                    ],
                }
            )
    return {
        "chapter_id": chapter_id,
        "title": ch["title"],
        "has_audio": False,
        "audio_file": None,
        "duration_ms": 0,
        "paragraphs": paragraphs,
    }
