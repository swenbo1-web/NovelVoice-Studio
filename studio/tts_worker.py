"""Standalone worker run under index-tts/.venv to synthesize dialogue/narration WAVs.

Features:
- Supports both IndexTTS-2.5 (default, BF16, 25Hz codec, Zipformer S2Mel, <字|PINYIN>, duration_factor)
  and legacy IndexTTS-2.0 (FP16 fallback).
- Disentangled emotion acting transfer via 10-emotion acting bank (emo_audio_prompt, emo_vector=None!)
  with seamless fallback to normalized 8-dim emo_vector.
- Smart torch.compile threshold (>= 15 remaining segments) + persistent NVMe Inductor cache.
- Orders tasks by (chapter_id, speaker, emotion_key, idx) so BOTH speaker & emotion caches stay hot!
- Disk-level per-sentence resume & real-time '@@SEG_RESULT@@ <json>' streaming.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

_STUDIO_DIR = Path(__file__).resolve().parent
_BASE_DIR = _STUDIO_DIR.parent
if str(_STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(_STUDIO_DIR))
from pronunciation import apply_pronunciation_guards, load_book_pronunciation

ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")
TAG_SPLIT_RE = re.compile(r"(<[^|>\n]+\|[^>\n]+>)")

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


def _sanitize_text_for_tts(text: str) -> str:
    t = text.strip()
    t = t.replace("“", "").replace("”", "").replace("「", "").replace("」", "")
    t = t.replace("《", "").replace("》", "")
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _apply_pinyin_notes_v25(text: str, pinyin_notes: dict | None) -> str:
    """Safely convert unambiguous pinyin_notes into IndexTTS-2.5 <字|PINYIN> tags."""
    if not pinyin_notes or not isinstance(pinyin_notes, dict):
        return text
    items = sorted(pinyin_notes.items(), key=lambda kv: len(str(kv[0])), reverse=True)
    for raw_word, raw_py in items:
        word = str(raw_word or "").strip()
        py = re.sub(r"\s+", " ", str(raw_py or "").strip().upper())
        if not word or not py or not re.search(r"[\u4e00-\u9fff]", word):
            continue
        syllables = py.split(" ")
        if len(syllables) == len(word):
            tag = f"<{word}|{syllables[0]}>" if len(word) == 1 else "".join(f"<{ch}|{sy}>" for ch, sy in zip(word, syllables))
        else:
            continue
        parts = TAG_SPLIT_RE.split(text)
        for i in range(0, len(parts), 2):
            parts[i] = parts[i].replace(word, tag)
        text = "".join(parts)
    return text


def _resolve_emo_bank_wav(emo_bank_dir: str, emotion: str) -> str | None:
    if not emo_bank_dir:
        return None
    fn = EMO_FILE_MAP.get((emotion or "").strip())
    if not fn:
        return None
    p = os.path.join(emo_bank_dir, fn)
    if os.path.isfile(p) and os.path.getsize(p) > 8000:
        return p
    return None


def _prepare_emo_vector(
    raw_vec: list[float] | None,
    seg_type: str,
    emotion: str,
    emo_alpha: float,
    tts_obj=None,
) -> tuple[list[float] | None, float]:
    """Pass ultra-restrained single-axis emotion vectors directly without artificial inflation."""
    if emotion == "平静" or not isinstance(raw_vec, list) or len(raw_vec) != 8:
        return None, 1.0
    vec = [max(0.0, float(x)) for x in raw_vec]
    raw_sum = sum(vec)
    if raw_sum < 0.03 or sum(vec[:7]) < 0.01:
        return None, 1.0

    # Only attenuate when emo_alpha < 1.0; NEVER inflate subtle vectors up!
    if 0.0 < emo_alpha < 1.0:
        vec = [x * emo_alpha for x in vec]

    cap = 0.38 if seg_type in ("dialogue", "monologue") else 0.20
    total = sum(vec)
    if total > cap:
        scale = cap / total
        vec = [x * scale for x in vec]

    if tts_obj is not None and hasattr(tts_obj, "normalize_emo_vec"):
        vec = tts_obj.normalize_emo_vec(vec, apply_bias=True)
    vec = [round(max(0.0, float(x)), 4) for x in vec]
    if sum(vec) < 0.025 or sum(vec[:7]) < 0.008:
        return None, 1.0
    return vec, 1.0


def _compute_duration_factor(seg_type: str, emotion: str, explicit: float | None = None) -> float:
    if explicit is not None:
        return max(0.5, min(2.0, float(explicit)))
    if seg_type == "monologue":
        return 1.02
    if seg_type == "dialogue":
        if emotion in ("急促", "愤怒"):
            return 0.97
        if emotion in ("低落", "悲伤", "温柔"):
            return 1.02
    return 1.0


def _check_wav(path: str, text: str) -> tuple[bool, float, float, str]:
    if not os.path.isfile(path):
        return False, 0.0, 0.0, "missing file"
    try:
        data, sr = sf.read(path, dtype="float32")
    except Exception as e:
        return False, 0.0, 0.0, f"unreadable wav: {e}"
    if data.ndim > 1:
        data = data.mean(axis=1)
    dur = len(data) / sr if sr > 0 else 0.0
    rms = float(np.sqrt(np.mean(data ** 2))) if len(data) > 0 else 0.0
    if dur < 0.2 or rms < 0.004:
        return False, dur, rms, f"silent/short dur={dur:.2f}s rms={rms:.5f}"
    n_chars = len(ZH_CHAR_RE.findall(text))
    if n_chars >= 4:
        spc = dur / n_chars
        if spc < 0.06:
            return False, dur, rms, f"too fast ({spc:.3f}s/ch, possible skip)"
        if spc > 0.85:
            return False, dur, rms, f"too slow ({spc:.3f}s/ch, possible loop)"
    return True, dur, rms, ""


def _emit_seg_result(result: dict) -> None:
    print("@@SEG_RESULT@@ " + json.dumps(result, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-dir", default=str(_BASE_DIR / "repos" / "index-tts"))
    parser.add_argument("--model-dir", default=str(_BASE_DIR / "models" / "indextts25"))
    parser.add_argument("--emo-bank-dir", default="")
    parser.add_argument("--version", choices=["2.5", "2.0"], default="2.5")
    parser.add_argument("--use-accel", action="store_true")
    parser.add_argument("--use-torch-compile", action="store_true")
    parser.add_argument("--use-qwen-emo", action="store_true")
    parser.add_argument("--qwen-emo-dialogue-scale", type=float, default=0.58)
    parser.add_argument("--qwen-emo-narrator-scale", type=float, default=0.32)
    parser.add_argument("--compile-min-segments", type=int, default=80)
    parser.add_argument("--book-pron-json", default="")
    parser.add_argument("--temperature", type=float, default=0.55)
    parser.add_argument("--top-p", type=float, default=0.70)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--repetition-penalty", type=float, default=8.0)
    parser.add_argument("--num-beams", type=int, default=3)
    parser.add_argument("--metrics-json", default="")
    parser.add_argument("--tasks-json", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()
    book_pron_rules = load_book_pronunciation(args.book_pron_json)
    print(f"[TTSWorker] Loaded {len(book_pron_rules)} book pronunciation override(s) from '{args.book_pron_json}'", flush=True)

    tasks = json.loads(Path(args.tasks_json).read_text(encoding="utf-8"))
    if not tasks:
        Path(args.out_json).write_text("[]", encoding="utf-8")
        return

    # Sort by (chapter_id, speaker, emotion_key, idx) for hot speaker + emotion caches!
    indexed_tasks = list(enumerate(tasks))
    indexed_tasks.sort(
        key=lambda pair: (
            int(pair[1].get("chapter_id", 0)),
            pair[1]["spk_audio_prompt"],
            str(pair[1].get("emotion", "平静")),
            pair[0],
        )
    )

    results = []
    todo_tasks = []
    seg_metrics = []
    cache_hits = 0

    for idx, task in indexed_tasks:
        seg_id = task["seg_id"]
        ch_id = int(task.get("chapter_id", 0))
        clean_text = _sanitize_text_for_tts(task["text"])
        out_wav = task["out_wav"]
        force = bool(task.get("force", False))
        input_hash = str(task.get("input_hash", ""))
        can_reuse_disk = bool(task.get("can_reuse_disk", False))

        if not clean_text or not ZH_CHAR_RE.search(clean_text):
            Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
            if force or not os.path.isfile(out_wav):
                sf.write(out_wav, np.zeros(int(22050 * 0.25), dtype=np.float32), 22050)
            res = {
                "seg_id": seg_id,
                "chapter_id": ch_id,
                "out_wav": out_wav,
                "duration_ms": 250,
                "ok": True,
                "skipped": True,
                "status": "wav_ready",
                "input_hash": input_hash,
                "attempts": 0,
                "gen_s": 0.0,
                "dur_s": 0.25,
                "rtf": 0.0,
                "rms": 0.0,
                "mode_tag": "silence",
                "error": "",
            }
            results.append(res)
            seg_metrics.append(res)
            cache_hits += 1
            _emit_seg_result(res)
            continue

        if not force and can_reuse_disk and os.path.isfile(out_wav):
            good, dur, rms, _ = _check_wav(out_wav, clean_text)
            if good:
                print(f"[TTSWorker] SKIP verified WAV ch={ch_id} seg={seg_id} dur={dur:.2f}s", flush=True)
                res = {
                    "seg_id": seg_id,
                    "chapter_id": ch_id,
                    "out_wav": out_wav,
                    "duration_ms": int(round(dur * 1000)),
                    "ok": True,
                    "skipped": True,
                    "status": "wav_ready",
                    "input_hash": input_hash,
                    "attempts": 0,
                    "gen_s": 0.0,
                    "dur_s": round(dur, 3),
                    "rtf": 0.0,
                    "rms": round(rms, 4),
                    "mode_tag": "cache",
                    "error": "",
                }
                results.append(res)
                seg_metrics.append(res)
                cache_hits += 1
                _emit_seg_result(res)
                continue

        todo_tasks.append((idx, task))

    if not todo_tasks:
        print("[TTSWorker] All segments verified and cached; nothing to synthesize.", flush=True)
        Path(args.out_json).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.metrics_json:
            Path(args.metrics_json).write_text(
                json.dumps({"load_s": 0.0, "compile_enabled": False, "cache_hits": cache_hits, "synthesized": 0, "needs_review": 0, "peak_vram_gb": 0.0, "segments": seg_metrics}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return

    if args.repo_dir not in sys.path:
        sys.path.insert(0, args.repo_dir)

    cfg_path = os.path.join(args.model_dir, "config.yaml")
    t0 = time.perf_counter()
    effective_compile = False
    if args.version == "2.5":
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_BASE_DIR / ".cache" / "torch_inductor"))
        effective_compile = bool(args.use_torch_compile and len(todo_tasks) >= args.compile_min_segments)
        from indextts.infer_v2_5 import IndexTTS2

        print(
            f"[TTSWorker] Loading IndexTTS-2.5 (BF16, accel={args.use_accel}, compile={effective_compile} "
            f"[todo={len(todo_tasks)} min={args.compile_min_segments}], qwen_emo={args.use_qwen_emo}, "
            f"emo_bank={bool(args.emo_bank_dir)}) ({len(results)} cached)...",
            flush=True,
        )
        tts = IndexTTS2(
            cfg_path=cfg_path,
            model_dir=args.model_dir,
            use_bf16=True,
            device="cuda:0",
            use_cuda_kernel=False,
            use_deepspeed=False,
            use_accel=args.use_accel,
            use_torch_compile=effective_compile,
            use_qwen_emo=bool(args.use_qwen_emo),
        )
    else:
        from indextts.infer_v2 import IndexTTS2

        print(
            f"[TTSWorker] Loading IndexTTS-2.0 (FP16) for {len(todo_tasks)} remaining segment(s) ({len(results)} cached)...",
            flush=True,
        )
        tts = IndexTTS2(
            cfg_path=cfg_path,
            model_dir=args.model_dir,
            use_fp16=True,
            device="cuda:0",
            use_cuda_kernel=False,
            use_deepspeed=False,
            use_qwen_emo=False,
        )
    load_s = round(time.perf_counter() - t0, 2)
    print(f"[TTSWorker] Model loaded in {load_s:.2f}s", flush=True)
    needs_review_count = 0
    retry_count = 0
    qwen_emo_cache: dict[str, list[float]] = {}
    last_spk_wav = ""

    for done_count, (_, task) in enumerate(todo_tasks, start=1):
        seg_id = task["seg_id"]
        ch_id = int(task.get("chapter_id", 0))
        raw_text = task["text"]
        clean_text = _sanitize_text_for_tts(raw_text)
        if args.version == "2.5":
            infer_text = _apply_pinyin_notes_v25(clean_text, task.get("pinyin_notes"))
            infer_text = apply_pronunciation_guards(infer_text, book_pron_rules)
        else:
            infer_text = clean_text
        spk_wav = task["spk_audio_prompt"]
        if torch.cuda.is_available() and ((last_spk_wav and spk_wav != last_spk_wav) or done_count % 25 == 0):
            torch.cuda.empty_cache()
        last_spk_wav = spk_wav
        emo_vec = task.get("emo_vector")
        seg_type = str(task.get("seg_type", "narrator"))
        emotion = str(task.get("emotion", "平静"))
        scene_cue = str(task.get("scene_cue", "") or "").strip()
        intensity = float(task.get("intensity", 0.72 if seg_type in ("dialogue", "monologue") else 0.45))
        emo_alpha_in = float(task.get("emo_alpha", 1.0 if seg_type in ("dialogue", "monologue") else 0.8))
        dur_factor = _compute_duration_factor(seg_type, emotion, task.get("duration_factor"))
        out_wav = task["out_wav"]
        Path(out_wav).parent.mkdir(parents=True, exist_ok=True)

        # Decide acting control mode:
        # Priority 1: Official IndexTTS-2.5 QwenEmotion scene-text mode (100% pure original character voice!)
        # Priority 2: "平静" -> release calm lock (pure original character voice + natural GRPO prosody)
        # Priority 3: Disentangled emo_bank WAV (only when --emo-bank-dir explicitly enabled)
        # Priority 4: Normalized 8-dim emo_vector fallback
        emo_wav = None
        eff_vec = None
        eff_alpha = 1.0
        mode_tag = "natural"

        if args.version == "2.5" and args.use_qwen_emo and getattr(tts, "qwen_emo", None) is not None:
            if emotion == "平静" and not scene_cue and seg_type == "narrator":
                eff_vec = None
                eff_alpha = 1.0
                mode_tag = "pure_natural"
            else:
                if scene_cue:
                    scene_text = f"{scene_cue}：{clean_text}"
                elif emotion != "平静":
                    scene_text = f"语气{emotion}：{clean_text}"
                else:
                    scene_text = clean_text
                cached_raw = qwen_emo_cache.get(scene_text)
                if cached_raw is None:
                    try:
                        emo_dict = tts.qwen_emo.inference(scene_text)
                        cached_raw = [float(v) for v in emo_dict.values()]
                        qwen_emo_cache[scene_text] = cached_raw
                    except Exception as qe:
                        print(f"[TTSWorker] QwenEmotion fallback ({qe}) on seg={seg_id}", flush=True)
                        cached_raw = []
                if len(cached_raw) == 8:
                    norm_v = tts.normalize_emo_vec(cached_raw, apply_bias=True)
                    if sum(norm_v[:7]) < 0.04:
                        eff_vec = None
                        mode_tag = "pure_natural"
                    else:
                        scale = args.qwen_emo_dialogue_scale if seg_type in ("dialogue", "monologue") else args.qwen_emo_narrator_scale
                        cap = 0.65 if seg_type in ("dialogue", "monologue") else 0.40
                        v = [max(0.0, float(x)) for x in norm_v]
                        v[7] = min(v[7], 0.10)
                        v = [x * scale for x in v]
                        s = sum(v)
                        if s > cap:
                            v = [x * (cap / s) for x in v]
                        eff_vec = [round(x, 4) for x in v]
                        eff_alpha = 1.0
                        top_idx = max(range(7), key=lambda k: eff_vec[k])
                        en_labels = ["happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised"]
                        mode_tag = f"qwenemo:{en_labels[top_idx]}({sum(eff_vec):.2f})"
                        print(f"[TTSWorker] QwenEmo seg={seg_id} scene='{scene_text[:28]}' -> {eff_vec}", flush=True)
                else:
                    eff_vec = None
                    mode_tag = "pure_natural"
        elif emotion != "平静":
            bank_hit = _resolve_emo_bank_wav(args.emo_bank_dir, emotion) if args.version == "2.5" else None
            if bank_hit and (seg_type in ("dialogue", "monologue") or intensity >= 0.55):
                emo_wav = bank_hit
                eff_vec = None
                eff_alpha = (
                    max(0.35, min(0.55, intensity * 0.72))
                    if seg_type in ("dialogue", "monologue")
                    else max(0.25, min(0.40, intensity * 0.55))
                )
                mode_tag = f"bank:{Path(bank_hit).stem}({eff_alpha:.2f})"
            else:
                eff_vec, eff_alpha = _prepare_emo_vector(
                    emo_vec, seg_type, emotion, emo_alpha_in, tts if args.version == "2.5" else None
                )
                mode_tag = f"vec:{emotion}({sum(eff_vec):.2f})" if eff_vec is not None else "natural"

        ok = False
        dur = 0.0
        rms = 0.0
        gen_s_total = 0.0
        attempts_used = 0
        err = ""
        input_hash = str(task.get("input_hash", ""))
        for attempt in range(3):
            attempts_used = attempt + 1
            if attempt > 0:
                retry_count += 1
            try:
                t1 = time.perf_counter()
                if args.version == "2.5":
                    try_temp = round(min(0.75, args.temperature + 0.1 * attempt), 2) if attempt > 0 else args.temperature
                    decode_kw = {
                        "temperature": try_temp,
                        "top_p": args.top_p,
                        "top_k": args.top_k,
                        "repetition_penalty": args.repetition_penalty,
                        "num_beams": args.num_beams,
                        "max_text_tokens_per_segment": 100,
                    }
                    if emo_wav is not None:
                        try_alpha = round(eff_alpha * 0.7, 2) if attempt == 2 else round(eff_alpha, 2)
                        tts.infer(
                            spk_audio_prompt=spk_wav,
                            text=infer_text,
                            output_path=out_wav,
                            lang="ZH",
                            emo_audio_prompt=emo_wav,
                            emo_alpha=try_alpha,
                            emo_vector=None,
                            use_random=(attempt > 0),
                            duration_factor=dur_factor,
                            verbose=False,
                            **decode_kw,
                        )
                    else:
                        try_vec = (
                            ([round(x * 0.7, 4) for x in eff_vec] if attempt == 2 else eff_vec)
                            if eff_vec is not None
                            else None
                        )
                        tts.infer(
                            spk_audio_prompt=spk_wav,
                            text=infer_text,
                            output_path=out_wav,
                            lang="ZH",
                            emo_vector=try_vec,
                            emo_alpha=eff_alpha,
                            use_random=(attempt > 0),
                            duration_factor=dur_factor,
                            verbose=False,
                            **decode_kw,
                        )
                else:
                    try_vec = (
                        ([round(x * 0.7, 4) for x in eff_vec] if attempt == 2 else eff_vec)
                        if eff_vec is not None
                        else None
                    )
                    tts.infer(
                        spk_audio_prompt=spk_wav,
                        text=infer_text,
                        output_path=out_wav,
                        emo_vector=try_vec,
                        emo_alpha=eff_alpha,
                        use_random=(attempt > 0),
                        verbose=False,
                    )
                gen_s = time.perf_counter() - t1
                gen_s_total += gen_s
                good, dur, rms, reason = _check_wav(out_wav, clean_text)
                if good:
                    rtf = gen_s / dur if dur > 0 else 0.0
                    print(
                        f"[TTSWorker] ({done_count}/{len(todo_tasks)}) ch={ch_id} seg={seg_id} [{mode_tag}] "
                        f"dur={dur:.2f}s gen={gen_s:.1f}s rtf={rtf:.2f} rms={rms:.3f} (try {attempt+1})",
                        flush=True,
                    )
                    ok = True
                    break
                err = reason
                print(f"[TTSWorker] ch={ch_id} seg={seg_id} QC retry {attempt+1}/3: {reason}", flush=True)
            except Exception as e:
                err = str(e)
                print(f"[TTSWorker] ch={ch_id} seg={seg_id} error try {attempt+1}/3: {err}", flush=True)

        # Strict QC: NEVER silently mark failed segments as ok=True just because dur >= 0.2s!
        if not ok:
            needs_review_count += 1
            print(f"[TTSWorker] ch={ch_id} seg={seg_id} MARKED needs_review: {err}", flush=True)

        res = {
            "seg_id": seg_id,
            "chapter_id": ch_id,
            "out_wav": out_wav if os.path.isfile(out_wav) else None,
            "duration_ms": int(round(dur * 1000)),
            "ok": ok,
            "skipped": False,
            "status": "wav_ready" if ok else "needs_review",
            "input_hash": input_hash if ok else "",
            "attempts": attempts_used,
            "gen_s": round(gen_s_total, 2),
            "dur_s": round(dur, 3),
            "rtf": round(gen_s_total / dur, 3) if dur > 0 else 0.0,
            "rms": round(rms, 4),
            "mode_tag": mode_tag,
            "error": "" if ok else err,
        }
        results.append(res)
        seg_metrics.append(res)
        _emit_seg_result(res)

    Path(args.out_json).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
    if args.metrics_json:
        Path(args.metrics_json).write_text(
            json.dumps(
                {
                    "version": args.version,
                    "load_s": load_s,
                    "compile_enabled": effective_compile,
                    "compile_min_segments": args.compile_min_segments,
                    "cache_hits": cache_hits,
                    "synthesized": len(todo_tasks),
                    "retries": retry_count,
                    "needs_review": needs_review_count,
                    "peak_vram_gb": peak_gb,
                    "segments": seg_metrics,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    print(
        f"[TTSWorker] Done. Peak VRAM: {peak_gb:.2f} GB, retries={retry_count}, needs_review={needs_review_count}",
        flush=True,
    )


if __name__ == "__main__":
    main()
