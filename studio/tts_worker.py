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
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

_STUDIO_DIR = Path(__file__).resolve().parent
_BASE_DIR = _STUDIO_DIR.parent
if str(_STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(_STUDIO_DIR))
from itts_accel import AccelConfig, LosslessIndexTTS25Engine, build_length_buckets
from pronunciation import apply_pronunciation_guards, load_book_pronunciation
from voice_cleaner import insert_breath_commas, soften_output_breaths, split_prosody_chunks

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


_HIGH_SENS_DAILY = {"微怒", "急促"}
_GENTLE_DAILY = {"冷峻", "轻嘲", "低落", "温柔", "微喜"}
_HIGH_SENS_CLIMAX = {"愤怒", "悲伤", "害怕"}
_GENTLE_CLIMAX = {"讽刺", "惊讶", "厌恶", "开心"}
_DEFAULT_EMO_BIAS = [0.9375, 0.875, 1.0, 1.0, 0.9375, 0.9375, 0.6875, 0.5625]


def _prepare_emo_vector(
    raw_vec: list[float] | None,
    seg_type: str,
    emotion: str,
    emo_alpha: float,
    tts_obj=None,
    chunk_text: str = "",
    intensity: float = 0.22,
    emo_gain: float = 1.0,
) -> tuple[list[float] | None, float]:
    """Calibrate single-axis emotion vectors directly in POST-BIAS space (M+H Hybrid + Per-Chunk Arc).

    - Daily gentle-slope axes (`冷峻/轻嘲/低落/温柔/微喜`): `[0.28, 0.33]` (peak cap `0.37`) for vivid acting.
    - Daily high-sensitivity axes (`微怒/急促`): `[0.26, 0.30]` (peak cap `0.34`) for crisp tension.
    - Climax axes (`愤怒/悲伤/害怕` cap `0.35`, `讽刺/惊讶/厌恶/开心` cap `0.37`): strong yet zero shrillness.
    - Per-chunk dynamic arc ("句内收放"): short `！`/`？` (`<=20ch`) ×1.18, medium `！`/`？` ×1.07, long (`>46ch`) ×0.88.
    - Pure-calm dialogue `？`/`！` chunks receive subtle punctuation micro-hints (`0.14–0.15`).
    - Narrator stays grounded (`平静 -> None`, emotional atmosphere `<= 0.16`).
    """
    is_dlg = seg_type in ("dialogue", "monologue")
    ct = (chunk_text or "").strip()
    gain = max(0.5, min(1.35, float(emo_gain)))

    has_vec = isinstance(raw_vec, list) and len(raw_vec) == 8
    vec = [max(0.0, float(x)) for x in raw_vec] if has_vec else [0.0] * 8
    raw_sum = sum(vec)

    if emotion == "平静" or raw_sum < 0.03 or sum(vec[:7]) < 0.01:
        if is_dlg and ct:
            if ct.endswith(("？", "?")):
                w = min(0.22, 0.15 * gain)
                return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, round(w, 4), 0.0], 1.0
            if ct.endswith(("！", "!")):
                w = min(0.20, 0.14 * gain)
                return [0.0, round(w * 0.68, 4), 0.0, 0.0, 0.0, 0.0, round(w * 0.32, 4), 0.0], 1.0
        return None, 1.0

    # Repair legacy `冷峻` calm-washout ([0,0,0,0,0,0.45,0,0.55]) cleanly
    if emotion == "冷峻" and vec[7] > 0.03:
        vec = [0.0, 0.0, 0.0, 0.0, 0.40, 0.60, 0.0, 0.0]

    # Apply IndexTTS-2.5 bias FIRST so target weight equals the EXACT post-bias effective weight!
    if tts_obj is not None and hasattr(tts_obj, "normalize_emo_vec"):
        biased = [max(0.0, float(x)) for x in tts_obj.normalize_emo_vec(vec, apply_bias=True)]
    else:
        biased = [max(0.0, float(v) * b) for v, b in zip(vec, _DEFAULT_EMO_BIAS)]
    b_sum = sum(biased)
    if b_sum < 1e-6:
        return None, 1.0
    unit = [x / b_sum for x in biased]

    if is_dlg:
        if emotion in _HIGH_SENS_CLIMAX:
            lo, hi, cap = 0.29, 0.32, 0.35
        elif emotion in _GENTLE_CLIMAX:
            lo, hi, cap = 0.30, 0.34, 0.37
        elif emotion in _HIGH_SENS_DAILY:
            lo, hi, cap = 0.26, 0.30, 0.34
        else:
            lo, hi, cap = 0.28, 0.33, 0.37

        # Map LLM intensity (either 0.12..0.36 compact scale or 0.45..0.90 legacy scale) cleanly into [lo, hi]
        inten = float(intensity)
        norm_int = (
            max(0.0, min(1.0, (inten - 0.12) / 0.24))
            if inten <= 0.40
            else max(0.0, min(1.0, (inten - 0.45) / 0.45))
        )
        base_w = lo + (hi - lo) * norm_int

        # Per-chunk dynamic arc ("起势有锋芒、长句有收势")
        clen = len(ct)
        ends_strong = ct.endswith(("！", "!", "？", "?"))
        if ends_strong and clen <= 20:
            w = min(cap, base_w * 1.18)
        elif ends_strong and clen <= 36:
            w = min(cap, base_w * 1.07)
        elif clen > 46:
            w = max(lo * 0.88, base_w * 0.88)
        else:
            w = base_w

        # Apply user-configurable emo_gain with hard distortion-free ceiling
        hard_cap = min(0.45, cap * max(1.0, gain))
        w = min(hard_cap, w * gain)
    else:
        # Narrator: calm, grounded backdrop
        w = min(0.16 * gain, max(0.08, b_sum) * gain)

    # Respect explicit attenuation when caller passes emo_alpha < 1.0
    if 0.0 < emo_alpha < 1.0:
        w *= emo_alpha

    out_vec = [round(max(0.0, x * w), 4) for x in unit]
    if sum(out_vec) < 0.025 or sum(out_vec[:7]) < 0.008:
        return None, 1.0
    return out_vec, 1.0


def _compute_duration_factor(seg_type: str, emotion: str, explicit: float | None = None) -> float:
    if explicit is not None:
        return max(0.5, min(2.0, float(explicit)))
    if seg_type == "monologue":
        return 1.02
    if seg_type == "dialogue":
        if emotion in ("愤怒", "急促"):
            return 0.94
        if emotion in ("微怒", "讽刺"):
            return 0.96
        if emotion in ("轻嘲", "开心", "惊讶"):
            return 0.98
        if emotion in ("悲伤", "低落", "温柔"):
            return 1.04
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
    # Catch rare GPT dead-silence hallucinations inside otherwise normal-length WAVs
    hop = max(1, sr // 20)  # 50ms frames
    nf = len(data) // hop
    if nf >= 4:
        fr_rms = np.sqrt(np.mean(data[: nf * hop].reshape(nf, hop) ** 2, axis=1))
        sil = fr_rms < 0.003
        idx_on = np.where(~sil)[0]
        if len(idx_on) >= 2:
            inner = sil[idx_on[0] : idx_on[-1] + 1]
            max_run = 0
            cur = 0
            for flag in inner:
                if flag:
                    cur += 1
                    if cur > max_run:
                        max_run = cur
                else:
                    cur = 0
            gap_s = max_run * 0.05
            if gap_s >= 2.2:
                return False, dur, rms, f"internal silence gap {gap_s:.2f}s (possible hallucination)"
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
    parser.add_argument("--compile-min-segments", type=int, default=40)
    parser.add_argument("--book-pron-json", default="")
    parser.add_argument("--temperature", type=float, default=0.66)
    parser.add_argument("--top-p", type=float, default=0.76)
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--repetition-penalty", type=float, default=8.0)
    parser.add_argument("--num-beams", type=int, default=3)
    parser.add_argument("--emo-gain", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cfm-chunk-size", type=int, default=4)
    parser.add_argument("--chapter-window", type=int, default=12)
    parser.add_argument("--kv-graph-cap", type=int, default=512)
    parser.add_argument("--s2mel-max-ref-sec", type=float, default=7.5)
    parser.add_argument("--no-bigvgan-compile", action="store_true")
    parser.add_argument("--max-batch-chars", type=int, default=95)
    parser.add_argument("--max-len-ratio", type=float, default=1.35)
    parser.add_argument("--no-kv-cache-opt", action="store_true")
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--no-chunk-flattening", action="store_true")
    parser.add_argument("--no-cross-speaker-gpt", action="store_true")
    parser.add_argument("--no-s2mel-bf16", action="store_true")
    parser.add_argument("--no-tf32", action="store_true")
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

    # Sort by (chapter_id, speaker, text_len, idx) when emo_bank is off so length-bucketed
    # batching packs tightly; keep emotion grouping if external emo_bank WAVs are used.
    indexed_tasks = list(enumerate(tasks))
    if args.emo_bank_dir:
        indexed_tasks.sort(
            key=lambda pair: (
                int(pair[1].get("chapter_id", 0)),
                pair[1]["spk_audio_prompt"],
                str(pair[1].get("emotion", "平静")),
                pair[0],
            )
        )
    else:
        indexed_tasks.sort(
            key=lambda pair: (
                int(pair[1].get("chapter_id", 0)),
                pair[1]["spk_audio_prompt"],
                len(_sanitize_text_for_tts(str(pair[1].get("text", "")))),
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
        os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
        effective_compile = bool(args.use_torch_compile and len(todo_tasks) >= args.compile_min_segments)
        # When our Tier 1-3 accel engine is active, it folds weight_norm + installs _FastDiTStep FIRST
        # and then compiles both _FastDiTStep and pure-FP32 BigVGAN (avoiding upstream double compile!).
        upstream_compile = bool(effective_compile and args.use_accel)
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
            use_torch_compile=upstream_compile,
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

    accel_engine: LosslessIndexTTS25Engine | None = None
    accel_cfg = AccelConfig(
        enable_kv_cache_opt=not args.no_kv_cache_opt,
        enable_cuda_graph=not args.no_cuda_graph,
        enable_s2mel_bf16=not args.no_s2mel_bf16,
        enable_tf32=not args.no_tf32,
        batch_size=max(1, min(8, int(args.batch_size))),
        cfm_chunk_size=max(1, min(8, int(args.cfm_chunk_size))),
        chapter_window=max(1, min(20, int(args.chapter_window))),
        enable_chunk_flattening=not args.no_chunk_flattening,
        enable_cross_speaker_gpt=not args.no_cross_speaker_gpt,
        kv_graph_cap=max(256, min(1536, int(args.kv_graph_cap))),
        max_batch_chars=max(20, int(args.max_batch_chars)),
        max_len_ratio=max(1.0, float(args.max_len_ratio)),
        max_text_tokens_per_segment=100,
        s2mel_max_ref_sec=max(0.0, float(args.s2mel_max_ref_sec)),
        enable_s2mel_compile=effective_compile,
        enable_bigvgan_compile=bool(effective_compile and not args.no_bigvgan_compile),
    )
    if args.version == "2.5" and not args.use_accel:
        accel_engine = LosslessIndexTTS25Engine(tts, accel_cfg)
        accel_engine.install()
        print(
            f"[TTSWorker] Lossless accel active: batch={accel_cfg.batch_size}, cfm_chunk={accel_cfg.cfm_chunk_size}, "
            f"win={accel_cfg.chapter_window}, kv_cap={accel_cfg.kv_graph_cap}, cuda_graph={accel_engine._graph_runner is not None}, "
            f"s2mel_ref={accel_cfg.s2mel_max_ref_sec}s, wn_folded={accel_engine._s2mel_wn_removed}, "
            f"s2mel_compile={accel_engine._s2mel_compiled}, bv_compile={accel_engine._bigvgan_compiled}, "
            f"flat={accel_cfg.enable_chunk_flattening}, xspk={accel_cfg.enable_cross_speaker_gpt}",
            flush=True,
        )

    needs_review_count = 0
    retry_count = 0
    batch_fallbacks = 0
    qwen_emo_cache: dict[str, list[float]] = {}

    # Prepare normalized items + pre-tokenize for IndexTTS-2.5 length bucketing
    prepared_items: list[dict] = []
    for _, task in todo_tasks:
        seg_id = task["seg_id"]
        ch_id = int(task.get("chapter_id", 0))
        raw_text = task["text"]
        clean_text = _sanitize_text_for_tts(raw_text)
        prosody_text = insert_breath_commas(clean_text)
        if args.version == "2.5":
            infer_text = _apply_pinyin_notes_v25(prosody_text, task.get("pinyin_notes"))
            infer_text = apply_pronunciation_guards(infer_text, book_pron_rules)
        else:
            infer_text = prosody_text
        spk_wav = task["spk_audio_prompt"]
        emo_vec = task.get("emo_vector")
        seg_type = str(task.get("seg_type", "narrator"))
        emotion = str(task.get("emotion", "平静"))
        scene_cue = str(task.get("scene_cue", "") or "").strip()
        intensity = float(task.get("intensity", 0.72 if seg_type in ("dialogue", "monologue") else 0.45))
        emo_alpha_in = float(task.get("emo_alpha", 1.0 if seg_type in ("dialogue", "monologue") else 0.8))
        dur_factor = _compute_duration_factor(seg_type, emotion, task.get("duration_factor"))
        out_wav = task["out_wav"]
        Path(out_wav).parent.mkdir(parents=True, exist_ok=True)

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
                    emo_vec,
                    seg_type,
                    emotion,
                    emo_alpha_in,
                    tts if args.version == "2.5" else None,
                    chunk_text=clean_text,
                    intensity=intensity,
                    emo_gain=args.emo_gain,
                )
                mode_tag = f"vec:{emotion}({sum(eff_vec):.2f})" if eff_vec is not None else "natural"
        else:
            eff_vec, eff_alpha = _prepare_emo_vector(
                emo_vec,
                seg_type,
                emotion,
                emo_alpha_in,
                tts if args.version == "2.5" else None,
                chunk_text=clean_text,
                intensity=intensity,
                emo_gain=args.emo_gain,
            )
            if eff_vec is not None:
                mode_tag = f"punct({sum(eff_vec):.2f})"

        parent_meta = {
            "seg_id": seg_id,
            "chapter_id": ch_id,
            "clean_text": clean_text,
            "text": infer_text,
            "char_len": len(clean_text),
            "spk_audio_prompt": spk_wav,
            "emo_wav": emo_wav,
            "emo_vector": eff_vec,
            "emo_alpha": eff_alpha,
            "duration_factor": dur_factor,
            "mode_tag": mode_tag,
            "out_wav": out_wav,
            "input_hash": str(task.get("input_hash", "")),
        }

        chunk_entries: list[tuple[torch.Tensor, int, list[float] | None, float, int]] = []
        use_per_chunk_emo = not (args.version == "2.5" and args.use_qwen_emo and getattr(tts, "qwen_emo", None) is not None)
        if accel_engine is not None and emo_wav is None:
            try:
                if accel_cfg.enable_chunk_flattening:
                    p_chunks = split_prosody_chunks(prosody_text, seg_type=seg_type, max_chars=72)
                else:
                    p_chunks = [(prosody_text, 0)]
                if not p_chunks:
                    p_chunks = [(prosody_text, 0)]

                for c_txt, c_pause_ms in p_chunks:
                    c_infer = _apply_pinyin_notes_v25(c_txt, task.get("pinyin_notes"))
                    c_infer = apply_pronunciation_guards(c_infer, book_pron_rules)
                    sub_toks = accel_engine.tokenize_text(c_infer, lang="ZH")
                    if use_per_chunk_emo:
                        c_vec, c_alpha = _prepare_emo_vector(
                            emo_vec,
                            seg_type,
                            emotion,
                            emo_alpha_in,
                            tts,
                            chunk_text=c_txt,
                            intensity=intensity,
                            emo_gain=args.emo_gain,
                        )
                    else:
                        c_vec, c_alpha = eff_vec, eff_alpha
                    for s_i, s_tok in enumerate(sub_toks):
                        p_ms = 105 if s_i < len(sub_toks) - 1 else c_pause_ms
                        chunk_entries.append((s_tok, p_ms, c_vec, c_alpha, len(c_txt)))
            except Exception as te:
                print(f"[TTSWorker] Tokenize fallback B=1 seg={seg_id}: {te}", flush=True)
                chunk_entries = []

        if len(chunk_entries) == 1:
            t0_tok, _, c_vec, c_alpha, c_len = chunk_entries[0]
            if c_vec is not None and parent_meta["mode_tag"] == "natural":
                parent_meta["mode_tag"] = f"punct({sum(c_vec):.2f})"
            prepared_items.append(
                {
                    **parent_meta,
                    "parent_meta": parent_meta,
                    "char_len": c_len,
                    "emo_vector": c_vec,
                    "emo_alpha": c_alpha,
                    "tokens": t0_tok,
                    "tok_len": int(t0_tok.shape[1]),
                    "batch_eligible": True,
                    "is_flattened_chunk": False,
                    "chunk_idx": 0,
                    "chunk_total": 1,
                    "pause_after_ms": 0,
                    "apply_fade": True,
                }
            )
        elif len(chunk_entries) > 1 and accel_engine is not None and accel_cfg.enable_chunk_flattening:
            # Flatten semantic prosody chunks into batch-eligible units (stitched with exact punctuation pauses!)
            if parent_meta["mode_tag"] == "natural":
                for _, _, cv, _, _ in chunk_entries:
                    if cv is not None:
                        parent_meta["mode_tag"] = f"punct({sum(cv):.2f})"
                        break
            for c_i, (c_tok, p_ms, c_vec, c_alpha, c_len) in enumerate(chunk_entries):
                prepared_items.append(
                    {
                        **parent_meta,
                        "parent_meta": parent_meta,
                        "char_len": c_len,
                        "emo_vector": c_vec,
                        "emo_alpha": c_alpha,
                        "tokens": c_tok,
                        "tok_len": int(c_tok.shape[1]),
                        "batch_eligible": True,
                        "is_flattened_chunk": True,
                        "chunk_idx": c_i,
                        "chunk_total": len(chunk_entries),
                        "pause_after_ms": p_ms,
                        "apply_fade": False,
                    }
                )
        else:
            prepared_items.append(
                {
                    **parent_meta,
                    "parent_meta": parent_meta,
                    "tokens": None,
                    "tok_len": 0,
                    "batch_eligible": False,
                    "is_flattened_chunk": False,
                    "chunk_idx": 0,
                    "chunk_total": 1,
                    "pause_after_ms": 0,
                    "apply_fade": True,
                }
            )

    done_count = 0

    def _record_result(
        item: dict,
        *,
        ok: bool,
        dur: float,
        rms: float,
        gen_s_total: float,
        attempts_used: int,
        err: str,
        batch_tag: str = "",
    ) -> None:
        nonlocal done_count, needs_review_count
        done_count += 1
        ch_id = item["chapter_id"]
        seg_id = item["seg_id"]
        out_wav = item["out_wav"]
        if ok:
            rtf = gen_s_total / dur if dur > 0 else 0.0
            b_str = f" [{batch_tag}]" if batch_tag else ""
            print(
                f"[TTSWorker] ({done_count}/{len(todo_tasks)}) ch={ch_id} seg={seg_id} [{item['mode_tag']}]{b_str} "
                f"dur={dur:.2f}s gen={gen_s_total:.1f}s rtf={rtf:.2f} rms={rms:.3f} (try {attempts_used})",
                flush=True,
            )
        else:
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
            "input_hash": item["input_hash"] if ok else "",
            "attempts": attempts_used,
            "gen_s": round(gen_s_total, 2),
            "dur_s": round(dur, 3),
            "rtf": round(gen_s_total / dur, 3) if dur > 0 else 0.0,
            "rms": round(rms, 4),
            "mode_tag": item["mode_tag"],
            "error": "" if ok else err,
        }
        results.append(res)
        seg_metrics.append(res)
        _emit_seg_result(res)

    def _synth_single_with_retries(
        item: dict,
        *,
        start_attempt: int = 0,
        prior_gen_s: float = 0.0,
        prior_err: str = "",
    ) -> None:
        nonlocal retry_count
        ch_id = item["chapter_id"]
        seg_id = item["seg_id"]
        out_wav = item["out_wav"]
        clean_text = item["clean_text"]
        infer_text = item["text"]
        spk_wav = item["spk_audio_prompt"]
        emo_wav = item["emo_wav"]
        eff_vec = item["emo_vector"]
        eff_alpha = item["emo_alpha"]
        dur_factor = item["duration_factor"]

        ok = False
        dur = 0.0
        rms = 0.0
        gen_s_total = prior_gen_s
        attempts_used = start_attempt
        err = prior_err

        for attempt in range(start_attempt, 3):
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
                if os.path.isfile(out_wav):
                    try:
                        w_data, w_sr = sf.read(out_wav, dtype="float32")
                        w_soft = soften_output_breaths(w_data, sr=w_sr, gain_db=-14.0)
                        sf.write(out_wav, w_soft, w_sr, subtype="PCM_16")
                    except Exception:
                        pass
                good, dur, rms, reason = _check_wav(out_wav, clean_text)
                if good:
                    ok = True
                    break
                err = reason
                print(f"[TTSWorker] ch={ch_id} seg={seg_id} QC retry {attempt+1}/3: {reason}", flush=True)
            except Exception as e:
                err = str(e)
                print(f"[TTSWorker] ch={ch_id} seg={seg_id} error try {attempt+1}/3: {err}", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()

        _record_result(
            item,
            ok=ok,
            dur=dur,
            rms=rms,
            gen_s_total=gen_s_total,
            attempts_used=attempts_used,
            err=err,
            batch_tag="B=1",
        )

    def _save_and_qc_async(
        wav_tensor: torch.Tensor, sr: int, item: dict, soften_single: bool = False
    ) -> tuple[bool, float, float, str]:
        assert accel_engine is not None
        if soften_single:
            arr = wav_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32) / 32767.0
            arr = soften_output_breaths(arr, sr=sr, gain_db=-14.0)
            wav_tensor = torch.from_numpy(np.clip(arr * 32767.0, -32767.0, 32767.0)).unsqueeze(0)
        accel_engine.save_wav_tensor(wav_tensor, item["out_wav"], sr)
        return _check_wav(item["out_wav"], item["clean_text"])

    distinct_chapters = len({int(it["chapter_id"]) for it in prepared_items})
    eff_window = 1 if (distinct_chapters <= 2 or args.emo_bank_dir) else accel_cfg.chapter_window
    eff_cross_spk = bool(
        accel_cfg.enable_cross_speaker_gpt
        and not args.emo_bank_dir
        and accel_engine is not None
        and getattr(tts.gpt, "spk_cond_mode", "") == "campplus"
    )

    buckets = (
        build_length_buckets(
            prepared_items,
            batch_size=accel_cfg.batch_size,
            max_batch_chars=accel_cfg.max_batch_chars,
            max_len_ratio=accel_cfg.max_len_ratio,
            chapter_window=eff_window,
            enable_cross_speaker_gpt=eff_cross_spk,
        )
        if accel_engine is not None
        else [[it] for it in prepared_items]
    )
    if accel_engine is not None and buckets:
        multi_cnt = sum(1 for b in buckets if len(b) > 1)
        xspk_cnt = sum(1 for b in buckets if len({x["spk_audio_prompt"] for x in b}) > 1)
        flat_cnt = sum(1 for it in prepared_items if it.get("is_flattened_chunk"))
        avg_b = sum(len(b) for b in buckets) / len(buckets)
        print(
            f"[TTSWorker] Bucket plan: {len(todo_tasks)} segs ({len(prepared_items)} chunks, flat={flat_cnt}) "
            f"-> {len(buckets)} batches (multi={multi_cnt}, xspk={xspk_cnt}, win={eff_window}, avg_batch={avg_b:.2f})",
            flush=True,
        )

    last_win_id: int | None = None
    pending_io: list[tuple[dict, float, str, Future]] = []
    retry_queue: list[tuple[dict, float, str]] = []
    parent_chunks: dict[int, dict] = {}
    handled_parents: set[int] = set()

    def _drain_io_and_retries(run_retries: bool = False) -> None:
        nonlocal pending_io, retry_queue
        if pending_io:
            for p_item, gen_s, b_tag, fut in pending_io:
                try:
                    good, dur, rms, reason = fut.result()
                except Exception as ioe:
                    good, dur, rms, reason = False, 0.0, 0.0, f"save/qc error: {ioe}"
                if good:
                    handled_parents.add(int(p_item["seg_id"]))
                    _record_result(
                        p_item,
                        ok=True,
                        dur=dur,
                        rms=rms,
                        gen_s_total=gen_s,
                        attempts_used=1,
                        err="",
                        batch_tag=b_tag,
                    )
                else:
                    print(
                        f"[TTSWorker] ch={p_item['chapter_id']} seg={p_item['seg_id']} QC retry 1/3 ({b_tag}): {reason}",
                        flush=True,
                    )
                    retry_queue.append((p_item, gen_s, reason))
            pending_io = []

        if run_retries and retry_queue:
            queued = retry_queue
            retry_queue = []
            for p_item, gen_s, reason in queued:
                sid = int(p_item["seg_id"])
                if sid in handled_parents:
                    continue
                handled_parents.add(sid)
                _synth_single_with_retries(p_item, start_attempt=1, prior_gen_s=gen_s, prior_err=reason)

    with ThreadPoolExecutor(max_workers=2) as io_pool:
        for b_idx, bucket in enumerate(buckets, start=1):
            # Filter out chunks whose parent already ran via fallback
            bucket = [it for it in bucket if int(it["seg_id"]) not in handled_parents]
            if not bucket:
                continue

            cur_ch = int(bucket[0]["chapter_id"])
            cur_win = (max(0, cur_ch - 1)) // max(1, eff_window) if cur_ch > 0 else 0

            # Flush window I/O and retries at window boundary so chapters complete & assemble promptly!
            if last_win_id is not None and cur_win != last_win_id:
                _drain_io_and_retries(run_retries=True)
            last_win_id = cur_win

            can_fast_batch = (
                accel_engine is not None
                and all(it["emo_wav"] is None and it["tokens"] is not None for it in bucket)
                and (len(bucket) > 1 or bucket[0]["batch_eligible"])
            )
            if not can_fast_batch:
                _drain_io_and_retries(run_retries=False)
                for item in bucket:
                    p_meta = item["parent_meta"]
                    sid = int(p_meta["seg_id"])
                    if sid in handled_parents:
                        continue
                    handled_parents.add(sid)
                    parent_chunks.pop(sid, None)
                    _synth_single_with_retries(p_meta, start_attempt=0)
                continue

            try:
                batch_outs = accel_engine.infer_batch(
                    bucket,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    repetition_penalty=args.repetition_penalty,
                    num_beams=args.num_beams,
                    lang="ZH",
                    apply_fade=True,
                )
                # Drain previous bucket's I/O (already overlapped with this bucket's GPU pass!)
                _drain_io_and_retries(run_retries=False)

                for item, b_out in zip(bucket, batch_outs):
                    p_meta = item["parent_meta"]
                    sid = int(p_meta["seg_id"])
                    if sid in handled_parents:
                        continue
                    b_sz = int(b_out.get("batch_size", 1))
                    x_suffix = "x" if b_out.get("cross_speaker") else ""
                    b_tag = f"B={b_sz}{x_suffix}"
                    gen_s = float(b_out.get("total_s", 0.0))
                    sr = int(b_out["sampling_rate"])

                    if int(item.get("chunk_total", 1)) <= 1:
                        fut = io_pool.submit(_save_and_qc_async, b_out["wav"], sr, p_meta, True)
                        pending_io.append((p_meta, gen_s, b_tag, fut))
                    else:
                        st = parent_chunks.setdefault(
                            sid,
                            {
                                "parent": p_meta,
                                "total": int(item["chunk_total"]),
                                "wavs": {},
                                "pauses": {},
                                "gen_s": 0.0,
                                "sr": sr,
                                "b_tag": b_tag,
                            },
                        )
                        st["wavs"][int(item["chunk_idx"])] = b_out["wav"]
                        st["pauses"][int(item["chunk_idx"])] = int(item.get("pause_after_ms", 200))
                        st["gen_s"] += gen_s
                        st["b_tag"] = f"flat{st['total']}:{b_tag}"
                        if len(st["wavs"]) >= st["total"]:
                            ordered = [st["wavs"][k] for k in range(st["total"])]
                            ordered_pauses = [st["pauses"].get(k, 200) for k in range(st["total"] - 1)]
                            stitched = accel_engine.stitch_chunk_wavs(
                                ordered,
                                sampling_rate=st["sr"],
                                pauses_ms=ordered_pauses,
                                trim_edges=True,
                                soften_breaths=True,
                            )
                            fut = io_pool.submit(_save_and_qc_async, stitched, st["sr"], p_meta, False)
                            pending_io.append((p_meta, st["gen_s"], st["b_tag"], fut))
                            del parent_chunks[sid]
            except Exception as be:
                batch_fallbacks += 1
                print(
                    f"[TTSWorker] Batch(size={len(bucket)}) fallback -> B=1 ({type(be).__name__}: {be})",
                    flush=True,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                _drain_io_and_retries(run_retries=False)
                for item in bucket:
                    p_meta = item["parent_meta"]
                    sid = int(p_meta["seg_id"])
                    if sid in handled_parents:
                        continue
                    handled_parents.add(sid)
                    parent_chunks.pop(sid, None)
                    _synth_single_with_retries(p_meta, start_attempt=0)

        # Safety net: any incomplete multi-chunk parent runs single fallback
        if parent_chunks:
            leftover = list(parent_chunks.values())
            parent_chunks.clear()
            for st in leftover:
                p_meta = st["parent"]
                sid = int(p_meta["seg_id"])
                if sid not in handled_parents:
                    handled_parents.add(sid)
                    _synth_single_with_retries(p_meta, start_attempt=0)

        # Final drain + retries for last window
        _drain_io_and_retries(run_retries=True)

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
                    "batch_size": accel_cfg.batch_size if accel_engine is not None else 1,
                    "cfm_chunk_size": accel_cfg.cfm_chunk_size if accel_engine is not None else 1,
                    "chapter_window": eff_window if accel_engine is not None else 1,
                    "kv_cache_opt": accel_cfg.enable_kv_cache_opt if accel_engine is not None else False,
                    "cuda_graph": bool(accel_engine is not None and accel_engine._graph_runner is not None),
                    "chunk_flattening": accel_cfg.enable_chunk_flattening if accel_engine is not None else False,
                    "cross_speaker_gpt": eff_cross_spk,
                    "s2mel_bf16": accel_cfg.enable_s2mel_bf16 if accel_engine is not None else False,
                    "tf32": accel_cfg.enable_tf32 if accel_engine is not None else False,
                    "batch_fallbacks": batch_fallbacks,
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
        f"[TTSWorker] Done. Peak VRAM: {peak_gb:.2f} GB, retries={retry_count}, "
        f"batch_fallbacks={batch_fallbacks}, needs_review={needs_review_count}",
        flush=True,
    )


if __name__ == "__main__":
    main()
