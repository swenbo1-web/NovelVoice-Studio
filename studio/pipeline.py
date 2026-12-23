"""Sequential GPU pipeline orchestrator (Strata -> VoiceDesign -> IndexTTS-2 -> FFmpeg).

Upgraded features:
- Per-sentence disk-level resume (skips existing valid WAVs)
- Real-time SQLite commit as each segment finishes
- Per-chapter instant .m4a + exact timeline assembly (while IndexTTS-2 stays hot on GPU!)
- Thread-safe graceful pause/cancel with automatic GPU release
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import uuid
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from .audio_post import build_chapter_audio_and_timeline
from .config import (
    CAMPPLUS_CKPT,
    EMO_BANK_DIR,
    GPU_LOCK,
    INDEXTTS25_MODEL_DIR,
    INDEXTTS2_MODEL_DIR,
    INDEXTTS_BATCH_SIZE,
    INDEXTTS_BIGVGAN_COMPILE,
    INDEXTTS_CFM_CHUNK_SIZE,
    INDEXTTS_CHAPTER_WINDOW,
    INDEXTTS_CHUNK_FLATTENING,
    INDEXTTS_CROSS_SPEAKER_GPT,
    INDEXTTS_CUDA_GRAPH,
    INDEXTTS_EMO_GAIN,
    INDEXTTS_KV_CACHE_OPT,
    INDEXTTS_KV_GRAPH_CAP,
    INDEXTTS_MAX_BATCH_CHARS,
    INDEXTTS_MAX_LEN_RATIO,
    INDEXTTS_NUM_BEAMS,
    INDEXTTS_PYTHON,
    INDEXTTS_QWEN_EMO_DIALOGUE_SCALE,
    INDEXTTS_QWEN_EMO_NARRATOR_SCALE,
    INDEXTTS_REPETITION_PENALTY,
    INDEXTTS_S2MEL_BF16,
    INDEXTTS_S2MEL_MAX_REF_SEC,
    INDEXTTS_TEMPERATURE,
    INDEXTTS_TF32,
    INDEXTTS_TOP_K,
    INDEXTTS_TOP_P,
    INDEXTTS_TORCH_COMPILE_MIN_SEGMENTS,
    INDEXTTS_USE_ACCEL,
    INDEXTTS_USE_EMO_BANK,
    INDEXTTS_USE_QWEN_EMO,
    INDEXTTS_USE_TORCH_COMPILE,
    INDEXTTS_VERSION,
    INDEX_TTS_REPO,
    METRICS_DIR,
    PROJECTS_DIR,
    QWENTTS_MODEL_DIR,
    QWENTTS_PYTHON,
    STUDIO_DIR,
)
from .db import (
    create_job,
    get_chapter,
    get_characters,
    get_segments,
    init_db,
    tx,
    update_job,
)
from .emo_bank import get_emo_bank_wav
from .llm_manager import StrataManager
from .novel_parser import parse_chapter

TQDM_BAR_RE = re.compile(r"\d+%\|.*\|")
VOICE_PROG_RE = re.compile(r"\[VoiceWorker\]\s*\((\d+)/(\d+)\)")
WORKER_NOISE_PATTERNS = (
    ">> starting inference...",
    "text after normalization:",
    "Use the specified emotion vector",
    "torch.Size([",
    ">> gpt_gen_time:",
    ">> s2mel_time:",
    ">> bigvgan_time:",
    ">> Total inference time:",
    ">> Generated audio length:",
    ">> RTF:",
    ">> wav file saved to:",
    "Setting `pad_token_id`",
    "Passing a tuple of `past_key_values`",
    "GPT2InferenceModel has generative capabilities",
    "trust_remote_code=True",
    "owner of the model architecture",
    "not the owner of the model architecture",
    "@@VOICE_RESULT@@",
)
_FP_CACHE: dict[tuple[str, int, int], str] = {}
INPUT_HASH_SCHEMA_VER = "prosody-hybrid-v6"


def _is_worker_noise(line: str) -> bool:
    if TQDM_BAR_RE.search(line):
        return True
    return any(p in line for p in WORKER_NOISE_PATTERNS)


def _file_fingerprint(path: str | Path | None) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.is_file():
        return ""
    st = p.stat()
    key = (str(p), st.st_mtime_ns, st.st_size)
    cached = _FP_CACHE.get(key)
    if cached:
        return cached
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    digest = h.hexdigest()[:16]
    _FP_CACHE[key] = digest
    return digest


def _compute_segment_input_hash(
    seg: dict[str, Any],
    spk_wav: str,
    emo_bank_wav: str | None,
    version: str,
    use_emo_bank: bool,
    use_qwen_emo: bool = False,
    pron_fp: str = "",
) -> str:
    payload = {
        "schema": INPUT_HASH_SCHEMA_VER,
        "ver": version,
        "text": seg.get("text", ""),
        "seg_type": seg.get("seg_type", "narrator"),
        "speaker": seg.get("speaker", "旁白"),
        "emotion": seg.get("emotion", "平静"),
        "scene_id": int(seg.get("scene_id", 0) or 0),
        "scene_desc": seg.get("scene_desc", ""),
        "scene_cue": seg.get("scene_cue", ""),
        "intensity": round(float(seg.get("intensity", 0.45)), 3),
        "emo_vector": seg.get("emo_vector") or [],
        "pinyin_notes": seg.get("pinyin_notes") or {},
        "pron_fp": pron_fp,
        "temperature": INDEXTTS_TEMPERATURE,
        "top_p": INDEXTTS_TOP_P,
        "top_k": INDEXTTS_TOP_K,
        "repetition_penalty": INDEXTTS_REPETITION_PENALTY,
        "num_beams": INDEXTTS_NUM_BEAMS,
        "emo_gain": INDEXTTS_EMO_GAIN,
        "spk_fp": _file_fingerprint(spk_wav),
        "use_qwen_emo": bool(use_qwen_emo),
        "emo_bank_on": bool(use_emo_bank),
        "emo_bank_fp": _file_fingerprint(emo_bank_wav) if emo_bank_wav else "",
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:20]

VOICE_WORKER = str(STUDIO_DIR / "voice_worker.py")
TTS_WORKER = str(STUDIO_DIR / "tts_worker.py")
SEG_RESULT_PREFIX = "@@SEG_RESULT@@ "

_STATE_LOCK = threading.Lock()
_CANCEL_EVENTS: dict[str, threading.Event] = {}
_ACTIVE_PROCS: dict[str, subprocess.Popen] = {}
_ACTIVE_JOB_ID: str | None = None


class JobCancelledError(Exception):
    """Raised when user requests graceful pause/stop."""


def _terminate_process_tree(proc: subprocess.Popen | None) -> None:
    """Cleanly terminate worker + child GPU processes (critical for Windows uv venv shims)."""
    if proc is None or proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
            return
        except Exception:
            pass
    try:
        proc.terminate()
    except Exception:
        pass


def request_cancel_job(job_id: str | None = None) -> dict[str, Any]:
    """Signal graceful pause for the specified (or currently active) job."""
    with _STATE_LOCK:
        target = job_id or _ACTIVE_JOB_ID
        if not target:
            return {"ok": False, "job_id": None, "message": "当前没有运行中的任务。"}
        ev = _CANCEL_EVENTS.get(target)
        if ev is not None:
            ev.set()
        proc = _ACTIVE_PROCS.get(target)
    _terminate_process_tree(proc)
    update_job(target, message="正在安全暂停并释放显存…", append_log="收到暂停请求，正在收尾当前步骤…")
    return {"ok": True, "job_id": target, "message": "已发送暂停请求，当前句/章收尾后将安全释放显存。"}


def _is_cancelled(job_id: str | None) -> bool:
    if not job_id:
        return False
    with _STATE_LOCK:
        ev = _CANCEL_EVENTS.get(job_id)
        return ev.is_set() if ev else False


def _run_worker(
    cmd: list[str],
    log_fn: Callable[[str], None],
    job_id: str | None = None,
    on_seg_result: Callable[[dict[str, Any]], None] | None = None,
    on_line: Callable[[str], None] | None = None,
) -> None:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )
    if job_id:
        with _STATE_LOCK:
            _ACTIVE_PROCS[job_id] = proc
    try:
        assert proc.stdout is not None
        tail: list[str] = []
        for line in proc.stdout:
            s = line.rstrip("\r\n")
            if not s:
                continue
            if s.startswith(SEG_RESULT_PREFIX):
                if on_seg_result:
                    try:
                        payload = json.loads(s[len(SEG_RESULT_PREFIX) :])
                        on_seg_result(payload)
                    except Exception as e:
                        log_fn(f"Failed to handle SEG_RESULT: {e}")
                continue
            tail.append(s)
            if len(tail) > 30:
                tail.pop(0)
            if on_line:
                try:
                    on_line(s)
                except Exception:
                    pass
            # Filter noisy tqdm/per-segment debug lines to keep logs concise & cut SQLite write I/O
            if _is_worker_noise(s):
                continue
            log_fn(s)
            if _is_cancelled(job_id):
                _terminate_process_tree(proc)
                break
        proc.wait()
        if _is_cancelled(job_id):
            raise JobCancelledError("Job paused by user.")
        if proc.returncode != 0:
            raise RuntimeError(f"Worker exited with code {proc.returncode}:\n" + "\n".join(tail[-15:]))
    finally:
        if job_id:
            with _STATE_LOCK:
                if _ACTIVE_PROCS.get(job_id) is proc:
                    _ACTIVE_PROCS.pop(job_id, None)


def _ensure_voices(
    book_id: str,
    needed_names: set[str] | None,
    log_fn: Callable[[str], None],
    force_char_ids: set[int] | None = None,
    job_id: str | None = None,
) -> dict[str, str]:
    """Generate missing character reference WAVs using Qwen3-TTS-1.7B-VoiceDesign."""
    chars = get_characters(book_id)
    voices_dir = PROJECTS_DIR / book_id / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    with tx() as conn:
        seg_counts = {
            r["speaker"]: int(r["cnt"])
            for r in conn.execute(
                "SELECT speaker, COUNT(*) AS cnt FROM segments WHERE book_id = ? GROUP BY speaker",
                (book_id,),
            ).fetchall()
        }

    tasks = []
    existing_refs = []
    for c in chars:
        ref = c.get("ref_audio_path")
        seg_cnt = seg_counts.get(c["name"], 0)
        is_core = (c["name"] == "旁白") or (seg_cnt >= 10)
        force = force_char_ids is not None and c["id"] in force_char_ids
        if not force and ref and Path(ref).is_file():
            existing_refs.append({
                "name": c["name"],
                "wav": ref,
                "is_narrator": c["name"] == "旁白",
                "is_core": is_core,
                "seg_count": seg_cnt,
            })
        if needed_names is not None and c["name"] not in needed_names and c["name"] != "旁白":
            continue
        if c["name"] == "未知角色":
            continue
        if not force and ref and Path(ref).is_file():
            continue
        out_wav = str(voices_dir / f"char_{c['id']:04d}.wav")
        # Auto-recover valid WAV already generated on disk before an earlier Stage 2 pause
        if not force and Path(out_wav).is_file() and Path(out_wav).stat().st_size > 16000:
            with tx() as conn:
                conn.execute("UPDATE characters SET ref_audio_path = ? WHERE id = ?", (out_wav, c["id"]))
            existing_refs.append({
                "name": c["name"],
                "wav": out_wav,
                "is_narrator": c["name"] == "旁白",
                "is_core": is_core,
                "seg_count": seg_cnt,
            })
            continue
        tasks.append(
            {
                "char_id": c["id"],
                "name": c["name"],
                "gender": c.get("gender", "unknown"),
                "age_group": c.get("age_group", "adult"),
                "voice_desc": c["voice_desc"] or "自然清晰的现代都市对话声音，吐字清楚，语速适中",
                "out_wav": out_wav,
                "is_core": is_core,
                "seg_count": seg_cnt,
            }
        )

    if tasks:
        log_fn(f"Stage 2: Generating {len(tasks)} character voice(s) with Qwen3-TTS-VoiceDesign + CAMPPlus anti-collision...")
        with tempfile.TemporaryDirectory() as td:
            in_json = Path(td) / "voice_tasks.json"
            out_json = Path(td) / "voice_results.json"
            refs_json = Path(td) / "existing_voices.json"
            in_json.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
            refs_json.write_text(json.dumps(existing_refs, ensure_ascii=False, indent=2), encoding="utf-8")
            def _on_voice_line(ln: str) -> None:
                if ln.startswith("@@VOICE_RESULT@@ "):
                    try:
                        vp = json.loads(ln[len("@@VOICE_RESULT@@ "):])
                        if vp.get("char_id") and vp.get("out_wav") and Path(vp["out_wav"]).is_file():
                            with tx() as conn:
                                conn.execute(
                                    "UPDATE characters SET ref_audio_path = ? WHERE id = ?",
                                    (vp["out_wav"], int(vp["char_id"])),
                                )
                    except Exception:
                        pass
                    return
                if not job_id:
                    return
                m = VOICE_PROG_RE.search(ln)
                if m:
                    cur_v, tot_v = int(m.group(1)), max(1, int(m.group(2)))
                    frac_v = min(1.0, cur_v / tot_v)
                    update_job(job_id, progress=0.32 + 0.12 * frac_v, message=f"捏音色中 ({cur_v}/{tot_v} 角色)")

            _run_worker(
                [
                    QWENTTS_PYTHON,
                    VOICE_WORKER,
                    "--model-dir", QWENTTS_MODEL_DIR,
                    "--repo-dir", INDEX_TTS_REPO,
                    "--campplus-ckpt", CAMPPLUS_CKPT,
                    "--existing-voices-json", str(refs_json),
                    "--tasks-json", str(in_json),
                    "--out-json", str(out_json),
                ],
                log_fn,
                job_id=job_id,
                on_line=_on_voice_line,
            )
            results = json.loads(out_json.read_text(encoding="utf-8"))
        with tx() as conn:
            for r in results:
                if r.get("ok") and r.get("out_wav"):
                    conn.execute(
                        "UPDATE characters SET ref_audio_path = ? WHERE id = ?",
                        (r["out_wav"], r["char_id"]),
                    )
    else:
        log_fn("Stage 2: All required character voices already exist.")

    mapping: dict[str, str] = {}
    for c in get_characters(book_id):
        if c.get("ref_audio_path") and Path(c["ref_audio_path"]).is_file():
            mapping[c["name"]] = c["ref_audio_path"]
    return mapping


def _synth_segments_streaming(
    book_id: str,
    chapter_ids: list[int],
    voice_map: dict[str, str],
    log_fn: Callable[[str], None],
    job_id: str | None = None,
    force_seg_ids: set[int] | None = None,
    assemble_each_chapter: bool = True,
) -> list[dict[str, Any]]:
    """Synthesize segments with real-time DB commit & per-chapter instant .m4a assembly."""
    narrator_wav = voice_map.get("旁白")
    if not narrator_wav or not Path(narrator_wav).is_file():
        raise RuntimeError("Missing narrator ('旁白') reference voice WAV!")

    init_db()
    seg_dir = PROJECTS_DIR / book_id / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    pending_by_ch: dict[int, set[int]] = {}
    failed_by_ch: dict[int, int] = {}
    assembled_chapters: list[dict[str, Any]] = []
    assembled_ids: set[int] = set()
    use_qwen_emo = INDEXTTS_VERSION == "2.5" and INDEXTTS_USE_QWEN_EMO
    emo_bank_has_wavs = (
        INDEXTTS_VERSION == "2.5"
        and (not use_qwen_emo)
        and INDEXTTS_USE_EMO_BANK
        and EMO_BANK_DIR.is_dir()
        and any(EMO_BANK_DIR.glob("*.wav"))
    )
    t_stage3 = time.perf_counter()
    first_seg_sec: float | None = None
    assembly_sec_total = 0.0
    skipped_by_hash = 0
    pron_json = PROJECTS_DIR / book_id / "pronunciation.json"
    pron_fp = _file_fingerprint(pron_json) if pron_json.is_file() else ""

    for cid in chapter_ids:
        ch_seg_dir = seg_dir / f"ch_{cid:04d}"
        ch_seg_dir.mkdir(parents=True, exist_ok=True)
        segs = get_segments(book_id, cid)
        if not segs:
            continue
        for s in segs:
            force = force_seg_ids is not None and s["id"] in force_seg_ids
            w = s.get("wav_path")
            out_wav = w if (w and Path(w).parent == ch_seg_dir) else str(ch_seg_dir / f"seg_{s['id']:07d}.wav")
            spk_wav = voice_map.get(s["speaker"], narrator_wav)
            emo_wav = (
                get_emo_bank_wav(s.get("emotion", "平静"), EMO_BANK_DIR)
                if (emo_bank_has_wavs and s.get("emotion", "平静") != "平静")
                else None
            )
            expected_hash = _compute_segment_input_hash(
                s,
                spk_wav,
                emo_wav,
                INDEXTTS_VERSION,
                emo_bank_has_wavs,
                use_qwen_emo=use_qwen_emo,
                pron_fp=pron_fp,
            )
            hash_match = (s.get("input_hash") or "") == expected_hash
            if not force and hash_match and w and Path(w).is_file() and s["synth_status"] in ("wav_ready", "done"):
                skipped_by_hash += 1
                continue
            tasks.append(
                {
                    "seg_id": s["id"],
                    "chapter_id": cid,
                    "text": s["text"],
                    "seg_type": s.get("seg_type", "narrator"),
                    "emotion": s.get("emotion", "平静"),
                    "scene_cue": s.get("scene_cue", "") or "",
                    "intensity": float(s.get("intensity", 0.72 if s.get("seg_type") in ("dialogue", "monologue") else 0.45)),
                    "pinyin_notes": s.get("pinyin_notes") or {},
                    "spk_audio_prompt": spk_wav,
                    "emo_vector": s.get("emo_vector") or [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    "emo_alpha": 1.0 if s["seg_type"] in ("dialogue", "monologue") else 0.8,
                    "input_hash": expected_hash,
                    "can_reuse_disk": bool(not force and hash_match),
                    "out_wav": out_wav,
                    "force": force,
                }
            )
            pending_by_ch.setdefault(cid, set()).add(s["id"])

    total_tasks = len(tasks)
    task_chars: dict[int, int] = {
        int(t["seg_id"]): max(1, len(str(t.get("text") or "").strip()))
        for t in tasks
    }
    total_chars = max(1, sum(task_chars.values()))
    done_counter = {
        "n": 0,
        "failed": 0,
        "done_chars": 0,
        "synth_chars": 0,
        "cum_gen_s": 0.0,
    }
    completed_seg_ids: set[int] = set()
    recent_rtf: deque[float] = deque(maxlen=30)

    asm_lock = threading.Lock()
    asm_futures: list[tuple[int, Future]] = []
    asm_submitted: set[int] = set()
    asm_pool = ThreadPoolExecutor(max_workers=1)

    def _assemble_chapter_bg(cid_val: int) -> None:
        nonlocal assembly_sec_total
        try:
            t_asm = time.perf_counter()
            info = build_chapter_audio_and_timeline(book_id, cid_val, log_fn=log_fn)
            dt_asm = time.perf_counter() - t_asm
            with asm_lock:
                assembly_sec_total += dt_asm
                assembled_chapters.append(info)
                assembled_ids.add(cid_val)
            log_fn(f"✅ 第 {cid_val} 章已即时封装完成（{dt_asm:.1f}s），手机端现在即可局域网同步！")
        except Exception as e:
            log_fn(f"Chapter {cid_val} instant assembly warning: {e}")

    def on_seg_result(r: dict[str, Any]) -> None:
        nonlocal first_seg_sec
        if first_seg_sec is None:
            first_seg_sec = round(time.perf_counter() - t_stage3, 2)
        sid = int(r["seg_id"])
        cid = int(r.get("chapter_id", 0))
        is_new = sid not in completed_seg_ids
        completed_seg_ids.add(sid)
        gen_s = float(r.get("gen_s", 0.0) or 0.0)
        rtf_v = float(r.get("rtf", 0.0) or 0.0)
        if is_new:
            seg_c = task_chars.get(sid, 1)
            done_counter["n"] += 1
            done_counter["done_chars"] += seg_c
            if not r.get("skipped") and gen_s > 0.0:
                done_counter["synth_chars"] += seg_c
                done_counter["cum_gen_s"] += gen_s
        if not r.get("skipped") and rtf_v > 0.0:
            recent_rtf.append(rtf_v)
        with tx() as conn:
            if r.get("ok") and r.get("out_wav"):
                conn.execute(
                    "UPDATE segments SET wav_path=?, duration_ms=?, input_hash=?, qc_error='', synth_status='wav_ready' WHERE id=?",
                    (r["out_wav"], int(r.get("duration_ms", 0)), str(r.get("input_hash", "")), sid),
                )
            else:
                done_counter["failed"] += 1
                failed_by_ch[cid] = failed_by_ch.get(cid, 0) + 1
                conn.execute(
                    "UPDATE segments SET wav_path=?, duration_ms=?, input_hash='', qc_error=?, synth_status='needs_review' WHERE id=?",
                    (r.get("out_wav"), int(r.get("duration_ms", 0)), str(r.get("error", "")), sid),
                )
        if job_id and total_tasks > 0:
            frac = min(1.0, done_counter["done_chars"] / total_chars)
            extra = ""
            if recent_rtf:
                avg_rtf = sum(recent_rtf) / len(recent_rtf)
                extra += f" · RTF {avg_rtf:.2f}x"
            rem_chars = max(0, total_chars - done_counter["done_chars"])
            if rem_chars > 0 and done_counter["synth_chars"] > 0 and done_counter["cum_gen_s"] > 0.0:
                # Smooth prior (~0.05s/char) only during the first ~4000 chars (~2 min), then pure cumulative rate
                if done_counter["synth_chars"] < 4000:
                    sec_per_char = (done_counter["cum_gen_s"] + 40.0) / (done_counter["synth_chars"] + 800.0)
                else:
                    sec_per_char = done_counter["cum_gen_s"] / done_counter["synth_chars"]
                rem_min = max(1, int(round((rem_chars * sec_per_char) / 60.0)))
                extra += f" · 约剩 {rem_min} 分"
            ch_lbl = f"第{cid}章 " if cid > 0 else ""
            update_job(
                job_id,
                progress=0.45 + 0.50 * frac,
                message=f"合成中 {ch_lbl}({done_counter['n']}/{total_tasks}{extra})",
            )

        if cid in pending_by_ch:
            pending_by_ch[cid].discard(sid)
            if assemble_each_chapter and not pending_by_ch[cid] and failed_by_ch.get(cid, 0) == 0 and cid not in asm_submitted:
                asm_submitted.add(cid)
                asm_futures.append((cid, asm_pool.submit(_assemble_chapter_bg, cid)))

    worker_metrics: dict[str, Any] = {}
    try:
        if tasks:
            model_dir = INDEXTTS25_MODEL_DIR if INDEXTTS_VERSION == "2.5" else INDEXTTS2_MODEL_DIR
            cmd = [
                INDEXTTS_PYTHON,
                TTS_WORKER,
                "--repo-dir",
                INDEX_TTS_REPO,
                "--model-dir",
                model_dir,
                "--version",
                INDEXTTS_VERSION,
                "--compile-min-segments",
                str(INDEXTTS_TORCH_COMPILE_MIN_SEGMENTS),
                "--temperature",
                str(INDEXTTS_TEMPERATURE),
                "--top-p",
                str(INDEXTTS_TOP_P),
                "--top-k",
                str(INDEXTTS_TOP_K),
                "--repetition-penalty",
                str(INDEXTTS_REPETITION_PENALTY),
                "--num-beams",
                str(INDEXTTS_NUM_BEAMS),
                "--emo-gain",
                str(INDEXTTS_EMO_GAIN),
                "--batch-size",
                str(INDEXTTS_BATCH_SIZE),
                "--cfm-chunk-size",
                str(INDEXTTS_CFM_CHUNK_SIZE),
                "--chapter-window",
                str(INDEXTTS_CHAPTER_WINDOW),
                "--kv-graph-cap",
                str(INDEXTTS_KV_GRAPH_CAP),
                "--s2mel-max-ref-sec",
                str(INDEXTTS_S2MEL_MAX_REF_SEC),
                "--max-batch-chars",
                str(INDEXTTS_MAX_BATCH_CHARS),
                "--max-len-ratio",
                str(INDEXTTS_MAX_LEN_RATIO),
                "--tasks-json",
                "",
                "--out-json",
                "",
            ]
            if not INDEXTTS_KV_CACHE_OPT:
                cmd.append("--no-kv-cache-opt")
            if not INDEXTTS_CUDA_GRAPH:
                cmd.append("--no-cuda-graph")
            if not INDEXTTS_CHUNK_FLATTENING:
                cmd.append("--no-chunk-flattening")
            if not INDEXTTS_CROSS_SPEAKER_GPT:
                cmd.append("--no-cross-speaker-gpt")
            if not INDEXTTS_S2MEL_BF16:
                cmd.append("--no-s2mel-bf16")
            if not INDEXTTS_TF32:
                cmd.append("--no-tf32")
            if not INDEXTTS_BIGVGAN_COMPILE:
                cmd.append("--no-bigvgan-compile")
            if pron_json.is_file():
                cmd.extend(["--book-pron-json", str(pron_json)])
            if INDEXTTS_VERSION == "2.5" and INDEXTTS_USE_ACCEL:
                cmd.append("--use-accel")
            if INDEXTTS_VERSION == "2.5" and INDEXTTS_USE_TORCH_COMPILE:
                cmd.append("--use-torch-compile")
            if use_qwen_emo:
                cmd.extend([
                    "--use-qwen-emo",
                    "--qwen-emo-dialogue-scale", str(INDEXTTS_QWEN_EMO_DIALOGUE_SCALE),
                    "--qwen-emo-narrator-scale", str(INDEXTTS_QWEN_EMO_NARRATOR_SCALE),
                ])
            elif emo_bank_has_wavs:
                cmd.extend(["--emo-bank-dir", str(EMO_BANK_DIR)])
            log_fn(
                f"Stage 3: Synthesizing {len(tasks)} segment(s) with IndexTTS-{INDEXTTS_VERSION} "
                f"(cached={skipped_by_hash}, batch={INDEXTTS_BATCH_SIZE}, cfm_chunk={INDEXTTS_CFM_CHUNK_SIZE}, "
                f"win={INDEXTTS_CHAPTER_WINDOW}, cuda_graph={INDEXTTS_CUDA_GRAPH}, "
                f"flat={INDEXTTS_CHUNK_FLATTENING}, xspk={INDEXTTS_CROSS_SPEAKER_GPT}, "
                f"s2mel_bf16={INDEXTTS_S2MEL_BF16})..."
            )
            with tempfile.TemporaryDirectory() as td:
                in_json = Path(td) / "tts_tasks.json"
                out_json = Path(td) / "tts_results.json"
                met_json = Path(td) / "tts_metrics.json"
                cmd[cmd.index("--tasks-json") + 1] = str(in_json)
                cmd[cmd.index("--out-json") + 1] = str(out_json)
                cmd.extend(["--metrics-json", str(met_json)])

                remaining_tasks = list(tasks)
                max_restarts = 4
                restarts = 0
                while True:
                    before_done = len(completed_seg_ids)
                    in_json.write_text(json.dumps(remaining_tasks, ensure_ascii=False, indent=2), encoding="utf-8")
                    try:
                        _run_worker(
                            cmd,
                            log_fn,
                            job_id=job_id,
                            on_seg_result=on_seg_result,
                        )
                        if met_json.is_file():
                            worker_metrics = json.loads(met_json.read_text(encoding="utf-8"))
                        break
                    except JobCancelledError:
                        raise
                    except RuntimeError as we:
                        made_progress = len(completed_seg_ids) > before_done
                        remaining_tasks = [t for t in tasks if int(t["seg_id"]) not in completed_seg_ids]
                        if (
                            not remaining_tasks
                            or restarts >= max_restarts
                            or (restarts > 0 and not made_progress)
                        ):
                            raise
                        restarts += 1
                        short_err = str(we).splitlines()[0][:140]
                        log_fn(
                            f"⚠️ 合成子进程异常退出（{short_err}），已保存全部进度，"
                            f"3 秒后自动重启续跑剩余 {len(remaining_tasks)} 句（第 {restarts}/{max_restarts} 次恢复）…"
                        )
                        if job_id:
                            update_job(job_id, message=f"子进程异常退出，自动恢复中 ({restarts}/{max_restarts})…")
                        time.sleep(3.0)
                        if _is_cancelled(job_id):
                            raise JobCancelledError("Job paused by user.")
        else:
            log_fn(f"Stage 3: All {skipped_by_hash} segment WAV(s) matched input_hash cache.")
    finally:
        for _, fut in asm_futures:
            try:
                fut.result()
            except Exception:
                pass
        asm_pool.shutdown(wait=True)

    if done_counter["failed"]:
        raise RuntimeError(
            f"IndexTTS-{INDEXTTS_VERSION} marked {done_counter['failed']} segment(s) as needs_review (see qc_error in DB)."
        )

    if assemble_each_chapter:
        for cid in chapter_ids:
            if cid in assembled_ids:
                continue
            ch = get_chapter(book_id, cid)
            segs = get_segments(book_id, cid)
            if not ch or not segs:
                continue
            if all(s.get("wav_path") and Path(s["wav_path"]).is_file() and s.get("synth_status") in ("wav_ready", "done") for s in segs):
                if ch["synth_status"] != "done" or (force_seg_ids and any(s["id"] in force_seg_ids for s in segs)):
                    t_asm = time.perf_counter()
                    info = build_chapter_audio_and_timeline(book_id, cid, log_fn=log_fn)
                    assembly_sec_total += time.perf_counter() - t_asm
                    assembled_chapters.append(info)
                    assembled_ids.add(cid)

    if job_id:
        stage3_wall = round(time.perf_counter() - t_stage3, 2)
        summary = {
            "job_id": job_id,
            "book_id": book_id,
            "chapters": chapter_ids,
            "skipped_by_hash": skipped_by_hash,
            "synthesized": total_tasks,
            "first_seg_sec": first_seg_sec,
            "assembly_sec": round(assembly_sec_total, 2),
            "stage3_wall_sec": stage3_wall,
            "assembled_chapters": assembled_chapters,
            "worker_metrics": worker_metrics,
        }
        METRICS_DIR.mkdir(parents=True, exist_ok=True)
        metrics_path = METRICS_DIR / f"job_{job_id}.json"
        metrics_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        log_fn(f"Saved structured metrics -> {metrics_path}")

    return assembled_chapters


def run_chapters_pipeline(
    book_id: str,
    chapter_ids: list[int],
    job_id: str | None = None,
    do_parse: bool = True,
    do_voices: bool = True,
    do_synth: bool = True,
    force_reparse: bool = False,
    log_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Full sequential GPU pipeline for selected chapters with resume & graceful cancel."""
    global _ACTIVE_JOB_ID
    if not job_id:
        job_id = uuid.uuid4().hex[:12]
        create_job(job_id, book_id, "pipeline", f"Starting chapters {chapter_ids}")

    cancel_ev = threading.Event()
    with _STATE_LOCK:
        _CANCEL_EVENTS[job_id] = cancel_ev
        _ACTIVE_JOB_ID = job_id

    def log(msg: str) -> None:
        print(f"[Pipeline {job_id}] {msg}", flush=True)
        update_job(job_id, append_log=msg)
        if log_cb:
            log_cb(msg)

    with GPU_LOCK:
        try:
            # Stage 1: Parse chapters via Strata (exclusive GPU)
            if do_parse:
                to_parse = []
                for cid in chapter_ids:
                    ch = get_chapter(book_id, cid)
                    if not ch:
                        continue
                    if force_reparse or ch["parse_status"] != "done":
                        to_parse.append(cid)
                if to_parse:
                    update_job(job_id, progress=0.05, message=f"Stage 1: Parsing {len(to_parse)} chapter(s) via Strata...")
                    strata = StrataManager(log_fn=log)
                    try:
                        strata.start()
                        for i, cid in enumerate(to_parse, start=1):
                            if _is_cancelled(job_id):
                                raise JobCancelledError("Paused before next chapter parse.")
                            log(f"Parsing chapter {cid} ({i}/{len(to_parse)})...")
                            res = parse_chapter(strata, book_id, cid, log_fn=log)
                            log(
                                f"Chapter {cid} parsed: {res['segments']} segs, "
                                f"+{res['new_characters']} chars, fallback={res['fallback_windows']}"
                            )
                            update_job(job_id, progress=0.05 + 0.25 * (i / len(to_parse)))
                    finally:
                        strata.stop()
                else:
                    log("Stage 1: All selected chapters already parsed.")

            if _is_cancelled(job_id):
                raise JobCancelledError("Paused after Stage 1.")

            # Stage 2: Generate missing character reference voices via Qwen3-TTS-VoiceDesign
            voice_map: dict[str, str] = {}
            needed_speakers: set[str] = {"旁白"}
            for cid in chapter_ids:
                for s in get_segments(book_id, cid):
                    if s["speaker"] and s["speaker"] != "未知角色":
                        needed_speakers.add(s["speaker"])

            if do_voices or do_synth:
                update_job(job_id, progress=0.32, message="Stage 2: Preparing character voices...")
                voice_map = _ensure_voices(book_id, needed_speakers, log, job_id=job_id)

            if _is_cancelled(job_id):
                raise JobCancelledError("Paused after Stage 2.")

            # Stage 3+4: Streaming IndexTTS-2 synthesis + instant per-chapter FFmpeg .m4a assembly
            assembled: list[dict[str, Any]] = []
            if do_synth:
                update_job(job_id, progress=0.45, message=f"Stage 3: Synthesizing audio via IndexTTS-{INDEXTTS_VERSION}...")
                assembled = _synth_segments_streaming(
                    book_id,
                    chapter_ids,
                    voice_map,
                    log,
                    job_id=job_id,
                    assemble_each_chapter=True,
                )

            update_job(job_id, status="done", progress=1.0, message=f"Completed {len(chapter_ids)} chapter(s).")
            return {"job_id": job_id, "status": "done", "chapters": assembled}
        except JobCancelledError:
            msg = "已安全暂停（已完成章节和单句已保留，下次填相同范围即可续跑）"
            log(msg)
            update_job(job_id, status="paused", message=msg)
            return {"job_id": job_id, "status": "paused"}
        except Exception as e:
            log(f"ERROR: {e}")
            update_job(job_id, status="failed", message=str(e))
            raise
        finally:
            with _STATE_LOCK:
                _CANCEL_EVENTS.pop(job_id, None)
                _ACTIVE_PROCS.pop(job_id, None)
                if _ACTIVE_JOB_ID == job_id:
                    _ACTIVE_JOB_ID = None


def _update_char_meta(
    book_id: str,
    char_id: int,
    voice_desc: str | None = None,
    gender: str | None = None,
) -> dict[str, Any]:
    """Update a character's voice_desc and/or gender in DB and return the refreshed row."""
    sets: list[str] = []
    params: list[Any] = []
    if voice_desc is not None:
        sets.append("voice_desc=?")
        params.append(voice_desc.strip())
    if gender is not None and gender in ("male", "female", "unknown"):
        sets.append("gender=?")
        params.append(gender)
    if sets:
        params.extend([char_id, book_id])
        with tx() as conn:
            conn.execute(f"UPDATE characters SET {', '.join(sets)} WHERE id=? AND book_id=?", params)
    target = next((c for c in get_characters(book_id) if c["id"] == char_id), None)
    if not target:
        raise ValueError("Character not found.")
    return target


def regenerate_character_voice(
    book_id: str,
    char_id: int,
    new_voice_desc: str | None = None,
    gender: str | None = None,
    direct_prompt: bool = True,
) -> dict[str, Any]:
    """Regenerate ONLY the specified character's reference WAV and return full acoustic + prompt feedback."""
    t0 = time.perf_counter()
    target = _update_char_meta(book_id, char_id, voice_desc=new_voice_desc, gender=gender)
    chars = get_characters(book_id)
    with tx() as conn:
        seg_rows = conn.execute(
            "SELECT speaker, COUNT(*) AS cnt, "
            "SUM(CASE WHEN synth_status IN ('done','wav_ready') THEN 1 ELSE 0 END) AS voiced "
            "FROM segments WHERE book_id=? GROUP BY speaker",
            (book_id,),
        ).fetchall()
    seg_total = {r["speaker"]: int(r["cnt"]) for r in seg_rows}
    seg_voiced = {r["speaker"]: int(r["voiced"] or 0) for r in seg_rows}

    voices_dir = PROJECTS_DIR / book_id / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    out_wav = str(voices_dir / f"char_{char_id:04d}.wav")
    existing_refs = [
        {
            "name": c["name"],
            "wav": c["ref_audio_path"],
            "is_narrator": c["name"] == "旁白",
            "is_core": (c["name"] == "旁白") or (seg_total.get(c["name"], 0) >= 10),
        }
        for c in chars
        if c["id"] != char_id and c.get("ref_audio_path") and Path(c["ref_audio_path"]).is_file()
    ]
    tasks = [{
        "char_id": char_id,
        "name": target["name"],
        "gender": target.get("gender", "unknown"),
        "age_group": target.get("age_group", "adult"),
        "voice_desc": target.get("voice_desc") or "",
        "out_wav": out_wav,
        "is_core": (target["name"] == "旁白") or (seg_total.get(target["name"], 0) >= 10),
        "direct_prompt": bool(direct_prompt),
    }]
    with GPU_LOCK:
        with tempfile.TemporaryDirectory() as td:
            in_json = Path(td) / "regen_tasks.json"
            out_json = Path(td) / "regen_results.json"
            refs_json = Path(td) / "existing_voices.json"
            in_json.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
            refs_json.write_text(json.dumps(existing_refs, ensure_ascii=False, indent=2), encoding="utf-8")
            _run_worker(
                [
                    QWENTTS_PYTHON,
                    VOICE_WORKER,
                    "--model-dir", QWENTTS_MODEL_DIR,
                    "--repo-dir", INDEX_TTS_REPO,
                    "--campplus-ckpt", CAMPPLUS_CKPT,
                    "--existing-voices-json", str(refs_json),
                    "--tasks-json", str(in_json),
                    "--out-json", str(out_json),
                ],
                lambda m: print(m, flush=True),
            )
            results = json.loads(out_json.read_text(encoding="utf-8"))
    if not results or not results[0].get("ok") or not results[0].get("out_wav"):
        err = results[0].get("error", "") if results else "empty worker output"
        raise RuntimeError(f"Voice regeneration failed: {err}")
    res = results[0]
    wav_path = res["out_wav"]
    with tx() as conn:
        conn.execute("UPDATE characters SET ref_audio_path=? WHERE id=? AND book_id=?", (wav_path, char_id, book_id))
    mtime = Path(wav_path).stat().st_mtime if Path(wav_path).is_file() else time.time()
    return {
        "ok": True,
        "char_id": char_id,
        "name": target["name"],
        "gender": target.get("gender", "unknown"),
        "voice_desc": target.get("voice_desc") or "",
        "prompt_used": res.get("prompt_used", target.get("voice_desc") or ""),
        "direct_prompt": bool(direct_prompt),
        "ref_audio_path": wav_path,
        "audio_mtime": mtime,
        "duration_sec": res.get("duration_sec", 0.0),
        "f0_med": res.get("f0_med", 0.0),
        "f0_std": res.get("f0_std", 0.0),
        "sim_narrator": res.get("sim_narrator", 0.0),
        "max_sim": res.get("max_sim", 0.0),
        "closest_name": res.get("closest_name", ""),
        "gen_sec": res.get("gen_sec", 0.0),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "affected_segments": seg_voiced.get(target["name"], 0),
    }


def generate_voice_candidates(
    book_id: str,
    char_id: int,
    voice_desc: str | None = None,
    count: int = 3,
    gender: str | None = None,
    direct_prompt: bool = True,
) -> dict[str, Any]:
    """Generate N distinct voice candidates for auditioning in Studio Web UI."""
    t0 = time.perf_counter()
    target = _update_char_meta(book_id, char_id, voice_desc=voice_desc, gender=gender)
    chars = get_characters(book_id)
    with tx() as conn:
        seg_total = {
            r["speaker"]: int(r["cnt"])
            for r in conn.execute("SELECT speaker, COUNT(*) AS cnt FROM segments WHERE book_id=? GROUP BY speaker", (book_id,)).fetchall()
        }

    voices_dir = PROJECTS_DIR / book_id / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    out_wav = str(voices_dir / f"char_{char_id:04d}.wav")

    existing_refs = [
        {
            "name": c["name"],
            "wav": c["ref_audio_path"],
            "is_narrator": c["name"] == "旁白",
            "is_core": (c["name"] == "旁白") or (seg_total.get(c["name"], 0) >= 10),
        }
        for c in chars
        if c["id"] != char_id and c.get("ref_audio_path") and Path(c["ref_audio_path"]).is_file()
    ]
    tasks = [{
        "char_id": char_id,
        "name": target["name"],
        "gender": target.get("gender", "unknown"),
        "age_group": target.get("age_group", "adult"),
        "voice_desc": target["voice_desc"] or "",
        "out_wav": out_wav,
        "direct_prompt": bool(direct_prompt),
    }]
    with GPU_LOCK:
        with tempfile.TemporaryDirectory() as td:
            in_json = Path(td) / "cand_tasks.json"
            out_json = Path(td) / "cand_results.json"
            refs_json = Path(td) / "existing_voices.json"
            in_json.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
            refs_json.write_text(json.dumps(existing_refs, ensure_ascii=False, indent=2), encoding="utf-8")
            _run_worker(
                [
                    QWENTTS_PYTHON,
                    VOICE_WORKER,
                    "--model-dir", QWENTTS_MODEL_DIR,
                    "--repo-dir", INDEX_TTS_REPO,
                    "--campplus-ckpt", CAMPPLUS_CKPT,
                    "--existing-voices-json", str(refs_json),
                    "--candidates", str(max(2, min(5, count))),
                    "--tasks-json", str(in_json),
                    "--out-json", str(out_json),
                ],
                lambda m: print(m, flush=True),
            )
            results = json.loads(out_json.read_text(encoding="utf-8"))
    if results and results[0].get("candidates"):
        return {
            "candidates": results[0]["candidates"],
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "gender": target.get("gender", "unknown"),
            "voice_desc": target.get("voice_desc") or "",
            "direct_prompt": bool(direct_prompt),
        }
    raise RuntimeError("Candidate generation failed.")


def resynth_single_segment(book_id: str, chapter_id: int, seg_id: int) -> dict[str, Any]:
    """Re-synthesize one segment and rebuild its chapter .m4a + exact timeline."""
    with GPU_LOCK:
        voice_map = _ensure_voices(book_id, None, lambda m: print(m, flush=True))
        _synth_segments_streaming(
            book_id,
            [chapter_id],
            voice_map,
            lambda m: print(m, flush=True),
            force_seg_ids={seg_id},
            assemble_each_chapter=True,
        )
        ch = get_chapter(book_id, chapter_id)
        return {"chapter_id": chapter_id, "audio_path": ch["audio_path"] if ch else None}
