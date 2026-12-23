"""Standalone worker run under qwentts-venv to generate character reference WAVs.

Upgrades:
- 6-dimension acoustic prompt blueprint (voice_blueprint.py)
- CPU CAMPPlus 192-dim voiceprint anti-collision guard (0 MB GPU VRAM!)
  Prevents any new character from sounding like the narrator or another cast member.
- F0 pitch-variance vitality check (rejects flat monotone takes).
- Multi-candidate audition mode (--candidates 3) for Studio Web UI.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
from qwen_tts import Qwen3TTSModel

_BASE_DIR = Path(__file__).resolve().parent.parent
STUDIO_ROOT = str(_BASE_DIR)
if STUDIO_ROOT not in sys.path:
    sys.path.insert(0, STUDIO_ROOT)

from studio.voice_blueprint import (
    build_voicedesign_prompt,
    is_female_voice,
    mutate_prompt_for_separation,
    pick_audition_text,
)
from studio.voice_cleaner import clean_ref_audio_breaths


def _load_campplus(repo_dir: str, ckpt_path: str):
    if not ckpt_path or not os.path.isfile(ckpt_path):
        print(f"[VoiceWorker] CAMPPlus checkpoint missing ({ckpt_path}), acoustic guard disabled.", flush=True)
        return None
    try:
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        from indextts.s2mel.modules.campplus.DTDNN import CAMPPlus

        t0 = time.perf_counter()
        model = CAMPPlus(feat_dim=80, embedding_size=192)
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        model.eval()
        print(f"[VoiceWorker] CAMPPlus CPU guard loaded in {time.perf_counter() - t0:.2f}s", flush=True)
        return model
    except Exception as e:
        print(f"[VoiceWorker] CAMPPlus load failed ({e}), acoustic guard disabled.", flush=True)
        return None


def _analyze_wav(wav: np.ndarray, sr: int, campplus) -> dict[str, Any]:
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32)
    dur = len(wav) / sr if sr > 0 else 0.0
    rms = float(np.sqrt(np.mean(wav ** 2))) if len(wav) else 0.0
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0

    f0_med = 0.0
    f0_std = 0.0
    if dur >= 1.0:
        try:
            f0 = librosa.yin(wav, fmin=65, fmax=500, sr=sr)
            voiced = f0[(f0 > 70) & (f0 < 480)]
            if len(voiced):
                f0_med = float(np.median(voiced))
                f0_std = float(np.std(voiced))
        except Exception:
            pass

    emb = None
    if campplus is not None and len(wav) >= int(sr * 0.8):
        try:
            wav_t = torch.from_numpy(wav).unsqueeze(0)
            if sr != 16000:
                wav_t = torchaudio.transforms.Resample(sr, 16000)(wav_t)
            feat = torchaudio.compliance.kaldi.fbank(
                wav_t, num_mel_bins=80, dither=0, sample_frequency=16000
            )
            feat = feat - feat.mean(dim=0, keepdim=True)
            with torch.no_grad():
                e = campplus(feat.unsqueeze(0)).squeeze(0)
                emb = e / (e.norm() + 1e-8)
        except Exception:
            emb = None

    return {
        "dur": dur,
        "rms": rms,
        "peak": peak,
        "f0_med": f0_med,
        "f0_std": f0_std,
        "emb": emb,
    }


def _eval_similarity(
    emb: torch.Tensor | None,
    refs: list[dict[str, Any]],
    is_narrator: bool,
) -> tuple[float, float, str, float, str]:
    if emb is None or not refs:
        return 0.0, 0.0, "", 0.0, ""
    sim_narr = 0.0
    max_core = 0.0
    closest_core = ""
    max_all = 0.0
    closest_all = ""
    for ref in refs:
        r_emb = ref.get("emb")
        if r_emb is None:
            continue
        s = float(torch.dot(emb, r_emb))
        if ref.get("is_narrator") and not is_narrator:
            if s > sim_narr:
                sim_narr = s
        if s > max_all:
            max_all = s
            closest_all = ref["name"]
        if ref.get("is_core", True) and s > max_core:
            max_core = s
            closest_core = ref["name"]
    return sim_narr, max_core, closest_core, max_all, closest_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=str(_BASE_DIR / "models" / "qwen3-tts-vd"))
    parser.add_argument("--repo-dir", default=str(_BASE_DIR / "repos" / "index-tts"))
    parser.add_argument("--campplus-ckpt", default=str(_BASE_DIR / "models" / "indextts2" / "hf_cache" / "campplus_cn_common.bin"))
    parser.add_argument("--existing-voices-json", default="")
    parser.add_argument("--max-sim-narrator", type=float, default=0.62)
    parser.add_argument("--max-sim-other", type=float, default=0.72)
    parser.add_argument("--max-sim-minor-core", type=float, default=0.76)
    parser.add_argument("--max-sim-minor-narrator", type=float, default=0.65)
    parser.add_argument("--min-f0-std", type=float, default=32.0)
    parser.add_argument("--candidates", type=int, default=1)
    parser.add_argument("--tasks-json", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    tasks = json.loads(Path(args.tasks_json).read_text(encoding="utf-8"))
    if not tasks:
        Path(args.out_json).write_text("[]", encoding="utf-8")
        return

    need_guard = any(not t.get("skip_acoustic_guard") for t in tasks)
    campplus = _load_campplus(args.repo_dir, args.campplus_ckpt) if need_guard else None

    refs: list[dict[str, Any]] = []
    if campplus is not None and args.existing_voices_json and os.path.isfile(args.existing_voices_json):
        raw_refs = json.loads(Path(args.existing_voices_json).read_text(encoding="utf-8"))
        for r in raw_refs:
            wp = r.get("wav") or ""
            if not os.path.isfile(wp):
                continue
            try:
                d, sr = sf.read(wp, dtype="float32")
                st = _analyze_wav(d, sr, campplus)
                if st["emb"] is not None:
                    refs.append({
                        "name": r.get("name", ""),
                        "is_narrator": bool(r.get("is_narrator", False)),
                        "is_core": bool(r.get("is_core", True)),
                        "emb": st["emb"],
                        "f0_med": st["f0_med"],
                    })
            except Exception as e:
                print(f"[VoiceWorker] Skip ref {wp}: {e}", flush=True)
        print(f"[VoiceWorker] Loaded {len(refs)} existing voiceprint(s) for anti-collision.", flush=True)

    print(f"[VoiceWorker] Loading Qwen3-TTS-VoiceDesign for {len(tasks)} task(s) (candidates={args.candidates})...", flush=True)
    t0 = time.perf_counter()
    try:
        model = Qwen3TTSModel.from_pretrained(
            args.model_dir,
            device_map="cuda:0",
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
    except Exception as e:
        print(f"[VoiceWorker] sdpa failed ({e}), falling back to eager...", flush=True)
        model = Qwen3TTSModel.from_pretrained(
            args.model_dir,
            device_map="cuda:0",
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
    print(f"[VoiceWorker] Model loaded in {time.perf_counter() - t0:.2f}s", flush=True)

    results = []
    for idx, task in enumerate(tasks, start=1):
        char_id = task["char_id"]
        name = task["name"]
        gender = task.get("gender", "")
        age_group = task.get("age_group", "adult")
        raw_desc = (task.get("voice_desc") or "").strip()
        out_wav = task["out_wav"]
        skip_guard = bool(task.get("skip_acoustic_guard", False))
        direct_prompt = bool(task.get("direct_prompt", False)) and bool(raw_desc)
        is_narrator = (name == "旁白")
        is_core = bool(task.get("is_core", True)) or is_narrator
        is_gentle_or_elder = any(k in f"{name} {raw_desc}" for k in ("旁白", "母", "妈", "虚弱", "老年", "温和"))
        female = is_female_voice(name, gender, raw_desc)
        norm_gender = "female" if female else "male"
        allow_high_male = any(k in f"{name} {raw_desc}" for k in ("少年", "孩", "童", "尖"))

        base_prompt = raw_desc if (skip_guard or direct_prompt) else build_voicedesign_prompt(name, norm_gender, age_group, raw_desc)
        sample_text = task.get("sample_text") or pick_audition_text(name, norm_gender, raw_desc)
        Path(out_wav).parent.mkdir(parents=True, exist_ok=True)

        # Multi-candidate audition mode (saves N distinct WAVs for Web UI selection)
        if args.candidates > 1:
            stem = Path(out_wav).with_suffix("")
            cand_list = []
            for c_idx in range(args.candidates):
                prompt = base_prompt if (direct_prompt and c_idx == 0) else mutate_prompt_for_separation(base_prompt, norm_gender, c_idx)
                cand_path = f"{stem}_cand{c_idx + 1}.wav"
                t1 = time.perf_counter()
                wavs, sr = model.generate_voice_design(
                    text=sample_text,
                    language="Chinese",
                    instruct=prompt,
                )
                wav = np.asarray(wavs[0], dtype=np.float32)
                wav, cleaned_gaps = clean_ref_audio_breaths(wav, sr)
                st = _analyze_wav(wav, sr, campplus)
                gen_sec = time.perf_counter() - t1
                sf.write(cand_path, wav, sr)
                sim_narr, max_core, closest_core, max_all, closest_all = _eval_similarity(st["emb"], refs, is_narrator)
                print(
                    f"[VoiceWorker] ({idx}/{len(tasks)}) {name} cand{c_idx+1}: dur={st['dur']:.2f}s "
                    f"f0={st['f0_med']:.0f}Hz(±{st['f0_std']:.0f}) core_sim={max_core:.2f}({closest_core}) "
                    f"max_sim={max_all:.2f}({closest_all}) debreath={len(cleaned_gaps)} gen={gen_sec:.1f}s",
                    flush=True,
                )
                cand_list.append({
                    "index": c_idx + 1,
                    "filename": Path(cand_path).name,
                    "wav_path": cand_path,
                    "duration_sec": round(st["dur"], 2),
                    "rms": round(st["rms"], 4),
                    "f0_med": round(st["f0_med"], 1),
                    "f0_std": round(st["f0_std"], 1),
                    "sim_narrator": round(sim_narr, 3),
                    "max_sim": round(max_all, 3),
                    "closest_name": closest_all,
                    "gen_sec": round(gen_sec, 1),
                    "prompt_used": prompt,
                })
            results.append({
                "char_id": char_id,
                "name": name,
                "ok": True,
                "candidates": cand_list,
                "error": "",
            })
            continue

        # Direct prompt mode: 1 verbatim take with full CPU CAMPPlus metrics (retry up to 2x only on invalid audio)
        # Tiered guarded generation mode: core cast strict (up to 3 tries), minor NPCs relaxed (up to 2 tries)
        if direct_prompt:
            max_attempts = 2
        else:
            max_attempts = 2 if (skip_guard or not is_core) else 3
        narr_limit = min(args.max_sim_narrator, 0.58) if is_core else args.max_sim_minor_narrator
        core_limit = min(args.max_sim_other, 0.70) if is_core else args.max_sim_minor_core
        best_score = -1e9
        best_wav = None
        best_sr = 24000
        best_meta: dict[str, Any] = {}
        last_err = ""
        task_t0 = time.perf_counter()

        for attempt in range(max_attempts):
            try:
                prompt = base_prompt if (skip_guard or direct_prompt) else mutate_prompt_for_separation(base_prompt, norm_gender, attempt)
                t1 = time.perf_counter()
                wavs, sr = model.generate_voice_design(
                    text=sample_text,
                    language="Chinese",
                    instruct=prompt,
                )
                wav = np.asarray(wavs[0], dtype=np.float32)
                wav, cleaned_gaps = clean_ref_audio_breaths(wav, sr)
                st = _analyze_wav(wav, sr, None if skip_guard else campplus)
                if st["dur"] < 2.5 or st["rms"] < 0.005 or st["peak"] >= 0.995:
                    raise RuntimeError(f"Bad clip: dur={st['dur']:.2f}s rms={st['rms']:.5f} peak={st['peak']:.3f}")

                if skip_guard:
                    best_wav, best_sr = wav, sr
                    best_meta = {**st, "sim_narr": 0.0, "max_other": 0.0, "closest": "", "prompt": prompt}
                    print(
                        f"[VoiceWorker] ({idx}/{len(tasks)}) {name}: {st['dur']:.2f}s rms={st['rms']:.4f} "
                        f"gen={time.perf_counter()-t1:.1f}s -> {out_wav}",
                        flush=True,
                    )
                    break

                sim_narr, max_core, closest_core, max_all, closest_all = _eval_similarity(st["emb"], refs, is_narrator)
                if direct_prompt:
                    best_wav, best_sr = wav, sr
                    best_meta = {
                        **st,
                        "sim_narr": sim_narr,
                        "max_other": max_all,
                        "closest": closest_all or closest_core,
                        "prompt": prompt,
                    }
                    print(
                        f"[VoiceWorker] ({idx}/{len(tasks)}) {name}[direct/{norm_gender[0]}]: "
                        f"dur={st['dur']:.2f}s f0={st['f0_med']:.0f}Hz(±{st['f0_std']:.0f}) "
                        f"sim_narr={sim_narr:.2f} max_sim={max_all:.2f}({closest_all}) "
                        f"gen={time.perf_counter()-t1:.1f}s",
                        flush=True,
                    )
                    break

                if female:
                    pitch_ok = st["f0_med"] >= 150.0
                else:
                    pitch_ok = allow_high_male or (st["f0_med"] <= 215.0)
                worst_sim = max(sim_narr, max_core)
                score = (-2.0 if not pitch_ok else 0.0) - worst_sim * 2.0 + min(st["f0_std"], 120.0) / 240.0
                if score > best_score:
                    best_score = score
                    best_wav, best_sr = wav, sr
                    best_meta = {
                        **st,
                        "sim_narr": sim_narr,
                        "max_other": max_core,
                        "closest": closest_core or closest_all,
                        "prompt": prompt,
                    }

                sim_ok = (is_narrator or sim_narr <= narr_limit) and (max_core <= core_limit)
                f0_ok = is_gentle_or_elder or (st["f0_std"] >= args.min_f0_std)
                tier_tag = "core" if is_core else "npc"
                print(
                    f"[VoiceWorker] ({idx}/{len(tasks)}) {name}[{tier_tag}/{norm_gender[0]}] try {attempt+1}/{max_attempts}: "
                    f"dur={st['dur']:.2f}s f0={st['f0_med']:.0f}Hz(±{st['f0_std']:.0f}) pitch={'OK' if pitch_ok else 'BAD'} "
                    f"sim_narr={sim_narr:.2f} core_sim={max_core:.2f}({closest_core}) all={max_all:.2f}({closest_all}) "
                    f"pass={'YES' if (sim_ok and f0_ok and pitch_ok) else 'RETRY'} gen={time.perf_counter()-t1:.1f}s",
                    flush=True,
                )
                if sim_ok and f0_ok and pitch_ok:
                    break
            except Exception as e:
                last_err = str(e)
                print(f"[VoiceWorker] {name} attempt {attempt+1} failed: {last_err}", flush=True)

        gen_sec = time.perf_counter() - task_t0
        ok = best_wav is not None
        if ok:
            sf.write(out_wav, best_wav, best_sr)
            if not skip_guard and best_meta.get("emb") is not None:
                refs.append({
                    "name": name,
                    "is_narrator": is_narrator,
                    "is_core": is_core,
                    "emb": best_meta["emb"],
                    "f0_med": best_meta.get("f0_med", 0.0),
                })

        res_item = {
            "char_id": char_id,
            "name": name,
            "out_wav": out_wav if ok else None,
            "duration_sec": round(best_meta.get("dur", 0.0), 2),
            "rms": round(best_meta.get("rms", 0.0), 4),
            "f0_med": round(best_meta.get("f0_med", 0.0), 1),
            "f0_std": round(best_meta.get("f0_std", 0.0), 1),
            "sim_narrator": round(best_meta.get("sim_narr", 0.0), 3),
            "max_sim": round(best_meta.get("max_other", 0.0), 3),
            "closest_name": best_meta.get("closest", ""),
            "gen_sec": round(gen_sec, 1),
            "prompt_used": best_meta.get("prompt", base_prompt),
            "direct_prompt": direct_prompt,
            "ok": ok,
            "error": "" if ok else last_err,
        }
        results.append(res_item)
        if ok:
            print("@@VOICE_RESULT@@ " + json.dumps({"char_id": char_id, "name": name, "out_wav": out_wav}, ensure_ascii=False), flush=True)

    Path(args.out_json).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    print(f"[VoiceWorker] Done. Peak VRAM: {peak_gb:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
