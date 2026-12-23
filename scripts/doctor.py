"""Environment & GPU health check for NovelVoice Studio.

Run:
    python scripts/doctor.py
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def _check_bin(path_or_name: str) -> tuple[bool, str]:
    if not path_or_name:
        return False, "empty"
    p = Path(path_or_name)
    if p.is_file():
        return True, str(p)
    found = shutil.which(path_or_name)
    return (True, found) if found else (False, f"not found: {path_or_name}")


def main() -> int:
    print("============================================================")
    print(" NovelVoice Studio - Environment Doctor")
    print(f" BaseDir: {BASE_DIR}")
    print("============================================================")

    cfg_path = Path(os.environ.get("NOVELVOICE_CONFIG") or (BASE_DIR / "env_config.json"))
    if not cfg_path.is_file():
        print(f"[FAIL] Missing config: {cfg_path}")
        print("       Run 'scripts\\setup_windows.ps1' or copy 'env_config.example.json' -> 'env_config.json'.")
        return 1
    print(f"[OK]   Config: {cfg_path}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    failures = 0
    warnings = 0

    # 1. Tools
    for name in ("ffmpeg", "ffprobe", "strata", "uv"):
        val = cfg.get("tools", {}).get(name, name)
        ok, detail = _check_bin(val)
        tag = "[OK]  " if ok else "[WARN]"
        if not ok:
            if name in ("ffmpeg", "ffprobe"):
                tag = "[FAIL]"
                failures += 1
            else:
                warnings += 1
        print(f"{tag} Tool {name:8s}: {detail}")

    # 2. Python virtual environments
    for name, py_path in cfg.get("python_envs", {}).items():
        ok = Path(py_path).is_file()
        print(f"{'[OK]  ' if ok else '[FAIL]'} Venv {name:13s}: {py_path}")
        if not ok:
            failures += 1

    # 3. Models & IndexTTS repo
    repo_dir = Path(cfg.get("repos", {}).get("index_tts", ""))
    ok_repo = (repo_dir / "indextts" / "infer_v2_5.py").is_file()
    print(f"{'[OK]  ' if ok_repo else '[FAIL]'} IndexTTS repo : {repo_dir}")
    if not ok_repo:
        failures += 1

    m = cfg.get("models", {})
    vd_dir = Path(m.get("qwen3_tts_voicedesign_dir", ""))
    ok_vd = (vd_dir / "config.json").is_file()
    print(f"{'[OK]  ' if ok_vd else '[WARN]'} VoiceDesign   : {vd_dir}")
    if not ok_vd:
        warnings += 1

    itts25_dir = Path(m.get("indextts25_dir", ""))
    ok_25 = (itts25_dir / "gpt.pth").is_file() and (itts25_dir / "s2mel.pth").is_file()
    print(f"{'[OK]  ' if ok_25 else '[FAIL]'} IndexTTS-2.5  : {itts25_dir}")
    if not ok_25:
        failures += 1

    llm_dir = Path(m.get("llm_strata_dir", ""))
    ok_llm = llm_dir.is_dir() and any(llm_dir.glob("*.strata"))
    print(f"{'[OK]  ' if ok_llm else '[WARN]'} Qwen4 Strata  : {llm_dir}")
    if not ok_llm:
        warnings += 1

    # 4. Studio imports & DB schema
    try:
        from studio import config, db, pronunciation

        db.init_db()
        cols = {r["name"] for r in db.get_conn().execute("PRAGMA table_info(segments)").fetchall()}
        req_cols = {"input_hash", "qc_error", "scene_cue", "scene_id", "scene_desc"}
        missing = req_cols - cols
        if missing:
            print(f"[FAIL] SQLite segments missing columns: {missing}")
            failures += 1
        else:
            print(f"[OK]   SQLite schema : {config.STUDIO_DB} ({len(cols)} cols)")
        print(
            f"[OK]   Runtime cfg   : IndexTTS-{config.INDEXTTS_VERSION}, "
            f"temp={config.INDEXTTS_TEMPERATURE}, top_p={config.INDEXTTS_TOP_P}, "
            f"top_k={config.INDEXTTS_TOP_K}, rep={config.INDEXTTS_REPETITION_PENALTY}, "
            f"beams={config.INDEXTTS_NUM_BEAMS}, emo_gain={config.INDEXTTS_EMO_GAIN}, "
            f"batch={config.INDEXTTS_BATCH_SIZE}/win={config.INDEXTTS_CHAPTER_WINDOW}/ref={config.INDEXTTS_S2MEL_MAX_REF_SEC}s, "
            f"compile={config.INDEXTTS_USE_TORCH_COMPILE}, rules={len(pronunciation.BUILTIN_POLYPHONE_RULES)}"
        )
        for b in db.list_books():
            audit = db.audit_book_characters(b["book_id"])
            if audit["total_issues"] == 0:
                print(
                    f"[OK]   Char DB audit : {b['title']} "
                    f"({audit['total_chars']} chars, 0 issues)"
                )
            else:
                print(
                    f"[WARN] Char DB audit : {b['title']} has {audit['total_issues']} issue(s) "
                    f"(hijack={len(audit['canonical_hijacks'])}, shared={len(audit['shared_aliases'])}, "
                    f"junk={len(audit['junk_or_generic_aliases'])}, gender={len(audit['gender_contradictions'])}, "
                    f"age={len(audit['age_contradictions'])})"
                )
                warnings += 1
    except Exception as e:
        print(f"[FAIL] Studio import/DB error: {e}")
        failures += 1

    # 5. GPU check
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.check_output(
                [smi, "--query-gpu=name,memory.used,memory.free,memory.total", "--format=csv,noheader"],
                text=True,
                timeout=5,
            ).strip()
            print(f"[OK]   NVIDIA GPU    : {out}")
        except Exception as e:
            print(f"[WARN] nvidia-smi error: {e}")
            warnings += 1
    else:
        print("[WARN] nvidia-smi not found.")
        warnings += 1

    print("============================================================")
    if failures == 0:
        print(f"RESULT: PASS (0 failures, {warnings} warnings)")
        return 0
    print(f"RESULT: FAIL ({failures} failures, {warnings} warnings)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
