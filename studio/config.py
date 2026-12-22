"""Configuration & shared constants for NovelVoice Studio."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_CONFIG_PATH = Path(os.environ.get("NOVELVOICE_CONFIG") or (BASE_DIR / "env_config.json"))
if not ENV_CONFIG_PATH.is_file():
    raise FileNotFoundError(
        f"Missing configuration file: {ENV_CONFIG_PATH}\n"
        f"Run 'scripts\\setup_windows.ps1' or copy 'env_config.example.json' to 'env_config.json' first."
    )
with open(ENV_CONFIG_PATH, "r", encoding="utf-8") as f:
    ENV_CFG = json.load(f)

ROOT_DIR = Path(ENV_CFG.get("root_dir") or BASE_DIR)
STUDIO_DIR = ROOT_DIR / "studio"
STUDIO_DB = STUDIO_DIR / "studio.db"
PROJECTS_DIR = ROOT_DIR / "projects"
EXPORTS_DIR = ROOT_DIR / "exports"
STATIC_DIR = STUDIO_DIR / "static"
EMO_BANK_DIR = STUDIO_DIR / "emo_bank"
METRICS_DIR = STUDIO_DIR / "metrics"
VOICE_LIBRARY_DIR = ROOT_DIR / "voice_library"

for _d in (STUDIO_DIR, PROJECTS_DIR, EXPORTS_DIR, STATIC_DIR, EMO_BANK_DIR, METRICS_DIR, VOICE_LIBRARY_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Ensure caches stay under the configured workspace/SSD root
for _k, _v in ENV_CFG.get("env_vars", {}).items():
    os.environ.setdefault(_k, _v)

APP_PYTHON = ENV_CFG["python_envs"]["app_venv"]
QWENTTS_PYTHON = ENV_CFG["python_envs"]["qwentts_venv"]
INDEXTTS_PYTHON = ENV_CFG["python_envs"]["indextts_venv"]
INDEX_TTS_REPO = ENV_CFG["repos"]["index_tts"]

FFMPEG = ENV_CFG["tools"]["ffmpeg"]
FFPROBE = ENV_CFG["tools"]["ffprobe"]
STRATA_BIN = ENV_CFG["tools"]["strata"]

STRATA_PRESET = ENV_CFG["strata_server"]["preset_name"]
STRATA_BASE_URL = ENV_CFG["strata_server"]["base_url"]
STRATA_MODEL_DIR = ENV_CFG["models"]["llm_strata_dir"]
QWENTTS_MODEL_DIR = ENV_CFG["models"]["qwen3_tts_voicedesign_dir"]
INDEXTTS2_MODEL_DIR = ENV_CFG["models"]["indextts2_dir"]
INDEXTTS25_MODEL_DIR = ENV_CFG["models"].get("indextts25_dir", str(ROOT_DIR / "models" / "indextts25"))

_ITTS_RT = ENV_CFG.get("indextts_runtime", {})
INDEXTTS_VERSION = str(_ITTS_RT.get("version", "2.5"))
INDEXTTS_USE_ACCEL = bool(_ITTS_RT.get("use_accel", False))
INDEXTTS_USE_TORCH_COMPILE = bool(_ITTS_RT.get("use_torch_compile", True))
INDEXTTS_TORCH_COMPILE_MIN_SEGMENTS = int(_ITTS_RT.get("torch_compile_min_segments", 40))
INDEXTTS_USE_EMO_BANK = bool(_ITTS_RT.get("use_emo_bank", False))
INDEXTTS_USE_QWEN_EMO = bool(_ITTS_RT.get("use_qwen_emo", False))
INDEXTTS_QWEN_EMO_DIALOGUE_SCALE = float(_ITTS_RT.get("qwen_emo_dialogue_scale", 0.58))
INDEXTTS_QWEN_EMO_NARRATOR_SCALE = float(_ITTS_RT.get("qwen_emo_narrator_scale", 0.32))
INDEXTTS_TEMPERATURE = float(_ITTS_RT.get("temperature", 0.66))
INDEXTTS_TOP_P = float(_ITTS_RT.get("top_p", 0.76))
INDEXTTS_TOP_K = int(_ITTS_RT.get("top_k", 25))
INDEXTTS_REPETITION_PENALTY = float(_ITTS_RT.get("repetition_penalty", 8.0))
INDEXTTS_NUM_BEAMS = int(_ITTS_RT.get("num_beams", 3))
INDEXTTS_EMO_GAIN = max(0.5, min(1.35, float(_ITTS_RT.get("emo_gain", 1.0))))
INDEXTTS_BATCH_SIZE = max(1, min(8, int(_ITTS_RT.get("batch_size", 8))))
INDEXTTS_CFM_CHUNK_SIZE = max(1, min(8, int(_ITTS_RT.get("cfm_chunk_size", 4))))
INDEXTTS_CHAPTER_WINDOW = max(1, min(20, int(_ITTS_RT.get("chapter_window", 12))))
INDEXTTS_KV_GRAPH_CAP = max(256, min(1536, int(_ITTS_RT.get("kv_graph_cap", 512))))
INDEXTTS_S2MEL_MAX_REF_SEC = max(0.0, min(15.0, float(_ITTS_RT.get("s2mel_max_ref_sec", 7.5))))
INDEXTTS_BIGVGAN_COMPILE = bool(_ITTS_RT.get("bigvgan_compile", True))
INDEXTTS_MAX_BATCH_CHARS = int(_ITTS_RT.get("max_batch_chars", 95))
INDEXTTS_MAX_LEN_RATIO = float(_ITTS_RT.get("max_len_ratio", 1.35))
INDEXTTS_KV_CACHE_OPT = bool(_ITTS_RT.get("kv_cache_opt", True))
INDEXTTS_CUDA_GRAPH = bool(_ITTS_RT.get("cuda_graph", True))
INDEXTTS_CHUNK_FLATTENING = bool(_ITTS_RT.get("chunk_flattening", True))
INDEXTTS_CROSS_SPEAKER_GPT = bool(_ITTS_RT.get("cross_speaker_gpt", True))
INDEXTTS_S2MEL_BF16 = bool(_ITTS_RT.get("s2mel_bf16", True))
INDEXTTS_TF32 = bool(_ITTS_RT.get("tf32", True))
MONOLOGUE_REVERB_ENABLED = False
CAMPPLUS_CKPT = str(Path(INDEXTTS2_MODEL_DIR) / "hf_cache" / "campplus_cn_common.bin")

# Default voice description (calm, understated urban male, zero announcer tone)
DEFAULT_NARRATOR_VOICE_DESC = (
    "一位34岁左右沉静平淡的现代都市男性，中低音区干净稳重、语调平直克制、情绪起伏很少，语速平稳均匀、气息平顺，像安静客观地讲一段日常故事，不拿腔不刻意加重音，彻底拒绝播音腔、电台主持感和朗诵腔。"
)

# Audio post-processing constants
TARGET_SR = 24000
AAC_BITRATE = "96k"
SAME_SPEAKER_PAUSE_MS = 150
CHANGE_SPEAKER_PAUSE_MS = 300
PARAGRAPH_PAUSE_MS = 550
SCENE_CHANGE_PAUSE_MS = 1100
TITLE_PAUSE_MS = 900

# Global GPU mutual-exclusion lock (RTX 3060 12GB runs 1 engine at a time)
GPU_LOCK = threading.Lock()
