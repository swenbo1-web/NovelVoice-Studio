<#
.SYNOPSIS
    NovelVoice Studio - One-Click Windows Environment Setup Script (PowerShell 5.1+)
.DESCRIPTION
    Sets up isolated Python virtual environments (app-venv, qwentts-venv, repos/index-tts),
    optionally downloads open TTS model weights (Qwen3-TTS-1.7B-VoiceDesign & IndexTTS-2.5),
    generates env_config.json with absolute paths for this machine, and runs scripts/doctor.py.
.EXAMPLE
    .\scripts\setup_windows.ps1
    .\scripts\setup_windows.ps1 -SkipModels
#>
[CmdletBinding()]
param(
    [string]$RootDir = "",
    [switch]$SkipModels,
    [switch]$SkipIndexTTS,
    [switch]$OverwriteConfig
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($RootDir)) {
    $RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
}
$RootDir = $RootDir.TrimEnd('\')

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " NovelVoice Studio - Windows One-Click Setup" -ForegroundColor Cyan
Write-Host " RootDir: $RootDir" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

function Find-Tool([string]$name, [string[]]$fallbacks = @()) {
    $cmd = Get-Command $name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($p in $fallbacks) {
        if (Test-Path $p) { return $p }
    }
    return ""
}

$uvBin = Find-Tool "uv" @("$env:USERPROFILE\.local\bin\uv.exe", "$env:LOCALAPPDATA\Microsoft\WinGet\Links\uv.exe")
$gitBin = Find-Tool "git"
$ffmpegBin = Find-Tool "ffmpeg" @("$RootDir\tools\ffmpeg\bin\ffmpeg.exe")
$ffprobeBin = Find-Tool "ffprobe" @("$RootDir\tools\ffmpeg\bin\ffprobe.exe")
$strataBin = Find-Tool "strata" @("$env:LOCALAPPDATA\Strata\terminal\current\bin\strata.cmd")

if (-not $uvBin) {
    throw "Missing required tool 'uv'. Install via: winget install --id=astral-sh.uv -e"
}
if (-not $gitBin) {
    throw "Missing required tool 'git'. Install via: winget install --id=Git.Git -e"
}

Write-Host "[OK] uv:     $uvBin" -ForegroundColor Green
Write-Host "[OK] git:    $gitBin" -ForegroundColor Green
if ($ffmpegBin) { Write-Host "[OK] ffmpeg: $ffmpegBin" -ForegroundColor Green } else { Write-Warning "ffmpeg not found in PATH or tools\ffmpeg\bin. Install FFmpeg before audio assembly." }
if ($strataBin) { Write-Host "[OK] strata: $strataBin" -ForegroundColor Green } else { Write-Warning "strata not found. Install Strata to run Qwen4-35B-A3B-Unbound locally." }

$nvidiaSmi = Find-Tool "nvidia-smi"
if ($nvidiaSmi) {
    $gpuInfo = & $nvidiaSmi --query-gpu=name,memory.total --format=csv,noheader 2>$null
    Write-Host "[OK] GPU:    $gpuInfo" -ForegroundColor Green
} else {
    Write-Warning "nvidia-smi not found. A 12 GB+ NVIDIA CUDA GPU is recommended."
}

# Keep all caches inside $RootDir\.cache
$env:UV_CACHE_DIR = "$RootDir\.cache\uv"
$env:UV_PYTHON_INSTALL_DIR = "$RootDir\.cache\uv-python"
$env:HF_HOME = "$RootDir\.cache\hf"
$env:TORCHINDUCTOR_CACHE_DIR = "$RootDir\.cache\torch_inductor"

foreach ($d in @(".cache\uv", ".cache\uv-python", ".cache\hf", ".cache\torch_inductor", "envs", "models", "repos", "projects", "exports", "voice_library")) {
    $full = Join-Path $RootDir $d
    if (-not (Test-Path $full)) { New-Item -ItemType Directory -Path $full -Force | Out-Null }
}

# 1. Studio Orchestrator venv (app-venv)
$appVenv = Join-Path $RootDir "envs\app-venv"
$appPy = Join-Path $appVenv "Scripts\python.exe"
if (-not (Test-Path $appPy)) {
    Write-Host "`n[1/4] Creating envs\app-venv (Python 3.12)..." -ForegroundColor Yellow
    & $uvBin venv $appVenv --python 3.12
    if ($LASTEXITCODE -ne 0) { throw "Failed to create app-venv" }
}
Write-Host "[1/4] Installing Studio dependencies into app-venv..." -ForegroundColor Yellow
& $uvBin pip install --python $appPy -r (Join-Path $RootDir "requirements-studio.txt")
if ($LASTEXITCODE -ne 0) { throw "Failed to install requirements-studio.txt" }

# 2. VoiceDesign venv (qwentts-venv)
$qwenVenv = Join-Path $RootDir "envs\qwentts-venv"
$qwenPy = Join-Path $qwenVenv "Scripts\python.exe"
if (-not (Test-Path $qwenPy)) {
    Write-Host "`n[2/4] Creating envs\qwentts-venv (Python 3.12 + PyTorch cu128 + qwen-tts)..." -ForegroundColor Yellow
    & $uvBin venv $qwenVenv --python 3.12
    if ($LASTEXITCODE -ne 0) { throw "Failed to create qwentts-venv" }
    & $uvBin pip install --python $qwenPy torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE -ne 0) { throw "Failed to install PyTorch cu128 in qwentts-venv" }
    & $uvBin pip install --python $qwenPy qwen-tts librosa soundfile
    if ($LASTEXITCODE -ne 0) { throw "Failed to install qwen-tts in qwentts-venv" }
} else {
    Write-Host "[2/4] envs\qwentts-venv already exists, skipping creation." -ForegroundColor Green
}

# 3. IndexTTS-2.5 repo & venv
$indexRepo = Join-Path $RootDir "repos\index-tts"
if (-not $SkipIndexTTS) {
    if (-not (Test-Path (Join-Path $indexRepo ".git"))) {
        Write-Host "`n[3/4] Cloning index-tts repository..." -ForegroundColor Yellow
        & $gitBin clone https://github.com/index-tts/index-tts.git $indexRepo
        if ($LASTEXITCODE -ne 0) { throw "Failed to clone index-tts" }
    }
    $indexPy = Join-Path $indexRepo ".venv\Scripts\python.exe"
    if (-not (Test-Path $indexPy)) {
        Write-Host "[3/4] Syncing index-tts dependencies via uv..." -ForegroundColor Yellow
        Push-Location $indexRepo
        try {
            & $uvBin sync --extra webui
            if ($LASTEXITCODE -ne 0) { throw "uv sync failed in repos\index-tts" }
        } finally {
            Pop-Location
        }
        & $uvBin pip install --python $indexPy pypinyin pypinyin-dict
        if ($LASTEXITCODE -ne 0) { throw "Failed to install pypinyin into index-tts venv" }
    } else {
        Write-Host "[3/4] repos\index-tts\.venv already exists, ensuring pypinyin is installed..." -ForegroundColor Green
        & $uvBin pip install --python $indexPy pypinyin pypinyin-dict
    }
} else {
    Write-Host "[3/4] Skipping IndexTTS repo setup (-SkipIndexTTS)." -ForegroundColor DarkGray
}

# 4. Download open TTS weights
$vdDir = Join-Path $RootDir "models\qwen3-tts-vd"
$itts25Dir = Join-Path $RootDir "models\indextts25"
if (-not $SkipModels) {
    Write-Host "`n[4/4] Checking/downloading open TTS models via HuggingFace Hub..." -ForegroundColor Yellow
    $dlScript = @"
from huggingface_hub import snapshot_download
import os
os.makedirs(r'$vdDir', exist_ok=True)
os.makedirs(r'$itts25Dir', exist_ok=True)
if not os.path.isfile(os.path.join(r'$vdDir', 'config.json')):
    print('Downloading Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign...')
    snapshot_download('Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign', local_dir=r'$vdDir')
if not os.path.isfile(os.path.join(r'$itts25Dir', 'gpt.pth')):
    print('Downloading IndexTeam/IndexTTS-2.5...')
    snapshot_download('IndexTeam/IndexTTS-2.5', local_dir=r'$itts25Dir')
print('Model download check complete.')
"@
    $dlScript | & $appPy -
    if ($LASTEXITCODE -ne 0) { throw "Model download failed" }
} else {
    Write-Host "[4/4] Skipping model download (-SkipModels)." -ForegroundColor DarkGray
}

# Generate env_config.json if missing or -OverwriteConfig
$cfgPath = Join-Path $RootDir "env_config.json"
if ($OverwriteConfig -or -not (Test-Path $cfgPath)) {
    Write-Host "`nGenerating $cfgPath ..." -ForegroundColor Yellow
    $cfgObj = [ordered]@{
        root_dir = $RootDir
        env_vars = [ordered]@{
            UV_CACHE_DIR = "$RootDir\.cache\uv"
            UV_PYTHON_INSTALL_DIR = "$RootDir\.cache\uv-python"
            HF_HOME = "$RootDir\.cache\hf"
            TORCHINDUCTOR_CACHE_DIR = "$RootDir\.cache\torch_inductor"
        }
        tools = [ordered]@{
            uv = $uvBin
            strata = $(if ($strataBin) { $strataBin } else { "strata" })
            ffmpeg = $(if ($ffmpegBin) { $ffmpegBin } else { "ffmpeg" })
            ffprobe = $(if ($ffprobeBin) { $ffprobeBin } else { "ffprobe" })
        }
        python_envs = [ordered]@{
            app_venv = "$RootDir\envs\app-venv\Scripts\python.exe"
            qwentts_venv = "$RootDir\envs\qwentts-venv\Scripts\python.exe"
            indextts_venv = "$RootDir\repos\index-tts\.venv\Scripts\python.exe"
        }
        repos = [ordered]@{
            index_tts = "$RootDir\repos\index-tts"
        }
        models = [ordered]@{
            llm_strata_dir = "$RootDir\models\llm\qwen4-unbound-strata"
            llm_repo = "nokeepai/Qwen4-35B-A3B-Unbound-Strata"
            qwen3_tts_voicedesign_dir = $vdDir
            qwen3_tts_voicedesign_repo = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
            indextts2_dir = "$RootDir\models\indextts2"
            indextts25_dir = $itts25Dir
            indextts25_repo = "IndexTeam/IndexTTS-2.5"
        }
        indextts_runtime = [ordered]@{
            version = "2.5"
            use_accel = $false
            use_torch_compile = $true
            use_emo_bank = $false
            use_qwen_emo = $false
            torch_compile_min_segments = 40
            temperature = 0.66
            top_p = 0.76
            top_k = 25
            repetition_penalty = 8.0
            num_beams = 3
            emo_gain = 1.0
            batch_size = 8
            cfm_chunk_size = 4
            chapter_window = 12
            kv_graph_cap = 512
            s2mel_max_ref_sec = 7.5
            bigvgan_compile = $true
            max_batch_chars = 95
            max_len_ratio = 1.35
            kv_cache_opt = $true
            cuda_graph = $true
            chunk_flattening = $true
            cross_speaker_gpt = $true
            s2mel_bf16 = $true
            tf32 = $true
        }
        strata_server = [ordered]@{
            preset_name = "qwen4-unbound-16k"
            base_url = "http://127.0.0.1:8080/v1"
            model_id = "qwen4-35b-a3b-custom-qwen4-35b-a3b-unbound-compact"
        }
    }
    $cfgObj | ConvertTo-Json -Depth 6 | Set-Content -Path $cfgPath -Encoding UTF8
    Write-Host "[OK] Wrote $cfgPath" -ForegroundColor Green
} else {
    Write-Host "`n[OK] Keeping existing $cfgPath (pass -OverwriteConfig to regenerate)." -ForegroundColor Green
}

Write-Host "`nRunning environment health check (scripts\doctor.py)..." -ForegroundColor Cyan
& $appPy (Join-Path $RootDir "scripts\doctor.py")
Write-Host "`nSetup complete! Launch NovelVoice Studio via: .\start_studio.bat" -ForegroundColor Green
