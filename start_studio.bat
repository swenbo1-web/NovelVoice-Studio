@echo off
chcp 65001 >nul
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "HF_HOME=%ROOT%\.cache\hf"
set "UV_CACHE_DIR=%ROOT%\.cache\uv"
set "UV_PYTHON_INSTALL_DIR=%ROOT%\.cache\uv-python"
set "TORCHINDUCTOR_CACHE_DIR=%ROOT%\.cache\torch_inductor"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONPATH=%ROOT%"
if not exist "%ROOT%\env_config.json" (
    echo [ERROR] Missing env_config.json. Run scripts\setup_windows.ps1 or copy env_config.example.json first.
    pause
    exit /b 1
)
start "" "http://127.0.0.1:7860"
"%ROOT%\envs\app-venv\Scripts\python.exe" -m studio.server
pause
