@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ======================================================
echo   Viet Story TTS - He thong doc truyen tieng Viet
echo   Online (Edge TTS) + Offline (Piper & VieNeu GPU)
echo ======================================================
echo.
if not exist ".venv\Scripts\python.exe" (
    echo [Loi] Chua thay moi truong .venv. Hay chay cai dat truoc.
    pause
    exit /b 1
)

echo Dang khoi dong may chu tai http://127.0.0.1:8765 ...
start "" http://127.0.0.1:8765
".venv\Scripts\python.exe" -m uvicorn app.server:app --host 127.0.0.1 --port 8765
pause
