@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo The project environment is missing. Open README.md for setup steps.
    pause
    exit /b 1
)

start "RAG app server" /min ".venv\Scripts\python.exe" -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true
timeout /t 5 /nobreak >nul
start "" "http://localhost:8501/"
endlocal
