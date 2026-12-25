@echo off
setlocal
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

if not exist "%ROOT%\app.py" (
    echo [ERROR] app.py not found in "%ROOT%".
    exit /b 1
)

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] python executable not found on PATH.
    exit /b 1
)

if exist "%ROOT%\runtime\packages" (
    set "PYTHONPATH=%ROOT%;%ROOT%\runtime\packages;%PYTHONPATH%"
    set "PYTHONNOUSERSITE=1"
    echo Using vendored offline runtime at "%ROOT%\runtime\packages".
) else (
    set "PYTHONPATH=%ROOT%;%PYTHONPATH%"
    echo Vendored runtime\packages not found; using active Python environment / site-packages.
)

python -c "import streamlit, soundfile, torch" >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Missing required Python packages. For a fresh install, run: pip install -r requirements.txt
    exit /b 1
)

set "OMP_NUM_THREADS=4"
set "MKL_NUM_THREADS=4"
set "STREAMLIT_GLOBAL_DEVELOPMENT_MODE=false"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
set "STREAMLIT_SERVER_ADDRESS=127.0.0.1"
set "STREAMLIT_SERVER_PORT=8501"
set "STREAMLIT_BROWSER_SERVER_ADDRESS=127.0.0.1"
set "STREAMLIT_BROWSER_SERVER_PORT=8501"
set "STREAMLIT_SERVER_MAX_UPLOAD_SIZE=20"
set "STREAMLIT_SERVER_FILE_WATCHER_TYPE=none"

echo Intended offline demo URL: http://127.0.0.1:8501
python -m streamlit run "%ROOT%\app.py" --global.developmentMode false --server.address 127.0.0.1 --server.port 8501 --browser.serverAddress 127.0.0.1 --browser.serverPort 8501 --server.maxUploadSize 20 --browser.gatherUsageStats false --server.fileWatcherType none
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo [ERROR] Streamlit exited with code %EXIT_CODE%.
    pause
)
endlocal & exit /b %EXIT_CODE%
