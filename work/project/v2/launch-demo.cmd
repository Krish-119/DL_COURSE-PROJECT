@echo off
setlocal
pushd "%~dp0.." || exit /b 1
set "PYTHON=python"
if exist "v2\.venv\Scripts\python.exe" set "PYTHON=v2\.venv\Scripts\python.exe"
if not "%PYTHON%"=="python" goto check
if not exist "runtime\packages\_cffi_backend.cp313-win_amd64.pyd" goto check
"%PYTHON%" -c "import sys, struct; sys.exit(sys.version_info[:2] != (3, 13) or struct.calcsize('P') != 8)" >nul 2>nul
if errorlevel 1 goto check
set "PYTHONPATH=%CD%\runtime\packages;%PYTHONPATH%"
set "PYTHONNOUSERSITE=1"
:check
"%PYTHON%" -c "import detector.inference" >nul 2>nul
if errorlevel 1 (
    echo Could not load the Python dependencies. See v2\README.md for installation.
    popd
    if "%~1"=="" pause
    exit /b 1
)
set "OMP_NUM_THREADS=4"
set "MKL_NUM_THREADS=4"
if "%~1"=="" (
    "%PYTHON%" -m v2.server --open-browser
) else (
    "%PYTHON%" -m v2.server %*
)
set "RESULT=%ERRORLEVEL%"
popd
if not "%RESULT%"=="0" if "%~1"=="" pause
exit /b %RESULT%
