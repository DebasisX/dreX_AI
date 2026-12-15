@echo off
setlocal enabledelayedexpansion

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
cd /d "%ROOT_DIR%"

call "%ROOT_DIR%\scripts\win_env.bat" --check-only

if not exist "%ROOT_DIR%\lib\drex_lib.dll" (
    echo [DREX Bench] lib\drex_lib.dll not found; running build_lib.bat first...
    call "%ROOT_DIR%\build_lib.bat"
    if errorlevel 1 exit /b !errorlevel!
)

set "PY_EXE="
if exist "%ROOT_DIR%\env\Scripts\python.exe" set "PY_EXE=%ROOT_DIR%\env\Scripts\python.exe"
if "%PY_EXE%"=="" if exist "%ROOT_DIR%\.venv\Scripts\python.exe" set "PY_EXE=%ROOT_DIR%\.venv\Scripts\python.exe"
if "%PY_EXE%"=="" set "PY_EXE=python"

"%PY_EXE%" "%ROOT_DIR%\scripts\bench_vs_llamacpp.py" %*
set "ERR=%errorlevel%"
endlocal & exit /b %ERR%
