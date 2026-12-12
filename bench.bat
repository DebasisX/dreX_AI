@echo off
setlocal enabledelayedexpansion

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
if "%DREX_BUILD_DIR%"=="" set "DREX_BUILD_DIR=%ROOT_DIR%\build"
set "DREX_DLL=%ROOT_DIR%\lib\drex_v3.dll"

if not exist "%DREX_DLL%" (
    echo [DREX v3 Bench] Building drex_v3.dll first...
    call "%ROOT_DIR%\build.bat" shared
    if errorlevel 1 exit /b !errorlevel!
)
if "%DREX_REBUILD%"=="1" (
    call "%ROOT_DIR%\build.bat" shared
    if errorlevel 1 exit /b !errorlevel!
)

set "PY_EXE=python"
if exist "%ROOT_DIR%\env\Scripts\python.exe" set "PY_EXE=%ROOT_DIR%\env\Scripts\python.exe"

set "TARGET=%~1"
if "%TARGET%"=="" set "TARGET=all"

"%PY_EXE%" "%ROOT_DIR%\scripts\bench_models.py" --model "%TARGET%" --lib "%DREX_DLL%" --profile "%ROOT_DIR%\drex_hw_profile.json"
exit /b %errorlevel%
