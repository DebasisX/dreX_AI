@echo off
setlocal enabledelayedexpansion

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
if "%DREX_BUILD_DIR%"=="" set "DREX_BUILD_DIR=%ROOT_DIR%\build"
set "DREX_DLL=%ROOT_DIR%\lib\drex_lib.dll"

if not exist "%DREX_DLL%" (
    echo [DREX Bench] Building drex_lib.dll first...
    call "%ROOT_DIR%\build_lib.bat"
    if errorlevel 1 exit /b !errorlevel!
)
if "%DREX_REBUILD%"=="1" (
    call "%ROOT_DIR%\build_lib.bat"
    if errorlevel 1 exit /b !errorlevel!
)

set "PY_EXE=python"
if exist "%ROOT_DIR%\env\Scripts\python.exe" set "PY_EXE=%ROOT_DIR%\env\Scripts\python.exe"

set "BENCH_ARGS="
if "%~1"=="" (
    set "BENCH_ARGS=--model all"
    goto done_args
)
set "FIRST_ARG=%~1"
if "!FIRST_ARG:~0,1!"=="-" goto collect_args
set "BENCH_ARGS=--model "%~1""
shift
:collect_args
if "%~1"=="" goto done_args
set "BENCH_ARGS=!BENCH_ARGS! "%~1""
shift
goto collect_args
:done_args

"%PY_EXE%" "%ROOT_DIR%\scripts\bench_models.py" !BENCH_ARGS! --lib "%DREX_DLL%" --profile "%ROOT_DIR%\drex_hw_profile.json"
exit /b %errorlevel%
