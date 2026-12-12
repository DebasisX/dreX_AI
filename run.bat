@echo off
setlocal enabledelayedexpansion

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
if "%DREX_BUILD_DIR%"=="" set "DREX_BUILD_DIR=%ROOT_DIR%\build-intel"

if "%~1"=="" (
    echo Usage: run.bat ^<model-name-or-path^> [extra drex_cli args...]
    echo   Examples:
    echo     set DREX_DTYPE=q8_0 ^& set DREX_PACK_B=1 ^& run.bat qwen2.5-0.5b --prompt "Hello"
    echo     run.bat qwen3-moe --batch 2 --max-tokens 16
    exit /b 1
)

set "MODEL_ARG=%~1"
shift

rem Initialize default environment variables if unset
if "%DREX_DTYPE%"=="" set "DREX_DTYPE=auto"
if "%DREX_PACK_B%"=="" set "DREX_PACK_B=0"
if "%DREX_NO_SLEEP%"=="" set "DREX_NO_SLEEP=1"
if "%DREX_BATCH_SIZE%"=="" set "DREX_BATCH_SIZE=1"
if "%DREX_ISA%"=="" set "DREX_ISA=auto"

echo ============================================================================
echo [DREX v3 Run] Phase 1/4: Hardware Profiling ^& Compile-Time Config Init
echo   DREX_DTYPE=%DREX_DTYPE% ^| DREX_PACK_B=%DREX_PACK_B% ^| DREX_BATCH_SIZE=%DREX_BATCH_SIZE% ^| DREX_NO_SLEEP=%DREX_NO_SLEEP% ^| DREX_ISA=%DREX_ISA%
echo ============================================================================

rem Always re-emit compile-time header reflecting current hardware + DREX_* env vars
set "DREX_REPROFILE=1"
if not "%DREX_FULL_PROBE%"=="1" set "DREX_QUICK_PROBE=1"
call "%ROOT_DIR%\build.bat" probe
if errorlevel 1 exit /b !errorlevel!

echo [DREX v3 Run] Phase 2/4: Compiling specialized shared lib ^& drex_cli binary...
set "DREX_REPROFILE=0"
call "%ROOT_DIR%\build.bat" all
if errorlevel 1 exit /b !errorlevel!

rem Resolve friendly model aliases or auto-generate compact synthetic checkpoint if needed
set "MODEL_PATH=%MODEL_ARG%"
if /I "%MODEL_ARG%"=="qwen2.5-0.5b" set "MODEL_PATH=%ROOT_DIR%\Qwen2.5-0.5B-Instruct"
if /I "%MODEL_ARG%"=="qwen-image-2.1" set "MODEL_PATH=%ROOT_DIR%\Qwen-Image-2.1"

if not exist "%MODEL_PATH%" (
    set "PY_EXE=python"
    if exist "%ROOT_DIR%\env\Scripts\python.exe" set "PY_EXE=%ROOT_DIR%\env\Scripts\python.exe"
    set "SYNTH_ROOT=%DREX_BUILD_DIR%\synth_models"
    if not exist "!SYNTH_ROOT!\%MODEL_ARG%" (
        echo [DREX v3 Run] Model path not found locally; generating synthetic checkpoint for "%MODEL_ARG%"...
        "!PY_EXE!" "%ROOT_DIR%\scripts\synth_models.py" --model "%MODEL_ARG%" --out-dir "!SYNTH_ROOT!"
        if errorlevel 1 exit /b !errorlevel!
    )
    set "MODEL_PATH=!SYNTH_ROOT!\%MODEL_ARG%"
)

rem Collect remaining CLI arguments
set "EXTRA_ARGS="
:collect_args
if "%~1"=="" goto done_args
set "EXTRA_ARGS=!EXTRA_ARGS! "%~1""
shift
goto collect_args
:done_args

echo [DREX v3 Run] Phase 3/4 ^& 4/4: Executing "%MODEL_PATH%"...
"%DREX_BUILD_DIR%\drex_cli.exe" --model "%MODEL_PATH%" --profile "%ROOT_DIR%\drex_hw_profile.json" !EXTRA_ARGS!
exit /b %errorlevel%
