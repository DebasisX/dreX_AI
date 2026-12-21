@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM dreX_AI (DREX) - Windows One-Click Chat, Benchmark & Peak Mode Launcher
REM Usage:
REM   scripts\run\chat.bat                         -> Interactive Chat + /bench + /peak + /tune + /hw + /models
REM   scripts\run\chat.bat --bench                 -> One-shot pre-warmed TTFT + ITL benchmark
REM   scripts\run\chat.bat --model path\model.gguf -> Launch with a specific model
REM   scripts\run\chat.bat --hw-gpu --dtype q8_0   -> Select hardware mask & precision
REM   scripts\run\chat.bat --tune                  -> Re-run exhaustive hardware profiler first
REM   scripts\run\chat.bat --rebuild               -> Force CMake Release rebuild of drex_lib & drex_cli
REM ============================================================================

call "%~dp0..\lib\common.bat"
cd /d "%ROOT_DIR%"

if "%DREX_BUILD_DIR%"=="" (
    set "BUILD_DIR=%ROOT_DIR%\build"
) else (
    set "BUILD_DIR=%DREX_BUILD_DIR%"
)
set "PROFILE=%DREX_PROFILE%"
set "MODE=chat"
set "FORCE_BUILD=0"
set "FORCE_TUNE=0"
set "EXTRA_ARGS="

:parse_args
if "%~1"=="" goto done_args
if /I "%~1"=="--bench" (
    set "MODE=bench"
    shift
    goto parse_args
)
if /I "%~1"=="--rebuild" (
    set "FORCE_BUILD=1"
    shift
    goto parse_args
)
if /I "%~1"=="--tune" (
    set "FORCE_TUNE=1"
    shift
    goto parse_args
)
set "EXTRA_ARGS=%EXTRA_ARGS% "%~1""
shift
goto parse_args
:done_args

set "CLI_EXE=%BUILD_DIR%\drex_cli.exe"

if "%FORCE_TUNE%"=="1" (
    call "%ROOT_DIR%\scripts\build\profile.bat"
    if errorlevel 1 exit /b 1
    set "FORCE_BUILD=1"
) else if not exist "%PROFILE%" (
    call "%ROOT_DIR%\scripts\build\profile.bat"
    if errorlevel 1 exit /b 1
    set "FORCE_BUILD=1"
)

if not exist "%CLI_EXE%" set "FORCE_BUILD=1"
if "%FORCE_BUILD%"=="1" (
    call "%ROOT_DIR%\scripts\build\build_lib.bat"
    if errorlevel 1 exit /b 1
)

echo.
"%CLI_EXE%" --mode %MODE% --profile "%PROFILE%" %EXTRA_ARGS%
set "CLI_ERR=%errorlevel%"
endlocal & exit /b %CLI_ERR%
