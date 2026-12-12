@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM dreX_AI (DREX v4.0) ? Windows One-Click Chat, Benchmark & Peak Mode Launcher
REM Usage:
REM   chat_win.bat                         -> Interactive Chat + /bench + /peak + /tune + /models
REM   chat_win.bat --bench                 -> One-shot pre-warmed TTFT + ITL benchmark
REM   chat_win.bat --model path\model.gguf -> Launch with a specific model
REM   chat_win.bat --tune                  -> Re-run hardware profiler (CPU+GPU+NPU) first
REM   chat_win.bat --rebuild               -> Force CMake Release rebuild of drex_probe & drex_cli
REM ============================================================================

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
cd /d "%ROOT_DIR%"

if "%DREX_BUILD_DIR%"=="" (
    set "BUILD_DIR=%ROOT_DIR%\build"
) else (
    set "BUILD_DIR=%DREX_BUILD_DIR%"
)
set "PROFILE=%ROOT_DIR%\drex_hw_profile.json"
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
set "EXTRA_ARGS=%EXTRA_ARGS% %1"
shift
goto parse_args
:done_args

set "PROBE_EXE=%BUILD_DIR%\drex_probe.exe"
set "CLI_EXE=%BUILD_DIR%\drex_cli.exe"

REM 1. Configure & build drex_probe + drex_cli if missing or --rebuild requested
if not exist "%CLI_EXE%" set "FORCE_BUILD=1"
if not exist "%PROBE_EXE%" set "FORCE_BUILD=1"

if "%FORCE_BUILD%"=="1" (
    echo [dreX_AI] Configuring and building DREX v4.0 CLI ^& Profiler ^(Release^)...
    if not exist "%BUILD_DIR%\CMakeCache.txt" (
        cmake -S "%ROOT_DIR%" -B "%BUILD_DIR%" -DCMAKE_BUILD_TYPE=Release -DDREX_BUILD_TOOLS=ON
        if errorlevel 1 (
            echo [dreX_AI] ERROR: CMake configure failed. Run .\machine_setup.bat to check/install required build tools.
            exit /b 1
        )
    )
    cmake --build "%BUILD_DIR%" --config Release --target drex_probe drex_cli
    if errorlevel 1 (
        echo [dreX_AI] ERROR: Build failed.
        exit /b 1
    )
)

REM 2. Auto-profile hardware (CPU + OpenCL / Vulkan / DirectML / CUDA) if profile missing or --tune requested
if not exist "%PROFILE%" set "FORCE_TUNE=1"
if not exist "%BUILD_DIR%\generated\drex_compiled_config.hpp" set "FORCE_TUNE=1"
if "%FORCE_TUNE%"=="1" (
    echo [dreX_AI] Profiling CPU + GPU + NPU hardware ^(drex_probe^)...
    if not exist "%BUILD_DIR%\generated" mkdir "%BUILD_DIR%\generated"
    "%PROBE_EXE%" --output "%PROFILE%" --emit-header "%BUILD_DIR%\generated\drex_compiled_config.hpp"
    if errorlevel 1 (
        echo [dreX_AI] WARNING: Hardware probe returned non-zero; continuing with live probe fallback.
    ) else (
        echo [dreX_AI] Re-building CLI with Auto-ISA + compiled hardware profile...
        cmake -S "%ROOT_DIR%" -B "%BUILD_DIR%" -DCMAKE_BUILD_TYPE=Release >nul
        cmake --build "%BUILD_DIR%" --config Release --target drex_cli
    )
)

REM 3. Launch DREX v4.0 Interactive Chat / Benchmark TUI
echo.
"%CLI_EXE%" --mode %MODE% --profile "%PROFILE%" %EXTRA_ARGS%
endlocal
