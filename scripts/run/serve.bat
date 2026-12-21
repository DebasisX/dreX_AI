@echo off
setlocal enabledelayedexpansion
REM OpenAI-compatible HTTP server (drex_serve.exe). Builds it on first use.
REM   scripts\run\serve.bat --model path\model.gguf [--host 0.0.0.0] [--port 8000]

call "%~dp0..\lib\common.bat"
cd /d "%ROOT_DIR%"

set "SERVE_EXE=%DREX_BUILD_DIR%\drex_serve.exe"
set "NEED_BUILD=0"
if not exist "%SERVE_EXE%" set "NEED_BUILD=1"
if "%DREX_REBUILD%"=="1" set "NEED_BUILD=1"
if "%NEED_BUILD%"=="1" (
    call "%ROOT_DIR%\scripts\build\build_lib.bat"
    if !errorlevel! neq 0 exit /b 1
    call "%WIN_ENV%"
    "!CMAKE_EXE!" --build "%DREX_BUILD_DIR%" --config Release --target drex_serve --parallel
    if !errorlevel! neq 0 exit /b 1
)
"%SERVE_EXE%" --profile "%DREX_PROFILE%" %*
set "ERR=%errorlevel%"
endlocal & exit /b %ERR%
