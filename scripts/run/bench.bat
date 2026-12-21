@echo off
setlocal enabledelayedexpansion
REM Benchmarks through drex_lib.dll (built on first use; DREX_REBUILD=1 forces a rebuild).
REM   scripts\run\bench.bat [python -m python.benchmarks run options]
REM       e.g. --model models\m.gguf --engines drex,llamacpp --input-sizes 128,512 --output-sizes 128 --batch-sizes 1,4
REM   scripts\run\bench.bat --smoke [model^|all] [smoke options]
REM Reports go to benchmarks\reports\<date>_<host>_<model>\ (see python\benchmarks\README.md).

call "%~dp0..\lib\common.bat"
cd /d "%ROOT_DIR%"

set "NEED_BUILD=0"
if not exist "%DREX_DLL%" set "NEED_BUILD=1"
if "%DREX_REBUILD%"=="1" set "NEED_BUILD=1"
if "%NEED_BUILD%"=="1" (
    call "%ROOT_DIR%\scripts\build\build_lib.bat"
    if !errorlevel! neq 0 exit /b 1
)
set "DREX_SHARED_LIB=%DREX_DLL%"

if /I "%~1"=="--smoke" goto smoke
"%PY_EXE%" -m python.benchmarks run --lib "%DREX_DLL%" --profile "%DREX_PROFILE%" %*
set "ERR=%errorlevel%"
endlocal & exit /b %ERR%

:smoke
shift
set "BENCH_ARGS=--model all"
if "%~1"=="" goto run_smoke
set "FIRST_ARG=%~1"
if "!FIRST_ARG:~0,1!"=="-" goto collect_args
set "BENCH_ARGS=--model "%~1""
shift
:collect_args
if "%~1"=="" goto run_smoke
set "BENCH_ARGS=!BENCH_ARGS! "%~1""
shift
goto collect_args
:run_smoke
"%PY_EXE%" -m python.benchmarks.smoke !BENCH_ARGS! --lib "%DREX_DLL%" --profile "%DREX_PROFILE%"
set "ERR=%errorlevel%"
endlocal & exit /b %ERR%
