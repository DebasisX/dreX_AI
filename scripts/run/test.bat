@echo off
setlocal enabledelayedexpansion
REM Build everything, then run CTest. ctest options pass through, e.g.:
REM   scripts\run\test.bat -L core        (labels: core, models, hardware, device, python, <stage>)
REM The full device-profile runner (python\tests\run_all.py) needs Linux, macOS or WSL.

call "%~dp0..\lib\common.bat"
cd /d "%ROOT_DIR%"

call "%ROOT_DIR%\scripts\build\build.bat"
if !errorlevel! neq 0 exit /b 1
ctest --test-dir "%DREX_BUILD_DIR%" -C Release --output-on-failure %*
set "ERR=%errorlevel%"
endlocal & exit /b %ERR%
