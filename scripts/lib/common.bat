@echo off
REM Shared settings for scripts\*\*.bat. Call it from a script after setlocal:
REM   call "%~dp0..\lib\common.bat"
REM
REM Environment overrides (all optional):
REM   DREX_BUILD_DIR   CMake build directory            (default: <repo>\build)
REM   DREX_ISA         CPU ISA, or auto from the profile  (default: auto)
REM   DREX_PROFILE     hardware profile JSON            (default: <repo>\drex_hw_profile.json)

for %%I in ("%~dp0..\..") do set "ROOT_DIR=%%~fI"
if "%DREX_BUILD_DIR%"=="" set "DREX_BUILD_DIR=%ROOT_DIR%\build"
set "DREX_LIB_DIR=%ROOT_DIR%\lib"
set "DREX_DLL=%DREX_LIB_DIR%\drex_lib.dll"
if "%DREX_ISA%"=="" set "DREX_ISA=auto"
if "%DREX_PROFILE%"=="" set "DREX_PROFILE=%ROOT_DIR%\drex_hw_profile.json"
set "GEN_HDR=%DREX_BUILD_DIR%\generated\drex_compiled_config.hpp"
set "WIN_ENV=%ROOT_DIR%\scripts\setup\windows\win_env.bat"

set "PY_EXE="
if exist "%ROOT_DIR%\env\Scripts\python.exe" set "PY_EXE=%ROOT_DIR%\env\Scripts\python.exe"
if "%PY_EXE%"=="" if exist "%ROOT_DIR%\.venv\Scripts\python.exe" set "PY_EXE=%ROOT_DIR%\.venv\Scripts\python.exe"
if "%PY_EXE%"=="" set "PY_EXE=python"
exit /b 0
