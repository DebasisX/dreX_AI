@echo off
setlocal enabledelayedexpansion

call "%~dp0..\lib\common.bat"
set "ACTION=%~1"
if "%ACTION%"=="" set "ACTION=all"

if /I "%ACTION%"=="probe" (
    call "%ROOT_DIR%\scripts\build\profile.bat"
    exit /b !errorlevel!
)
if /I "%ACTION%"=="shared" (
    call "%ROOT_DIR%\scripts\build\build_lib.bat"
    exit /b !errorlevel!
)

call "%ROOT_DIR%\scripts\build\build_lib.bat"
if !errorlevel! neq 0 exit /b 1

call "%WIN_ENV%"

"%CMAKE_EXE%" --build "%DREX_BUILD_DIR%" --config Release --parallel
if !errorlevel! neq 0 exit /b 1
exit /b 0
