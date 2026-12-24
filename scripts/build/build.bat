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

if /I "%ACTION%"=="portable" goto portable

call "%ROOT_DIR%\scripts\build\build_lib.bat"
if !errorlevel! neq 0 exit /b 1

call "%WIN_ENV%"

"%CMAKE_EXE%" --build "%DREX_BUILD_DIR%" --config Release --parallel
if !errorlevel! neq 0 exit /b 1
exit /b 0

REM One folder (build-portable\dist) for every x86-64 CPU with AVX2. Needs no profile.
REM Fewer levels build faster: set DREX_LEVELS=avx2
:portable
call "%WIN_ENV%"
set "PORTABLE_DIR=%ROOT_DIR%\build-portable"
set "LEVEL_ARGS="
if defined DREX_LEVELS set LEVEL_ARGS="-DDREX_LEVELS=%DREX_LEVELS%"
"%CMAKE_EXE%" -S "%ROOT_DIR%" -B "%PORTABLE_DIR%" %CMAKE_GEN_ARGS% -DCMAKE_BUILD_TYPE=Release -DDREX_PORTABLE=ON !LEVEL_ARGS!
if !errorlevel! neq 0 exit /b 1
"%CMAKE_EXE%" --build "%PORTABLE_DIR%" --config Release --parallel
if !errorlevel! neq 0 exit /b 1
echo [DREX Portable] Ready: copy the whole folder %PORTABLE_DIR%\dist
exit /b 0
