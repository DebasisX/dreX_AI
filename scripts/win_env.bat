@echo off
REM ============================================================================
REM dreX_AI - Shared Windows Compiler & Environment Setup
REM
REM Discovers Visual Studio 2022/2026 (vcvars64.bat), Intel oneAPI (setvars.bat),
REM CMake, MinGW/MSYS2, and WinGet tools, updating the caller's environment.
REM Usage:
REM   call scripts\win_env.bat               -> Load MSVC/oneAPI & set tool vars
REM   call scripts\win_env.bat --check-only  -> Detect paths only (no vcvars call)
REM ============================================================================

set "WIN_ENV_CHECK_ONLY=0"
if /I "%~1"=="--check-only" set "WIN_ENV_CHECK_ONLY=1"

set "HAS_MSVC=0"
set "HAS_ONEAPI=0"
set "VCVARS_BAT="

for %%P in (
    "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
    "%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
    "%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
    "%ProgramFiles%\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
    "%ProgramFiles%\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
) do (
    if exist "%%~P" if not defined VCVARS_BAT set "VCVARS_BAT=%%~P"
)

if defined VCVARS_BAT (
    set "HAS_MSVC=1"
    if "%WIN_ENV_CHECK_ONLY%"=="0" call "%VCVARS_BAT%" >nul 2>&1
)

if exist "%ProgramFiles(x86)%\Intel\oneAPI\setvars.bat" (
    set "HAS_ONEAPI=1"
    if "%WIN_ENV_CHECK_ONLY%"=="0" call "%ProgramFiles(x86)%\Intel\oneAPI\setvars.bat" --force >nul 2>&1
)

if exist "%ProgramFiles%\CMake\bin" set "PATH=%ProgramFiles%\CMake\bin;%PATH%"
if exist "C:\mingw64\bin" set "PATH=C:\mingw64\bin;%PATH%"
if exist "C:\msys64\ucrt64\bin" set "PATH=C:\msys64\ucrt64\bin;%PATH%"
if exist "%LocalAppData%\Microsoft\WinGet\Links" set "PATH=%LocalAppData%\Microsoft\WinGet\Links;%PATH%"

set "CMAKE_EXE=cmake"
if exist "%ProgramFiles%\CMake\bin\cmake.exe" set "CMAKE_EXE=%ProgramFiles%\CMake\bin\cmake.exe"
set "WIN_ENV_CHECK_ONLY="
