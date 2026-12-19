@echo off
setlocal enabledelayedexpansion
REM Ninja reports some failures as -1, which "if errorlevel 1" treats as success: compare with 0 instead.

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
cd /d "%ROOT_DIR%"
if "%DREX_BUILD_DIR%"=="" set "DREX_BUILD_DIR=%ROOT_DIR%\build"
set "DREX_LIB_DIR=%ROOT_DIR%\lib"
if "%DREX_ISA%"=="" set "DREX_ISA=auto"

call "%ROOT_DIR%\scripts\win_env.bat"

set "GEN_HDR=%DREX_BUILD_DIR%\generated\drex_compiled_config.hpp"
if "%DREX_REPROFILE%"=="1" del /f /q "%GEN_HDR%" >nul 2>&1
if not exist "%ROOT_DIR%\drex_hw_profile.json" (
    call "%ROOT_DIR%\profile.bat"
    if !errorlevel! neq 0 exit /b 1
) else if not exist "%GEN_HDR%" (
    call "%ROOT_DIR%\profile.bat"
    if !errorlevel! neq 0 exit /b 1
)

if defined CMAKE_GEN_ARGS if exist "%DREX_BUILD_DIR%\CMakeCache.txt" (
    findstr /c:"CMAKE_GENERATOR:INTERNAL=Ninja" "%DREX_BUILD_DIR%\CMakeCache.txt" >nul 2>&1
    if errorlevel 1 (
        echo [DREX BuildLib] Switching CMake generator to Ninja; cleaning stale cache...
        del /f /q "%DREX_BUILD_DIR%\CMakeCache.txt" >nul 2>&1
        rmdir /s /q "%DREX_BUILD_DIR%\CMakeFiles" >nul 2>&1
    )
)

echo [DREX BuildLib] Building optimized shared library ^& CLI (ISA=%DREX_ISA%)...
"%CMAKE_EXE%" -S "%ROOT_DIR%" -B "%DREX_BUILD_DIR%" %CMAKE_GEN_ARGS% -DCMAKE_BUILD_TYPE=Release -DDREX_BUILD_SHARED=ON -DDREX_ISA=%DREX_ISA%
if !errorlevel! neq 0 exit /b 1

"%CMAKE_EXE%" --build "%DREX_BUILD_DIR%" --config Release --target drex_lib drex_cli --parallel
if !errorlevel! neq 0 exit /b 1

echo.
echo [DREX BuildLib] Ready!
echo   Shared Library : %DREX_LIB_DIR%\drex_lib.dll
echo   CLI Binary     : %DREX_BUILD_DIR%\drex_cli.exe
echo   Python SDK     : from python.drex import DrexRuntime, SamplingParams
exit /b 0
