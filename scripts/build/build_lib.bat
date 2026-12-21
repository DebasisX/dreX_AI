@echo off
setlocal enabledelayedexpansion
REM Ninja reports some failures as -1, which "if errorlevel 1" treats as success: compare with 0 instead.

call "%~dp0..\lib\common.bat"
cd /d "%ROOT_DIR%"

call "%WIN_ENV%"

if "%DREX_REPROFILE%"=="1" del /f /q "%GEN_HDR%" >nul 2>&1
if not exist "%DREX_PROFILE%" (
    call "%ROOT_DIR%\scripts\build\profile.bat"
    if !errorlevel! neq 0 exit /b 1
) else if not exist "%GEN_HDR%" (
    call "%ROOT_DIR%\scripts\build\profile.bat"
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
"%CMAKE_EXE%" -S "%ROOT_DIR%" -B "%DREX_BUILD_DIR%" %CMAKE_GEN_ARGS% -DCMAKE_BUILD_TYPE=Release -DDREX_BUILD_SHARED=ON -DDREX_ISA=%DREX_ISA% -DDREX_HW_PROFILE_FILE="%DREX_PROFILE%"
if !errorlevel! neq 0 exit /b 1

"%CMAKE_EXE%" --build "%DREX_BUILD_DIR%" --config Release --target drex_lib drex_cli --parallel
if !errorlevel! neq 0 exit /b 1

echo.
echo [DREX BuildLib] Ready!
echo   Shared Library : %DREX_LIB_DIR%\drex_lib.dll
echo   CLI Binary     : %DREX_BUILD_DIR%\drex_cli.exe
echo   Python SDK     : from python.drex import DrexRuntime, SamplingParams
exit /b 0
