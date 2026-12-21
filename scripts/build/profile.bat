@echo off
setlocal enabledelayedexpansion

call "%~dp0..\lib\common.bat"
cd /d "%ROOT_DIR%"

call "%WIN_ENV%"

if defined CMAKE_GEN_ARGS if exist "%DREX_BUILD_DIR%\CMakeCache.txt" (
    findstr /c:"CMAKE_GENERATOR:INTERNAL=Ninja" "%DREX_BUILD_DIR%\CMakeCache.txt" >nul 2>&1
    if errorlevel 1 (
        echo [DREX Profile] Switching CMake generator to Ninja; cleaning stale cache...
        del /f /q "%DREX_BUILD_DIR%\CMakeCache.txt" >nul 2>&1
        rmdir /s /q "%DREX_BUILD_DIR%\CMakeFiles" >nul 2>&1
    )
)

echo [DREX Profile] Configuring CMake and building hardware probe...
"%CMAKE_EXE%" -S "%ROOT_DIR%" -B "%DREX_BUILD_DIR%" %CMAKE_GEN_ARGS% -DCMAKE_BUILD_TYPE=Release -DDREX_BUILD_SHARED=ON -DDREX_ISA=%DREX_ISA% -DDREX_HW_PROFILE_FILE="%DREX_PROFILE%"
if !errorlevel! neq 0 exit /b 1

"%CMAKE_EXE%" --build "%DREX_BUILD_DIR%" --config Release --target drex_probe --parallel
if !errorlevel! neq 0 exit /b 1

echo [DREX Profile] Running exhaustive CPU/GPU/NPU + per-dtype roofline probe...
"%DREX_BUILD_DIR%\drex_probe.exe" %* --output "%DREX_PROFILE%" --emit-header "%GEN_HDR%"
if !errorlevel! neq 0 exit /b 1

echo [DREX Profile] Re-configuring CMake with Auto-ISA + generated compile-time headers...
"%CMAKE_EXE%" -S "%ROOT_DIR%" -B "%DREX_BUILD_DIR%" %CMAKE_GEN_ARGS% -DCMAKE_BUILD_TYPE=Release -DDREX_BUILD_SHARED=ON -DDREX_ISA=%DREX_ISA% -DDREX_HW_PROFILE_FILE="%DREX_PROFILE%"
if !errorlevel! neq 0 exit /b 1

echo.
echo [DREX Profile] Complete!
echo   Profile JSON : %DREX_PROFILE%
echo   Config Header: %GEN_HDR%
echo   Next steps   :
echo     scripts\build\build_lib.bat                          ^(compile optimized lib\drex_lib.dll ^& CLI^)
echo     scripts\run\chat.bat                      ^(interactive chat^)
exit /b 0
