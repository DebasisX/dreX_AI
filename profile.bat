@echo off
setlocal enabledelayedexpansion

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
cd /d "%ROOT_DIR%"
if "%DREX_BUILD_DIR%"=="" set "DREX_BUILD_DIR=%ROOT_DIR%\build"
if "%DREX_ISA%"=="" set "DREX_ISA=auto"

if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
) else if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
)
if exist "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" (
    call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" --force >nul 2>&1
)

set "CMAKE_EXE=cmake"
if exist "C:\Program Files\CMake\bin\cmake.exe" set "CMAKE_EXE=C:\Program Files\CMake\bin\cmake.exe"

echo [DREX Profile] Configuring CMake and building hardware probe...
"%CMAKE_EXE%" -S "%ROOT_DIR%" -B "%DREX_BUILD_DIR%" -DCMAKE_BUILD_TYPE=Release -DDREX_BUILD_SHARED=ON -DDREX_ISA=%DREX_ISA%
if errorlevel 1 exit /b !errorlevel!

"%CMAKE_EXE%" --build "%DREX_BUILD_DIR%" --config Release --target drex_probe
if errorlevel 1 exit /b !errorlevel!

set "GEN_HDR=%DREX_BUILD_DIR%\generated\drex_compiled_config.hpp"
echo [DREX Profile] Running exhaustive CPU/GPU/NPU + per-dtype roofline probe...
"%DREX_BUILD_DIR%\drex_probe.exe" %* --output "%ROOT_DIR%\drex_hw_profile.json" --emit-header "%GEN_HDR%"
if errorlevel 1 exit /b !errorlevel!

echo [DREX Profile] Re-configuring CMake with Auto-ISA + generated compile-time headers...
"%CMAKE_EXE%" -S "%ROOT_DIR%" -B "%DREX_BUILD_DIR%" -DCMAKE_BUILD_TYPE=Release -DDREX_BUILD_SHARED=ON -DDREX_ISA=%DREX_ISA%
if errorlevel 1 exit /b !errorlevel!

echo.
echo [DREX Profile] Complete!
echo   Profile JSON : %ROOT_DIR%\drex_hw_profile.json
echo   Config Header: %GEN_HDR%
echo   Next steps   :
echo     .\build_lib.bat                          ^(compile optimized lib\drex_lib.dll ^& CLI^)
echo     .\bench.bat models\your-model.gguf       ^(benchmark with your choice of --dtype / --hw-*^)
exit /b 0
