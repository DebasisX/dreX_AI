@echo off
setlocal enabledelayedexpansion

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
if "%DREX_BUILD_DIR%"=="" set "DREX_BUILD_DIR=%ROOT_DIR%\build"
set "DREX_LIB_DIR=%ROOT_DIR%\lib"
if "%DREX_ISA%"=="" set "DREX_ISA=auto"

set "ACTION=%~1"
if "%ACTION%"=="" set "ACTION=all"

rem Initialize Visual Studio BuildTools + Intel oneAPI if present
if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
) else if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
)

set "CMAKE_GEN_ARGS="
if exist "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" (
    call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" --force >nul 2>&1
)

set "CMAKE_EXE=cmake"
if exist "C:\Program Files\CMake\bin\cmake.exe" set "CMAKE_EXE=C:\Program Files\CMake\bin\cmake.exe"

echo [DREX v3 Build] Build dir: "%DREX_BUILD_DIR%" ^| Target: "%ACTION%" ^| ISA: "%DREX_ISA%"

"%CMAKE_EXE%" -S "%ROOT_DIR%" -B "%DREX_BUILD_DIR%" -DDREX_BUILD_SHARED=ON -DDREX_ISA=%DREX_ISA%
if errorlevel 1 exit /b !errorlevel!

if /I "%ACTION%"=="probe" (
    "%CMAKE_EXE%" --build "%DREX_BUILD_DIR%" --config Release --target drex_probe
    if errorlevel 1 exit /b !errorlevel!
    "%DREX_BUILD_DIR%\drex_probe.exe" --output "%ROOT_DIR%\drex_hw_profile.json" --emit-header "%DREX_BUILD_DIR%\generated\drex_compiled_config.hpp"
    exit /b !errorlevel!
)

rem Ensure hardware profile + compile-time header exist (or regenerate if DREX_REPROFILE=1)
set "GEN_HDR=%DREX_BUILD_DIR%\generated\drex_compiled_config.hpp"
if "%DREX_REPROFILE%"=="1" del /f /q "%GEN_HDR%" >nul 2>&1
if not exist "%GEN_HDR%" (
    echo [DREX v4 Build] Running hardware profiler to generate compile-time microkernel config...
    "%CMAKE_EXE%" --build "%DREX_BUILD_DIR%" --config Release --target drex_probe
    if errorlevel 1 exit /b !errorlevel!
    set "PROBE_FLAGS="
    if "%DREX_QUICK_PROBE%"=="1" set "PROBE_FLAGS=--quick"
    "%DREX_BUILD_DIR%\drex_probe.exe" !PROBE_FLAGS! --output "%ROOT_DIR%\drex_hw_profile.json" --emit-header "%GEN_HDR%"
    if errorlevel 1 exit /b !errorlevel!
    rem Re-configure CMake so auto-ISA picks up the exact fastest `best_isa` from drex_hw_profile.json!
    "%CMAKE_EXE%" -S "%ROOT_DIR%" -B "%DREX_BUILD_DIR%" -DDREX_BUILD_SHARED=ON -DDREX_ISA=%DREX_ISA%
    if errorlevel 1 exit /b !errorlevel!
)

if /I "%ACTION%"=="shared" (
    "%CMAKE_EXE%" --build "%DREX_BUILD_DIR%" --config Release --target drex_v3_shared
    if errorlevel 1 exit /b !errorlevel!
    echo [DREX v3 Build] Shared library ready: "%DREX_LIB_DIR%\drex_v3.dll"
    exit /b 0
)

"%CMAKE_EXE%" --build "%DREX_BUILD_DIR%" --config Release --clean-first
if errorlevel 1 exit /b !errorlevel!
echo [DREX v3 Build] Complete. Binaries in "%DREX_BUILD_DIR%" and shared DLL at "%DREX_LIB_DIR%\drex_v3.dll"
exit /b 0
