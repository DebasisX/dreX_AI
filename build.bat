@echo off
setlocal enabledelayedexpansion

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
if "%KAI_BUILD_DIR%"=="" set "KAI_BUILD_DIR=%ROOT_DIR%\build-intel"
if "%KAI_ISA%"=="" set "KAI_ISA=auto"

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

echo [KAI v3 Build] Build dir: "%KAI_BUILD_DIR%" ^| Target: "%ACTION%" ^| ISA: "%KAI_ISA%"

"%CMAKE_EXE%" -S "%ROOT_DIR%" -B "%KAI_BUILD_DIR%" -DKAI_BUILD_SHARED=ON -DKAI_ISA=%KAI_ISA%
if errorlevel 1 exit /b !errorlevel!

if /I "%ACTION%"=="probe" (
    "%CMAKE_EXE%" --build "%KAI_BUILD_DIR%" --config Release --target kai_probe
    if errorlevel 1 exit /b !errorlevel!
    "%KAI_BUILD_DIR%\kai_probe.exe" --output "%ROOT_DIR%\kai_hw_profile.json" --emit-header "%KAI_BUILD_DIR%\generated\kai_compiled_config.hpp"
    exit /b !errorlevel!
)

rem Ensure hardware profile + compile-time header exist (or regenerate if KAI_REPROFILE=1)
set "GEN_HDR=%KAI_BUILD_DIR%\generated\kai_compiled_config.hpp"
if "%KAI_REPROFILE%"=="1" del /f /q "%GEN_HDR%" >nul 2>&1
if not exist "%GEN_HDR%" (
    echo [KAI v3 Build] Running hardware profiler to generate compile-time microkernel config...
    "%CMAKE_EXE%" --build "%KAI_BUILD_DIR%" --config Release --target kai_probe
    if errorlevel 1 exit /b !errorlevel!
    set "PROBE_FLAGS="
    if "%KAI_QUICK_PROBE%"=="1" set "PROBE_FLAGS=--quick"
    "%KAI_BUILD_DIR%\kai_probe.exe" !PROBE_FLAGS! --output "%ROOT_DIR%\kai_hw_profile.json" --emit-header "%GEN_HDR%"
    if errorlevel 1 exit /b !errorlevel!
)

if /I "%ACTION%"=="shared" (
    "%CMAKE_EXE%" --build "%KAI_BUILD_DIR%" --config Release --target kai_v3_shared
    if errorlevel 1 exit /b !errorlevel!
    echo [KAI v3 Build] Shared library ready: "%KAI_BUILD_DIR%\kai_v3.dll"
    exit /b 0
)

"%CMAKE_EXE%" --build "%KAI_BUILD_DIR%" --config Release --clean-first
if errorlevel 1 exit /b !errorlevel!
echo [KAI v3 Build] Complete. Binaries and kai_v3.dll are in "%KAI_BUILD_DIR%"
exit /b 0
