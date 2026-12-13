@echo off
setlocal EnableExtensions DisableDelayedExpansion

REM ============================================================================
REM dreX_AI (DREX v4.0) - Windows Machine Setup & Verification Script
REM
REM Checks and installs required build tools (CMake >= 3.25, Ninja, C++23
REM compiler), inspects GPU/NPU headers and runtimes, builds drex_probe +
REM drex_cli, and generates drex_hw_profile.json + compiled headers.
REM
REM Usage:
REM   machine_setup.bat             -> Check/install tools, build, and probe HW
REM   machine_setup.bat --check     -> Read-only environment diagnostic report
REM   machine_setup.bat --no-build  -> Check/install prerequisites only
REM   machine_setup.bat --auto      -> Auto-install missing tools via winget
REM   machine_setup.bat --msvc      -> Install VS 2022 Build Tools + Win11 SDK
REM   machine_setup.bat --help      -> Show usage
REM ============================================================================

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
cd /d "%ROOT_DIR%"

if "%DREX_BUILD_DIR%"=="" (
    set "BUILD_DIR=%ROOT_DIR%\build"
) else (
    set "BUILD_DIR=%DREX_BUILD_DIR%"
)
set "PROFILE=%ROOT_DIR%\drex_hw_profile.json"
set "CHECK_ONLY=0"
set "NO_BUILD=0"
set "AUTO_INSTALL=0"
set "INSTALL_MSVC=0"

:parse_args
if "%~1"=="" goto done_args
if /I "%~1"=="--check"    ( set "CHECK_ONLY=1"   & shift & goto parse_args )
if /I "%~1"=="--no-build" ( set "NO_BUILD=1"     & shift & goto parse_args )
if /I "%~1"=="--auto"     ( set "AUTO_INSTALL=1" & shift & goto parse_args )
if /I "%~1"=="-y"         ( set "AUTO_INSTALL=1" & shift & goto parse_args )
if /I "%~1"=="--msvc"     ( set "INSTALL_MSVC=1" & shift & goto parse_args )
if /I "%~1"=="--help"     goto show_help
if /I "%~1"=="-h"         goto show_help
echo [dreX_Setup] Unknown option: %~1
goto show_help

:show_help
echo.
echo Usage: machine_setup.bat [--check] [--no-build] [--auto^|-y] [--msvc] [--help]
echo   --check     Read-only environment and accelerator diagnostic report
echo   --no-build  Check/install prerequisites without building or probing
echo   --auto, -y  Install missing required tools via winget without prompting
echo   --msvc      Install VS 2022 Build Tools + Windows SDK (enables DirectML NPU/GPU)
echo   --help, -h  Show this help message
exit /b 0

:done_args
echo ============================================================================
echo  dreX_AI (DREX v4.0) - Windows Machine Setup
echo ============================================================================
echo  Workspace : %ROOT_DIR%
echo.

REM ----------------------------------------------------------------------------
REM 1. Load Visual Studio 2022 / Intel oneAPI environment if installed
REM ----------------------------------------------------------------------------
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
    if "%CHECK_ONLY%"=="0" call "%VCVARS_BAT%" >nul 2>&1
)

if exist "%ProgramFiles(x86)%\Intel\oneAPI\setvars.bat" (
    set "HAS_ONEAPI=1"
    if "%CHECK_ONLY%"=="0" call "%ProgramFiles(x86)%\Intel\oneAPI\setvars.bat" --force >nul 2>&1
)

REM Refresh PATH with common winget/manual install locations in case this shell is stale
if exist "%ProgramFiles%\CMake\bin" set "PATH=%ProgramFiles%\CMake\bin;%PATH%"
if exist "C:\mingw64\bin" set "PATH=C:\mingw64\bin;%PATH%"
if exist "C:\msys64\ucrt64\bin" set "PATH=C:\msys64\ucrt64\bin;%PATH%"
if exist "%LocalAppData%\Microsoft\WinGet\Links" set "PATH=%LocalAppData%\Microsoft\WinGet\Links;%PATH%"

:detect_tools
REM ----------------------------------------------------------------------------
REM 2. Detect Compilers, CMake, Ninja, Python, Git, and winget
REM ----------------------------------------------------------------------------
set "HAS_CMAKE=0"
set "CMAKE_VER="
set "CMAKE_OK=0"
set "HAS_NINJA=0"
set "HAS_CPP=0"
set "CPP_DESC=none"
set "HAS_MINGW=0"
set "HAS_CLANG=0"
set "HAS_PYTHON=0"
set "HAS_GIT=0"
set "HAS_WINGET=0"

where winget >nul 2>&1 && set "HAS_WINGET=1"
where cmake  >nul 2>&1 && set "HAS_CMAKE=1"
where ninja  >nul 2>&1 && set "HAS_NINJA=1"
where git    >nul 2>&1 && set "HAS_GIT=1"

where python >nul 2>&1 && (
    python --version >nul 2>&1 && set "HAS_PYTHON=1"
)
if "%HAS_PYTHON%"=="0" (
    where py >nul 2>&1 && set "HAS_PYTHON=1"
)

if "%HAS_CMAKE%"=="1" (
    for /f "tokens=3" %%V in ('cmake --version 2^>nul ^| findstr /b /c:"cmake version"') do (
        set "CMAKE_VER=%%V"
        for /f "tokens=1,2 delims=." %%A in ("%%V") do (
            if %%A GTR 3 set "CMAKE_OK=1"
            if %%A EQU 3 if %%B GEQ 25 set "CMAKE_OK=1"
        )
    )
)

where icx-cl >nul 2>&1 && (
    set "HAS_CPP=1"
    set "CPP_DESC=Intel oneAPI icx-cl"
)
if "%HAS_CPP%"=="0" if "%HAS_MSVC%"=="1" (
    set "HAS_CPP=1"
    set "CPP_DESC=MSVC 2022+ (vcvars64.bat)"
)
if "%HAS_CPP%"=="0" (
    where cl >nul 2>&1 && (
        set "HAS_CPP=1"
        set "CPP_DESC=MSVC cl.exe"
    )
)
where g++ >nul 2>&1 && (
    set "HAS_MINGW=1"
    if "%HAS_CPP%"=="0" (
        set "HAS_CPP=1"
        for /f "tokens=*" %%V in ('g++ -dumpversion 2^>nul') do set "CPP_DESC=MinGW-w64 g++ %%V"
    )
)
where clang++ >nul 2>&1 && (
    set "HAS_CLANG=1"
    if "%HAS_CPP%"=="0" (
        set "HAS_CPP=1"
        set "CPP_DESC=Clang++"
    )
)

REM ----------------------------------------------------------------------------
REM 3. Check DirectML SDK Headers and Accelerator Runtime DLLs
REM ----------------------------------------------------------------------------
set "HAS_DML_HEADERS=0"
if exist "%ProgramFiles(x86)%\Windows Kits\10\Include" (
    dir /s /b "%ProgramFiles(x86)%\Windows Kits\10\Include\*DirectML.h" >nul 2>&1 && (
        dir /s /b "%ProgramFiles(x86)%\Windows Kits\10\Include\*dxcore.h" >nul 2>&1 && (
            set "HAS_DML_HEADERS=1"
        )
    )
)

set "DLL_OPENCL=missing"
set "DLL_VULKAN=missing"
set "DLL_DIRECTML=missing"
set "DLL_CUDA=missing"
set "HAS_NVRTC=0"
set "NVRTC_DESC=missing"
if exist "%SystemRoot%\System32\OpenCL.dll"   set "DLL_OPENCL=present"
if exist "%SystemRoot%\System32\vulkan-1.dll" set "DLL_VULKAN=present"
if exist "%SystemRoot%\System32\DirectML.dll" set "DLL_DIRECTML=present"
if exist "%SystemRoot%\System32\nvcuda.dll"   set "DLL_CUDA=present"

for %%N in (nvrtc64_120_0.dll nvrtc64_130_0.dll nvrtc64_112_0.dll) do (
    if exist "%ROOT_DIR%\lib\%%N" (
        set "HAS_NVRTC=1"
        set "NVRTC_DESC=%ROOT_DIR%\lib\%%N"
    )
    if defined CUDA_PATH if exist "%CUDA_PATH%\bin\%%N" (
        set "HAS_NVRTC=1"
        set "NVRTC_DESC=%CUDA_PATH%\bin\%%N"
    )
    where %%N >nul 2>&1 && (
        set "HAS_NVRTC=1"
        set "NVRTC_DESC=%%N (on PATH)"
    )
)
set "HAS_CUBLAS=0"
set "CUBLAS_DESC=missing"
for %%N in (cublas64_13.dll cublas64_12.dll) do (
    if exist "%ROOT_DIR%\lib\%%N" (
        set "HAS_CUBLAS=1"
        set "CUBLAS_DESC=%ROOT_DIR%\lib\%%N"
    )
    if defined CUDA_PATH if exist "%CUDA_PATH%\bin\%%N" (
        set "HAS_CUBLAS=1"
        set "CUBLAS_DESC=%CUDA_PATH%\bin\%%N"
    )
    where %%N >nul 2>&1 && (
        set "HAS_CUBLAS=1"
        set "CUBLAS_DESC=%%N (on PATH)"
    )
)

echo --- Toolchain Status ---
if "%CMAKE_OK%"=="1" (
    echo   [OK]   CMake        : %CMAKE_VER%
) else if "%HAS_CMAKE%"=="1" (
    echo   [WARN] CMake        : %CMAKE_VER% ^(need ^>= 3.25^)
) else (
    echo   [MISS] CMake        : not found ^(need ^>= 3.25^)
)

if "%HAS_CPP%"=="1" (
    echo   [OK]   C++23 Tool   : %CPP_DESC%
) else (
    echo   [MISS] C++23 Tool   : no MSVC, Intel oneAPI, MinGW-w64 g++, or Clang++ found
)

if "%HAS_NINJA%"=="1" (
    echo   [OK]   Ninja        : found
) else (
    echo   [INFO] Ninja        : not found ^(optional for MSVC, recommended for MinGW^)
)

if "%HAS_PYTHON%"=="1" (
    echo   [OK]   Python 3     : found ^(optional, for scripts/benchmarks^)
) else (
    echo   [INFO] Python 3     : not found ^(optional; native chat uses C++ BPE tokenizer^)
)

if "%HAS_GIT%"=="1" (
    echo   [OK]   Git          : found
) else (
    echo   [INFO] Git          : not found
)

echo.
echo --- Accelerator Headers ^& Runtime DLLs ---
if "%HAS_MSVC%"=="1" if "%HAS_DML_HEADERS%"=="1" (
    echo   [OK]   DirectML SDK : MSVC + Windows SDK headers ^(DirectML.h + dxcore.h^) ready
) else (
    echo   [INFO] DirectML SDK : Windows SDK DirectML headers unavailable for MinGW-w64;
    echo                         CPU + OpenCL + Vulkan + CUDA build cleanly ^(DirectML uses stub^).
    echo                         Run "machine_setup.bat --msvc" for full DirectML NPU/GPU support.
)
echo   [RT]   OpenCL.dll   : %DLL_OPENCL%
echo   [RT]   vulkan-1.dll : %DLL_VULKAN%
echo   [RT]   DirectML.dll : %DLL_DIRECTML%
echo   [RT]   nvcuda.dll   : %DLL_CUDA%
if "%DLL_CUDA%"=="present" (
    if "%HAS_NVRTC%"=="1" (
        echo   [OK]   NVIDIA NVRTC : %NVRTC_DESC%
    ) else (
        echo   [MISS] NVIDIA NVRTC : not found ^(needed for CUDA backend^)
    )
    if "%HAS_CUBLAS%"=="1" (
        echo   [OK]   NVIDIA cuBLAS: %CUBLAS_DESC%
    ) else (
        echo   [MISS] NVIDIA cuBLAS: not found ^(optional Tensor Core boost^)
    )
)
echo.

if "%CHECK_ONLY%"=="1" (
    if "%CMAKE_OK%"=="1" if "%HAS_CPP%"=="1" (
        echo [dreX_Setup] Check PASSED: system is ready to build dreX_AI.
        exit /b 0
    )
    echo [dreX_Setup] Check FAILED: missing required CMake ^>= 3.25 or C++23 compiler.
    exit /b 1
)

REM ----------------------------------------------------------------------------
REM 4. Install Missing Prerequisites via winget (if requested / confirmed)
REM ----------------------------------------------------------------------------
set "NEED_INSTALL=0"
if "%CMAKE_OK%"=="0" set "NEED_INSTALL=1"
if "%HAS_CPP%"=="0"  set "NEED_INSTALL=1"
if "%HAS_MINGW%"=="1" if "%HAS_MSVC%"=="0" if "%HAS_NINJA%"=="0" set "NEED_INSTALL=1"
if "%INSTALL_MSVC%"=="1" if "%HAS_MSVC%"=="0" set "NEED_INSTALL=1"

set "NEED_NVRTC=0"
if "%DLL_CUDA%"=="present" if "%HAS_NVRTC%"=="0" set "NEED_NVRTC=1"
if "%DLL_CUDA%"=="present" if "%HAS_CUBLAS%"=="0" set "NEED_NVRTC=1"

if "%NEED_INSTALL%"=="0" if "%NEED_NVRTC%"=="0" goto after_install

if "%NEED_INSTALL%"=="1" (
    if "%HAS_WINGET%"=="0" (
        echo [dreX_Setup] ERROR: Missing tools detected and winget is not available.
        echo   Please install:
        echo     - CMake ^>= 3.25   ^(https://cmake.org/download/^)
        echo     - MinGW-w64 GCC 13+ ^(WinLibs UCRT64^) OR Visual Studio 2022 Build Tools
        echo     - Ninja            ^(https://github.com/ninja-build/ninja/releases^)
        exit /b 1
    )

    set "DO_INSTALL=%AUTO_INSTALL%"
    if "%INSTALL_MSVC%"=="1" set "DO_INSTALL=1"
    if "%DO_INSTALL%"=="0" (
        set /p "ANS=[dreX_Setup] Install missing required build tools via winget? [Y/n]: "
        if /I "%ANS%"=="" set "DO_INSTALL=1"
        if /I "%ANS%"=="Y" set "DO_INSTALL=1"
    )

    if not "%DO_INSTALL%"=="1" (
        echo [dreX_Setup] Skipping installation.
        if "%CMAKE_OK%"=="0" exit /b 1
        if "%HAS_CPP%"=="0" exit /b 1
        goto check_nvrtc_install
    )

    if "%CMAKE_OK%"=="0" (
        echo [dreX_Setup] Installing CMake via winget...
        winget install --id Kitware.CMake -e --accept-package-agreements --accept-source-agreements
    )
    if "%HAS_NINJA%"=="0" (
        echo [dreX_Setup] Installing Ninja via winget...
        winget install --id Ninja-build.Ninja -e --accept-package-agreements --accept-source-agreements
    )
    if "%INSTALL_MSVC%"=="1" if "%HAS_MSVC%"=="0" (
        echo [dreX_Setup] Installing Visual Studio 2022 Build Tools ^(Desktop C++ + Windows SDK^)...
        winget install --id Microsoft.VisualStudio.2022.BuildTools -e --accept-package-agreements --accept-source-agreements --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
    )
    if "%HAS_CPP%"=="0" if "%INSTALL_MSVC%"=="0" (
        echo [dreX_Setup] Installing WinLibs MinGW-w64 GCC + Ninja via winget...
        winget install --id BrechtSanders.WinLibs.POSIX.UCRT -e --accept-package-agreements --accept-source-agreements
    )

    echo [dreX_Setup] Refreshing PATH and re-checking tools...
    if exist "%ProgramFiles%\CMake\bin" set "PATH=%ProgramFiles%\CMake\bin;%PATH%"
    if exist "%LocalAppData%\Microsoft\WinGet\Links" set "PATH=%LocalAppData%\Microsoft\WinGet\Links;%PATH%"
    for /f "delims=" %%D in ('dir /b /ad "%LocalAppData%\Microsoft\WinGet\Packages\BrechtSanders.WinLibs*" 2^>nul') do (
        if exist "%LocalAppData%\Microsoft\WinGet\Packages\%%D\mingw64\bin" (
            set "PATH=%LocalAppData%\Microsoft\WinGet\Packages\%%D\mingw64\bin;%PATH%"
        )
    )
    for %%P in (
        "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
        "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
    ) do (
        if exist "%%~P" (
            set "HAS_MSVC=1"
            call "%%~P" >nul 2>&1
        )
    )

    where cmake >nul 2>&1 && set "CMAKE_OK=1"
    where g++   >nul 2>&1 && set "HAS_CPP=1"
    where cl    >nul 2>&1 && set "HAS_CPP=1"

    if "%CMAKE_OK%"=="0" (
        echo [dreX_Setup] ERROR: CMake still not visible on PATH. Open a new terminal and re-run machine_setup.bat.
        exit /b 1
    )
    if "%HAS_CPP%"=="0" (
        echo [dreX_Setup] ERROR: C++23 compiler still not visible on PATH. Open a new terminal and re-run machine_setup.bat.
        exit /b 1
    )
)

:check_nvrtc_install
if "%NEED_NVRTC%"=="0" goto after_install
if "%HAS_PYTHON%"=="0" (
    echo [dreX_Setup] INFO: NVIDIA GPU detected, but Python/pip not found to auto-install nvidia-cuda-nvrtc-cu12.
    echo   Install Python or CUDA Toolkit ^(winget install Nvidia.CUDA^) to enable CudaBackend.
    goto after_install
)
set "DO_NVRTC=%AUTO_INSTALL%"
if "%DO_NVRTC%"=="0" (
    set /p "ANS_NV=[dreX_Setup] NVIDIA GPU detected; install/stage NVRTC ^(nvidia-cuda-nvrtc-cu12^) into lib\? [Y/n]: "
    if /I "%ANS_NV%"=="" set "DO_NVRTC=1"
    if /I "%ANS_NV%"=="Y" set "DO_NVRTC=1"
)
if not "%DO_NVRTC%"=="1" goto after_install

set "PY_CMD=python"
where python >nul 2>&1 || set "PY_CMD=py"
if not exist "%ROOT_DIR%\lib" mkdir "%ROOT_DIR%\lib"
if "%HAS_NVRTC%"=="0" (
    echo [dreX_Setup] Installing nvidia-cuda-nvrtc-cu12 and staging NVRTC DLLs into lib\...
    "%PY_CMD%" -m pip install --upgrade --quiet nvidia-cuda-nvrtc-cu12
    "%PY_CMD%" -c "import pathlib, shutil, nvidia.cuda_nvrtc as m; base = pathlib.Path(list(m.__path__)[0]); src = base / 'bin'; dst = pathlib.Path(r'%ROOT_DIR%\lib'); dst.mkdir(parents=True, exist_ok=True); [shutil.copy2(p, dst / p.name) for p in src.glob('*.dll')]"
    if exist "%ROOT_DIR%\lib\nvrtc64_120_0.dll" (
        set "HAS_NVRTC=1"
        echo [dreX_Setup] Staged NVRTC DLLs into "%ROOT_DIR%\lib\".
    ) else (
        echo [dreX_Setup] WARNING: Could not stage NVRTC DLLs; CUDA backend will fall back to Vulkan/OpenCL.
    )
)
if "%HAS_CUBLAS%"=="0" (
    echo [dreX_Setup] Staging NVIDIA cuBLAS DLLs into lib\ ^(for vendor Tensor Core prefill^)...
    "%PY_CMD%" -c "import importlib.util, pathlib, shutil, sys; s = importlib.util.find_spec('torch'); p = (pathlib.Path(s.origin).parent / 'lib') if s and s.origin else None; dst = pathlib.Path(r'%ROOT_DIR%\lib'); dst.mkdir(parents=True, exist_ok=True); copied = [shutil.copy2(f, dst / f.name) for f in (p.glob('cublas*.dll') if p and p.exists() else [])]; sys.exit(0 if copied else 1)" 2>nul
    if errorlevel 1 (
        "%PY_CMD%" -m pip install --upgrade --quiet nvidia-cublas-cu12
        "%PY_CMD%" -c "import pathlib, shutil, nvidia.cublas as m; base = pathlib.Path(list(m.__path__)[0]); src = base / 'bin'; dst = pathlib.Path(r'%ROOT_DIR%\lib'); dst.mkdir(parents=True, exist_ok=True); [shutil.copy2(p, dst / p.name) for p in src.glob('cublas*.dll')]" 2>nul
    )
    if exist "%ROOT_DIR%\lib\cublas64_13.dll" set "HAS_CUBLAS=1"
    if exist "%ROOT_DIR%\lib\cublas64_12.dll" set "HAS_CUBLAS=1"
    if "%HAS_CUBLAS%"=="1" echo [dreX_Setup] Staged cuBLAS DLLs into "%ROOT_DIR%\lib\".
)

:after_install
if "%NO_BUILD%"=="1" (
    echo [dreX_Setup] Prerequisites verified ^(--no-build set^).
    exit /b 0
)

REM ----------------------------------------------------------------------------
REM 5. Build drex_probe + drex_cli and Run Initial Hardware Profile
REM ----------------------------------------------------------------------------
if exist "%BUILD_DIR%\generated\drex_compiled_config.hpp" del /f /q "%BUILD_DIR%\generated\drex_compiled_config.hpp" >nul 2>&1
if exist "%BUILD_DIR%\generated\drex_compiled_accel_config.hpp" del /f /q "%BUILD_DIR%\generated\drex_compiled_accel_config.hpp" >nul 2>&1
echo [dreX_Setup] Configuring CMake ^(Release^) in "%BUILD_DIR%"...
cmake -S "%ROOT_DIR%" -B "%BUILD_DIR%" -DCMAKE_BUILD_TYPE=Release -DDREX_BUILD_TOOLS=ON
if errorlevel 1 (
    echo [dreX_Setup] ERROR: CMake configure failed.
    exit /b 1
)

echo [dreX_Setup] Building drex_probe, drex_cli, and drex_lib...
cmake --build "%BUILD_DIR%" --config Release --target drex_probe drex_cli drex_lib
if errorlevel 1 (
    echo [dreX_Setup] ERROR: Build failed.
    exit /b 1
)

echo [dreX_Setup] Running hardware profiler ^(drex_probe^)...
if not exist "%BUILD_DIR%\generated" mkdir "%BUILD_DIR%\generated"
"%BUILD_DIR%\drex_probe.exe" --output "%PROFILE%" --emit-header "%BUILD_DIR%\generated\drex_compiled_config.hpp"
if errorlevel 1 (
    echo [dreX_Setup] WARNING: Hardware probe returned non-zero; continuing with runtime fallback.
) else (
    echo [dreX_Setup] Re-building drex_cli and lib\drex_lib.dll with Auto-ISA + compiled hardware profile...
    cmake -S "%ROOT_DIR%" -B "%BUILD_DIR%" -DCMAKE_BUILD_TYPE=Release -DDREX_BUILD_TOOLS=ON >nul
    cmake --build "%BUILD_DIR%" --config Release --target drex_cli drex_lib
    if errorlevel 1 (
        echo [dreX_Setup] ERROR: Auto-ISA rebuild failed.
        exit /b 1
    )
)

echo.
echo [dreX_Setup] Setup complete! Launch dreX_AI anytime with:
echo   .\chat_win.bat
echo   .\chat_win.bat --bench
exit /b 0
