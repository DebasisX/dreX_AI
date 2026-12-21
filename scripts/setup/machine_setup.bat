@echo off
setlocal EnableExtensions EnableDelayedExpansion

REM ============================================================================
REM dreX_AI - Complete One-Shot Windows Machine Setup & Verification Script
REM
REM Auto-detects all hardware on the machine (CPU, NVIDIA CUDA, AMD ROCm/HIP,
REM Intel GPU/NPU OpenVINO, Windows DirectML NPU/GPU, OpenCL, Vulkan, Hailo
REM PCIe NPU, Android SDK/NDK + Qualcomm QAIRT Hexagon HTP), installs/stages all
REM required compilers, SDKs, DLLs, and Python packages, persists User PATH and
REM SDK env vars, profiles hardware, builds all targets, and runs CTest.
REM
REM Usage:
REM   scripts\setup\machine_setup.bat                  -> Interactive one-shot full setup
REM   scripts\setup\machine_setup.bat --auto | -y      -> Non-interactive full install + build
REM   scripts\setup\machine_setup.bat --check          -> Read-only environment diagnostic
REM   scripts\setup\machine_setup.bat --no-build       -> Install/persist tools & SDKs only
REM   scripts\setup\machine_setup.bat --mingw          -> Skip MSVC Build Tools install (MinGW)
REM   scripts\setup\machine_setup.bat --with-openvino  -> Force OpenVINO staging even w/o Intel silicon
REM   scripts\setup\machine_setup.bat --skip-android   -> Skip Android SDK/NDK/JDK setup
REM   scripts\setup\machine_setup.bat --skip-vulkan-sdk -> Skip Khronos Vulkan SDK (glslc)
REM   scripts\setup\machine_setup.bat --help           -> Show help
REM ============================================================================

for %%I in ("%~dp0..\..") do set "ROOT_DIR=%%~fI"
cd /d "%ROOT_DIR%"

if "%DREX_BUILD_DIR%"=="" (
    set "BUILD_DIR=%ROOT_DIR%\build"
) else (
    set "BUILD_DIR=%DREX_BUILD_DIR%"
)
set "PROFILE=%ROOT_DIR%\drex_hw_profile.json"
if not "%DREX_PROFILE%"=="" set "PROFILE=%DREX_PROFILE%"
set "CHECK_ONLY=0"
set "NO_BUILD=0"
set "AUTO_INSTALL=0"
set "SKIP_MSVC=0"
set "SKIP_ANDROID=0"
set "SKIP_VULKAN_SDK=0"
set "WITH_OPENVINO=0"

:parse_args
if "%~1"=="" goto done_args
if /I "%~1"=="--check"           ( set "CHECK_ONLY=1"      & shift & goto parse_args )
if /I "%~1"=="--no-build"        ( set "NO_BUILD=1"        & shift & goto parse_args )
if /I "%~1"=="--auto"            ( set "AUTO_INSTALL=1"    & shift & goto parse_args )
if /I "%~1"=="-y"                ( set "AUTO_INSTALL=1"    & shift & goto parse_args )
if /I "%~1"=="--msvc"            ( set "SKIP_MSVC=0"       & shift & goto parse_args )
if /I "%~1"=="--mingw"           ( set "SKIP_MSVC=1"       & shift & goto parse_args )
if /I "%~1"=="--with-openvino"   ( set "WITH_OPENVINO=1"   & shift & goto parse_args )
if /I "%~1"=="--skip-android"    ( set "SKIP_ANDROID=1"    & shift & goto parse_args )
if /I "%~1"=="--skip-vulkan-sdk" ( set "SKIP_VULKAN_SDK=1" & shift & goto parse_args )
if /I "%~1"=="--help"            goto show_help
if /I "%~1"=="-h"                goto show_help
echo [dreX_Setup] Unknown option: %~1
goto show_help

:show_help
echo.
echo Usage: scripts\setup\machine_setup.bat [options]
echo   --auto, -y          Install all missing tools/SDKs/DLLs non-interactively
echo   --check             Read-only environment, HW vendor, SDK, and DLL check
echo   --no-build          Install/persist tools & SDKs without CMake build/test
echo   --mingw             Do not auto-install VS 2022 Build Tools (use MinGW)
echo   --with-openvino     Stage OpenVINO C runtime even without Intel GPU/NPU PCI
echo   --skip-android      Skip JDK 17 / Android SDK+NDK / platform-tools setup
echo   --skip-vulkan-sdk   Skip optional Khronos Vulkan SDK (glslc shader compiler)
echo   --help, -h          Show this help message
exit /b 0

:done_args
echo ============================================================================
echo  dreX_AI - One-Shot Windows Machine Setup
echo ============================================================================
echo  Workspace : %ROOT_DIR%
echo.

REM ----------------------------------------------------------------------------
REM 1. Load compilers, SDKs, and tools into session environment
REM ----------------------------------------------------------------------------
if "%CHECK_ONLY%"=="1" (
    call "%ROOT_DIR%\scripts\setup\windows\win_env.bat" --check-only
) else (
    call "%ROOT_DIR%\scripts\setup\windows\win_env.bat"
)

call :detect_pci_vendors
call :detect_all
call :print_status

if "%CHECK_ONLY%"=="1" (
    if "%CMAKE_OK%"=="1" if "%HAS_CPP%"=="1" if "%HAS_NINJA%"=="1" if "%HAS_GIT%"=="1" (
        echo [dreX_Setup] Check PASSED: core build environment is ready.
        exit /b 0
    )
    echo [dreX_Setup] Check FAILED: missing required toolchain component^(s^).
    exit /b 1
)

REM ----------------------------------------------------------------------------
REM 2. Decide whether installation / staging is needed
REM ----------------------------------------------------------------------------
set "ANY_ACTION=0"
if "%CMAKE_OK%"=="0" set "ANY_ACTION=1"
if "%HAS_CPP%"=="0" set "ANY_ACTION=1"
if "%HAS_NINJA%"=="0" set "ANY_ACTION=1"
if "%HAS_GIT%"=="0" set "ANY_ACTION=1"
if "%HAS_PYTHON%"=="0" set "ANY_ACTION=1"
if "%SKIP_MSVC%"=="0" if "%HAS_MSVC%"=="0" set "ANY_ACTION=1"
if "%SKIP_MSVC%"=="0" if "%HAS_DML_HEADERS%"=="0" set "ANY_ACTION=1"
if "%HAS_PY_DEPS%"=="0" set "ANY_ACTION=1"
if "%DLL_CUDA%"=="present" if "%HAS_NVRTC%"=="0" set "ANY_ACTION=1"
if "%DLL_CUDA%"=="present" if "%HAS_CUBLAS%"=="0" set "ANY_ACTION=1"
if "%NEED_OPENVINO%"=="1" if "%HAS_OPENVINO%"=="0" set "ANY_ACTION=1"
if "%HAS_DIRECTML_RT%"=="0" set "ANY_ACTION=1"
if "%SKIP_VULKAN_SDK%"=="0" if "%HAS_GLSLC%"=="0" set "ANY_ACTION=1"
if "%SKIP_ANDROID%"=="0" (
    if "%HAS_JDK%"=="0" set "ANY_ACTION=1"
    if "%HAS_ADB%"=="0" set "ANY_ACTION=1"
    if "%HAS_ANDROID_SDK%"=="0" set "ANY_ACTION=1"
    if "%HAS_ANDROID_NDK%"=="0" set "ANY_ACTION=1"
    if "%HAS_QNN_SDK%"=="1" if "%HAS_QNN_JNILIBS%"=="0" set "ANY_ACTION=1"
)

if "%ANY_ACTION%"=="0" goto persist_step

set "DO_INSTALL=%AUTO_INSTALL%"
if "%DO_INSTALL%"=="0" (
    set /p "ANS=[dreX_Setup] Install/configure missing tools, SDKs, and runtime DLLs? [Y/n]: "
    if /I "!ANS!"=="" set "DO_INSTALL=1"
    if /I "!ANS!"=="Y" set "DO_INSTALL=1"
)
if not "%DO_INSTALL%"=="1" (
    echo [dreX_Setup] Skipping installation steps.
    goto persist_step
)

REM ----------------------------------------------------------------------------
REM 3. Run targeted installation / staging subroutines cleanly
REM ----------------------------------------------------------------------------
if "%HAS_WINGET%"=="1" (
    if "%CMAKE_OK%"=="0" call :install_cmake
    if "%HAS_NINJA%"=="0" call :install_ninja
    if "%HAS_GIT%"=="0" call :install_git
    if "%HAS_PYTHON%"=="0" call :install_python_pkg
    if "%SKIP_MSVC%"=="0" call :install_msvc_if_needed
    if "%SKIP_ANDROID%"=="0" call :install_android_winget
    if "%SKIP_VULKAN_SDK%"=="0" if "%HAS_GLSLC%"=="0" call :install_vulkan_sdk
) else (
    echo [dreX_Setup] WARNING: winget not found; skipping winget package installs.
)

call "%ROOT_DIR%\scripts\setup\windows\win_env.bat"
call :detect_python

if "%HAS_PYTHON%"=="1" call :install_python_and_gpu_dlls
if "%NEED_OPENVINO%"=="1" if "%HAS_OPENVINO%"=="0" call :stage_openvino_from_dir
if "%HAS_DIRECTML_RT%"=="0" call :stage_directml_rt

if "%SKIP_ANDROID%"=="0" if "%HAS_ANDROID_SDK%"=="0" call :install_android_sdk
call "%ROOT_DIR%\scripts\setup\windows\win_env.bat"
if "%SKIP_ANDROID%"=="0" if defined ANDROID_HOME call :write_android_local_props
if "%SKIP_ANDROID%"=="0" if defined QNN_SDK_ROOT call :stage_qnn_jnilibs

:persist_step
REM ----------------------------------------------------------------------------
REM 4. Persist User Environment Variables & PATH permanently across terminals
REM ----------------------------------------------------------------------------
call "%ROOT_DIR%\scripts\setup\windows\win_env.bat"
call :detect_all

set "PERSIST_LIST="
if exist "%ProgramFiles%\CMake\bin" set "PERSIST_LIST=%PERSIST_LIST%;%ProgramFiles%\CMake\bin"
if exist "%ProgramFiles%\Git\cmd" set "PERSIST_LIST=%PERSIST_LIST%;%ProgramFiles%\Git\cmd"
if exist "%LocalAppData%\Programs\Git\cmd" set "PERSIST_LIST=%PERSIST_LIST%;%LocalAppData%\Programs\Git\cmd"
if defined DREX_GIT_BIN set "PERSIST_LIST=%PERSIST_LIST%;%DREX_GIT_BIN%"
if defined DREX_NINJA_BIN set "PERSIST_LIST=%PERSIST_LIST%;%DREX_NINJA_BIN%"
if exist "%LocalAppData%\Microsoft\WinGet\Links" set "PERSIST_LIST=%PERSIST_LIST%;%LocalAppData%\Microsoft\WinGet\Links"
if defined JAVA_HOME if exist "%JAVA_HOME%\bin" set "PERSIST_LIST=%PERSIST_LIST%;%JAVA_HOME%\bin"
if defined DREX_GRADLE_BIN set "PERSIST_LIST=%PERSIST_LIST%;%DREX_GRADLE_BIN%"
if defined ANDROID_HOME if exist "%ANDROID_HOME%\platform-tools" set "PERSIST_LIST=%PERSIST_LIST%;%ANDROID_HOME%\platform-tools"
if defined ANDROID_HOME if exist "%ANDROID_HOME%\cmdline-tools\latest\bin" set "PERSIST_LIST=%PERSIST_LIST%;%ANDROID_HOME%\cmdline-tools\latest\bin"
if defined VULKAN_SDK if exist "%VULKAN_SDK%\Bin" set "PERSIST_LIST=%PERSIST_LIST%;%VULKAN_SDK%\Bin"
if defined CUDA_PATH if exist "%CUDA_PATH%\bin" set "PERSIST_LIST=%PERSIST_LIST%;%CUDA_PATH%\bin"
if defined HIP_PATH if exist "%HIP_PATH%\bin" set "PERSIST_LIST=%PERSIST_LIST%;%HIP_PATH%\bin"
if defined DREX_HAILO_BIN set "PERSIST_LIST=%PERSIST_LIST%;%DREX_HAILO_BIN%"
if defined PY_DIR set "PERSIST_LIST=%PERSIST_LIST%;%PY_DIR%;%PY_DIR%\Scripts"

echo [dreX_Setup] Persisting User PATH and SDK environment variables...
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT_DIR%\scripts\setup\windows\persist_win_env.ps1" ^
    -AddPaths "%PERSIST_LIST%" ^
    -JavaHome "%JAVA_HOME%" ^
    -AndroidHome "%ANDROID_HOME%" ^
    -AndroidNdkHome "%ANDROID_NDK_HOME%" ^
    -QnnSdkRoot "%QNN_SDK_ROOT%" ^
    -VulkanSdk "%VULKAN_SDK%" ^
    -OpenVinoDir "%OPENVINO_DIR%" ^
    -CudaPath "%CUDA_PATH%" ^
    -HipPath "%HIP_PATH%"

if "%CMAKE_OK%"=="0" (
    echo [dreX_Setup] ERROR: CMake ^>= 3.25 still missing after install.
    exit /b 1
)
if "%HAS_CPP%"=="0" (
    echo [dreX_Setup] ERROR: C++23 compiler still missing after install.
    exit /b 1
)

if "%NO_BUILD%"=="1" (
    echo [dreX_Setup] Prerequisites installed and persisted ^(--no-build set^).
    exit /b 0
)

REM ----------------------------------------------------------------------------
REM 5. Build drex_probe -> Probe Hardware -> Rebuild All Targets -> Run CTest
REM ----------------------------------------------------------------------------
call :clean_stale_generator_if_needed

if exist "%BUILD_DIR%\generated\drex_compiled_config.hpp" del /f /q "%BUILD_DIR%\generated\drex_compiled_config.hpp" >nul 2>&1
if exist "%BUILD_DIR%\generated\drex_compiled_accel_config.hpp" del /f /q "%BUILD_DIR%\generated\drex_compiled_accel_config.hpp" >nul 2>&1

echo.
echo [dreX_Setup] Configuring CMake ^(Release^) in "%BUILD_DIR%"...
"%CMAKE_EXE%" -S "%ROOT_DIR%" -B "%BUILD_DIR%" %CMAKE_GEN_ARGS% -DCMAKE_BUILD_TYPE=Release -DDREX_BUILD_SHARED=ON -DDREX_BUILD_TOOLS=ON -DDREX_BUILD_TESTS=ON -DDREX_HW_PROFILE_FILE="%PROFILE%"
if errorlevel 1 (
    echo [dreX_Setup] ERROR: CMake configure failed.
    exit /b 1
)

echo [dreX_Setup] Building drex_probe...
"%CMAKE_EXE%" --build "%BUILD_DIR%" --config Release --target drex_probe --parallel
if errorlevel 1 (
    echo [dreX_Setup] ERROR: drex_probe build failed.
    exit /b 1
)

echo [dreX_Setup] Running exhaustive hardware profiler ^(drex_probe^)...
if not exist "%BUILD_DIR%\generated" mkdir "%BUILD_DIR%\generated"
"%BUILD_DIR%\drex_probe.exe" --output "%PROFILE%" --emit-header "%BUILD_DIR%\generated\drex_compiled_config.hpp"
if errorlevel 1 (
    echo [dreX_Setup] WARNING: Hardware probe returned non-zero; continuing with runtime fallback.
)

echo [dreX_Setup] Re-building ALL dreX_AI binaries, shared library ^& tests with Auto-ISA + compiled profile...
"%CMAKE_EXE%" -S "%ROOT_DIR%" -B "%BUILD_DIR%" %CMAKE_GEN_ARGS% -DCMAKE_BUILD_TYPE=Release -DDREX_BUILD_SHARED=ON -DDREX_BUILD_TOOLS=ON -DDREX_BUILD_TESTS=ON -DDREX_HW_PROFILE_FILE="%PROFILE%" >nul
"%CMAKE_EXE%" --build "%BUILD_DIR%" --config Release --parallel
if errorlevel 1 (
    echo [dreX_Setup] ERROR: Full Release build failed.
    exit /b 1
)

echo [dreX_Setup] Running CTest verification suite...
ctest --test-dir "%BUILD_DIR%" --output-on-failure
if errorlevel 1 (
    echo [dreX_Setup] ERROR: One or more CTest suites failed.
    exit /b 1
)

echo.
echo ============================================================================
echo  [dreX_Setup] Machine Setup Complete ^& Verified!
echo ============================================================================
echo   Interactive Chat : scripts\run\chat.bat
echo   Benchmark        : scripts\run\chat.bat --bench
echo   OpenAI HTTP Srv  : scripts\run\serve.bat --model ^<model.gguf^> --port 8080
echo   Test suites      : scripts\run\test.bat -L core   (labels: core, models, hardware, python, ^<stage^>)
echo   Benchmark report : scripts\run\bench.bat --model ^<model.gguf^> --batch-sizes 1,4
echo   Android APK      : scripts\build\build_android.bat apk
echo   Open a new terminal anytime - PATH and SDK env vars are now persisted.
exit /b 0

REM ============================================================================
REM Subroutines
REM ============================================================================
:detect_pci_vendors
set "PCI_NVIDIA=0"
set "PCI_AMD=0"
set "PCI_INTEL=0"
set "PCI_HAILO=0"
for /f "delims=" %%L in ('powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $v=(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | ForEach-Object { $_.PNPDeviceID + ' ' + $_.Name }); $n=(Get-CimInstance Win32_PnPEntity -ErrorAction SilentlyContinue | Where-Object { $_.Name -match 'NPU|AI Boost|Hailo' -or $_.PNPDeviceID -match 'VEN_1E60' } | ForEach-Object { $_.PNPDeviceID + ' ' + $_.Name }); $all=($v + $n) -join ' '; if($all -match 'VEN_10DE'){'NV'}; if($all -match 'VEN_1002'){'AMD'}; if($all -match 'VEN_8086'){'INT'}; if($all -match 'VEN_1E60|Hailo'){'HAILO'} } catch {}" 2^>nul') do (
    if "%%L"=="NV"    set "PCI_NVIDIA=1"
    if "%%L"=="AMD"   set "PCI_AMD=1"
    if "%%L"=="INT"   set "PCI_INTEL=1"
    if "%%L"=="HAILO" set "PCI_HAILO=1"
)
set "NEED_OPENVINO=%WITH_OPENVINO%"
if "%PCI_INTEL%"=="1" set "NEED_OPENVINO=1"
if exist "%ROOT_DIR%\lib\openvino\openvino_c.dll" set "NEED_OPENVINO=1"
exit /b 0

:install_cmake
echo [dreX_Setup] Installing Kitware.CMake...
winget install --id Kitware.CMake -e --accept-package-agreements --accept-source-agreements
exit /b 0

:install_ninja
echo [dreX_Setup] Installing Ninja-build.Ninja...
winget install --id Ninja-build.Ninja -e --accept-package-agreements --accept-source-agreements
exit /b 0

:install_git
echo [dreX_Setup] Installing Git ^(Git.MinGit portable, zero-UAC^)...
winget install --id Git.MinGit -e --accept-package-agreements --accept-source-agreements
exit /b 0

:install_python_pkg
echo [dreX_Setup] Installing Python 3.12...
winget install --id Python.Python.3.12 -e --accept-package-agreements --accept-source-agreements
exit /b 0

:install_msvc_if_needed
set "NEED_VS_INSTALL=0"
if "%HAS_MSVC%"=="0" set "NEED_VS_INSTALL=1"
if "%HAS_DML_HEADERS%"=="0" set "NEED_VS_INSTALL=1"
if "%NEED_VS_INSTALL%"=="0" exit /b 0
echo [dreX_Setup] Installing Visual Studio 2022 Build Tools ^(MSVC C++23 + Windows SDK DirectML^)...
winget install --id Microsoft.VisualStudio.2022.BuildTools -e --accept-package-agreements --accept-source-agreements --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
exit /b 0

:install_android_winget
if "%HAS_JDK%"=="0" (
    echo [dreX_Setup] Installing Eclipse Adoptium JDK 17...
    winget install --id EclipseAdoptium.Temurin.17.JDK -e --accept-package-agreements --accept-source-agreements
)
if "%HAS_ADB%"=="0" (
    echo [dreX_Setup] Installing Android Platform-Tools ^(adb^)...
    winget install --id Google.PlatformTools -e --accept-package-agreements --accept-source-agreements
)
exit /b 0

:install_vulkan_sdk
echo [dreX_Setup] Installing Khronos Vulkan SDK ^(for glslc shader compilation^)...
winget install --id KhronosGroup.VulkanSDK -e --accept-package-agreements --accept-source-agreements --silent
if errorlevel 1 echo [dreX_Setup] INFO: Vulkan SDK install skipped/needs elevation ^(runtime uses embedded SPIR-V without it^).
exit /b 0

:install_python_and_gpu_dlls
if not exist "%ROOT_DIR%\lib" mkdir "%ROOT_DIR%\lib"
if "%HAS_PY_DEPS%"=="0" (
    echo [dreX_Setup] Installing Python packages ^(numpy, pillow, huggingface_hub, safetensors, requests^)...
    "%PY_EXE%" -m pip install --disable-pip-version-check --upgrade --quiet numpy pillow huggingface_hub safetensors requests >nul 2>&1
    if errorlevel 1 (
        for %%P in (numpy pillow huggingface_hub safetensors requests) do (
            "%PY_EXE%" -m pip install --disable-pip-version-check --upgrade --quiet %%P >nul 2>&1
        )
    )
)
if "%DLL_CUDA%"=="present" if "%HAS_NVRTC%"=="0" call :stage_nvrtc
if "%DLL_CUDA%"=="present" if "%HAS_CUBLAS%"=="0" call :stage_cublas
if "%NEED_OPENVINO%"=="1" if "%HAS_OPENVINO%"=="0" call :stage_openvino_pip
exit /b 0

:stage_nvrtc
echo [dreX_Setup] Installing nvidia-cuda-nvrtc-cu12 and staging NVRTC + builtins DLLs into lib\...
"%PY_EXE%" -m pip install --disable-pip-version-check --upgrade --quiet nvidia-cuda-nvrtc-cu12 >nul 2>&1
if not errorlevel 1 (
    "%PY_EXE%" -c "import pathlib, shutil, nvidia.cuda_nvrtc as m; src=pathlib.Path(list(m.__path__)[0])/'bin'; dst=pathlib.Path(r'%ROOT_DIR%\lib'); dst.mkdir(parents=True,exist_ok=True); [shutil.copy2(p, dst/p.name) for p in src.glob('*.dll')]" >nul 2>&1
) else (
    "%PY_EXE%" -c "import pathlib, shutil, subprocess, sys, tempfile, zipfile; tmp=pathlib.Path(tempfile.mkdtemp()); subprocess.run([sys.executable,'-m','pip','download','--disable-pip-version-check','--quiet','--only-binary=:all:','--platform','win_amd64','--no-deps','nvidia-cuda-nvrtc-cu12','-d',str(tmp)]); whls=list(tmp.glob('nvidia_cuda_nvrtc*.whl')); dst=pathlib.Path(r'%ROOT_DIR%\lib'); dst.mkdir(parents=True,exist_ok=True); z=zipfile.ZipFile(whls[0]) if whls else None; [dst.joinpath(pathlib.Path(n).name).write_bytes(z.read(n)) for n in (z.namelist() if z else []) if n.lower().endswith('.dll')]; z.close() if z else None; shutil.rmtree(tmp, ignore_errors=True)" >nul 2>&1
)
exit /b 0

:stage_cublas
echo [dreX_Setup] Staging NVIDIA cuBLAS + cuBLASLt DLLs into lib\...
"%PY_EXE%" -c "import importlib.util, pathlib, shutil, sys; s=importlib.util.find_spec('torch'); p=(pathlib.Path(s.origin).parent/'lib') if s and s.origin else None; dst=pathlib.Path(r'%ROOT_DIR%\lib'); dst.mkdir(parents=True,exist_ok=True); copied=[shutil.copy2(f, dst/f.name) for f in (p.glob('cublas*.dll') if p and p.exists() else [])]; sys.exit(0 if copied else 1)" >nul 2>&1
if errorlevel 1 (
    "%PY_EXE%" -m pip install --disable-pip-version-check --upgrade --quiet nvidia-cublas-cu12 >nul 2>&1
    if not errorlevel 1 (
        "%PY_EXE%" -c "import pathlib, shutil, nvidia.cublas as m; src=pathlib.Path(list(m.__path__)[0])/'bin'; dst=pathlib.Path(r'%ROOT_DIR%\lib'); dst.mkdir(parents=True,exist_ok=True); [shutil.copy2(p, dst/p.name) for p in src.glob('cublas*.dll')]" >nul 2>&1
    ) else (
        "%PY_EXE%" -c "import pathlib, shutil, subprocess, sys, tempfile, zipfile; tmp=pathlib.Path(tempfile.mkdtemp()); subprocess.run([sys.executable,'-m','pip','download','--disable-pip-version-check','--quiet','--only-binary=:all:','--platform','win_amd64','--no-deps','nvidia-cublas-cu12','-d',str(tmp)]); whls=list(tmp.glob('nvidia_cublas*.whl')); dst=pathlib.Path(r'%ROOT_DIR%\lib'); dst.mkdir(parents=True,exist_ok=True); z=zipfile.ZipFile(whls[0]) if whls else None; [dst.joinpath(pathlib.Path(n).name).write_bytes(z.read(n)) for n in (z.namelist() if z else []) if n.lower().endswith('.dll') and 'cublas' in n.lower()]; z.close() if z else None; shutil.rmtree(tmp, ignore_errors=True)" >nul 2>&1
    )
)
exit /b 0

:stage_openvino_pip
echo [dreX_Setup] Checking/staging OpenVINO C runtime into lib\openvino\...
"%PY_EXE%" -m pip install --disable-pip-version-check --upgrade --quiet openvino >nul 2>&1
if not errorlevel 1 (
    "%PY_EXE%" -c "import pathlib, shutil, openvino as ov; libs=pathlib.Path(ov.__file__).parent/'libs'; dst=pathlib.Path(r'%ROOT_DIR%\lib\openvino'); dst.mkdir(parents=True,exist_ok=True); [shutil.copy2(f, dst/f.name) for f in libs.glob('*') if f.is_file()]" >nul 2>&1
) else (
    "%PY_EXE%" -c "import pathlib, shutil, subprocess, sys, tempfile, zipfile; tmp=pathlib.Path(tempfile.mkdtemp()); r=subprocess.run([sys.executable,'-m','pip','download','--disable-pip-version-check','--quiet','--only-binary=:all:','--python-version','3.12','--platform','win_amd64','--no-deps','openvino','-d',str(tmp)]); whls=list(tmp.glob('openvino-*.whl')); dst=pathlib.Path(r'%ROOT_DIR%\lib\openvino'); dst.mkdir(parents=True,exist_ok=True); z=zipfile.ZipFile(whls[0]) if whls else None; [dst.joinpath(pathlib.Path(n).name).write_bytes(z.read(n)) for n in (z.namelist() if z else []) if '/libs/' in n and not n.endswith('/')]; z.close() if z else None; shutil.rmtree(tmp, ignore_errors=True)" >nul 2>&1
)
if exist "%ROOT_DIR%\lib\openvino\openvino_c.dll" set "HAS_OPENVINO=1"
exit /b 0

:stage_openvino_from_dir
if exist "%ROOT_DIR%\lib\openvino\openvino_c.dll" exit /b 0
if not defined OPENVINO_DIR exit /b 0
if not exist "%OPENVINO_DIR%\runtime\bin\intel64\Release\openvino_c.dll" exit /b 0
if not exist "%ROOT_DIR%\lib\openvino" mkdir "%ROOT_DIR%\lib\openvino"
copy /Y "%OPENVINO_DIR%\runtime\bin\intel64\Release\*.dll" "%ROOT_DIR%\lib\openvino\" >nul 2>&1
copy /Y "%OPENVINO_DIR%\runtime\bin\intel64\Release\plugins.xml" "%ROOT_DIR%\lib\openvino\" >nul 2>&1
exit /b 0

:stage_directml_rt
echo [dreX_Setup] Staging DirectML.dll into lib\ from Microsoft.AI.DirectML NuGet...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$zip=Join-Path $env:TEMP 'drex_dml.zip'; Invoke-WebRequest -UseBasicParsing -Uri 'https://www.nuget.org/api/v2/package/Microsoft.AI.DirectML' -OutFile $zip; $ex=Join-Path $env:TEMP 'drex_dml'; if(Test-Path $ex){Remove-Item $ex -Recurse -Force}; Expand-Archive -Path $zip -DestinationPath $ex -Force; $dll=Join-Path $ex 'bin\x64-win\DirectML.dll'; if(Test-Path $dll){ New-Item -ItemType Directory -Force -Path '%ROOT_DIR%\lib' | Out-Null; Copy-Item $dll '%ROOT_DIR%\lib\DirectML.dll' -Force }" >nul 2>&1
exit /b 0

:install_android_sdk
echo [dreX_Setup] Installing Android SDK Platform 35, NDK 27.2.12479018, and CMake 3.22.1...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$sdk='C:\Android\Sdk'; $cl=Join-Path $sdk 'cmdline-tools\latest'; if(-not (Test-Path (Join-Path $cl 'bin\sdkmanager.bat'))){ $zip=Join-Path $env:TEMP 'cmdline-tools.zip'; Invoke-WebRequest -UseBasicParsing -Uri 'https://dl.google.com/android/repository/commandlinetools-win-11076708_latest.zip' -OutFile $zip; $tmp=Join-Path $env:TEMP 'drex_cl_tmp'; if(Test-Path $tmp){Remove-Item $tmp -Recurse -Force}; Expand-Archive -Path $zip -DestinationPath $tmp -Force; New-Item -ItemType Directory -Force -Path (Split-Path $cl) | Out-Null; Move-Item (Join-Path $tmp 'cmdline-tools') $cl -Force }"
if not exist "C:\Android\Sdk\cmdline-tools\latest\bin\sdkmanager.bat" exit /b 0
set "ANDROID_HOME=C:\Android\Sdk"
set "ANDROID_SDK_ROOT=C:\Android\Sdk"
cmd /c "echo y| C:\Android\Sdk\cmdline-tools\latest\bin\sdkmanager.bat --sdk_root=C:\Android\Sdk --licenses" >nul 2>&1
call "C:\Android\Sdk\cmdline-tools\latest\bin\sdkmanager.bat" --sdk_root=C:\Android\Sdk "platform-tools" "platforms;android-35" "build-tools;35.0.0" "ndk;27.2.12479018" "cmake;3.22.1"
exit /b 0

:write_android_local_props
powershell -NoProfile -ExecutionPolicy Bypass -Command "$p='%ROOT_DIR%\android\local.properties'; $esc=('%ANDROID_HOME%' -replace '\\','\\' -replace ':','\:'); $want='sdk.dir=' + $esc; if((-not (Test-Path $p)) -or ((Get-Content $p -Raw) -notmatch [regex]::Escape($want))){ Set-Content -Path $p -Value $want -Encoding ASCII; Write-Host '[dreX_Setup] Updated android/local.properties -> ' $want }"
exit /b 0

:stage_qnn_jnilibs
if exist "%ROOT_DIR%\android\app\src\main\jniLibs\arm64-v8a\libQnnHtp.so" exit /b 0
echo [dreX_Setup] Staging Qualcomm QAIRT Hexagon HTP libs from "%QNN_SDK_ROOT%"...
call "%ROOT_DIR%\scripts\setup\windows\install_qnn_libs.bat" "%QNN_SDK_ROOT%"
exit /b 0

:clean_stale_generator_if_needed
if not defined CMAKE_GEN_ARGS exit /b 0
if not exist "%BUILD_DIR%\CMakeCache.txt" exit /b 0
findstr /c:"CMAKE_GENERATOR:INTERNAL=Ninja" "%BUILD_DIR%\CMakeCache.txt" >nul 2>&1
if not errorlevel 1 exit /b 0
echo [dreX_Setup] Switching CMake generator to Ninja; cleaning stale cache...
del /f /q "%BUILD_DIR%\CMakeCache.txt" >nul 2>&1
rmdir /s /q "%BUILD_DIR%\CMakeFiles" >nul 2>&1
exit /b 0

:detect_python
set "HAS_PYTHON=0"
set "PY_EXE="
set "PY_DIR="
set "HAS_PY_DEPS=0"
where python >nul 2>&1
if not errorlevel 1 (
    for /f "delims=" %%I in ('python -c "import sys; print(sys.executable)" 2^>nul') do set "PY_EXE=%%I"
)
if "%PY_EXE%"=="" (
    where py >nul 2>&1
    if not errorlevel 1 (
        for /f "delims=" %%I in ('py -c "import sys; print(sys.executable)" 2^>nul') do set "PY_EXE=%%I"
    )
)
if not "%PY_EXE%"=="" if exist "%PY_EXE%" (
    set "HAS_PYTHON=1"
    for %%F in ("%PY_EXE%") do set "PY_DIR=%%~dpF"
    if "!PY_DIR:~-1!"=="\" set "PY_DIR=!PY_DIR:~0,-1!"
    "%PY_EXE%" -c "import numpy, PIL, huggingface_hub, safetensors, requests" >nul 2>&1 && set "HAS_PY_DEPS=1"
)
exit /b 0

:detect_all
set "HAS_WINGET=0"
set "HAS_CMAKE=0"
set "CMAKE_VER="
set "CMAKE_OK=0"
set "HAS_NINJA=0"
set "HAS_CPP=0"
set "CPP_DESC=none"
set "HAS_MINGW=0"
set "HAS_GIT=0"

where winget >nul 2>&1 && set "HAS_WINGET=1"
where cmake  >nul 2>&1 && set "HAS_CMAKE=1"
where ninja  >nul 2>&1 && set "HAS_NINJA=1"
where git    >nul 2>&1 && set "HAS_GIT=1"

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
    set "CPP_DESC=MSVC 2022+ vcvars64.bat"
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
    if "%HAS_CPP%"=="0" (
        set "HAS_CPP=1"
        set "CPP_DESC=Clang++"
    )
)

call :detect_python

set "HAS_DML_HEADERS=0"
set "WKITS10_INC=%ProgramFiles(x86)%\Windows Kits\10\Include"
if exist "%WKITS10_INC%" (
    dir /s /b "%WKITS10_INC%\*DirectML.h" >nul 2>&1 && (
        dir /s /b "%WKITS10_INC%\*dxcore.h" >nul 2>&1 && set "HAS_DML_HEADERS=1"
    )
)

set "DLL_OPENCL=missing"
set "DLL_VULKAN=missing"
set "DLL_DIRECTML=missing"
set "HAS_DIRECTML_RT=0"
set "DLL_CUDA=missing"
set "HAS_NVRTC=0"
set "NVRTC_DESC=missing"
set "HAS_CUBLAS=0"
set "CUBLAS_DESC=missing"
set "HAS_HIP=0"
set "HIP_DESC=not installed"
set "HAS_OPENVINO=0"
set "OPENVINO_DESC=missing"
set "HAS_HAILO=0"
set "HAILO_DESC=not installed"
set "HAS_GLSLC=0"

if exist "%SystemRoot%\System32\OpenCL.dll"   set "DLL_OPENCL=present"
if exist "%SystemRoot%\System32\vulkan-1.dll" set "DLL_VULKAN=present"
if exist "%SystemRoot%\System32\DirectML.dll" (
    set "DLL_DIRECTML=present ^(System32^)"
    set "HAS_DIRECTML_RT=1"
) else if exist "%ROOT_DIR%\lib\DirectML.dll" (
    set "DLL_DIRECTML=present ^(lib\^)"
    set "HAS_DIRECTML_RT=1"
)
if exist "%SystemRoot%\System32\nvcuda.dll"   set "DLL_CUDA=present"

where glslc >nul 2>&1 && set "HAS_GLSLC=1"

for %%N in (nvrtc64_120_0.dll nvrtc64_130_0.dll nvrtc64_112_0.dll) do (
    if exist "%ROOT_DIR%\lib\%%N" (
        set "HAS_NVRTC=1"
        set "NVRTC_DESC=%ROOT_DIR%\lib\%%N"
    ) else if defined CUDA_PATH if exist "%CUDA_PATH%\bin\%%N" (
        set "HAS_NVRTC=1"
        set "NVRTC_DESC=%CUDA_PATH%\bin\%%N"
    ) else (
        where %%N >nul 2>&1 && (
            set "HAS_NVRTC=1"
            set "NVRTC_DESC=%%N on PATH"
        )
    )
)
for %%N in (cublas64_13.dll cublas64_12.dll) do (
    if exist "%ROOT_DIR%\lib\%%N" (
        set "HAS_CUBLAS=1"
        set "CUBLAS_DESC=%ROOT_DIR%\lib\%%N"
    ) else if defined CUDA_PATH if exist "%CUDA_PATH%\bin\%%N" (
        set "HAS_CUBLAS=1"
        set "CUBLAS_DESC=%CUDA_PATH%\bin\%%N"
    ) else (
        where %%N >nul 2>&1 && (
            set "HAS_CUBLAS=1"
            set "CUBLAS_DESC=%%N on PATH"
        )
    )
)

for %%N in (amdhip64.dll amdhip64_6.dll amdhip64_7.dll) do (
    if exist "%ROOT_DIR%\lib\rocm\%%N" (
        set "HAS_HIP=1"
        set "HIP_DESC=%ROOT_DIR%\lib\rocm\%%N"
    ) else if defined HIP_PATH if exist "%HIP_PATH%\bin\%%N" (
        set "HAS_HIP=1"
        set "HIP_DESC=%HIP_PATH%\bin\%%N"
    ) else (
        where %%N >nul 2>&1 && (
            set "HAS_HIP=1"
            set "HIP_DESC=%%N on PATH"
        )
    )
)

if exist "%ROOT_DIR%\lib\openvino\openvino_c.dll" (
    set "HAS_OPENVINO=1"
    set "OPENVINO_DESC=%ROOT_DIR%\lib\openvino\openvino_c.dll"
) else if exist "%ROOT_DIR%\lib\openvino_c.dll" (
    set "HAS_OPENVINO=1"
    set "OPENVINO_DESC=%ROOT_DIR%\lib\openvino_c.dll"
) else if defined OPENVINO_DIR if exist "%OPENVINO_DIR%\runtime\bin\intel64\Release\openvino_c.dll" (
    set "HAS_OPENVINO=1"
    set "OPENVINO_DESC=%OPENVINO_DIR%\runtime\bin\intel64\Release\openvino_c.dll"
) else (
    where openvino_c.dll >nul 2>&1 && (
        set "HAS_OPENVINO=1"
        set "OPENVINO_DESC=openvino_c.dll on PATH"
    )
)

if defined DREX_HAILO_BIN (
    set "HAS_HAILO=1"
    set "HAILO_DESC=%DREX_HAILO_BIN%\hailort.dll"
) else (
    where hailort.dll >nul 2>&1 && (
        set "HAS_HAILO=1"
        set "HAILO_DESC=hailort.dll on PATH"
    )
)

set "HAS_JDK=0"
where javac >nul 2>&1 && set "HAS_JDK=1"
set "HAS_ADB=0"
where adb >nul 2>&1 && set "HAS_ADB=1"
set "HAS_GRADLEW=0"
if exist "%ROOT_DIR%\android\gradlew.bat" set "HAS_GRADLEW=1"
set "HAS_ANDROID_SDK=0"
if defined ANDROID_HOME if exist "%ANDROID_HOME%\platforms\android-35" set "HAS_ANDROID_SDK=1"
set "HAS_ANDROID_NDK=0"
if defined ANDROID_NDK_HOME if exist "%ANDROID_NDK_HOME%\build\cmake\android.toolchain.cmake" set "HAS_ANDROID_NDK=1"
set "HAS_QNN_SDK=0"
if defined QNN_SDK_ROOT if exist "%QNN_SDK_ROOT%\lib\aarch64-android\libQnnHtp.so" set "HAS_QNN_SDK=1"
set "HAS_QNN_JNILIBS=0"
if exist "%ROOT_DIR%\android\app\src\main\jniLibs\arm64-v8a\libQnnHtp.so" set "HAS_QNN_JNILIBS=1"
exit /b 0

:print_status
echo --- Toolchain Status ---
if "%CMAKE_OK%"=="1" (
    echo   [OK]   CMake         : %CMAKE_VER%
) else if "%HAS_CMAKE%"=="1" (
    echo   [WARN] CMake         : %CMAKE_VER% ^(need ^>= 3.25^)
) else (
    echo   [MISS] CMake         : not found ^(need ^>= 3.25^)
)
if "%HAS_CPP%"=="1" (
    echo   [OK]   C++23 Tool    : %CPP_DESC%
) else (
    echo   [MISS] C++23 Tool    : no MSVC, Intel oneAPI, MinGW-w64 g++, or Clang++ found
)
if "%HAS_NINJA%"=="1" (echo   [OK]   Ninja         : found) else (echo   [MISS] Ninja         : missing)
if "%HAS_GIT%"=="1"   (echo   [OK]   Git           : found) else (echo   [MISS] Git           : missing)
if "%HAS_PYTHON%"=="1" (
    echo   [OK]   Python 3      : %PY_EXE%
    if "%HAS_PY_DEPS%"=="1" (
        echo   [OK]   Python Deps   : numpy, pillow, huggingface_hub, safetensors, requests
    ) else (
        echo   [MISS] Python Deps   : some packages missing ^(numpy/pillow/huggingface_hub/safetensors/requests^)
    )
) else (
    echo   [MISS] Python 3      : not found
)

echo.
echo --- Detected Silicon ^& Accelerator Runtimes ---
echo   [HW]   PCI Vendors   : NVIDIA=%PCI_NVIDIA% ^| AMD=%PCI_AMD% ^| Intel=%PCI_INTEL% ^| Hailo=%PCI_HAILO%
if "%HAS_MSVC%"=="1" if "%HAS_DML_HEADERS%"=="1" (
    echo   [OK]   DirectML SDK  : MSVC + Windows SDK ^(DirectML.h + dxcore.h^) ready
) else (
    echo   [MISS] DirectML SDK  : VS 2022 Build Tools / Windows SDK headers missing
)
echo   [RT]   OpenCL.dll    : %DLL_OPENCL%
echo   [RT]   vulkan-1.dll  : %DLL_VULKAN%
echo   [RT]   DirectML.dll  : %DLL_DIRECTML%
if "%DLL_CUDA%"=="present" (
    echo   [RT]   nvcuda.dll    : present
    if "%HAS_NVRTC%"=="1"  (echo   [OK]   NVIDIA NVRTC  : %NVRTC_DESC%) else (echo   [MISS] NVIDIA NVRTC  : missing ^(will auto-stage^) )
    if "%HAS_CUBLAS%"=="1" (echo   [OK]   NVIDIA cuBLAS : %CUBLAS_DESC%) else (echo   [MISS] NVIDIA cuBLAS : missing ^(will auto-stage^) )
) else if "%PCI_NVIDIA%"=="1" (
    echo   [WARN] NVIDIA Driver : PCI GPU detected but nvcuda.dll missing ^(install NVIDIA GameReady/Studio Driver^)
) else (
    echo   [INFO] NVIDIA CUDA   : no NVIDIA GPU detected
)
if "%HAS_HIP%"=="1" (
    echo   [OK]   AMD ROCm/HIP  : %HIP_DESC%
) else if "%PCI_AMD%"=="1" (
    echo   [INFO] AMD ROCm/HIP  : AMD GPU detected ^(OpenCL+Vulkan+DirectML ready; install AMD HIP SDK for native ROCm^)
)
if "%HAS_OPENVINO%"=="1" (
    echo   [OK]   OpenVINO      : %OPENVINO_DESC%
) else if "%PCI_INTEL%"=="1" (
    echo   [MISS] OpenVINO      : Intel GPU/NPU detected; runtime not staged yet
) else (
    echo   [INFO] OpenVINO      : not needed ^(no Intel GPU/NPU detected; pass --with-openvino to stage^)
)
if "%HAS_HAILO%"=="1" (
    echo   [OK]   HailoRT NPU   : %HAILO_DESC%
) else if "%PCI_HAILO%"=="1" (
    echo   [WARN] HailoRT NPU   : Hailo PCIe card detected; install HailoRT Windows driver/runtime
)
if "%HAS_GLSLC%"=="1"    (echo   [OK]   Vulkan SDK    : glslc found) else (echo   [INFO] Vulkan SDK    : glslc missing ^(optional; runtime uses embedded SPIR-V^))

echo.
echo --- Android ^& Hexagon HTP NPU Toolchain ---
if "%HAS_JDK%"=="1"         (echo   [OK]   JDK 17+       : %JAVA_HOME%) else (echo   [MISS] JDK 17+       : javac not found)
if "%HAS_GRADLEW%"=="1"     (echo   [OK]   Gradle Wrap   : android\gradlew.bat ready) else (echo   [MISS] Gradle Wrap   : missing)
if "%HAS_ADB%"=="1"         (echo   [OK]   ADB           : found) else (echo   [MISS] ADB           : platform-tools missing)
if "%HAS_ANDROID_SDK%"=="1" (echo   [OK]   Android SDK   : %ANDROID_HOME% ^(API 35^)) else (echo   [MISS] Android SDK   : missing platforms\android-35)
if "%HAS_ANDROID_NDK%"=="1" (echo   [OK]   Android NDK   : %ANDROID_NDK_HOME%) else (echo   [MISS] Android NDK   : missing)
if "%HAS_QNN_SDK%"=="1" (
    echo   [OK]   QAIRT SDK     : %QNN_SDK_ROOT%
) else (
    echo   [INFO] QAIRT SDK     : not found ^(pre-bundled Hexagon jniLibs still used if present^)
)
if "%HAS_QNN_JNILIBS%"=="1" (echo   [OK]   Hexagon HTP   : libQnnHtp.so staged in android\app\src\main\jniLibs) else (echo   [INFO] Hexagon HTP   : libQnnHtp.so not yet staged)
echo.
exit /b 0
