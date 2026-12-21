@echo off
REM ============================================================================
REM dreX_AI - Shared Windows Compiler, SDK & Toolchain Environment Setup
REM
REM Discovers Visual Studio 2022/2026 (vcvars64.bat), Intel oneAPI (setvars.bat),
REM CMake, Ninja, Git, MinGW/MSYS2, JDK 17+, Gradle, Android SDK/NDK, QAIRT NPU,
REM Vulkan SDK, and OpenVINO, updating the caller's session environment.
REM
REM Usage:
REM   call scripts\setup\windows\win_env.bat               -> Load MSVC/oneAPI & set tool vars
REM   call scripts\setup\windows\win_env.bat --check-only  -> Detect paths without vcvars call
REM ============================================================================

set "WIN_ENV_CHECK_ONLY=0"
if /I "%~1"=="--check-only" set "WIN_ENV_CHECK_ONLY=1"

REM vcvars64.bat and setvars.bat call helper scripts from their own folder by bare name. This variable forbids
REM that, and the Intel library paths would then be missing without any message (LNK1104: libircmt.lib).
set "NoDefaultCurrentDirectoryInExePath="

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

REM --- Core build & CLI tools ---
if exist "%ProgramFiles%\CMake\bin" set "PATH=%ProgramFiles%\CMake\bin;%PATH%"
if exist "%ProgramFiles%\Git\cmd" set "PATH=%ProgramFiles%\Git\cmd;%PATH%"
if exist "%LocalAppData%\Programs\Git\cmd" set "PATH=%LocalAppData%\Programs\Git\cmd;%PATH%"
if exist "C:\mingw64\bin" set "PATH=C:\mingw64\bin;%PATH%"
if exist "C:\msys64\ucrt64\bin" set "PATH=C:\msys64\ucrt64\bin;%PATH%"
if exist "%LocalAppData%\Microsoft\WinGet\Links" set "PATH=%LocalAppData%\Microsoft\WinGet\Links;%PATH%"

for /f "delims=" %%D in ('dir /b /ad "%LocalAppData%\Microsoft\WinGet\Packages\Git.MinGit*" 2^>nul') do (
    if exist "%LocalAppData%\Microsoft\WinGet\Packages\%%D\cmd\git.exe" (
        set "DREX_GIT_BIN=%LocalAppData%\Microsoft\WinGet\Packages\%%D\cmd"
        set "PATH=%LocalAppData%\Microsoft\WinGet\Packages\%%D\cmd;%PATH%"
    )
)
for /f "delims=" %%D in ('dir /b /ad "%LocalAppData%\Microsoft\WinGet\Packages\Ninja-build.Ninja*" 2^>nul') do (
    if exist "%LocalAppData%\Microsoft\WinGet\Packages\%%D\ninja.exe" (
        set "DREX_NINJA_BIN=%LocalAppData%\Microsoft\WinGet\Packages\%%D"
        set "PATH=%LocalAppData%\Microsoft\WinGet\Packages\%%D;%PATH%"
    )
)
for /f "delims=" %%D in ('dir /b /ad "%LocalAppData%\Microsoft\WinGet\Packages\BrechtSanders.WinLibs*" 2^>nul') do (
    if exist "%LocalAppData%\Microsoft\WinGet\Packages\%%D\mingw64\bin" (
        set "PATH=%LocalAppData%\Microsoft\WinGet\Packages\%%D\mingw64\bin;%PATH%"
    )
)

REM --- JDK 17+ ---
if defined JAVA_HOME if not exist "%JAVA_HOME%\bin\javac.exe" set "JAVA_HOME="
if not defined JAVA_HOME (
    for /d %%D in ("%ProgramFiles%\Eclipse Adoptium\jdk-17*" "%ProgramFiles%\Eclipse Adoptium\jdk-21*" "C:\jdk-17*") do (
        if not defined JAVA_HOME if exist "%%~D\bin\javac.exe" set "JAVA_HOME=%%~D"
    )
)
if defined JAVA_HOME if exist "%JAVA_HOME%\bin" set "PATH=%JAVA_HOME%\bin;%PATH%"

REM --- Gradle standalone ---
set "DREX_GRADLE_BIN="
for /d %%D in ("C:\gradle\gradle-*") do (
    if exist "%%~D\bin\gradle.bat" (
        set "DREX_GRADLE_BIN=%%~D\bin"
        set "PATH=%%~D\bin;%PATH%"
    )
)

REM --- Android SDK & NDK ---
if defined ANDROID_HOME if not exist "%ANDROID_HOME%" set "ANDROID_HOME="
if not defined ANDROID_HOME (
    if exist "C:\Android\Sdk\platforms" set "ANDROID_HOME=C:\Android\Sdk"
)
if not defined ANDROID_HOME (
    if exist "%LocalAppData%\Android\Sdk\platforms" set "ANDROID_HOME=%LocalAppData%\Android\Sdk"
)
if defined ANDROID_HOME (
    set "ANDROID_SDK_ROOT=%ANDROID_HOME%"
    if exist "%ANDROID_HOME%\platform-tools" set "PATH=%ANDROID_HOME%\platform-tools;%PATH%"
    if exist "%ANDROID_HOME%\cmdline-tools\latest\bin" set "PATH=%ANDROID_HOME%\cmdline-tools\latest\bin;%PATH%"
)

if defined ANDROID_NDK_HOME if not exist "%ANDROID_NDK_HOME%\build\cmake\android.toolchain.cmake" set "ANDROID_NDK_HOME="
if not defined ANDROID_NDK_HOME if exist "C:\android-ndk-r27c\build\cmake\android.toolchain.cmake" (
    set "ANDROID_NDK_HOME=C:\android-ndk-r27c"
)
if not defined ANDROID_NDK_HOME if defined ANDROID_HOME (
    for /d %%D in ("%ANDROID_HOME%\ndk\*") do (
        if exist "%%~D\build\cmake\android.toolchain.cmake" set "ANDROID_NDK_HOME=%%~D"
    )
)

REM --- Qualcomm QAIRT SDK (Hexagon HTP NPU) ---
if defined QNN_SDK_ROOT if not exist "%QNN_SDK_ROOT%\lib\aarch64-android\libQnnHtp.so" set "QNN_SDK_ROOT="
if not defined QNN_SDK_ROOT (
    for /d %%D in ("C:\Qualcomm\QAIRT\*" "%USERPROFILE%\qairt\*") do (
        if not defined QNN_SDK_ROOT if exist "%%~D\lib\aarch64-android\libQnnHtp.so" set "QNN_SDK_ROOT=%%~D"
    )
)
if not defined QNN_SDK_ROOT (
    for /d %%A in ("%USERPROFILE%\Downloads\*") do (
        if exist "%%~A\qairt" (
            for /d %%D in ("%%~A\qairt\*") do (
                if not defined QNN_SDK_ROOT if exist "%%~D\lib\aarch64-android\libQnnHtp.so" set "QNN_SDK_ROOT=%%~D"
            )
        )
    )
)

REM --- Vulkan SDK (optional glslc shader compiler) ---
if defined VULKAN_SDK if not exist "%VULKAN_SDK%\Bin\glslc.exe" set "VULKAN_SDK="
if not defined VULKAN_SDK (
    for /d %%D in ("C:\VulkanSDK\*") do (
        if exist "%%~D\Bin\glslc.exe" set "VULKAN_SDK=%%~D"
    )
)
if defined VULKAN_SDK if exist "%VULKAN_SDK%\Bin" set "PATH=%VULKAN_SDK%\Bin;%PATH%"

REM --- OpenVINO Runtime (Intel NPU / GPU) ---
if defined OPENVINO_DIR if not exist "%OPENVINO_DIR%" set "OPENVINO_DIR="
if not defined OPENVINO_DIR (
    for /d %%D in ("%ProgramFiles(x86)%\Intel\openvino*" "C:\openvino*") do (
        if exist "%%~D\runtime\bin\intel64\Release\openvino_c.dll" set "OPENVINO_DIR=%%~D"
    )
)
if defined OPENVINO_DIR if exist "%OPENVINO_DIR%\runtime\bin\intel64\Release" (
    set "PATH=%OPENVINO_DIR%\runtime\bin\intel64\Release;%PATH%"
)

REM --- NVIDIA CUDA Toolkit (optional when lib\ NVRTC/cuBLAS already staged) ---
if defined CUDA_PATH if not exist "%CUDA_PATH%\bin" set "CUDA_PATH="
if not defined CUDA_PATH (
    for /d %%D in ("%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v*") do (
        if exist "%%~D\bin\nvcuda.dll" (
            set "CUDA_PATH=%%~D"
        ) else if exist "%%~D\bin" (
            set "CUDA_PATH=%%~D"
        )
    )
)
if defined CUDA_PATH if exist "%CUDA_PATH%\bin" set "PATH=%CUDA_PATH%\bin;%PATH%"

REM --- AMD ROCm / HIP SDK ---
if defined HIP_PATH if not exist "%HIP_PATH%\bin" set "HIP_PATH="
if not defined HIP_PATH (
    for /d %%D in ("%ProgramFiles%\AMD\ROCm\*") do (
        if exist "%%~D\bin\amdhip64*.dll" set "HIP_PATH=%%~D"
    )
)
if defined HIP_PATH if exist "%HIP_PATH%\bin" set "PATH=%HIP_PATH%\bin;%PATH%"

REM --- HailoRT PCIe NPU Runtime ---
set "DREX_HAILO_BIN="
if exist "%ProgramFiles%\HailoRT\bin\hailort.dll" (
    set "DREX_HAILO_BIN=%ProgramFiles%\HailoRT\bin"
    set "PATH=%ProgramFiles%\HailoRT\bin;%PATH%"
)

set "CMAKE_EXE=cmake"
if exist "%ProgramFiles%\CMake\bin\cmake.exe" set "CMAKE_EXE=%ProgramFiles%\CMake\bin\cmake.exe"

set "CMAKE_GEN_ARGS="
where ninja >nul 2>&1 && set "CMAKE_GEN_ARGS=-G Ninja"

set "WIN_ENV_CHECK_ONLY="
