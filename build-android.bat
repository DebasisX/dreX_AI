@echo off
setlocal enabledelayedexpansion

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"

set "NDK_HOME=%ANDROID_NDK_HOME%"
if "%NDK_HOME%"=="" set "NDK_HOME=%ANDROID_NDK_ROOT%"
if "%NDK_HOME%"=="" (
    echo Error: set ANDROID_NDK_HOME or ANDROID_NDK_ROOT to your Android NDK path.
    exit /b 1
)

if "%ANDROID_ABI%"=="" set "ANDROID_ABI=arm64-v8a"
if "%ANDROID_PLATFORM%"=="" set "ANDROID_PLATFORM=android-29"
if "%DREX_ISA%"=="" set "DREX_ISA=neon_dotprod"
if "%DREX_BUILD_DIR%"=="" set "DREX_BUILD_DIR=%ROOT_DIR%\build-android-%DREX_ISA%"

set "ACTION=%~1"
if "%ACTION%"=="" set "ACTION=all"

set "CMAKE_EXE=cmake"
if exist "C:\Program Files\CMake\bin\cmake.exe" set "CMAKE_EXE=C:\Program Files\CMake\bin\cmake.exe"

set "NINJA_ARG="
where ninja >nul 2>&1
if not errorlevel 1 (
    set "NINJA_ARG=-G Ninja"
) else if exist "%NDK_HOME%\prebuilt\windows-x86_64\bin\make.exe" (
    set "NINJA_ARG=-G "Unix Makefiles" -DCMAKE_MAKE_PROGRAM=%NDK_HOME%/prebuilt/windows-x86_64/bin/make.exe"
)

echo [DREX v3 Android] NDK: "%NDK_HOME%" ^| ABI: %ANDROID_ABI% ^| API: %ANDROID_PLATFORM% ^| ISA: %DREX_ISA%

"%CMAKE_EXE%" -S "%ROOT_DIR%" -B "%DREX_BUILD_DIR%" %NINJA_ARG% ^
    -DCMAKE_TOOLCHAIN_FILE="%NDK_HOME%\build\cmake\android.toolchain.cmake" ^
    -DANDROID_ABI=%ANDROID_ABI% ^
    -DANDROID_PLATFORM=%ANDROID_PLATFORM% ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DDREX_BUILD_SHARED=ON ^
    -DDREX_NATIVE_ARCH=OFF ^
    -DDREX_LIB_DIR="%DREX_BUILD_DIR%\lib" ^
    -DDREX_ISA=%DREX_ISA%
if errorlevel 1 exit /b !errorlevel!

if /I "%ACTION%"=="shared" (
    "%CMAKE_EXE%" --build "%DREX_BUILD_DIR%" --target drex_lib
) else (
    "%CMAKE_EXE%" --build "%DREX_BUILD_DIR%"
)
if errorlevel 1 exit /b !errorlevel!

echo [DREX v3 Android] Complete! Outputs in "%DREX_BUILD_DIR%"
exit /b 0
