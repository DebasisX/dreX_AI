@echo off
setlocal enabledelayedexpansion

for %%I in ("%~dp0..\..") do set "ROOT_DIR=%%~fI"

call "%ROOT_DIR%\scripts\setup\windows\win_env.bat"

set "ACTION=%~1"
if "%ACTION%"=="" set "ACTION=all"

if /I "%ACTION%"=="apk" (
    if defined QNN_SDK_ROOT if not exist "%ROOT_DIR%\android\app\src\main\jniLibs\arm64-v8a\libQnnHtp.so" (
        call "%ROOT_DIR%\scripts\setup\windows\install_qnn_libs.bat" "%QNN_SDK_ROOT%"
    )
    if not defined ANDROID_HOME (
        echo Error: ANDROID_HOME not found. Run scripts\setup\machine_setup.bat first.
        exit /b 1
    )
    echo [DREX Android] Building release APK via Gradle wrapper...
    call "%ROOT_DIR%\android\gradlew.bat" -p "%ROOT_DIR%\android" assembleRelease --no-daemon
    if !errorlevel! neq 0 exit /b 1
    copy /Y "%ROOT_DIR%\android\app\build\outputs\apk\release\app-release.apk" "%ROOT_DIR%\dreX_AI.apk" >nul
    echo [DREX Android] APK ready: "%ROOT_DIR%\dreX_AI.apk"
    exit /b 0
)

set "NDK_HOME=%ANDROID_NDK_HOME%"
if "%NDK_HOME%"=="" set "NDK_HOME=%ANDROID_NDK_ROOT%"
if "%NDK_HOME%"=="" (
    echo Error: set ANDROID_NDK_HOME or run scripts\setup\machine_setup.bat to configure the Android NDK.
    exit /b 1
)

if "%ANDROID_ABI%"=="" set "ANDROID_ABI=arm64-v8a"
if "%ANDROID_PLATFORM%"=="" set "ANDROID_PLATFORM=android-29"
if "%DREX_ISA%"=="" set "DREX_ISA=neon_dotprod"
if "%DREX_BUILD_DIR%"=="" set "DREX_BUILD_DIR=%ROOT_DIR%\build-android-%DREX_ISA%"

set "NINJA_ARG="
where ninja >nul 2>&1
if not errorlevel 1 (
    set "NINJA_ARG=-G Ninja"
) else if exist "%NDK_HOME%\prebuilt\windows-x86_64\bin\make.exe" (
    set "NINJA_ARG=-G "Unix Makefiles" -DCMAKE_MAKE_PROGRAM=%NDK_HOME%/prebuilt/windows-x86_64/bin/make.exe"
)

echo [DREX Android] NDK: "%NDK_HOME%" ^| ABI: %ANDROID_ABI% ^| API: %ANDROID_PLATFORM% ^| ISA: %DREX_ISA%

"%CMAKE_EXE%" -S "%ROOT_DIR%" -B "%DREX_BUILD_DIR%" %NINJA_ARG% ^
    -DCMAKE_TOOLCHAIN_FILE="%NDK_HOME%\build\cmake\android.toolchain.cmake" ^
    -DANDROID_ABI=%ANDROID_ABI% ^
    -DANDROID_PLATFORM=%ANDROID_PLATFORM% ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DDREX_BUILD_SHARED=ON ^
    -DDREX_NATIVE_ARCH=OFF ^
    -DDREX_LIB_DIR="%DREX_BUILD_DIR%\lib" ^
    -DDREX_ISA=%DREX_ISA%
if !errorlevel! neq 0 exit /b 1

if /I "%ACTION%"=="shared" (
    "%CMAKE_EXE%" --build "%DREX_BUILD_DIR%" --target drex_lib --parallel
) else (
    "%CMAKE_EXE%" --build "%DREX_BUILD_DIR%" --parallel
)
if !errorlevel! neq 0 exit /b 1

echo [DREX Android] Complete! Outputs in "%DREX_BUILD_DIR%"
exit /b 0
