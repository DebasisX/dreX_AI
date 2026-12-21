@echo off
setlocal enabledelayedexpansion

if "%~1"=="" (
    echo Usage: scripts\install_qnn_libs.bat ^<path-to-extracted-QAIRT-SDK-root^>
    echo.
    echo Download Qualcomm AI Runtime ^(QAIRT^) Community SDK from:
    echo   https://softwarecenter.qualcomm.com/catalog/item/Qualcomm_AI_Runtime_Community
    echo Extract it, then run this script to bundle Hexagon HTP v79/v75 NPU libs into the APK.
    exit /b 1
)

set "QAIRT_ROOT=%~1"
set "DST_DIR=%~dp0..\..\..\android\app\src\main\jniLibs\arm64-v8a"
mkdir "%DST_DIR%" 2>nul

echo [DREX v4 QNN] Copying ARM64 Android HTP host libraries...
for %%F in (libQnnHtp.so libQnnSystem.so libQnnHtpPrepare.so libQnnHtpV79Stub.so libQnnHtpV75Stub.so libQnnHtpV73Stub.so) do (
    if exist "%QAIRT_ROOT%\lib\aarch64-android\%%F" (
        copy /Y "%QAIRT_ROOT%\lib\aarch64-android\%%F" "%DST_DIR%\" >nul
        echo   + %%F
    )
)

echo [DREX v4 QNN] Copying Hexagon DSP Skel libraries (v79 = S25 Ultra / 8 Elite, v75 = 8 Gen 3, v73 = 8s Gen 4)...
for %%A in ("v79:libQnnHtpV79Skel.so" "v75:libQnnHtpV75Skel.so" "v73:libQnnHtpV73Skel.so") do (
    for /f "tokens=1,2 delims=:" %%V in ("%%~A") do (
        if exist "%QAIRT_ROOT%\lib\hexagon-%%V\unsigned\%%W" (
            copy /Y "%QAIRT_ROOT%\lib\hexagon-%%V\unsigned\%%W" "%DST_DIR%\%%W" >nul
            echo   + %%W
        )
    )
)

echo [DREX v4 QNN] Done! Rebuild APK with: cd android ^&^& gradle assembleRelease
exit /b 0
