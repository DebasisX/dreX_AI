param(
    [string]$AddPaths = '',
    [string]$JavaHome = '',
    [string]$AndroidHome = '',
    [string]$AndroidNdkHome = '',
    [string]$QnnSdkRoot = '',
    [string]$VulkanSdk = '',
    [string]$OpenVinoDir = '',
    [string]$CudaPath = '',
    [string]$HipPath = ''
)

$ErrorActionPreference = 'Stop'

function Set-UserVar([string]$Name, [string]$Value) {
    if ([string]::IsNullOrWhiteSpace($Value)) { return }
    if (-not (Test-Path -LiteralPath $Value)) { return }
    $norm = [System.IO.Path]::GetFullPath($Value).TrimEnd('\')
    $cur = [Environment]::GetEnvironmentVariable($Name, 'User')
    if ($cur -ne $norm) {
        [Environment]::SetEnvironmentVariable($Name, $norm, 'User')
        Write-Host "[dreX_Env] Persisted $Name = $norm"
    }
}

Set-UserVar 'JAVA_HOME'        $JavaHome
if (-not [string]::IsNullOrWhiteSpace($AndroidHome) -and (Test-Path -LiteralPath $AndroidHome)) {
    Set-UserVar 'ANDROID_HOME'     $AndroidHome
    Set-UserVar 'ANDROID_SDK_ROOT' $AndroidHome
}
Set-UserVar 'ANDROID_NDK_HOME' $AndroidNdkHome
Set-UserVar 'QNN_SDK_ROOT'     $QnnSdkRoot
Set-UserVar 'VULKAN_SDK'       $VulkanSdk
Set-UserVar 'OPENVINO_DIR'     $OpenVinoDir
Set-UserVar 'CUDA_PATH'        $CudaPath
Set-UserVar 'HIP_PATH'         $HipPath

$existingRaw = [Environment]::GetEnvironmentVariable('Path', 'User')
$existing = @()
if ($existingRaw) {
    $existing = $existingRaw -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
}

$seen = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
$finalList = [System.Collections.Generic.List[string]]::new()

foreach ($p in $existing) {
    $norm = $p.Trim().TrimEnd('\')
    if ($norm -and $seen.Add($norm)) {
        $finalList.Add($norm)
    }
}

$added = [System.Collections.Generic.List[string]]::new()
$rawList = @()
if (-not [string]::IsNullOrWhiteSpace($AddPaths)) {
    $rawList = $AddPaths -split ';'
}
foreach ($p in $rawList) {
    if ([string]::IsNullOrWhiteSpace($p)) { continue }
    $norm = $p.Trim().TrimEnd('\')
    if ((Test-Path -LiteralPath $norm) -and $seen.Add($norm)) {
        $finalList.Add($norm)
        $added.Add($norm)
    }
}

if ($added.Count -gt 0) {
    [Environment]::SetEnvironmentVariable('Path', ($finalList -join ';'), 'User')
    foreach ($a in $added) {
        Write-Host "[dreX_Env] Added to User PATH: $a"
    }
} else {
    Write-Host "[dreX_Env] User PATH already contains all detected dreX_AI tool directories."
}

# Broadcast WM_SETTINGCHANGE so new Explorer / terminal windows pick up env changes immediately.
try {
    Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class DrexEnvBroadcast {
    [DllImport("user32.dll", SetLastError = true, CharSet = CharSet.Auto)]
    public static extern IntPtr SendMessageTimeout(
        IntPtr hWnd, uint Msg, UIntPtr wParam, string lParam,
        uint fuFlags, uint uTimeout, out UIntPtr lpdwResult);
}
"@ -ErrorAction SilentlyContinue
    $res = [UIntPtr]::Zero
    [void][DrexEnvBroadcast]::SendMessageTimeout([IntPtr]0xffff, 0x001A, [UIntPtr]::Zero, 'Environment', 2, 1000, [ref]$res)
} catch {
}
