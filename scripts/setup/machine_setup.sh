#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# dreX_AI - Complete One-Shot Linux / macOS / Raspberry Pi Machine Setup
#
# Auto-detects all accelerators present on the host (CPU, NVIDIA CUDA, AMD
# ROCm/HIP, Intel GPU/NPU OpenVINO, OpenCL, Vulkan, Apple Metal, Hailo NPU,
# Android SDK/NDK + Qualcomm QAIRT Hexagon HTP), installs required packages,
# stages runtime shared libraries into lib/, persists shell env vars, probes
# hardware, builds ALL targets, and verifies everything with CTest.
#
# Usage:
#   scripts/setup/machine_setup.sh                 # Interactive one-shot full setup
#   scripts/setup/machine_setup.sh --auto | -y     # Non-interactive install + build + test
#   scripts/setup/machine_setup.sh --check         # Read-only environment diagnostic
#   scripts/setup/machine_setup.sh --no-build      # Install/persist tools & SDKs only
#   scripts/setup/machine_setup.sh --with-hailo    # Force Hailo-8/8L hailo-all install
#   scripts/setup/machine_setup.sh --with-openvino # Force OpenVINO staging into lib/openvino/
#   scripts/setup/machine_setup.sh --android       # Also install OpenJDK 17 + Android SDK/NDK
#   scripts/setup/machine_setup.sh --help          # Show usage
# ============================================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

BUILD_DIR="${DREX_BUILD_DIR:-$ROOT_DIR/build}"
PROFILE="${DREX_PROFILE:-$ROOT_DIR/drex_hw_profile.json}"
CHECK_ONLY=0
NO_BUILD=0
AUTO_INSTALL=0
WITH_HAILO=0
WITH_OPENVINO=0
WITH_ANDROID=0

for arg in "$@"; do
    case "$arg" in
        --check)         CHECK_ONLY=1 ;;
        --no-build)      NO_BUILD=1 ;;
        --auto|-y)       AUTO_INSTALL=1 ;;
        --with-hailo)    WITH_HAILO=1 ;;
        --with-openvino) WITH_OPENVINO=1 ;;
        --android)       WITH_ANDROID=1 ;;
        --help|-h)
            cat <<'EOF'
Usage: scripts/setup/machine_setup.sh [options]
  --auto, -y        Install missing packages/runtimes without prompting
  --check           Read-only environment, PCI vendor & accelerator check
  --no-build        Install/persist tools & SDKs without CMake build/test
  --with-hailo      Install hailo-all (HailoRT NPU SDK) on Raspberry Pi OS
  --with-openvino   Install & stage OpenVINO runtime into lib/openvino/
  --android         Install OpenJDK 17 + Android SDK 35 + NDK 27.2.12479018
  --help, -h        Show this help message
EOF
            exit 0
            ;;
        *)
            echo "[dreX_Setup] Unknown option: $arg"
            exit 1
            ;;
    esac
done

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
IS_RPI=0
if [ -r /proc/device-tree/model ] && grep -qi "raspberry pi" /proc/device-tree/model 2>/dev/null; then
    IS_RPI=1
fi

PCI_NVIDIA=0
PCI_AMD=0
PCI_INTEL=0
PCI_HAILO=0
if [ "$OS_NAME" = "Linux" ]; then
    [ -e /dev/nvidia0 ] && PCI_NVIDIA=1 || true
    [ -e /dev/kfd ] && PCI_AMD=1 || true
    [ -e /dev/accel/accel0 ] && PCI_INTEL=1 || true
    ls /dev/hailo* >/dev/null 2>&1 && { PCI_HAILO=1; WITH_HAILO=1; } || true
    for vfile in /sys/class/drm/card*/device/vendor /sys/bus/pci/devices/*/vendor; do
        [ -r "$vfile" ] || continue
        v="$(cat "$vfile" 2>/dev/null || true)"
        case "$v" in
            0x10de|0x10DE) PCI_NVIDIA=1 ;;
            0x1002)        PCI_AMD=1 ;;
            0x8086)        PCI_INTEL=1 ;;
            0x1e60|0x1E60) PCI_HAILO=1; WITH_HAILO=1 ;;
        esac
    done
    [ "$PCI_INTEL" -eq 1 ] && WITH_OPENVINO=1 || true
fi

PKG_MGR="none"
if [ "$OS_NAME" = "Darwin" ]; then
    command -v brew >/dev/null 2>&1 && PKG_MGR="brew"
elif command -v apt-get >/dev/null 2>&1; then
    PKG_MGR="apt"
elif command -v dnf >/dev/null 2>&1; then
    PKG_MGR="dnf"
elif command -v pacman >/dev/null 2>&1; then
    PKG_MGR="pacman"
fi

echo "============================================================================"
echo " dreX_AI - One-Shot Unix Machine Setup"
echo "============================================================================"
echo " OS / Arch  : $OS_NAME / $ARCH_NAME (RPi=$IS_RPI)"
echo " Pkg Mgr    : $PKG_MGR"
echo " Workspace  : $ROOT_DIR"
echo ""

ver_ge() {
    local actual="$1" min_maj="$2" min_min="$3"
    local maj min
    maj="$(echo "$actual" | cut -d. -f1 | tr -cd '0-9')"
    min="$(echo "$actual" | cut -d. -f2 | tr -cd '0-9')"
    maj="${maj:-0}"
    min="${min:-0}"
    if [ "$maj" -gt "$min_maj" ]; then return 0; fi
    if [ "$maj" -eq "$min_maj" ] && [ "$min" -ge "$min_min" ]; then return 0; fi
    return 1
}

check_tools() {
    CMAKE_OK=0
    CMAKE_VER=""
    if command -v cmake >/dev/null 2>&1; then
        CMAKE_VER="$(cmake --version | head -n1 | awk '{print $3}')"
        ver_ge "$CMAKE_VER" 3 25 && CMAKE_OK=1 || true
    fi

    CPP_OK=0
    CPP_DESC="none"
    CXX_CHOICE=""
    if command -v icpx >/dev/null 2>&1; then
        CPP_OK=1; CPP_DESC="Intel oneAPI icpx"; CXX_CHOICE="icpx"
    elif command -v clang++ >/dev/null 2>&1; then
        local cver
        cver="$(clang++ -dumpversion 2>/dev/null | cut -d. -f1 | tr -cd '0-9')"
        cver="${cver:-0}"
        if [ "$OS_NAME" = "Darwin" ] || [ "$cver" -ge 17 ]; then
            CPP_OK=1; CPP_DESC="clang++ ($cver)"; CXX_CHOICE="clang++"
        else
            CPP_DESC="clang++ $cver (need >= 17)"
        fi
    fi
    if [ "$CPP_OK" -eq 0 ] && command -v g++ >/dev/null 2>&1; then
        local gver
        gver="$(g++ -dumpversion 2>/dev/null | cut -d. -f1 | tr -cd '0-9')"
        gver="${gver:-0}"
        if [ "$gver" -ge 13 ]; then
            CPP_OK=1; CPP_DESC="g++ $gver"; CXX_CHOICE="g++"
        else
            CPP_DESC="g++ $gver (need >= 13 for C++23)"
        fi
    fi

    NINJA_OK=0; command -v ninja >/dev/null 2>&1 && NINJA_OK=1
    PY_OK=0;    command -v python3 >/dev/null 2>&1 && PY_OK=1
    GIT_OK=0;   command -v git >/dev/null 2>&1 && GIT_OK=1
    PY_DEPS_OK=0
    if [ "$PY_OK" -eq 1 ]; then
        python3 -c "import numpy, PIL, huggingface_hub, safetensors, requests" >/dev/null 2>&1 && PY_DEPS_OK=1 || true
    fi

    NUMA_OK=0; VULKAN_OK=0; OPENCL_OK=0; HAILO_OK=0
    CUDA_OK="$PCI_NVIDIA"; NVRTC_OK=0; CUBLAS_OK=0
    ROCM_OK="$PCI_AMD"; HIP_LIB_OK=0; HIPRTC_OK=0; ROCBLAS_OK=0; OV_OK=0
    if [ "$OS_NAME" = "Linux" ]; then
        ([ -f /usr/include/numa.h ] || ldconfig -p 2>/dev/null | grep -q "libnuma.so") && NUMA_OK=1 || true
        ldconfig -p 2>/dev/null | grep -q "libvulkan.so" && VULKAN_OK=1 || true
        ldconfig -p 2>/dev/null | grep -q "libOpenCL.so" && OPENCL_OK=1 || true
        ldconfig -p 2>/dev/null | grep -q "libcuda.so.1" && CUDA_OK=1 || true
        if ldconfig -p 2>/dev/null | grep -q "libnvrtc.so" || ls "$ROOT_DIR"/lib/libnvrtc.so* >/dev/null 2>&1 || [ -e "${CUDA_PATH:-/usr/local/cuda}/lib64/libnvrtc.so" ]; then
            NVRTC_OK=1
        fi
        if ldconfig -p 2>/dev/null | grep -q "libcublas.so" || ls "$ROOT_DIR"/lib/libcublas.so* >/dev/null 2>&1 || [ -e "${CUDA_PATH:-/usr/local/cuda}/lib64/libcublas.so" ]; then
            CUBLAS_OK=1
        fi
        if ldconfig -p 2>/dev/null | grep -q "libamdhip64.so" || ls "${ROCM_PATH:-/opt/rocm}/lib/libamdhip64.so"* >/dev/null 2>&1 || ls "$ROOT_DIR"/lib/rocm/libamdhip64.so* >/dev/null 2>&1; then
            HIP_LIB_OK=1; ROCM_OK=1
        fi
        if ldconfig -p 2>/dev/null | grep -q "libhiprtc.so" || ls "${ROCM_PATH:-/opt/rocm}/lib/libhiprtc.so"* >/dev/null 2>&1 || ls "$ROOT_DIR"/lib/rocm/libhiprtc.so* >/dev/null 2>&1; then
            HIPRTC_OK=1
        fi
        if ldconfig -p 2>/dev/null | grep -q "librocblas.so" || ls "${ROCM_PATH:-/opt/rocm}/lib/librocblas.so"* >/dev/null 2>&1 || ls "$ROOT_DIR"/lib/rocm/librocblas.so* >/dev/null 2>&1; then
            ROCBLAS_OK=1
        fi
        if ldconfig -p 2>/dev/null | grep -q "libopenvino_c.so" || [ -f "$ROOT_DIR/lib/openvino/libopenvino_c.so" ] || [ -f "$ROOT_DIR/lib/libopenvino_c.so" ]; then
            OV_OK=1
        fi
        if [ -f /usr/include/hailo/hailort.hpp ] || ldconfig -p 2>/dev/null | grep -q "libhailort.so"; then
            HAILO_OK=1
        fi
    fi

    # Detect Qualcomm QAIRT SDK on host (for Android Hexagon HTP APK bundling)
    if [ -z "${QNN_SDK_ROOT:-}" ] || [ ! -f "${QNN_SDK_ROOT:-}/lib/aarch64-android/libQnnHtp.so" ]; then
        QNN_SDK_ROOT=""
        for d in "$HOME/qairt"/* /opt/qcom/aistack/qairt/* "$HOME"/Downloads/*/qairt/*; do
            if [ -f "$d/lib/aarch64-android/libQnnHtp.so" ]; then
                QNN_SDK_ROOT="$d"
                break
            fi
        done
    fi

    JDK_OK=0; command -v javac >/dev/null 2>&1 && JDK_OK=1
    ANDROID_HOME_DETECTED="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Android/Sdk}}"
    ANDROID_OK=0
    [ -d "$ANDROID_HOME_DETECTED/platforms/android-35" ] && ANDROID_OK=1 || true
}

check_tools

echo "--- Toolchain Status ---"
echo "  [$([ "$CMAKE_OK" -eq 1 ] && echo OK || echo MISS)]   CMake         : ${CMAKE_VER:-not found} (need >= 3.25)"
echo "  [$([ "$CPP_OK" -eq 1 ] && echo OK || echo MISS)]   C++23 Tool    : $CPP_DESC"
echo "  [$([ "$NINJA_OK" -eq 1 ] && echo OK || echo MISS)]   Ninja         : $([ "$NINJA_OK" -eq 1 ] && echo found || echo missing)"
echo "  [$([ "$GIT_OK" -eq 1 ] && echo OK || echo MISS)]   Git           : $([ "$GIT_OK" -eq 1 ] && echo found || echo missing)"
echo "  [$([ "$PY_OK" -eq 1 ] && echo OK || echo MISS)]   Python 3      : $([ "$PY_OK" -eq 1 ] && command -v python3 || echo missing)"
echo "  [$([ "$PY_DEPS_OK" -eq 1 ] && echo OK || echo MISS)]   Python Deps   : numpy, pillow, huggingface_hub, safetensors, requests"

if [ "$OS_NAME" = "Linux" ]; then
    echo ""
    echo "--- Detected Silicon & Linux Accelerator Libraries ---"
    echo "  [HW]   PCI Vendors   : NVIDIA=$PCI_NVIDIA | AMD=$PCI_AMD | Intel=$PCI_INTEL | Hailo=$PCI_HAILO"
    echo "  [$([ "$NUMA_OK" -eq 1 ] && echo OK || echo MISS)]   libnuma       : $([ "$NUMA_OK" -eq 1 ] && echo present || echo missing)"
    echo "  [$([ "$VULKAN_OK" -eq 1 ] && echo OK || echo MISS)]   libvulkan     : $([ "$VULKAN_OK" -eq 1 ] && echo present || echo missing)"
    echo "  [$([ "$OPENCL_OK" -eq 1 ] && echo OK || echo MISS)]   libOpenCL     : $([ "$OPENCL_OK" -eq 1 ] && echo present || echo missing)"
    if [ "$CUDA_OK" -eq 1 ]; then
        echo "  [$([ "$NVRTC_OK" -eq 1 ] && echo OK || echo MISS)]   NVIDIA NVRTC  : $([ "$NVRTC_OK" -eq 1 ] && echo present || echo 'missing (will auto-stage)')"
        echo "  [$([ "$CUBLAS_OK" -eq 1 ] && echo OK || echo MISS)]   NVIDIA cuBLAS : $([ "$CUBLAS_OK" -eq 1 ] && echo present || echo 'missing (will auto-stage)')"
    fi
    if [ "$ROCM_OK" -eq 1 ]; then
        echo "  [$([ "$HIP_LIB_OK" -eq 1 ] && [ "$HIPRTC_OK" -eq 1 ] && echo OK || echo INFO)]   AMD ROCm/HIP  : libamdhip64=$HIP_LIB_OK libhiprtc=$HIPRTC_OK librocblas=$ROCBLAS_OK"
    fi
    if [ "$WITH_OPENVINO" -eq 1 ] || [ "$OV_OK" -eq 1 ]; then
        echo "  [$([ "$OV_OK" -eq 1 ] && echo OK || echo MISS)]   OpenVINO      : $([ "$OV_OK" -eq 1 ] && echo present || echo 'Intel GPU/NPU detected; will stage lib/openvino/')"
    fi
    if [ "$IS_RPI" -eq 1 ] || [ "$WITH_HAILO" -eq 1 ]; then
        echo "  [$([ "$HAILO_OK" -eq 1 ] && echo OK || echo INFO)]   HailoRT SDK   : $([ "$HAILO_OK" -eq 1 ] && echo present || echo 'missing (install hailo-all on RPi OS or HailoRT .deb)')"
    fi
elif [ "$OS_NAME" = "Darwin" ]; then
    echo ""
    echo "--- macOS Frameworks ---"
    if xcode-select -p >/dev/null 2>&1; then
        echo "  [OK]   Xcode CLT     : installed (Metal + Accelerate ready)"
    else
        echo "  [MISS] Xcode CLT     : run 'xcode-select --install'"
    fi
fi
[ -n "${QNN_SDK_ROOT:-}" ] && echo "  [OK]   QAIRT SDK     : $QNN_SDK_ROOT"
echo ""

if [ "$CHECK_ONLY" -eq 1 ]; then
    if [ "$CMAKE_OK" -eq 1 ] && [ "$CPP_OK" -eq 1 ]; then
        echo "[dreX_Setup] Check PASSED: system is ready to build dreX_AI."
        exit 0
    fi
    echo "[dreX_Setup] Check FAILED: missing required CMake >= 3.25 or C++23 compiler."
    exit 1
fi

NEED_INSTALL=0
[ "$CMAKE_OK" -eq 0 ] && NEED_INSTALL=1
[ "$CPP_OK" -eq 0 ] && NEED_INSTALL=1
[ "$NINJA_OK" -eq 0 ] && NEED_INSTALL=1
[ "$GIT_OK" -eq 0 ] && NEED_INSTALL=1
[ "$PY_OK" -eq 0 ] && NEED_INSTALL=1
if [ "$OS_NAME" = "Linux" ]; then
    [ "$NUMA_OK" -eq 0 ] && NEED_INSTALL=1
    [ "$VULKAN_OK" -eq 0 ] && NEED_INSTALL=1
    [ "$OPENCL_OK" -eq 0 ] && NEED_INSTALL=1
    [ "$WITH_HAILO" -eq 1 ] && [ "$HAILO_OK" -eq 0 ] && NEED_INSTALL=1
    [ "$PCI_AMD" -eq 1 ] && [ "$HIP_LIB_OK" -eq 0 ] && NEED_INSTALL=1
fi
[ "$WITH_ANDROID" -eq 1 ] && [ "$JDK_OK" -eq 0 ] && NEED_INSTALL=1

if [ "$NEED_INSTALL" -eq 1 ]; then
    DO_INSTALL="$AUTO_INSTALL"
    if [ "$DO_INSTALL" -eq 0 ]; then
        read -r -p "[dreX_Setup] Install missing build/accelerator packages? [Y/n]: " ANS || ANS="Y"
        ANS="${ANS:-Y}"
        case "$ANS" in [Yy]*) DO_INSTALL=1 ;; *) DO_INSTALL=0 ;; esac
    fi

    if [ "$DO_INSTALL" -eq 1 ]; then
        SUDO=""
        if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
            SUDO="sudo"
        fi
        case "$PKG_MGR" in
            apt)
                $SUDO apt-get update
                PKGS=(build-essential cmake ninja-build git python3 python3-pip g++ libnuma-dev libvulkan1 mesa-vulkan-drivers vulkan-tools glslang-tools ocl-icd-libopencl1)
                if [ "$ARCH_NAME" = "x86_64" ] && [ "$PCI_INTEL" -eq 1 ]; then
                    PKGS+=(intel-opencl-icd)
                fi
                if [ "$PCI_AMD" -eq 1 ] || [ "$ARCH_NAME" = "aarch64" ]; then
                    PKGS+=(mesa-opencl-icd)
                fi
                if [ "$WITH_HAILO" -eq 1 ] && [ "$IS_RPI" -eq 1 ]; then
                    PKGS+=(hailo-all)
                fi
                if [ "$WITH_ANDROID" -eq 1 ]; then
                    PKGS+=(openjdk-17-jdk unzip curl)
                fi
                $SUDO apt-get install -y "${PKGS[@]}"
                # Attempt distro ROCm HIP/rocBLAS install if AMD GPU present and packages exist in configured repos
                if [ "$PCI_AMD" -eq 1 ] && [ "$HIP_LIB_OK" -eq 0 ]; then
                    $SUDO apt-get install -y libamdhip64-dev rocblas || $SUDO apt-get install -y hipcc rocminfo || true
                fi
                ;;
            dnf)
                PKGS=(gcc-c++ cmake ninja-build git python3 python3-pip numactl-devel vulkan-loader mesa-vulkan-drivers vulkan-tools glslang ocl-icd)
                [ "$WITH_ANDROID" -eq 1 ] && PKGS+=(java-17-openjdk-devel unzip curl)
                $SUDO dnf install -y "${PKGS[@]}"
                if [ "$PCI_AMD" -eq 1 ] && [ "$HIP_LIB_OK" -eq 0 ]; then
                    $SUDO dnf install -y rocm-hip rocm-opencl rocblas || true
                fi
                ;;
            pacman)
                PKGS=(base-devel cmake ninja git python python-pip numactl vulkan-icd-loader shaderc ocl-icd)
                [ "$WITH_ANDROID" -eq 1 ] && PKGS+=(jdk17-openjdk unzip curl)
                $SUDO pacman -Sy --needed --noconfirm "${PKGS[@]}"
                if [ "$PCI_AMD" -eq 1 ] && [ "$HIP_LIB_OK" -eq 0 ]; then
                    $SUDO pacman -Sy --needed --noconfirm hip-runtime-amd rocblas || true
                fi
                ;;
            brew)
                if ! xcode-select -p >/dev/null 2>&1; then
                    xcode-select --install || true
                fi
                brew install cmake ninja git python
                [ "$WITH_ANDROID" -eq 1 ] && brew install --cask temurin@17
                ;;
            *)
                echo "[dreX_Setup] No supported package manager found. Please install CMake >= 3.25, Ninja, GCC >= 13 / Clang >= 17, Git, Python 3."
                ;;
        esac
        check_tools
    fi
fi

if [ "$CMAKE_OK" -eq 0 ] || [ "$CPP_OK" -eq 0 ]; then
    echo "[dreX_Setup] ERROR: Required CMake >= 3.25 or C++23 compiler still missing."
    exit 1
fi

# Mark all shell scripts + Gradle wrapper executable
chmod +x "$ROOT_DIR"/scripts/*/*.sh \
    "$ROOT_DIR/android/gradlew" 2>/dev/null || true

# Install Python runtime dependencies (handling PEP 668 externally-managed-environment)
if [ "$PY_OK" -eq 1 ] && [ "$PY_DEPS_OK" -eq 0 ]; then
    echo "[dreX_Setup] Installing Python dependencies (numpy, pillow, huggingface_hub, safetensors, requests)..."
    python3 -m pip install --upgrade --quiet numpy pillow huggingface_hub safetensors requests 2>/dev/null \
        || python3 -m pip install --user --break-system-packages --upgrade --quiet numpy pillow huggingface_hub safetensors requests 2>/dev/null \
        || echo "[dreX_Setup] WARNING: pip install of some Python packages failed; continuing."
fi

# Stage NVIDIA NVRTC + builtins + cuBLAS + cuBLASLt into lib/ when NVIDIA GPU is detected
if [ "$CUDA_OK" -eq 1 ] && { [ "$NVRTC_OK" -eq 0 ] || [ "$CUBLAS_OK" -eq 0 ]; } && [ "$PY_OK" -eq 1 ]; then
    DO_NVRTC="$AUTO_INSTALL"
    if [ "$DO_NVRTC" -eq 0 ]; then
        read -r -p "[dreX_Setup] NVIDIA GPU detected; install/stage NVRTC + cuBLAS into lib/? [Y/n]: " ANS_NV || ANS_NV="Y"
        ANS_NV="${ANS_NV:-Y}"
        case "$ANS_NV" in [Yy]*) DO_NVRTC=1 ;; *) DO_NVRTC=0 ;; esac
    fi
    if [ "$DO_NVRTC" -eq 1 ]; then
        echo "[dreX_Setup] Installing nvidia-cuda-nvrtc-cu12 + nvidia-cublas-cu12 and staging into $ROOT_DIR/lib/..."
        python3 -m pip install --upgrade --quiet nvidia-cuda-nvrtc-cu12 nvidia-cublas-cu12 2>/dev/null \
            || python3 -m pip install --user --break-system-packages --upgrade --quiet nvidia-cuda-nvrtc-cu12 nvidia-cublas-cu12 2>/dev/null || true
        mkdir -p "$ROOT_DIR/lib"
        python3 - <<PY || true
import importlib.util, pathlib, shutil
dst = pathlib.Path(r"$ROOT_DIR/lib")
dst.mkdir(parents=True, exist_ok=True)
for mod in ("nvidia.cuda_nvrtc", "nvidia.cublas"):
    spec = importlib.util.find_spec(mod)
    if spec and spec.submodule_search_locations:
        src = pathlib.Path(list(spec.submodule_search_locations)[0]) / "lib"
        if src.exists():
            for p in src.glob("lib*.so*"):
                shutil.copy2(p, dst / p.name)
PY
    fi
fi

# Stage OpenVINO into lib/openvino/ when Intel GPU/NPU silicon detected or --with-openvino requested
if [ "$OS_NAME" = "Linux" ] && [ "$WITH_OPENVINO" -eq 1 ] && [ "$OV_OK" -eq 0 ] && [ "$PY_OK" -eq 1 ]; then
    echo "[dreX_Setup] Installing/staging OpenVINO C runtime into $ROOT_DIR/lib/openvino/..."
    if python3 -m pip install --upgrade --quiet openvino 2>/dev/null \
        || python3 -m pip install --user --break-system-packages --upgrade --quiet openvino 2>/dev/null; then
        python3 - <<PY || true
import pathlib, shutil, openvino as ov
libs = pathlib.Path(ov.__file__).parent / "libs"
dst = pathlib.Path(r"$ROOT_DIR/lib/openvino")
dst.mkdir(parents=True, exist_ok=True)
if libs.exists():
    for p in libs.iterdir():
        if p.is_file():
            shutil.copy2(p, dst / p.name)
PY
    else
        python3 - <<PY || true
import pathlib, shutil, subprocess, sys, tempfile, zipfile
tmp = pathlib.Path(tempfile.mkdtemp())
plat = "manylinux_2_28_x86_64" if "$(uname -m)" == "x86_64" else "manylinux_2_28_aarch64"
subprocess.run([sys.executable, "-m", "pip", "download", "--quiet", "--only-binary=:all:",
                "--python-version", "3.12", "--platform", plat, "--no-deps", "openvino", "-d", str(tmp)])
whls = list(tmp.glob("openvino-*.whl"))
dst = pathlib.Path(r"$ROOT_DIR/lib/openvino")
dst.mkdir(parents=True, exist_ok=True)
if whls:
    with zipfile.ZipFile(whls[0]) as z:
        for n in z.namelist():
            if "/libs/" in n and not n.endswith("/"):
                dst.joinpath(pathlib.Path(n).name).write_bytes(z.read(n))
shutil.rmtree(tmp, ignore_errors=True)
PY
    fi
fi

# Optional Android SDK + NDK + QNN staging
if [ "$WITH_ANDROID" -eq 1 ]; then
    ANDROID_HOME="${ANDROID_HOME:-$HOME/Android/Sdk}"
    CL_DIR="$ANDROID_HOME/cmdline-tools/latest"
    if [ ! -x "$CL_DIR/bin/sdkmanager" ]; then
        echo "[dreX_Setup] Downloading Android commandlinetools..."
        mkdir -p "$ANDROID_HOME/cmdline-tools"
        TMP_CL="$(mktemp -d)"
        CL_URL="https://dl.google.com/android/repository/commandlinetools-linux-11076708_latest.zip"
        [ "$OS_NAME" = "Darwin" ] && CL_URL="https://dl.google.com/android/repository/commandlinetools-mac-11076708_latest.zip"
        curl -fsSL "$CL_URL" -o "$TMP_CL/cl.zip"
        unzip -q "$TMP_CL/cl.zip" -d "$TMP_CL"
        mv "$TMP_CL/cmdline-tools" "$CL_DIR"
        rm -rf "$TMP_CL"
    fi
    yes | "$CL_DIR/bin/sdkmanager" --sdk_root="$ANDROID_HOME" --licenses >/dev/null 2>&1 || true
    "$CL_DIR/bin/sdkmanager" --sdk_root="$ANDROID_HOME" "platform-tools" "platforms;android-35" "build-tools;35.0.0" "ndk;27.2.12479018" "cmake;3.22.1"
    ANDROID_NDK_HOME="$ANDROID_HOME/ndk/27.2.12479018"
    printf 'sdk.dir=%s\n' "$ANDROID_HOME" > "$ROOT_DIR/android/local.properties"
fi

if [ -n "${QNN_SDK_ROOT:-}" ] && [ ! -f "$ROOT_DIR/android/app/src/main/jniLibs/arm64-v8a/libQnnHtp.so" ]; then
    echo "[dreX_Setup] Staging Qualcomm QAIRT Hexagon HTP libs from $QNN_SDK_ROOT..."
    mkdir -p "$ROOT_DIR/android/app/src/main/jniLibs/arm64-v8a"
    for f in libQnnHtp.so libQnnSystem.so libQnnHtpPrepare.so libQnnHtpV79Stub.so libQnnHtpV75Stub.so libQnnHtpV73Stub.so; do
        [ -f "$QNN_SDK_ROOT/lib/aarch64-android/$f" ] && cp -f "$QNN_SDK_ROOT/lib/aarch64-android/$f" "$ROOT_DIR/android/app/src/main/jniLibs/arm64-v8a/"
    done
    for pair in v79:libQnnHtpV79Skel.so v75:libQnnHtpV75Skel.so v73:libQnnHtpV73Skel.so; do
        arch="${pair%%:*}"; skel="${pair#*:}"
        [ -f "$QNN_SDK_ROOT/lib/hexagon-$arch/unsigned/$skel" ] && cp -f "$QNN_SDK_ROOT/lib/hexagon-$arch/unsigned/$skel" "$ROOT_DIR/android/app/src/main/jniLibs/arm64-v8a/$skel"
    done
fi

# Persist detected SDK env vars in ~/.bashrc / ~/.zshrc (idempotent marker block)
PERSIST_LINES=""
if [ "$WITH_ANDROID" -eq 1 ] && [ -n "${ANDROID_HOME:-}" ]; then
    PERSIST_LINES="${PERSIST_LINES}export ANDROID_HOME=\"$ANDROID_HOME\"\nexport ANDROID_SDK_ROOT=\"$ANDROID_HOME\"\nexport ANDROID_NDK_HOME=\"$ANDROID_NDK_HOME\"\nexport PATH=\"\$ANDROID_HOME/platform-tools:\$ANDROID_HOME/cmdline-tools/latest/bin:\$PATH\"\n"
fi
if [ -n "${QNN_SDK_ROOT:-}" ]; then
    PERSIST_LINES="${PERSIST_LINES}export QNN_SDK_ROOT=\"$QNN_SDK_ROOT\"\n"
fi
if [ -d "/opt/rocm/lib" ]; then
    PERSIST_LINES="${PERSIST_LINES}export ROCM_PATH=\"/opt/rocm\"\nexport LD_LIBRARY_PATH=\"/opt/rocm/lib:\${LD_LIBRARY_PATH:-}\"\n"
fi
if [ -n "$PERSIST_LINES" ]; then
    for RC in "$HOME/.bashrc" "$HOME/.zshrc"; do
        if [ -f "$RC" ] && ! grep -q "# >>> dreX_AI >>>" "$RC"; then
            {
                echo "# >>> dreX_AI >>>"
                printf "%b" "$PERSIST_LINES"
                echo "# <<< dreX_AI <<<"
            } >> "$RC"
        fi
    done
fi

if [ "$NO_BUILD" -eq 1 ]; then
    echo "[dreX_Setup] Prerequisites installed and configured (--no-build set)."
    exit 0
fi

CMAKE_EXTRA=()
if [ -n "${CXX:-}" ]; then
    CMAKE_EXTRA+=("-DCMAKE_CXX_COMPILER=${CXX}")
elif [ -n "$CXX_CHOICE" ]; then
    CMAKE_EXTRA+=("-DCMAKE_CXX_COMPILER=${CXX_CHOICE}")
fi
if [ "$NINJA_OK" -eq 1 ]; then
    CMAKE_EXTRA+=("-G" "Ninja")
    if [ -f "$BUILD_DIR/CMakeCache.txt" ] && ! grep -q "CMAKE_GENERATOR:INTERNAL=Ninja" "$BUILD_DIR/CMakeCache.txt"; then
        echo "[dreX_Setup] Switching CMake generator to Ninja; cleaning stale cache..."
        rm -rf "$BUILD_DIR/CMakeCache.txt" "$BUILD_DIR/CMakeFiles"
    fi
fi

JOBS="${DREX_JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"

rm -f "$BUILD_DIR/generated/drex_compiled_config.hpp" "$BUILD_DIR/generated/drex_compiled_accel_config.hpp"
echo "[dreX_Setup] Configuring CMake (Release) in $BUILD_DIR..."
cmake -S "$ROOT_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DDREX_BUILD_SHARED=ON -DDREX_BUILD_TOOLS=ON -DDREX_BUILD_TESTS=ON "-DDREX_HW_PROFILE_FILE=$PROFILE" "${CMAKE_EXTRA[@]}"

echo "[dreX_Setup] Building drex_probe..."
cmake --build "$BUILD_DIR" -j"$JOBS" --target drex_probe

echo "[dreX_Setup] Running hardware profiler (drex_probe)..."
mkdir -p "$BUILD_DIR/generated"
if "$BUILD_DIR/drex_probe" --output "$PROFILE" --emit-header "$BUILD_DIR/generated/drex_compiled_config.hpp"; then
    echo "[dreX_Setup] Re-building ALL dreX_AI binaries, shared library & tests with Auto-ISA + compiled hardware profile..."
else
    echo "[dreX_Setup] WARNING: Hardware probe returned non-zero; continuing with runtime fallback."
fi

cmake -S "$ROOT_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DDREX_BUILD_SHARED=ON -DDREX_BUILD_TOOLS=ON -DDREX_BUILD_TESTS=ON "-DDREX_HW_PROFILE_FILE=$PROFILE" "${CMAKE_EXTRA[@]}" >/dev/null
cmake --build "$BUILD_DIR" -j"$JOBS"

echo "[dreX_Setup] Running CTest verification suite..."
ctest --test-dir "$BUILD_DIR" --output-on-failure

echo ""
echo "============================================================================"
echo " [dreX_Setup] Machine Setup Complete & Verified!"
echo "============================================================================"
echo "  Interactive Chat : scripts/run/chat.sh"
echo "  Quick benchmark  : scripts/run/chat.sh --bench"
echo "  Benchmark report : scripts/run/bench.sh --model <model.gguf> --batch-sizes 1,4"
echo "  OpenAI HTTP Srv  : scripts/run/serve.sh --model <model.gguf> --port 8080"
echo "  Full test suite  : scripts/run/test.sh --full   (see tests/README.md)"
[ "$WITH_ANDROID" -eq 1 ] && echo "  Android APK      : scripts/build/build_android.sh apk"
exit 0
