#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# dreX_AI (DREX v4.0) - Linux / macOS / Raspberry Pi Machine Setup Script
#
# Checks and installs required build tools (CMake >= 3.25, Ninja, C++23
# compiler), optional NUMA/OpenCL/Vulkan/Hailo packages, marks shell scripts
# executable, builds drex_probe + drex_cli, and runs hardware profiling.
#
# Usage:
#   ./machine_setup.sh               # Check/install tools, build, and probe HW
#   ./machine_setup.sh --check       # Read-only environment diagnostic report
#   ./machine_setup.sh --no-build    # Check/install prerequisites only
#   ./machine_setup.sh --auto | -y   # Auto-install missing packages via pkg mgr
#   ./machine_setup.sh --with-hailo  # Also install hailo-all on Raspberry Pi OS
#   ./machine_setup.sh --help        # Show usage
# ============================================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

BUILD_DIR="${DREX_BUILD_DIR:-$ROOT_DIR/build}"
PROFILE="$ROOT_DIR/drex_hw_profile.json"
CHECK_ONLY=0
NO_BUILD=0
AUTO_INSTALL=0
WITH_HAILO=0

for arg in "$@"; do
    case "$arg" in
        --check)      CHECK_ONLY=1 ;;
        --no-build)   NO_BUILD=1 ;;
        --auto|-y)    AUTO_INSTALL=1 ;;
        --with-hailo) WITH_HAILO=1 ;;
        --help|-h)
            cat <<'EOF'
Usage: ./machine_setup.sh [--check] [--no-build] [--auto|-y] [--with-hailo] [--help]
  --check       Read-only environment and accelerator diagnostic report
  --no-build    Check/install prerequisites without building or probing
  --auto, -y    Install missing packages without prompting
  --with-hailo  Install hailo-all (HailoRT NPU SDK) on Raspberry Pi OS
  --help, -h    Show this help message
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
echo " dreX_AI (DREX v4.0) - Unix Machine Setup"
echo "============================================================================"
echo " OS / Arch  : $OS_NAME / $ARCH_NAME (RPi=$IS_RPI)"
echo " Pkg Mgr    : $PKG_MGR"
echo " Workspace  : $ROOT_DIR"
echo ""

ver_ge() {
    # Usage: ver_ge <actual> <min_major> <min_minor>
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
        CPP_OK=1
        CPP_DESC="Intel oneAPI icpx"
        CXX_CHOICE="icpx"
    elif command -v clang++ >/dev/null 2>&1; then
        local cver
        cver="$(clang++ -dumpversion 2>/dev/null | cut -d. -f1 | tr -cd '0-9')"
        cver="${cver:-0}"
        if [ "$OS_NAME" = "Darwin" ] || [ "$cver" -ge 17 ]; then
            CPP_OK=1
            CPP_DESC="clang++ ($cver)"
            CXX_CHOICE="clang++"
        else
            CPP_DESC="clang++ $cver (need >= 17)"
        fi
    fi
    if [ "$CPP_OK" -eq 0 ] && command -v g++ >/dev/null 2>&1; then
        local gver
        gver="$(g++ -dumpversion 2>/dev/null | cut -d. -f1 | tr -cd '0-9')"
        gver="${gver:-0}"
        if [ "$gver" -ge 13 ]; then
            CPP_OK=1
            CPP_DESC="g++ $gver"
            CXX_CHOICE="g++"
        else
            CPP_DESC="g++ $gver (need >= 13 for C++23)"
        fi
    fi

    NINJA_OK=0; command -v ninja >/dev/null 2>&1 && NINJA_OK=1
    PY_OK=0;    command -v python3 >/dev/null 2>&1 && PY_OK=1
    GIT_OK=0;   command -v git >/dev/null 2>&1 && GIT_OK=1

    NUMA_OK=0
    if [ "$OS_NAME" = "Linux" ]; then
        if [ -f /usr/include/numa.h ] || ldconfig -p 2>/dev/null | grep -q "libnuma.so"; then
            NUMA_OK=1
        fi
    fi

    VULKAN_OK=0
    OPENCL_OK=0
    HAILO_OK=0
    CUDA_OK=0
    NVRTC_OK=0
    if [ "$OS_NAME" = "Linux" ]; then
        ldconfig -p 2>/dev/null | grep -q "libvulkan.so" && VULKAN_OK=1 || true
        ldconfig -p 2>/dev/null | grep -q "libOpenCL.so" && OPENCL_OK=1 || true
        (ldconfig -p 2>/dev/null | grep -q "libcuda.so.1" || [ -e /dev/nvidia0 ]) && CUDA_OK=1 || true
        if ldconfig -p 2>/dev/null | grep -q "libnvrtc.so" || [ -e "$ROOT_DIR/lib/libnvrtc.so.12" ] || [ -e "$ROOT_DIR/lib/libnvrtc.so" ]; then
            NVRTC_OK=1
        fi
        [ -f /usr/include/hailo/hailort.hpp ] && HAILO_OK=1 || true
    fi
}

check_tools

echo "--- Toolchain Status ---"
if [ "$CMAKE_OK" -eq 1 ]; then
    echo "  [OK]   CMake        : $CMAKE_VER"
elif [ -n "$CMAKE_VER" ]; then
    echo "  [WARN] CMake        : $CMAKE_VER (need >= 3.25)"
else
    echo "  [MISS] CMake        : not found (need >= 3.25)"
fi

if [ "$CPP_OK" -eq 1 ]; then
    echo "  [OK]   C++23 Tool   : $CPP_DESC"
else
    echo "  [MISS] C++23 Tool   : $CPP_DESC"
fi

echo "  [$([ "$NINJA_OK" -eq 1 ] && echo OK || echo INFO)]   Ninja        : $([ "$NINJA_OK" -eq 1 ] && echo found || echo 'not found (optional, faster builds)')"
echo "  [$([ "$PY_OK" -eq 1 ] && echo OK || echo INFO)]   Python 3     : $([ "$PY_OK" -eq 1 ] && echo found || echo 'not found (optional, native chat uses C++ BPE)')"
echo "  [$([ "$GIT_OK" -eq 1 ] && echo OK || echo INFO)]   Git          : $([ "$GIT_OK" -eq 1 ] && echo found || echo 'not found')"

if [ "$OS_NAME" = "Linux" ]; then
    echo ""
    echo "--- Linux Accelerator & NUMA Libraries ---"
    echo "  [$([ "$NUMA_OK" -eq 1 ] && echo OK || echo INFO)]   libnuma      : $([ "$NUMA_OK" -eq 1 ] && echo present || echo 'not installed (optional multi-socket NUMA)')"
    echo "  [$([ "$VULKAN_OK" -eq 1 ] && echo OK || echo INFO)]   libvulkan    : $([ "$VULKAN_OK" -eq 1 ] && echo present || echo 'not installed (optional GPU Vulkan backend)')"
    echo "  [$([ "$OPENCL_OK" -eq 1 ] && echo OK || echo INFO)]   libOpenCL    : $([ "$OPENCL_OK" -eq 1 ] && echo present || echo 'not installed (optional GPU OpenCL backend)')"
    if [ "$CUDA_OK" -eq 1 ]; then
        echo "  [$([ "$NVRTC_OK" -eq 1 ] && echo OK || echo MISS)]   NVIDIA NVRTC : $([ "$NVRTC_OK" -eq 1 ] && echo present || echo 'not found (needed for CUDA backend)')"
    fi
    if [ "$IS_RPI" -eq 1 ] || [ "$WITH_HAILO" -eq 1 ]; then
        echo "  [$([ "$HAILO_OK" -eq 1 ] && echo OK || echo INFO)]   HailoRT SDK  : $([ "$HAILO_OK" -eq 1 ] && echo present || echo 'not installed (pass --with-hailo to install hailo-all)')"
    fi
elif [ "$OS_NAME" = "Darwin" ]; then
    echo ""
    echo "--- macOS Frameworks ---"
    if xcode-select -p >/dev/null 2>&1; then
        echo "  [OK]   Xcode CLT    : installed (Metal + Foundation ready)"
    else
        echo "  [MISS] Xcode CLT    : run 'xcode-select --install'"
    fi
fi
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
if [ "$OS_NAME" = "Linux" ]; then
    [ "$NUMA_OK" -eq 0 ] && NEED_INSTALL=1
    [ "$VULKAN_OK" -eq 0 ] && NEED_INSTALL=1
    [ "$OPENCL_OK" -eq 0 ] && NEED_INSTALL=1
    [ "$WITH_HAILO" -eq 1 ] && [ "$HAILO_OK" -eq 0 ] && NEED_INSTALL=1
fi

if [ "$NEED_INSTALL" -eq 1 ]; then
    DO_INSTALL="$AUTO_INSTALL"
    if [ "$DO_INSTALL" -eq 0 ]; then
        read -r -p "[dreX_Setup] Install missing build/accelerator packages? [Y/n]: " ANS || ANS="Y"
        ANS="${ANS:-Y}"
        case "$ANS" in
            [Yy]*) DO_INSTALL=1 ;;
            *) DO_INSTALL=0 ;;
        esac
    fi

    if [ "$DO_INSTALL" -eq 1 ]; then
        SUDO=""
        if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
            SUDO="sudo"
        fi
        case "$PKG_MGR" in
            apt)
                $SUDO apt-get update
                PKGS=(build-essential cmake ninja-build g++ libnuma-dev libvulkan1 mesa-vulkan-drivers ocl-icd-libopencl1)
                if [ "$WITH_HAILO" -eq 1 ]; then
                    PKGS+=(hailo-all)
                fi
                $SUDO apt-get install -y "${PKGS[@]}"
                ;;
            dnf)
                $SUDO dnf install -y gcc-c++ cmake ninja-build numactl-devel vulkan-loader mesa-vulkan-drivers ocl-icd
                ;;
            pacman)
                $SUDO pacman -Sy --needed --noconfirm base-devel cmake ninja numactl vulkan-icd-loader ocl-icd
                ;;
            brew)
                if ! xcode-select -p >/dev/null 2>&1; then
                    xcode-select --install || true
                fi
                brew install cmake ninja
                ;;
            *)
                if [ "$OS_NAME" = "Darwin" ]; then
                    echo "[dreX_Setup] Install Xcode CLT ('xcode-select --install') and Homebrew CMake ('brew install cmake ninja')."
                else
                    echo "[dreX_Setup] No supported package manager found. Please install CMake >= 3.25, Ninja, and GCC >= 13 / Clang >= 17."
                fi
                ;;
        esac
        check_tools
    fi
fi

if [ "$CMAKE_OK" -eq 0 ] || [ "$CPP_OK" -eq 0 ]; then
    echo "[dreX_Setup] ERROR: Required CMake >= 3.25 or C++23 compiler still missing."
    exit 1
fi

# Ensure shell launchers are executable
chmod +x \
    "$ROOT_DIR/profile.sh" \
    "$ROOT_DIR/build_lib.sh" \
    "$ROOT_DIR/build.sh" \
    "$ROOT_DIR/bench.sh" \
    "$ROOT_DIR/chat_linux.sh" \
    "$ROOT_DIR/build-android.sh" \
    "$ROOT_DIR/machine_setup.sh" 2>/dev/null || true

    if [ "$CUDA_OK" -eq 1 ] && [ "$NVRTC_OK" -eq 0 ] && [ "$PY_OK" -eq 1 ]; then
        DO_NVRTC="$AUTO_INSTALL"
        if [ "$DO_NVRTC" -eq 0 ]; then
            read -r -p "[dreX_Setup] NVIDIA GPU detected; install/stage NVRTC (nvidia-cuda-nvrtc-cu12) into lib/? [Y/n]: " ANS_NV || ANS_NV="Y"
            ANS_NV="${ANS_NV:-Y}"
            case "$ANS_NV" in [Yy]*) DO_NVRTC=1 ;; *) DO_NVRTC=0 ;; esac
        fi
        if [ "$DO_NVRTC" -eq 1 ]; then
            echo "[dreX_Setup] Installing nvidia-cuda-nvrtc-cu12 + nvidia-cublas-cu12 and staging into $ROOT_DIR/lib/..."
            python3 -m pip install --upgrade --quiet nvidia-cuda-nvrtc-cu12 nvidia-cublas-cu12 || true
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

if [ "$NO_BUILD" -eq 1 ]; then
    echo "[dreX_Setup] Prerequisites verified (--no-build set)."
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
fi

JOBS="${DREX_JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"

rm -f "$BUILD_DIR/generated/drex_compiled_config.hpp" "$BUILD_DIR/generated/drex_compiled_accel_config.hpp"
echo "[dreX_Setup] Configuring CMake (Release) in $BUILD_DIR..."
cmake -S "$ROOT_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DDREX_BUILD_TOOLS=ON "${CMAKE_EXTRA[@]}"

echo "[dreX_Setup] Building drex_probe, drex_cli, and drex_lib..."
cmake --build "$BUILD_DIR" -j"$JOBS" --target drex_probe drex_cli drex_lib

echo "[dreX_Setup] Running hardware profiler (drex_probe)..."
mkdir -p "$BUILD_DIR/generated"
if "$BUILD_DIR/drex_probe" --output "$PROFILE" --emit-header "$BUILD_DIR/generated/drex_compiled_config.hpp"; then
    echo "[dreX_Setup] Re-building drex_cli and shared library with Auto-ISA + compiled hardware profile..."
    cmake -S "$ROOT_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DDREX_BUILD_TOOLS=ON "${CMAKE_EXTRA[@]}" >/dev/null
    cmake --build "$BUILD_DIR" -j"$JOBS" --target drex_cli drex_lib
else
    echo "[dreX_Setup] WARNING: Hardware probe returned non-zero; continuing with runtime fallback."
fi

echo ""
echo "[dreX_Setup] Setup complete! Launch dreX_AI anytime with:"
echo "  ./chat_linux.sh"
echo "  ./chat_linux.sh --bench"
