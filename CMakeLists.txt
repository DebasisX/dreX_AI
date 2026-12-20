cmake_minimum_required(VERSION 3.25)
project(drex VERSION 4.1.0 LANGUAGES CXX)

if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    set(CMAKE_CXX_STANDARD 26)
else()
    set(CMAKE_CXX_STANDARD 23)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(DREX_BUILD_SHARED "Build drex_lib shared library (.dll on Windows, .so on Linux, .dylib on macOS)" ON)
option(DREX_BUILD_TESTS  "Build unit and integration tests" ON)
option(DREX_BUILD_TOOLS  "Build drex_probe and drex_cli tools" ON)
option(DREX_NATIVE_ARCH  "Compile with -march=native / /QxHost for maximum local performance" ON)
option(DREX_ENABLE_OPENMP "Optional OpenMP fallback support" OFF)
set(DREX_ISA "auto" CACHE STRING "Target ISA override (auto, amx, avx512_bf16, avx512_vnni, avx512, avx2_vnni, avx2, amd, neon, neon_dotprod, neon_i8mm, sve, sve2)")

set(DREX_GENERATED_DIR "${CMAKE_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${DREX_GENERATED_DIR}")

if(ANDROID OR CMAKE_CROSSCOMPILING)
    set(DREX_LIB_DIR "${CMAKE_BINARY_DIR}/lib" CACHE PATH "Canonical output directory for cross-compiled drex_lib shared library")
else()
    set(DREX_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/lib" CACHE PATH "Single canonical output directory for drex_lib shared library")
endif()
file(MAKE_DIRECTORY "${DREX_LIB_DIR}")

# Keep static lib, shared DLL/SO, and executables in a predictable output folder
# (WIN32 definitions applied above)

if(MSVC)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}")
endif()

# ---------------------------------------------------------------------------
# Compiler & Multi-ISA Flags (AMX / AVX-512 BF16/VNNI / AVX-VNNI / AVX2 / AMD)
# ---------------------------------------------------------------------------
set(DREX_COMPILE_FLAGS "")
set(DREX_LINK_LIBS "")

string(TOLOWER "${DREX_ISA}" _DREX_ISA_LC)

# Automatic ISA selection from hardware profile (`drex_hw_profile.json`) when DREX_ISA=auto!
# Ensures Raspberry Pi 4 (neon), Pi 5 (neon_dotprod), Apple Silicon/S25 (neon_i8mm),
# ARMv9 servers (sve2), laptops (avx2/avx2_vnni), and Xeons (avx512_bf16/amx) automatically
# compile for the exact fastest ISA detected by `drex_probe` with ZERO manual flags.
set(DREX_HW_PROFILE_FILE "${CMAKE_CURRENT_SOURCE_DIR}/drex_hw_profile.json" CACHE FILEPATH "Optional hardware profile JSON for auto ISA selection")
if(_DREX_ISA_LC STREQUAL "auto" AND NOT ANDROID AND NOT CMAKE_CROSSCOMPILING AND EXISTS "${DREX_HW_PROFILE_FILE}" AND EXISTS "${DREX_GENERATED_DIR}/drex_compiled_config.hpp")
    file(READ "${DREX_HW_PROFILE_FILE}" _DREX_PROF_JSON)
    string(JSON _DREX_PROBED_ISA ERROR_VARIABLE _DREX_JSON_ERR GET "${_DREX_PROF_JSON}" "best_isa")
    if(NOT _DREX_JSON_ERR AND _DREX_PROBED_ISA AND NOT _DREX_PROBED_ISA STREQUAL "scalar")
        string(TOLOWER "${_DREX_PROBED_ISA}" _DREX_ISA_LC)
        message(STATUS "[DREX Auto-ISA] Selected '${_DREX_ISA_LC}' automatically from ${DREX_HW_PROFILE_FILE}")
    endif()
endif()

# (WIN32 definitions applied above)

if(MSVC)
    list(APPEND DREX_COMPILE_FLAGS /O2 /Oi /Ot /fp:precise /W4 /wd4100 /wd4244 /wd4267)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        list(APPEND DREX_COMPILE_FLAGS /GL)
    endif()
    if(_DREX_ISA_LC STREQUAL "amx" OR _DREX_ISA_LC STREQUAL "amx_bf16" OR _DREX_ISA_LC STREQUAL "avx512_bf16" OR
       _DREX_ISA_LC STREQUAL "avx512_vnni" OR _DREX_ISA_LC STREQUAL "avx512" OR _DREX_ISA_LC STREQUAL "avx512f")
        if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
            list(APPEND DREX_COMPILE_FLAGS /QxHost)
        else()
            list(APPEND DREX_COMPILE_FLAGS /arch:AVX512)
        endif()
    elseif(_DREX_ISA_LC STREQUAL "avx2" OR _DREX_ISA_LC STREQUAL "avx2_fma" OR _DREX_ISA_LC STREQUAL "avx2_vnni")
        list(APPEND DREX_COMPILE_FLAGS /arch:AVX2)
    elseif(DREX_NATIVE_ARCH)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
            list(APPEND DREX_COMPILE_FLAGS /QxHost)
        else()
            list(APPEND DREX_COMPILE_FLAGS /arch:AVX2)
        endif()
    endif()
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
else()
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        list(APPEND DREX_COMPILE_FLAGS -O0 -g -Wall -Wextra)
    else()
        # Preserve the release model arithmetic used to generate reference logits.
        # Keep finite checks enabled in the planner, cache parser and tests.
        set_property(SOURCE src/models/qwen2.cpp APPEND PROPERTY COMPILE_OPTIONS -ffinite-math-only)
        list(APPEND DREX_COMPILE_FLAGS -O3 -ffast-math -fno-finite-math-only -fno-math-errno -funroll-loops -fomit-frame-pointer -Wall -Wextra -Wno-unused-parameter)
    endif()
    if(_DREX_ISA_LC STREQUAL "amx" OR _DREX_ISA_LC STREQUAL "amx_bf16" OR _DREX_ISA_LC STREQUAL "amx_int8")
        list(APPEND DREX_COMPILE_FLAGS -march=native -mamx-tile -mamx-bf16 -mamx-int8 -mavx512bf16 -mavx512vnni)
    elseif(_DREX_ISA_LC STREQUAL "avx512_bf16")
        list(APPEND DREX_COMPILE_FLAGS -march=native -mavx512f -mavx512vl -mavx512bw -mavx512vnni -mavx512bf16)
    elseif(_DREX_ISA_LC STREQUAL "avx512_vnni")
        list(APPEND DREX_COMPILE_FLAGS -march=native -mavx512f -mavx512vl -mavx512bw -mavx512vnni)
    elseif(_DREX_ISA_LC STREQUAL "avx512" OR _DREX_ISA_LC STREQUAL "avx512f")
        list(APPEND DREX_COMPILE_FLAGS -mavx512f -mavx512vl -mavx512bw -mfma)
    elseif(_DREX_ISA_LC STREQUAL "avx2_vnni" OR _DREX_ISA_LC STREQUAL "avx_vnni")
        list(APPEND DREX_COMPILE_FLAGS -mavx2 -mfma -mf16c -mavxvnni)
    elseif(_DREX_ISA_LC STREQUAL "avx2" OR _DREX_ISA_LC STREQUAL "avx2_fma")
        list(APPEND DREX_COMPILE_FLAGS -mavx2 -mfma -mf16c)
    elseif(_DREX_ISA_LC STREQUAL "amd")
        list(APPEND DREX_COMPILE_FLAGS -march=native -mtune=native)
    elseif(_DREX_ISA_LC STREQUAL "sve2")
        list(APPEND DREX_COMPILE_FLAGS -march=armv9-a+sve2+bf16+i8mm)
    elseif(_DREX_ISA_LC STREQUAL "sve")
        list(APPEND DREX_COMPILE_FLAGS -march=armv8.2-a+sve+dotprod+fp16)
    elseif(_DREX_ISA_LC STREQUAL "neon_i8mm" OR _DREX_ISA_LC STREQUAL "i8mm")
        list(APPEND DREX_COMPILE_FLAGS -march=armv8.6-a+dotprod+i8mm+bf16)
    elseif(_DREX_ISA_LC STREQUAL "neon_dotprod" OR _DREX_ISA_LC STREQUAL "dotprod")
        list(APPEND DREX_COMPILE_FLAGS -march=armv8.2-a+dotprod+fp16)
    elseif(_DREX_ISA_LC STREQUAL "neon")
        list(APPEND DREX_COMPILE_FLAGS -march=armv8-a)
    elseif(DREX_NATIVE_ARCH AND NOT CMAKE_CROSSCOMPILING AND NOT ANDROID)
        list(APPEND DREX_COMPILE_FLAGS -march=native -mtune=native)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
        list(APPEND DREX_COMPILE_FLAGS -march=armv8-a)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        list(APPEND DREX_COMPILE_FLAGS -mavx2 -mfma -mf16c)
    endif()
endif()

find_package(Threads REQUIRED)
list(APPEND DREX_LINK_LIBS Threads::Threads)

if(DREX_ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        list(APPEND DREX_LINK_LIBS OpenMP::OpenMP_CXX)
        add_compile_definitions(DREX_USE_OPENMP)
    endif()
endif()

if(UNIX AND NOT APPLE AND NOT ANDROID)
    find_library(NUMA_LIB numa)
    if(NUMA_LIB)
        list(APPEND DREX_LINK_LIBS ${NUMA_LIB})
        add_compile_definitions(DREX_HAS_LIBNUMA)
    endif()
    list(APPEND DREX_LINK_LIBS m dl)
elseif(ANDROID)
    list(APPEND DREX_LINK_LIBS m dl)
endif()

set(DREX_CORE_SOURCES
    src/hw_profile.cpp
    src/parallel.cpp
    src/models/qwen2.cpp
    src/models/qwen_image.cpp
    src/runtime.cpp
    src/strategy_store.cpp
    src/strategy_manager.cpp
    src/backends/backend_registry.cpp
    src/backends/opencl/opencl_backend.cpp
    src/backends/vulkan/vulkan_backend.cpp
    src/backends/npu/qnn_htp_backend.cpp
)
if(NOT ANDROID AND NOT APPLE)
    list(APPEND DREX_CORE_SOURCES
        src/backends/cuda/cuda_backend.cpp
        src/backends/rocm/rocm_backend.cpp
        src/backends/npu/openvino_backend.cpp
    )
endif()
if(WIN32)
    list(APPEND DREX_CORE_SOURCES src/backends/npu/directml_backend.cpp)
endif()
if(NOT ANDROID)
    list(APPEND DREX_CORE_SOURCES src/backends/npu/hailo_backend.cpp)
endif()

# Auto-detect HailoRT C++ SDK (e.g. `sudo apt install hailo-all` on Raspberry Pi OS)
find_path(DREX_HAILORT_INCLUDE_DIR NAMES hailo/hailort.hpp PATHS /usr/include /usr/local/include)
find_library(DREX_HAILORT_LIB NAMES hailort PATHS /usr/lib /usr/local/lib /usr/lib/aarch64-linux-gnu)
if(DREX_HAILORT_INCLUDE_DIR AND DREX_HAILORT_LIB)
    message(STATUS "[DREX Hailo NPU] Found HailoRT SDK (${DREX_HAILORT_LIB}) — enabling native VDevice + InferModel::run_async!")
    add_compile_definitions(DREX_HAS_HAILORT=1)
    include_directories(${DREX_HAILORT_INCLUDE_DIR})
    list(APPEND DREX_LINK_LIBS ${DREX_HAILORT_LIB})
else()
    message(STATUS "[DREX Hailo NPU] HailoRT headers not installed — using zero-dependency dynamic probe fallback.")
endif()
if(APPLE)
    list(APPEND DREX_CORE_SOURCES src/backends/metal/metal_backend.mm)
    set_source_files_properties(src/backends/metal/metal_backend.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    list(APPEND DREX_LINK_LIBS "-framework Metal" "-framework Foundation")
endif()

# ---------------------------------------------------------------------------
# Static Core Library: drex_static (for tools & tests)
# ---------------------------------------------------------------------------
add_library(drex_static STATIC ${DREX_CORE_SOURCES})
set_target_properties(drex_static PROPERTIES
    OUTPUT_NAME "drex_static"
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(drex_static PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${DREX_GENERATED_DIR}>
    $<INSTALL_INTERFACE:include>
)
target_compile_options(drex_static PUBLIC ${DREX_COMPILE_FLAGS})
target_link_libraries(drex_static PUBLIC ${DREX_LINK_LIBS})

# ---------------------------------------------------------------------------
# Shared Library: drex_lib.dll (Windows) / libdrex_lib.so (Linux) / libdrex_lib.dylib (macOS)
# ---------------------------------------------------------------------------
if(DREX_BUILD_SHARED)
    add_library(drex_lib SHARED ${DREX_CORE_SOURCES})
    if(WIN32)
        set(_DREX_SHARED_PREFIX "")
    else()
        set(_DREX_SHARED_PREFIX "${CMAKE_SHARED_LIBRARY_PREFIX}")
    endif()
    set_target_properties(drex_lib PROPERTIES
        OUTPUT_NAME "drex_lib"
        PREFIX "${_DREX_SHARED_PREFIX}"
        POSITION_INDEPENDENT_CODE ON
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        RUNTIME_OUTPUT_DIRECTORY "${DREX_LIB_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${DREX_LIB_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_DEBUG "${DREX_LIB_DIR}"
        LIBRARY_OUTPUT_DIRECTORY "${DREX_LIB_DIR}"
        LIBRARY_OUTPUT_DIRECTORY_RELEASE "${DREX_LIB_DIR}"
        LIBRARY_OUTPUT_DIRECTORY_DEBUG "${DREX_LIB_DIR}"
        ARCHIVE_OUTPUT_DIRECTORY "${DREX_LIB_DIR}"
        ARCHIVE_OUTPUT_DIRECTORY_RELEASE "${DREX_LIB_DIR}"
        ARCHIVE_OUTPUT_DIRECTORY_DEBUG "${DREX_LIB_DIR}"
    )
    target_compile_definitions(drex_lib PRIVATE DREX_BUILDING_DLL)
    target_include_directories(drex_lib PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${DREX_GENERATED_DIR}>
        $<INSTALL_INTERFACE:include>
    )
    target_compile_options(drex_lib PRIVATE ${DREX_COMPILE_FLAGS})
    target_link_libraries(drex_lib PUBLIC ${DREX_LINK_LIBS})
    if(MINGW)
        target_link_options(drex_lib PRIVATE -static-libgcc -static-libstdc++)
    endif()
endif()

# ---------------------------------------------------------------------------
# Tools: drex_probe (hardware probe + microkernel autotuner) & drex_cli
# ---------------------------------------------------------------------------
if(DREX_BUILD_TOOLS)
    add_executable(drex_probe tools/drex_probe.cpp)
    target_link_libraries(drex_probe PRIVATE drex_static)

    add_executable(drex_cli tools/drex_cli.cpp)
    target_link_libraries(drex_cli PRIVATE drex_static)

    add_executable(drex_serve tools/drex_serve.cpp)
    target_link_libraries(drex_serve PRIVATE drex_static)
    if(WIN32)
        target_link_libraries(drex_serve PRIVATE ws2_32)
    endif()
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(DREX_BUILD_TESTS)
    enable_testing()
    add_executable(test_drex_core tests/test_drex_v3.cpp)
    target_link_libraries(test_drex_core PRIVATE drex_static)
    add_test(NAME test_drex_core COMMAND test_drex_core)

    add_executable(test_drex_hetero tests/test_drex_v4_hetero.cpp)
    target_link_libraries(test_drex_hetero PRIVATE drex_static)
    add_test(NAME test_drex_hetero COMMAND test_drex_hetero)

    if(DREX_BUILD_SHARED AND NOT CMAKE_CROSSCOMPILING)
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_FOUND)
            add_test(NAME test_python_shared COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_python_shared.py")
            set_tests_properties(test_python_shared PROPERTIES ENVIRONMENT "DREX_SHARED_LIB=$<TARGET_FILE:drex_lib>")
        endif()
    endif()

    # Layered test suite (core / models / devices / hardware): see tests/README.md
    add_subdirectory(tests)
endif()

# ---------------------------------------------------------------------------
# Windows + IntelLLVM: Stage required Intel runtime DLLs next to binaries
# so drex_lib.dll, drex_cli.exe, drex_probe.exe & tests run without PATH edits.
# ---------------------------------------------------------------------------
if(WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    get_filename_component(_INTEL_COMPILER_BIN "${CMAKE_CXX_COMPILER}" DIRECTORY)
    set(_INTEL_RUNTIME_DLLS "")
    foreach(_dll svml_dispmd.dll libmmd.dll)
        if(EXISTS "${_INTEL_COMPILER_BIN}/${_dll}")
            list(APPEND _INTEL_RUNTIME_DLLS "${_INTEL_COMPILER_BIN}/${_dll}")
        endif()
    endforeach()
    if(_INTEL_RUNTIME_DLLS)
        foreach(_t drex_lib drex_cli drex_probe drex_serve test_drex_core test_drex_hetero)
            if(TARGET ${_t})
                add_custom_command(TARGET ${_t} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                            ${_INTEL_RUNTIME_DLLS}
                            $<TARGET_FILE_DIR:${_t}>
                    COMMENT "Staging Intel oneAPI runtime DLLs for ${_t}")
            endif()
        endforeach()
    endif()
endif()
