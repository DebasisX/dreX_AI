cmake_minimum_required(VERSION 3.25)

# The version lives in drex/version.hpp (single source of truth, also used by the Android build).
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/drex/version.hpp" _drex_ver REGEX "^#define DREX_VERSION_(MAJOR|MINOR|PATCH) ")
foreach(_l IN LISTS _drex_ver)
    if(_l MATCHES "^#define DREX_VERSION_([A-Z]+) ([0-9]+)")
        set(_DREX_V_${CMAKE_MATCH_1} ${CMAKE_MATCH_2})
    endif()
endforeach()
project(drex VERSION ${_DREX_V_MAJOR}.${_DREX_V_MINOR}.${_DREX_V_PATCH} LANGUAGES CXX)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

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

option(DREX_PORTABLE "One folder for every x86-64 CPU: an engine per CPU level and starters that choose (cmake/DrexPortable.cmake)" OFF)
set(DREX_CPU_LEVEL "" CACHE STRING "Compile for exactly this CPU level instead of this machine (cmake/DrexLevels.cmake)")

set(DREX_GENERATED_DIR "${CMAKE_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${DREX_GENERATED_DIR}")

if(ANDROID OR CMAKE_CROSSCOMPILING)
    set(DREX_LIB_DIR "${CMAKE_BINARY_DIR}/lib" CACHE PATH "Canonical output directory for cross-compiled drex_lib shared library")
else()
    set(DREX_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/lib" CACHE PATH "Single canonical output directory for drex_lib shared library")
endif()
file(MAKE_DIRECTORY "${DREX_LIB_DIR}")

# Keep static lib, shared DLL/SO, and executables in a predictable output folder

if(MSVC)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}")
endif()


include(DrexLevels)
include(DrexIsa)   # -> DREX_COMPILE_FLAGS / DREX_LINK_LIBS for the selected ISA

find_package(Threads REQUIRED)
list(APPEND DREX_LINK_LIBS Threads::Threads)

# The runtime libraries of MinGW go into the programs. As DLLs, Windows would take the first ones on PATH, and those that
# Git for Windows ships do not fit: every program then stops with 0xc0000139 (entry point not found).
if(MINGW)
    add_link_options(-static)
    # Windows keeps the stack aligned to 16 bytes only, but GCC (bug 54412) writes 32- and 64-byte vectors to it with moves
    # that fault on such addresses. The assembler can encode them as the moves that do not; on aligned data both are as fast.
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag(-Wa,-muse-unaligned-vector-move DREX_HAS_UNALIGNED_VECTOR_MOVE)
    if(DREX_HAS_UNALIGNED_VECTOR_MOVE)
        add_compile_options(-Wa,-muse-unaligned-vector-move)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|x86")
        message(WARNING "The assembler is older than binutils 2.38: programs that use AVX can crash. Update MinGW-w64.")
    endif()
endif()

if(DREX_ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        list(APPEND DREX_LINK_LIBS OpenMP::OpenMP_CXX)
        add_compile_definitions(DREX_USE_OPENMP)
    endif()
endif()

if(UNIX AND NOT APPLE AND NOT ANDROID)
    list(APPEND DREX_LINK_LIBS m dl)
elseif(ANDROID)
    list(APPEND DREX_LINK_LIBS m dl)
endif()


include(DrexSources)
drex_engine_sources(DREX_CORE_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}")

# Auto-detect HailoRT C++ SDK (e.g. `sudo apt install hailo-all` on Raspberry Pi OS)
find_path(DREX_HAILORT_INCLUDE_DIR NAMES hailo/hailort.hpp PATHS /usr/include /usr/local/include)
find_library(DREX_HAILORT_LIB NAMES hailort PATHS /usr/lib /usr/local/lib /usr/lib/aarch64-linux-gnu)
if(DREX_HAILORT_INCLUDE_DIR AND DREX_HAILORT_LIB AND NOT DREX_PORTABLE)
    message(STATUS "[DREX Hailo NPU] Found HailoRT SDK (${DREX_HAILORT_LIB}) — enabling native VDevice + InferModel::run_async!")
    add_compile_definitions(DREX_HAS_HAILORT=1)
    include_directories(${DREX_HAILORT_INCLUDE_DIR})
    list(APPEND DREX_LINK_LIBS ${DREX_HAILORT_LIB})
else()
    message(STATUS "[DREX Hailo NPU] HailoRT headers not installed — using zero-dependency dynamic probe fallback.")
endif()
if(APPLE)
    set_source_files_properties(drex/kernels/gpu/metal/metal_backend.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    list(APPEND DREX_LINK_LIBS "-framework Metal" "-framework Foundation")
endif()

if(DREX_PORTABLE)
    include(DrexPortable)
    return()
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
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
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
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<BUILD_INTERFACE:${DREX_GENERATED_DIR}>
        $<INSTALL_INTERFACE:include>
    )
    target_compile_options(drex_lib PRIVATE ${DREX_COMPILE_FLAGS})
    target_link_libraries(drex_lib PUBLIC ${DREX_LINK_LIBS})
endif()

# ---------------------------------------------------------------------------
# Tools: drex_probe (hardware probe + microkernel autotuner) & drex_cli
# ---------------------------------------------------------------------------
if(DREX_BUILD_TOOLS)
    add_executable(drex_probe tools/drex_probe.cpp)
    target_link_libraries(drex_probe PRIVATE drex_static)

    add_executable(drex_kbench tools/drex_kbench.cpp)
    target_link_libraries(drex_kbench PRIVATE drex_static)
    add_executable(drex_servebench tools/drex_servebench.cpp)
    target_link_libraries(drex_servebench PRIVATE drex_static)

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
    # C++ stage suites (tests/<stage>/, mirroring drex/): see tests/README.md
    add_subdirectory(tests)

    # Python SDK through the shared library (python/tests/)
    if(DREX_BUILD_SHARED AND NOT CMAKE_CROSSCOMPILING)
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_FOUND)
            add_test(NAME python_shared_lib COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/python/tests/test_shared_lib.py")
            set_tests_properties(python_shared_lib PROPERTIES LABELS "python;execution;core"
                ENVIRONMENT "DREX_SHARED_LIB=$<TARGET_FILE:drex_lib>;DREX_TUNE=off")
            add_test(NAME python_next_steps COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/python/tests/test_next_steps.py")
            set_tests_properties(python_next_steps PROPERTIES LABELS "python;core")
        endif()
    endif()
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
        foreach(_t drex_lib drex_cli drex_probe drex_serve)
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
