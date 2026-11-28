cmake_minimum_required(VERSION 3.25)
project(kai_v3 VERSION 3.0.0 LANGUAGES CXX)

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

option(KAI_BUILD_TESTS "Build unit and integration tests" ON)
option(KAI_BUILD_TOOLS "Build kai_probe and kai_cli tools" ON)
option(KAI_NATIVE_ARCH "Compile with -march=native / /arch:AVX2 for maximum local performance" ON)
option(KAI_ENABLE_OPENMP "Optional OpenMP fallback support" OFF)

# ---------------------------------------------------------------------------
# Compiler & ISA flags
# ---------------------------------------------------------------------------
set(KAI_COMPILE_FLAGS "")
set(KAI_LINK_LIBS "")

if(MSVC)
    list(APPEND KAI_COMPILE_FLAGS /O2 /Oi /Ot /fp:fast /W4 /wd4100 /wd4244 /wd4267)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        list(APPEND KAI_COMPILE_FLAGS /GL)
    endif()
    if(KAI_NATIVE_ARCH)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
            list(APPEND KAI_COMPILE_FLAGS /QxHost)
        else()
            list(APPEND KAI_COMPILE_FLAGS /arch:AVX2)
        endif()
    endif()
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        list(APPEND KAI_COMPILE_FLAGS -O0 -g -Wall -Wextra)
    else()
        list(APPEND KAI_COMPILE_FLAGS -O3 -ffast-math -fno-math-errno -funroll-loops -fomit-frame-pointer -Wall -Wextra -Wno-unused-parameter)
    endif()
    if(KAI_NATIVE_ARCH)
        list(APPEND KAI_COMPILE_FLAGS -march=native -mtune=native)
    else()
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
            list(APPEND KAI_COMPILE_FLAGS -mavx2 -mfma -mf16c)
        endif()
    endif()
endif()

find_package(Threads REQUIRED)
list(APPEND KAI_LINK_LIBS Threads::Threads)

if(KAI_ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        list(APPEND KAI_LINK_LIBS OpenMP::OpenMP_CXX)
        add_compile_definitions(KAI_USE_OPENMP)
    endif()
endif()

if(UNIX AND NOT APPLE)
    find_library(NUMA_LIB numa)
    if(NUMA_LIB)
        list(APPEND KAI_LINK_LIBS ${NUMA_LIB})
        add_compile_definitions(KAI_HAS_LIBNUMA)
    endif()
    list(APPEND KAI_LINK_LIBS m)
endif()

# ---------------------------------------------------------------------------
# Core Library: kai_v3
# ---------------------------------------------------------------------------
add_library(kai_v3 STATIC
    src/hw_profile.cpp
    src/parallel.cpp
    src/models/qwen2.cpp
    src/models/qwen_image.cpp
    src/runtime.cpp
)

target_include_directories(kai_v3 PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_compile_options(kai_v3 PUBLIC ${KAI_COMPILE_FLAGS})
target_link_libraries(kai_v3 PUBLIC ${KAI_LINK_LIBS})

# ---------------------------------------------------------------------------
# Tools: kai_probe (hardware probe + microkernel autotuner) & kai_cli
# ---------------------------------------------------------------------------
if(KAI_BUILD_TOOLS)
    add_executable(kai_probe tools/kai_probe.cpp)
    target_link_libraries(kai_probe PRIVATE kai_v3)

    add_executable(kai_cli tools/kai_cli.cpp)
    target_link_libraries(kai_cli PRIVATE kai_v3)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(KAI_BUILD_TESTS)
    enable_testing()
    add_executable(test_kai_v3 tests/test_kai_v3.cpp)
    target_link_libraries(test_kai_v3 PRIVATE kai_v3)
    add_test(NAME test_kai_v3 COMMAND test_kai_v3)
endif()

# ---------------------------------------------------------------------------
# Windows + IntelLLVM: Stage required Intel runtime DLLs next to executables
# so binaries run out-of-the-box in any shell without modifying PATH.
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
        set(_STAGE_TARGET "")
        if(TARGET kai_cli)
            set(_STAGE_TARGET kai_cli)
        elseif(TARGET test_kai_v3)
            set(_STAGE_TARGET test_kai_v3)
        endif()
        if(_STAGE_TARGET)
            add_custom_command(TARGET ${_STAGE_TARGET} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        ${_INTEL_RUNTIME_DLLS}
                        $<TARGET_FILE_DIR:${_STAGE_TARGET}>
                COMMENT "Staging Intel oneAPI runtime DLLs into build directory")
        endif()
    endif()
endif()
