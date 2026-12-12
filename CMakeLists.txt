cmake_minimum_required(VERSION 3.25)
project(kai_v3 VERSION 3.1.0 LANGUAGES CXX)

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

option(KAI_BUILD_SHARED "Build kai_v3 shared library (.dll on Windows, .so on Linux)" ON)
option(KAI_BUILD_TESTS  "Build unit and integration tests" ON)
option(KAI_BUILD_TOOLS  "Build kai_probe and kai_cli tools" ON)
option(KAI_NATIVE_ARCH  "Compile with -march=native / /QxHost for maximum local performance" ON)
option(KAI_ENABLE_OPENMP "Optional OpenMP fallback support" OFF)
set(KAI_ISA "auto" CACHE STRING "Target ISA override (auto, amx, avx512_bf16, avx512_vnni, avx512, avx2_vnni, avx2, amd, neon, neon_dotprod, neon_i8mm, sve, sve2)")

set(KAI_GENERATED_DIR "${CMAKE_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${KAI_GENERATED_DIR}")

# Keep static lib, shared DLL/SO, and executables in a predictable output folder
if(MSVC)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}")
endif()

# ---------------------------------------------------------------------------
# Compiler & Multi-ISA Flags (AMX / AVX-512 BF16/VNNI / AVX-VNNI / AVX2 / AMD)
# ---------------------------------------------------------------------------
set(KAI_COMPILE_FLAGS "")
set(KAI_LINK_LIBS "")

string(TOLOWER "${KAI_ISA}" _KAI_ISA_LC)

if(MSVC)
    list(APPEND KAI_COMPILE_FLAGS /O2 /Oi /Ot /fp:fast /W4 /wd4100 /wd4244 /wd4267)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        list(APPEND KAI_COMPILE_FLAGS /GL)
    endif()
    if(_KAI_ISA_LC STREQUAL "amx" OR _KAI_ISA_LC STREQUAL "amx_bf16" OR _KAI_ISA_LC STREQUAL "avx512_bf16" OR
       _KAI_ISA_LC STREQUAL "avx512_vnni" OR _KAI_ISA_LC STREQUAL "avx512" OR _KAI_ISA_LC STREQUAL "avx512f")
        if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
            list(APPEND KAI_COMPILE_FLAGS /QxHost)
        else()
            list(APPEND KAI_COMPILE_FLAGS /arch:AVX512)
        endif()
    elseif(_KAI_ISA_LC STREQUAL "avx2" OR _KAI_ISA_LC STREQUAL "avx2_fma" OR _KAI_ISA_LC STREQUAL "avx2_vnni")
        list(APPEND KAI_COMPILE_FLAGS /arch:AVX2)
    elseif(KAI_NATIVE_ARCH)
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
    if(_KAI_ISA_LC STREQUAL "amx" OR _KAI_ISA_LC STREQUAL "amx_bf16" OR _KAI_ISA_LC STREQUAL "amx_int8")
        list(APPEND KAI_COMPILE_FLAGS -march=native -mamx-tile -mamx-bf16 -mamx-int8 -mavx512bf16 -mavx512vnni)
    elseif(_KAI_ISA_LC STREQUAL "avx512_bf16")
        list(APPEND KAI_COMPILE_FLAGS -march=native -mavx512f -mavx512vl -mavx512bw -mavx512vnni -mavx512bf16)
    elseif(_KAI_ISA_LC STREQUAL "avx512_vnni")
        list(APPEND KAI_COMPILE_FLAGS -march=native -mavx512f -mavx512vl -mavx512bw -mavx512vnni)
    elseif(_KAI_ISA_LC STREQUAL "avx512" OR _KAI_ISA_LC STREQUAL "avx512f")
        list(APPEND KAI_COMPILE_FLAGS -mavx512f -mavx512vl -mavx512bw -mfma)
    elseif(_KAI_ISA_LC STREQUAL "avx2_vnni" OR _KAI_ISA_LC STREQUAL "avx_vnni")
        list(APPEND KAI_COMPILE_FLAGS -mavx2 -mfma -mf16c -mavxvnni)
    elseif(_KAI_ISA_LC STREQUAL "avx2" OR _KAI_ISA_LC STREQUAL "avx2_fma")
        list(APPEND KAI_COMPILE_FLAGS -mavx2 -mfma -mf16c)
    elseif(_KAI_ISA_LC STREQUAL "amd")
        list(APPEND KAI_COMPILE_FLAGS -march=native -mtune=native)
    elseif(_KAI_ISA_LC STREQUAL "sve2")
        list(APPEND KAI_COMPILE_FLAGS -march=armv9-a+sve2+bf16+i8mm)
    elseif(_KAI_ISA_LC STREQUAL "sve")
        list(APPEND KAI_COMPILE_FLAGS -march=armv8.2-a+sve+dotprod+fp16)
    elseif(_KAI_ISA_LC STREQUAL "neon_i8mm" OR _KAI_ISA_LC STREQUAL "i8mm")
        list(APPEND KAI_COMPILE_FLAGS -march=armv8.6-a+dotprod+i8mm+bf16)
    elseif(_KAI_ISA_LC STREQUAL "neon_dotprod" OR _KAI_ISA_LC STREQUAL "dotprod")
        list(APPEND KAI_COMPILE_FLAGS -march=armv8.2-a+dotprod+fp16)
    elseif(_KAI_ISA_LC STREQUAL "neon")
        list(APPEND KAI_COMPILE_FLAGS -march=armv8.2-a+fp16)
    elseif(KAI_NATIVE_ARCH AND NOT CMAKE_CROSSCOMPILING AND NOT ANDROID)
        list(APPEND KAI_COMPILE_FLAGS -march=native -mtune=native)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
        list(APPEND KAI_COMPILE_FLAGS -march=armv8.2-a+dotprod+fp16)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        list(APPEND KAI_COMPILE_FLAGS -mavx2 -mfma -mf16c)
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

if(UNIX AND NOT APPLE AND NOT ANDROID)
    find_library(NUMA_LIB numa)
    if(NUMA_LIB)
        list(APPEND KAI_LINK_LIBS ${NUMA_LIB})
        add_compile_definitions(KAI_HAS_LIBNUMA)
    endif()
    list(APPEND KAI_LINK_LIBS m)
elseif(ANDROID)
    list(APPEND KAI_LINK_LIBS m)
endif()

set(KAI_CORE_SOURCES
    src/hw_profile.cpp
    src/parallel.cpp
    src/models/qwen2.cpp
    src/models/qwen_image.cpp
    src/runtime.cpp
)

# ---------------------------------------------------------------------------
# Static Core Library: kai_v3 (for tools & tests)
# ---------------------------------------------------------------------------
add_library(kai_v3 STATIC ${KAI_CORE_SOURCES})
set_target_properties(kai_v3 PROPERTIES
    OUTPUT_NAME "kai_v3_static"
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(kai_v3 PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${KAI_GENERATED_DIR}>
    $<INSTALL_INTERFACE:include>
)
target_compile_options(kai_v3 PUBLIC ${KAI_COMPILE_FLAGS})
target_link_libraries(kai_v3 PUBLIC ${KAI_LINK_LIBS})

# ---------------------------------------------------------------------------
# Shared Library: kai_v3.dll (Windows) / libkai_v3.so (Linux)
# ---------------------------------------------------------------------------
if(KAI_BUILD_SHARED)
    add_library(kai_v3_shared SHARED ${KAI_CORE_SOURCES})
    set_target_properties(kai_v3_shared PROPERTIES
        OUTPUT_NAME "kai_v3"
        PREFIX "${CMAKE_SHARED_LIBRARY_PREFIX}"
        POSITION_INDEPENDENT_CODE ON
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
    target_compile_definitions(kai_v3_shared PRIVATE KAI_BUILDING_DLL)
    target_include_directories(kai_v3_shared PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${KAI_GENERATED_DIR}>
        $<INSTALL_INTERFACE:include>
    )
    target_compile_options(kai_v3_shared PRIVATE ${KAI_COMPILE_FLAGS})
    target_link_libraries(kai_v3_shared PUBLIC ${KAI_LINK_LIBS})
endif()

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
# Windows + IntelLLVM: Stage required Intel runtime DLLs next to binaries
# so kai_v3.dll, kai_cli.exe, kai_probe.exe & test_kai_v3.exe run without PATH edits.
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
        foreach(_t kai_v3_shared kai_cli kai_probe test_kai_v3)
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
