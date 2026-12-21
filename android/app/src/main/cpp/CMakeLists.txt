cmake_minimum_required(VERSION 3.22)
project(drex_jni LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(DREX_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../.." ABSOLUTE)

find_package(Threads REQUIRED)
find_library(LOG_LIB log REQUIRED)
find_library(ANDROID_LIB android REQUIRED)

# Same engine sources as the desktop build (single list in cmake/DrexSources.cmake; Android picks
# the OpenCL, Vulkan and QNN HTP backends automatically).
include("${DREX_ROOT}/cmake/DrexSources.cmake")
drex_engine_sources(DREX_ENGINE_SOURCES "${DREX_ROOT}")
add_library(drex_jni SHARED
    drex_jni.cpp
    ${DREX_ENGINE_SOURCES}
)

target_include_directories(drex_jni PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${DREX_ROOT}"
)

target_compile_definitions(drex_jni PRIVATE NDEBUG)

# Optional Qualcomm QNN SDK headers (when DREX_QNN_SDK_ROOT is provided, enables full QnnGraph HTP NPU execution)
set(_qnn_inc_dir "")
if(DEFINED DREX_QNN_SDK_ROOT)
    if(EXISTS "${DREX_QNN_SDK_ROOT}/include/QNN/QnnInterface.h")
        set(_qnn_inc_dir "${DREX_QNN_SDK_ROOT}/include/QNN")
    else()
        file(GLOB _qnn_nested "${DREX_QNN_SDK_ROOT}/*/include/QNN/QnnInterface.h")
        if(_qnn_nested)
            list(GET _qnn_nested 0 _qnn_hdr)
            get_filename_component(_qnn_inc_dir "${_qnn_hdr}" DIRECTORY)
        endif()
    endif()
endif()
if(_qnn_inc_dir)
    message(STATUS "[DREX v4 QNN] Enabling full QnnGraph Hexagon HTP NPU compilation from ${_qnn_inc_dir}")
    target_include_directories(drex_jni PRIVATE "${_qnn_inc_dir}")
    target_compile_definitions(drex_jni PRIVATE DREX_HAS_QNN_SDK=1)
endif()

set(DREX_ANDROID_ISA "armv8.6-a+dotprod+i8mm+bf16" CACHE STRING "Target ARM64 ISA extensions for Android JNI")

target_compile_options(drex_jni PRIVATE
    -O3
    -ffast-math
    -fno-math-errno
    -funroll-loops
    -fomit-frame-pointer
    -Wall
    -Wextra
    -Wno-unused-parameter
)
if(ANDROID_ABI STREQUAL "arm64-v8a")
    target_compile_options(drex_jni PRIVATE "-march=${DREX_ANDROID_ISA}")
endif()

target_link_libraries(drex_jni PRIVATE
    Threads::Threads
    ${LOG_LIB}
    ${ANDROID_LIB}
    m
    dl
)
