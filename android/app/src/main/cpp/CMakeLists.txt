cmake_minimum_required(VERSION 3.22)
project(drex_jni LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(DREX_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../.." ABSOLUTE)

find_package(Threads REQUIRED)
find_library(LOG_LIB log REQUIRED)
find_library(ANDROID_LIB android REQUIRED)

add_library(drex_jni SHARED
    drex_jni.cpp
    "${DREX_ROOT}/src/hw_profile.cpp"
    "${DREX_ROOT}/src/parallel.cpp"
    "${DREX_ROOT}/src/models/qwen2.cpp"
    "${DREX_ROOT}/src/models/qwen_image.cpp"
    "${DREX_ROOT}/src/runtime.cpp"
    "${DREX_ROOT}/src/backends/backend_registry.cpp"
    "${DREX_ROOT}/src/backends/opencl/opencl_backend.cpp"
    "${DREX_ROOT}/src/backends/vulkan/vulkan_backend.cpp"
    "${DREX_ROOT}/src/backends/npu/qnn_htp_backend.cpp"
)

target_include_directories(drex_jni PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${DREX_ROOT}/include"
)

target_compile_definitions(drex_jni PRIVATE NDEBUG)

# Optional Qualcomm QNN SDK headers (when DREX_QNN_SDK_ROOT is provided, enables full QnnGraph HTP NPU execution)
if(DEFINED DREX_QNN_SDK_ROOT AND EXISTS "${DREX_QNN_SDK_ROOT}/include/QNN/QnnInterface.h")
    message(STATUS "[DREX v4 QNN] Enabling full QnnGraph Hexagon HTP NPU compilation from ${DREX_QNN_SDK_ROOT}")
    target_include_directories(drex_jni PRIVATE "${DREX_QNN_SDK_ROOT}/include/QNN")
    target_compile_definitions(drex_jni PRIVATE DREX_HAS_QNN_SDK=1)
endif()

target_compile_options(drex_jni PRIVATE
    -O3
    -ffast-math
    -fno-math-errno
    -funroll-loops
    -fomit-frame-pointer
    -march=armv8.6-a+dotprod+i8mm+bf16
    -Wall
    -Wextra
    -Wno-unused-parameter
)

target_link_libraries(drex_jni PRIVATE
    Threads::Threads
    ${LOG_LIB}
    ${ANDROID_LIB}
    m
    dl
)
