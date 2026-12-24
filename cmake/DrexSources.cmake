# DREX engine source list, shared by the top-level build and the Android JNI build
# (android/app/src/main/cpp/CMakeLists.txt), so both always compile the same files.
#
#   drex_engine_sources(<out_var> <repo_root>)
#
# Order follows the runtime pipeline: profiler -> tuner -> models -> execution -> hal -> kernels.
# Headers are not listed: almost all of the engine is header-only and is pulled in by these units.
# A new .cpp/.mm file must be added here (and nowhere else).

function(drex_engine_sources out_var root)
    set(_s
        ${root}/drex/profiler/hw_profile.cpp
        ${root}/drex/profiler/probes/cpu_peak.cpp
        ${root}/drex/kernels/cpu/tile/tile_registry.cpp
        ${root}/drex/kernels/cpu/tile/compact_panels.cpp
        ${root}/drex/kernels/cpu/tile/tile_amx.cpp
        ${root}/drex/kernels/cpu/tile/tile_avx512.cpp
        ${root}/drex/kernels/cpu/tile/tile_avx512vnni.cpp
        ${root}/drex/kernels/cpu/tile/tile_avx2.cpp
        ${root}/drex/kernels/cpu/tile/tile_avxvnni.cpp
        ${root}/drex/kernels/cpu/tile/tile_int8_avx2.cpp
        ${root}/drex/common/parallel.cpp
        ${root}/drex/models/decoder.cpp
        ${root}/drex/models/qwen_image.cpp
        ${root}/drex/execution/runtime.cpp
        ${root}/drex/execution/weight_prep.cpp
        ${root}/drex/tuner/quick_profile.cpp
        ${root}/drex/tuner/strategy_store.cpp
        ${root}/drex/tuner/strategy_manager.cpp
        ${root}/drex/hal/backend_registry.cpp
        # GPU / NPU backends available on every platform (all load their drivers at run time)
        ${root}/drex/kernels/gpu/opencl/opencl_backend.cpp
        ${root}/drex/kernels/gpu/vulkan/vulkan_backend.cpp
        ${root}/drex/kernels/npu/qnn_htp/qnn_htp_backend.cpp
    )
    if(NOT ANDROID AND NOT APPLE)
        list(APPEND _s
            ${root}/drex/kernels/gpu/cuda/cuda_backend.cpp
            ${root}/drex/kernels/gpu/rocm/rocm_backend.cpp
            ${root}/drex/kernels/npu/openvino/openvino_backend.cpp
        )
    endif()
    if(WIN32)
        list(APPEND _s ${root}/drex/kernels/npu/directml/directml_backend.cpp ${root}/drex/common/mingw_tls.cpp)
    endif()
    if(NOT ANDROID)
        list(APPEND _s ${root}/drex/kernels/npu/hailo/hailo_backend.cpp)
    endif()
    if(APPLE)
        list(APPEND _s ${root}/drex/kernels/gpu/metal/metal_backend.mm)
    endif()
    set(${out_var} ${_s} PARENT_SCOPE)
endfunction()
