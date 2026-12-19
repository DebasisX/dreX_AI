# DREX layered test suite (see tests/README.md).
#   ctest -L core       kernel & component unit tests
#   ctest -L models     end-to-end model correctness vs. the HuggingFace oracle
#   ctest -L hardware   per-backend (CUDA/ROCm/OpenCL/Vulkan/Metal/NPU) parity, skipped when absent
#   ctest -L device     device-class profiles (android / laptop / server / edge)
set(DREX_TESTS_DIR ${CMAKE_CURRENT_SOURCE_DIR})

function(drex_add_test name)
    cmake_parse_arguments(T "" "" "SOURCES;LABELS;ARGS" ${ARGN})
    add_executable(${name} ${T_SOURCES})
    target_link_libraries(${name} PRIVATE drex_static)
    target_include_directories(${name} PRIVATE ${DREX_TESTS_DIR})
    target_compile_definitions(${name} PRIVATE DREX_TESTS_SOURCE_DIR="${DREX_TESTS_DIR}")
    add_test(NAME ${name} COMMAND ${name} ${T_ARGS})
    # Suites must not depend on, or write to, the strategy cache of the user running them
    set_tests_properties(${name} PROPERTIES LABELS "${T_LABELS}" ENVIRONMENT "DREX_TUNE=off")
endfunction()

drex_add_test(drex_test_kernels    SOURCES core/test_kernels.cpp    LABELS "core")
drex_add_test(drex_test_strategy   SOURCES core/test_strategy.cpp   LABELS "core")
drex_add_test(drex_test_tuner      SOURCES core/test_tuner.cpp      LABELS "core")
drex_add_test(drex_test_manager    SOURCES core/test_manager.cpp    LABELS "core")
drex_add_test(drex_test_tokenizer SOURCES core/test_tokenizer.cpp  LABELS "core")
drex_add_test(drex_test_models     SOURCES models/test_model_e2e.cpp LABELS "models")
drex_add_test(drex_test_hardware   SOURCES hardware/test_backends.cpp LABELS "hardware")
drex_add_test(drex_test_v6_profile SOURCES hardware/test_v6_profile.cpp LABELS "hardware")
