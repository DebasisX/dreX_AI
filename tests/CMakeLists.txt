# DREX test suites. The folders mirror drex/ (one binary per stage); see tests/README.md.
#
#   ctest -L <stage>    common | profiler | tuner | planner | loader | models | kernels | hal | execution
#   ctest -L core       everything that needs no model fixtures and no accelerator
#   ctest -L models     end-to-end model correctness (HF oracle fixtures, synthetic families)
#   ctest -L hardware   GPU / NPU backends (each case skips when its device or driver is absent)
set(DREX_TESTS_DIR ${CMAKE_CURRENT_SOURCE_DIR})

# drex_add_test(<name> SOURCES <files...> LABELS <labels...> [SUITE <title>] [ARGS <args...>] [OWN_MAIN])
# Sources that use DREX_TEST get the shared main (framework/main.cpp) unless OWN_MAIN is given.
function(drex_add_test name)
    cmake_parse_arguments(T "OWN_MAIN" "SUITE" "SOURCES;LABELS;ARGS" ${ARGN})
    set(_src ${T_SOURCES})
    if(NOT T_OWN_MAIN)
        list(APPEND _src ${DREX_TESTS_DIR}/framework/main.cpp)
    endif()
    if(NOT T_SUITE)
        set(T_SUITE "${name}")
    endif()
    add_executable(${name} ${_src})
    target_link_libraries(${name} PRIVATE drex_static)
    target_include_directories(${name} PRIVATE ${DREX_TESTS_DIR})
    target_compile_definitions(${name} PRIVATE DREX_TESTS_SOURCE_DIR="${DREX_TESTS_DIR}" DREX_TEST_SUITE="${T_SUITE}")
    add_test(NAME ${name} COMMAND ${name} ${T_ARGS})
    # Suites must not depend on, or write to, the strategy cache of the user running them
    set_tests_properties(${name} PROPERTIES LABELS "${T_LABELS}" ENVIRONMENT "DREX_TUNE=off")
endfunction()

add_subdirectory(common)
add_subdirectory(profiler)
add_subdirectory(tuner)
add_subdirectory(planner)
add_subdirectory(loader)
add_subdirectory(models)
add_subdirectory(kernels)
add_subdirectory(hal)
add_subdirectory(execution)
add_subdirectory(starter)
