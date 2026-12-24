# All-CPU build (-DDREX_PORTABLE=ON): one folder that runs at full speed on every x86-64 CPU with AVX2.
#
#   <build>/dist/drex_cli, drex_serve, ...     starters: a few KB, compiled for any x86-64 CPU
#   <build>/dist/drex_lib.dll | libdrex_lib.so the C API, passed on to the engine module
#   <build>/dist/drex_engine-<level>.dll|.so   the engine with all tools, once per CPU level
#
# Each engine is a library of its own because C++ templates and inline functions compiled for different instruction sets must
# never meet in one linker step: the linker keeps one copy, and an AVX-512 copy crashes other CPUs.
# Included once from the top-level CMakeLists.txt, in place of the targets for this machine.

if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64" OR APPLE OR ANDROID)
    message(FATAL_ERROR "[DREX] DREX_PORTABLE is for x86-64 Windows and Linux")
endif()

set(DREX_LEVELS "${DREX_ALL_LEVELS}" CACHE STRING "CPU levels of an all-CPU build (fewer levels build faster)")
set(DREX_DIST_DIR "${CMAKE_BINARY_DIR}/dist")
set(_tools cli serve probe kbench servebench)

# One output folder for all configurations and target kinds
function(_drex_dist target)
    foreach(_kind RUNTIME LIBRARY)
        set_target_properties(${target} PROPERTIES ${_kind}_OUTPUT_DIRECTORY "${DREX_DIST_DIR}" ${_kind}_OUTPUT_DIRECTORY_RELEASE "${DREX_DIST_DIR}")
    endforeach()
    target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${DREX_GENERATED_DIR}")
    # The C++ runtime inside each file: the folder must work on machines without this compiler
    if(MSVC)
        set_target_properties(${target} PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    elseif(MINGW)
        target_link_options(${target} PRIVATE -static) # its thread library too
    else()
        target_link_options(${target} PRIVATE -static-libgcc -static-libstdc++)
    endif()
endfunction()

if(NOT MSVC)
    # Export the C API and nothing else, not even the C++ runtime's symbols
    file(WRITE "${DREX_GENERATED_DIR}/exports.map" "{ global: drex_*; local: *; };\n")
    set(_exports "-Wl,--version-script=${DREX_GENERATED_DIR}/exports.map" -Wl,-Bsymbolic)
endif()

# ---- engines ----
set(_tool_sources "")
foreach(_t IN LISTS _tools)
    list(APPEND _tool_sources tools/drex_${_t}.cpp)
    set_source_files_properties(tools/drex_${_t}.cpp PROPERTIES COMPILE_DEFINITIONS "main=drex_main_${_t}")
endforeach()
foreach(_level IN LISTS DREX_LEVELS)
    drex_level_flags(${_level} _flags)
    set(_e drex_engine-${_level})
    add_library(${_e} MODULE ${DREX_CORE_SOURCES} ${_tool_sources} drex/starter/engine.cpp)
    set_target_properties(${_e} PROPERTIES PREFIX "" CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
    target_compile_definitions(${_e} PRIVATE DREX_BUILDING_DLL)
    target_compile_options(${_e} PRIVATE ${DREX_COMPILE_FLAGS} ${_flags})
    target_link_libraries(${_e} PRIVATE ${DREX_LINK_LIBS})
    if(WIN32)
        target_link_libraries(${_e} PRIVATE ws2_32)
    endif()
    target_link_options(${_e} PRIVATE ${_exports})
    _drex_dist(${_e})
endforeach()

# ---- what programs and users see ----
if(MSVC)
    set(_any_cpu /utf-8 /O2 /W4)
else()
    set(_any_cpu -O2 -march=x86-64 -Wall -Wextra)
endif()
foreach(_t IN LISTS _tools)
    add_executable(drex_${_t} drex/starter/tool.cpp)
    target_compile_definitions(drex_${_t} PRIVATE DREX_TOOL="drex_${_t}")
    target_compile_options(drex_${_t} PRIVATE ${_any_cpu})
    target_link_libraries(drex_${_t} PRIVATE ${CMAKE_DL_LIBS})
    _drex_dist(drex_${_t})
endforeach()
add_library(drex_lib SHARED drex/starter/c_api_forward.cpp)
if(WIN32)
    set_target_properties(drex_lib PROPERTIES PREFIX "")
endif()
target_compile_definitions(drex_lib PRIVATE DREX_BUILDING_DLL)
target_compile_options(drex_lib PRIVATE ${_any_cpu})
target_link_libraries(drex_lib PRIVATE ${CMAKE_DL_LIBS})
target_link_options(drex_lib PRIVATE ${_exports})
_drex_dist(drex_lib)

# ---- tests: the Python SDK suite through drex_lib, once per level (levels this CPU lacks skip) ----
if(DREX_BUILD_TESTS)
    enable_testing()
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_FOUND)
        add_test(NAME portable_starters COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/starter/test_portable.py" "${DREX_DIST_DIR}" ${DREX_LEVELS})
        set_tests_properties(portable_starters PROPERTIES ENVIRONMENT "DREX_TUNE=off")
    endif()
endif()
message(STATUS "[DREX] All-CPU build: ${DREX_LEVELS} -> ${DREX_DIST_DIR}")
