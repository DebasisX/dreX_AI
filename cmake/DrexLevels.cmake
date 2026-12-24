# CPU levels: the instruction sets an engine is compiled for, independent of the machine that compiles it.
# Used by all-CPU builds (cmake/DrexPortable.cmake) and by -DDREX_CPU_LEVEL=<level>, which builds everything, tests included, for
# exactly one of them. drex/starter/cpu_level.hpp decides which level a CPU runs: keep both in step.
#
#   drex_level_flags(<level> <out_var>)

set(DREX_ALL_LEVELS amx avx512_bf16 avx512_vnni avx512 avx2_vnni avx2)
if(MSVC AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang|IntelLLVM")
    # cl.exe has one switch for all of AVX-512. The kernels for VNNI, BF16 and AMX in drex/kernels/cpu/tile are chosen at run time.
    set(DREX_ALL_LEVELS avx512 avx2)
elseif(WIN32)
    list(REMOVE_ITEM DREX_ALL_LEVELS amx) # the AMX tile kernels are for Linux only so far
endif()

function(drex_level_flags level out)
    if(NOT level IN_LIST DREX_ALL_LEVELS)
        message(FATAL_ERROR "[DREX] Unknown CPU level '${level}'. This compiler builds: ${DREX_ALL_LEVELS}")
    endif()
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang|IntelLLVM")
        string(TOUPPER "${level}" _l)
        set(${out} "/arch:${_l}" PARENT_SCOPE)
        return()
    endif()
    set(_avx512 -march=x86-64-v4)
    if(level STREQUAL "avx2")
        set(_f -march=x86-64-v3)
    elseif(level STREQUAL "avx2_vnni")
        set(_f -march=x86-64-v3 -mavxvnni)
    elseif(level STREQUAL "avx512")
        set(_f ${_avx512})
    elseif(level STREQUAL "avx512_vnni")
        set(_f ${_avx512} -mavx512vnni)
    elseif(level STREQUAL "avx512_bf16")
        set(_f ${_avx512} -mavx512vnni -mavx512bf16)
    elseif(level STREQUAL "amx")
        set(_f ${_avx512} -mavx512vnni -mavx512bf16 -mamx-tile -mamx-bf16 -mamx-int8)
    endif()
    if(MSVC) # clang-cl and icx take the GCC switches through /clang:
        list(TRANSFORM _f PREPEND "/clang:")
    endif()
    set(${out} "${_f}" PARENT_SCOPE)
endfunction()
