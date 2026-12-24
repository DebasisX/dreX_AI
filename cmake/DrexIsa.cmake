# DREX compiler flags per target ISA.
#
# Inputs : DREX_ISA (auto | amx | avx512_bf16 | ... | neon_i8mm | sve2), DREX_NATIVE_ARCH,
#          DREX_HW_PROFILE_FILE + DREX_GENERATED_DIR (auto ISA comes from the probed profile's best_isa).
# Outputs: DREX_COMPILE_FLAGS, DREX_LINK_LIBS (initialised empty here).
# Included once from the top-level CMakeLists.txt; the flags are identical to the pre-v5 inline block.

# ---------------------------------------------------------------------------
# Compiler & Multi-ISA Flags (AMX / AVX-512 BF16/VNNI / AVX-VNNI / AVX2 / AMD)
# ---------------------------------------------------------------------------
set(DREX_COMPILE_FLAGS "")
set(DREX_LINK_LIBS "")

string(TOLOWER "${DREX_ISA}" _DREX_ISA_LC)

# Automatic ISA selection from hardware profile (`drex_hw_profile.json`) when DREX_ISA=auto!
# Ensures Raspberry Pi 4 (neon), Pi 5 (neon_dotprod), Apple Silicon/S25 (neon_i8mm),
# ARMv9 servers (sve2), laptops (avx2/avx2_vnni), and Xeons (avx512_bf16/amx) automatically
# compile for the exact fastest ISA detected by `drex_probe` with ZERO manual flags.
set(DREX_HW_PROFILE_FILE "${CMAKE_CURRENT_SOURCE_DIR}/drex_hw_profile.json" CACHE FILEPATH "Optional hardware profile JSON for auto ISA selection")
if(_DREX_ISA_LC STREQUAL "auto" AND NOT ANDROID AND NOT CMAKE_CROSSCOMPILING AND EXISTS "${DREX_HW_PROFILE_FILE}" AND EXISTS "${DREX_GENERATED_DIR}/drex_compiled_config.hpp")
    file(READ "${DREX_HW_PROFILE_FILE}" _DREX_PROF_JSON)
    string(JSON _DREX_PROBED_ISA ERROR_VARIABLE _DREX_JSON_ERR GET "${_DREX_PROF_JSON}" "best_isa")
    if(NOT _DREX_JSON_ERR AND _DREX_PROBED_ISA AND NOT _DREX_PROBED_ISA STREQUAL "scalar")
        string(TOLOWER "${_DREX_PROBED_ISA}" _DREX_ISA_LC)
        message(STATUS "[DREX Auto-ISA] Selected '${_DREX_ISA_LC}' automatically from ${DREX_HW_PROFILE_FILE}")
    endif()
endif()

# (WIN32 definitions applied above)

if(MSVC)
    # /utf-8: the sources are UTF-8. Without it, characters the Windows code page lacks become "?", in tokenizer tables too.
    list(APPEND DREX_COMPILE_FLAGS /utf-8 /O2 /Oi /Ot /fp:precise /W4 /wd4100 /wd4244 /wd4267)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        list(APPEND DREX_COMPILE_FLAGS /GL)
    endif()
    if(DREX_PORTABLE)
        # each engine adds the flags of its level
    elseif(DREX_CPU_LEVEL)
        drex_level_flags(${DREX_CPU_LEVEL} _level_flags)
        list(APPEND DREX_COMPILE_FLAGS ${_level_flags})
    elseif(_DREX_ISA_LC STREQUAL "amx" OR _DREX_ISA_LC STREQUAL "amx_bf16" OR _DREX_ISA_LC STREQUAL "avx512_bf16" OR
       _DREX_ISA_LC STREQUAL "avx512_vnni" OR _DREX_ISA_LC STREQUAL "avx512" OR _DREX_ISA_LC STREQUAL "avx512f")
        if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
            list(APPEND DREX_COMPILE_FLAGS /QxHost)
        else()
            list(APPEND DREX_COMPILE_FLAGS /arch:AVX512)
        endif()
    elseif(_DREX_ISA_LC STREQUAL "avx2" OR _DREX_ISA_LC STREQUAL "avx2_fma" OR _DREX_ISA_LC STREQUAL "avx2_vnni")
        list(APPEND DREX_COMPILE_FLAGS /arch:AVX2)
    elseif(DREX_NATIVE_ARCH)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
            list(APPEND DREX_COMPILE_FLAGS /QxHost)
        else()
            list(APPEND DREX_COMPILE_FLAGS /arch:AVX2)
        endif()
    endif()
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
else()
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        list(APPEND DREX_COMPILE_FLAGS -O0 -g -Wall -Wextra)
    else()
        # Preserve the release model arithmetic used to generate reference logits.
        # Keep finite checks enabled in the planner, cache parser and tests.
        set_property(SOURCE drex/models/decoder.cpp APPEND PROPERTY COMPILE_OPTIONS -ffinite-math-only)
        list(APPEND DREX_COMPILE_FLAGS -O3 -ffast-math -fno-finite-math-only -fno-math-errno -funroll-loops -fomit-frame-pointer -Wall -Wextra -Wno-unused-parameter)
    endif()
    if(DREX_PORTABLE)
        # each engine adds the flags of its level
    elseif(DREX_CPU_LEVEL)
        drex_level_flags(${DREX_CPU_LEVEL} _level_flags)
        list(APPEND DREX_COMPILE_FLAGS ${_level_flags})
    elseif(_DREX_ISA_LC STREQUAL "amx" OR _DREX_ISA_LC STREQUAL "amx_bf16" OR _DREX_ISA_LC STREQUAL "amx_int8")
        list(APPEND DREX_COMPILE_FLAGS -march=native -mamx-tile -mamx-bf16 -mamx-int8 -mavx512bf16 -mavx512vnni)
    elseif(_DREX_ISA_LC STREQUAL "avx512_bf16")
        list(APPEND DREX_COMPILE_FLAGS -march=native -mavx512f -mavx512vl -mavx512bw -mavx512vnni -mavx512bf16)
    elseif(_DREX_ISA_LC STREQUAL "avx512_vnni")
        list(APPEND DREX_COMPILE_FLAGS -march=native -mavx512f -mavx512vl -mavx512bw -mavx512vnni)
    elseif(_DREX_ISA_LC STREQUAL "avx512" OR _DREX_ISA_LC STREQUAL "avx512f")
        list(APPEND DREX_COMPILE_FLAGS -mavx512f -mavx512vl -mavx512bw -mfma)
    elseif(_DREX_ISA_LC STREQUAL "avx2_vnni" OR _DREX_ISA_LC STREQUAL "avx_vnni")
        list(APPEND DREX_COMPILE_FLAGS -mavx2 -mfma -mf16c -mavxvnni)
    elseif(_DREX_ISA_LC STREQUAL "avx2" OR _DREX_ISA_LC STREQUAL "avx2_fma")
        list(APPEND DREX_COMPILE_FLAGS -mavx2 -mfma -mf16c)
    elseif(_DREX_ISA_LC STREQUAL "amd")
        list(APPEND DREX_COMPILE_FLAGS -march=native -mtune=native)
    elseif(_DREX_ISA_LC STREQUAL "sve2")
        list(APPEND DREX_COMPILE_FLAGS -march=armv9-a+sve2+bf16+i8mm)
    elseif(_DREX_ISA_LC STREQUAL "sve")
        list(APPEND DREX_COMPILE_FLAGS -march=armv8.2-a+sve+dotprod+fp16)
    elseif(_DREX_ISA_LC STREQUAL "neon_i8mm" OR _DREX_ISA_LC STREQUAL "i8mm")
        list(APPEND DREX_COMPILE_FLAGS -march=armv8.6-a+dotprod+i8mm+bf16)
    elseif(_DREX_ISA_LC STREQUAL "neon_dotprod" OR _DREX_ISA_LC STREQUAL "dotprod")
        list(APPEND DREX_COMPILE_FLAGS -march=armv8.2-a+dotprod+fp16)
    elseif(_DREX_ISA_LC STREQUAL "neon")
        list(APPEND DREX_COMPILE_FLAGS -march=armv8-a)
    elseif(DREX_NATIVE_ARCH AND NOT CMAKE_CROSSCOMPILING AND NOT ANDROID)
        list(APPEND DREX_COMPILE_FLAGS -march=native -mtune=native)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
        list(APPEND DREX_COMPILE_FLAGS -march=armv8-a)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        list(APPEND DREX_COMPILE_FLAGS -mavx2 -mfma -mf16c)
    endif()
endif()
