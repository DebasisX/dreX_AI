// The starter's CPU detection: levels imply each other as cmake/DrexLevels.cmake builds them, and agree with the engine's own probe
#include "framework/drex_test.hpp"
#include "framework/fixtures.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include "drex/profiler/hw_profile.hpp"
#include "drex/starter/cpu_level.hpp"

#include <string>

using namespace drex;
using starter::CpuBits;
using starter::runs;

DREX_TEST(levels_need_every_bit, "starter") {
    t.expect(!runs(CpuBits{}, "avx2"), "a CPU without anything runs nothing");
    CpuBits b; // Haswell
    b.c1 = (1u << 20) | (1u << 12) | (1u << 22) | (1u << 23) | (1u << 27) | (1u << 28) | (1u << 29);
    b.b7 = (1u << 3) | (1u << 5) | (1u << 8);
    b.cx = 1u << 5;
    b.xcr0 = 0x7;
    t.expect(runs(b, "avx2") && !runs(b, "avx2_vnni") && !runs(b, "avx512"), "AVX2 only");
    CpuBits no_os = b;
    no_os.xcr0 = 0x3;
    t.expect(!runs(no_os, "avx2"), "the operating system must save the registers");
    b.a71 = 1u << 4; // Alder Lake
    t.expect(runs(b, "avx2_vnni") && !runs(b, "avx512_vnni"), "AVX-VNNI without AVX-512");
    b.a71 = 0;
    b.b7 |= (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
    t.expect(!runs(b, "avx512"), "AVX-512 that the operating system does not save");
    b.xcr0 = 0xE7; // Skylake-X
    t.expect(runs(b, "avx512") && !runs(b, "avx512_vnni"), "AVX-512");
    b.c7 = 1u << 11; // Tiger Lake
    t.expect(runs(b, "avx512_vnni") && !runs(b, "avx512_bf16"), "VNNI");
    b.a71 = 1u << 5; // Zen 4
    t.expect(runs(b, "avx512_bf16") && !runs(b, "amx"), "BF16");
    b.d7 = (1u << 22) | (1u << 24) | (1u << 25);
    b.xcr0 |= 3ull << 17;
    t.expect(!runs(b, "amx"), "tiles need permission");
    b.amx_allowed = true;
    t.expect(runs(b, "amx") && runs(b, "avx2"), "Sapphire Rapids runs every AVX-512 level and AVX2");
    t.expect(!runs(b, "avx1024"), "unknown names run nowhere");
}

DREX_TEST(detection_agrees_with_the_probe, "starter") {
    const CpuBits cpu = starter::read_cpu();
    const HardwareProfile& hw = drex_test::live_hw();
    t.expect(runs(cpu, "avx2") == (hw.has_avx2 && hw.has_fma), "AVX2");
    t.expect(runs(cpu, "avx512_vnni") == (hw.has_avx512f && hw.has_avx512_vnni), "AVX-512 VNNI");
    t.expect(runs(cpu, "avx512_bf16") == hw.has_avx512_bf16, "AVX-512 BF16");
    t.expect(runs(cpu, compiled_isa()), std::string("this build (") + compiled_isa() + ") runs here");
}
#else
DREX_TEST(no_starter_for_this_architecture, "starter") { t.expect(true, "x86-64 only"); }
#endif
