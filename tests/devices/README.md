# tests/devices: device-class profiles

`profiles.json` lists the device classes `python/tests/run_all.py` builds and runs: x86 laptops by ISA tier,
an AMX server, Android phones (i8mm, dotprod), Raspberry Pi 4/5 and an SVE2 server, each with CMake flags,
suites and environment. `toolchain-aarch64-linux-gnu.cmake` cross-compiles the ARM profiles (run under QEMU
or over `adb`). Table: [docs/testing.md](../../docs/testing.md#device-profiles).
