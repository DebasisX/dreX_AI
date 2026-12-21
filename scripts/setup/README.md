# scripts/setup: one-shot machine setup

Part of [scripts/](../README.md). `machine_setup.sh` (Linux, macOS, Raspberry Pi) and `machine_setup.bat`
(Windows) detect the machine's devices and drivers, install missing toolchains, SDKs, runtime libraries and
Python packages, save the environment, profile the machine, build every target and run `ctest`.
Options and what is installed per backend: [docs/getting-started.md](../../docs/getting-started.md#2-one-shot-machine-setup).

[`windows/`](windows/README.md) holds the Windows helpers the `.bat` scripts use.
