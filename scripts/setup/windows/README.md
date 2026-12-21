# scripts/setup/windows: Windows environment helpers

| File | What it does |
|---|---|
| `win_env.bat` | finds MSVC / Intel oneAPI, CMake, Ninja, Git and the SDKs and sets up the build environment; called by every `.bat` build script |
| `persist_win_env.ps1` | saves `PATH` and SDK variables (`JAVA_HOME`, `ANDROID_*`, `QNN_SDK_ROOT`, `VULKAN_SDK`, `OPENVINO_DIR`, `CUDA_PATH`, `HIP_PATH`) to the user environment; called by `machine_setup.bat` |
| `install_qnn_libs.bat <qairt-dir>` | copies the Qualcomm QAIRT HTP libraries into the Android app's `jniLibs` |
