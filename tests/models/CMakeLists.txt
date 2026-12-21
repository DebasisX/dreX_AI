# HF-oracle runner (own main: also runs on phones over adb, on a Pi and under QEMU)
drex_add_test(drex_test_models SOURCES test_model_e2e.cpp LABELS "models" OWN_MAIN)
# Synthetic checkpoints of every family, built in-process
drex_add_test(drex_test_model_families SUITE "models: synthetic end-to-end families"
    SOURCES test_model_families.cpp LABELS "models;core")
