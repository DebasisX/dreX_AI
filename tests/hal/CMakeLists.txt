drex_add_test(drex_test_hal SUITE "hal: GPU / NPU backends (skip when absent)"
    SOURCES test_backends.cpp test_live_backends.cpp test_slots.cpp LABELS "hal;hardware")
