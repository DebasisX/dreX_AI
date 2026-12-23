drex_add_test(drex_test_kernels_cpu SUITE "kernels/cpu: formats, fused ops, packing vs references"
    SOURCES test_kernels.cpp test_cpu_ops.cpp test_tile.cpp LABELS "kernels;core")
