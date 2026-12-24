drex_add_test(drex_test_execution SUITE "execution: runtime, dispatcher, paged KV, batching"
    SOURCES test_runtime.cpp test_weight_prep.cpp test_scheduler.cpp test_speculation.cpp test_dispatcher.cpp test_paged_kv.cpp LABELS "execution;core")
