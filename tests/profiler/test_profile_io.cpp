// Hardware profile JSON round trip and generated accelerator header.
// Each case is self-contained and deterministic (fixed seeds); see tests/README.md.
#include "framework/drex_test.hpp"
#include "framework/fixtures.hpp"

#include "drex/common/parallel.hpp"
#include "drex/execution/c_api.h"
#include "drex/execution/continuous_scheduler.hpp"
#include "drex/execution/dispatcher.hpp"
#include "drex/execution/npu_cache.hpp"
#include "drex/execution/paged_kv_cache.hpp"
#include "drex/execution/runtime.hpp"
#include "drex/hal/backend.hpp"
#include "drex/hal/resident_engine.hpp"
#include "drex/kernels/cpu/gemm.hpp"
#include "drex/kernels/cpu/kernels.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/loader/gguf.hpp"
#include "drex/loader/safetensors.hpp"
#include "drex/loader/tokenizer/bpe_tokenizer.hpp"
#include "drex/models/decoder.hpp"
#include "drex/models/layers/gqa_attention.hpp"
#include "drex/models/layers/kv_cache.hpp"
#include "drex/models/layers/mla_attention.hpp"
#include "drex/models/layers/moe_ffn.hpp"
#include "drex/models/layers/vae_qwen_image.hpp"
#include "drex/models/model_base.hpp"
#include "drex/models/model_config.hpp"
#include "drex/models/qwen_image.hpp"
#include "drex/planner/hetero_planner.hpp"
#include "drex/planner/planner.hpp"
#include "drex/profiler/hw_profile.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace drex;
using namespace drex::hal;
using namespace drex_test;

DREX_TEST(profile_json_round_trip_and_accel_header, "profiler") {
    [[maybe_unused]] HardwareProfile s25 = drex_test::make_s25_ultra_profile();
    [[maybe_unused]] HeterogeneousPlanner hp(s25);
    auto tmp_json = std::filesystem::temp_directory_path() / "drex_v4_test_profile.json";
    auto tmp_hdr  = std::filesystem::temp_directory_path() / "drex_compiled_accel_config.hpp";
    ContentionEntry ce;
    ce.subset_mask       = kMaskCPU | kMaskGPU;
    ce.cpu_eff_gflops    = 170.0;
    ce.gpu_eff_gflops    = 2850.0;
    ce.aggregate_gflops  = 3020.0;
    ce.cpu_eff_bw_gbps   = 24.0;
    ce.gpu_eff_bw_gbps   = 48.0;
    ce.aggregate_bw_gbps = 72.0;
    s25.contention_matrix.push_back(ce);

    HardwareProfile::DtypeRooflineEntry dr;
    dr.dtype = "q4_k";
    dr.bytes_per_elem = 0.5625;
    dr.cpu_prefill_gflops = 120.0;
    dr.cpu_roofline_gflops = 180.0;
    dr.cpu_prefill_eff_pct = 66.7;
    dr.gpu_prefill_gflops = 900.0;
    s25.dtype_rooflines.push_back(dr);

    HardwareProfile::SubsetRooflineEntry sr;
    sr.subset_mask = kMaskCPU | kMaskGPU;
    sr.label = "cpu+gpu";
    sr.peak_gflops = 3020.0;
    sr.mem_bw_gbps = 72.0;
    sr.recommended_mode = "GPU-Resident";
    s25.subset_rooflines.push_back(sr);

    EXPECT(static_cast<bool>(s25.save_json(tmp_json)), "HardwareProfile v5 save_json succeeded");
    auto loaded = HardwareProfile::load_json(tmp_json);
    EXPECT(static_cast<bool>(loaded) && loaded->accelerators.size() == 2 &&
          loaded->contention_matrix.size() == 1 &&
          loaded->dtype_rooflines.size() == 1 &&
          loaded->subset_rooflines.size() == 1,
          "HardwareProfile v5 load_json round-tripped accelerators + contention + dtype & subset rooflines");
    EXPECT(static_cast<bool>(s25.emit_compiled_accel_header(tmp_hdr)),
          "emit_compiled_accel_header generated drex_compiled_accel_config.hpp");
    std::filesystem::remove(tmp_json);
    std::filesystem::remove(tmp_hdr);
}
