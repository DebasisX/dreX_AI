#include "drex/hal/backend.hpp"
#include "drex/hal/resident_engine.hpp"
#include "vulkan_dyn.hpp"
#include "vulkan_spirv.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace drex::hal {

namespace {

using namespace vkdyn;

struct VkBufAlloc {
    VkBuffer       buf = 0;
    VkDeviceMemory mem = 0;
    std::size_t    sz  = 0;
    void*          mapped = nullptr;
};

struct VkTicketState {
    VkBufAlloc      x_b, w_b, b_b, y_b;
    bool            owns_w = false;
    VkDescriptorSet dset   = 0;
    VkCommandBuffer cmd    = nullptr;
    VkFence         fence  = 0;
    bf16*           dst_y  = nullptr;
    std::size_t     M = 0, N_total = 0, row_begin = 0, row_count = 0;
};

struct VkLinearPC {
    std::uint32_t M;
    std::uint32_t N_slice;
    std::uint32_t K;
    std::uint32_t row_begin;
    std::int32_t  has_bias;
};

struct VkLinearScaledPC {
    std::uint32_t M;
    std::uint32_t N_slice;
    std::uint32_t K;
    std::uint32_t row_begin;
    std::int32_t  has_bias;
    float         tensor_scale;
};

struct VkFlashPC {
    std::uint32_t seq_q;
    std::uint32_t past_len;
    std::uint32_t max_seq;
    std::uint32_t num_heads;
    std::uint32_t num_kv_heads;
    std::uint32_t head_dim;
    float         scale;
};

struct VkResNormPC {
    std::uint32_t M;
    std::uint32_t D;
    float         eps;
    std::int32_t  zero_centered;
    std::uint32_t mode;
};

struct VkResElemPC {
    std::uint32_t n_items;
    std::uint32_t param1;
    std::uint32_t mode;
};

struct VkResRopePC {
    std::uint32_t B;
    std::uint32_t total_tok;
    std::uint32_t num_heads;
    std::uint32_t num_kv_heads;
    std::uint32_t head_dim;
    std::uint32_t rotary_dim;
    std::uint32_t max_seq;
    std::uint32_t layer_idx;
    std::uint32_t num_layers;
    float         eps;
    std::int32_t  zero_centered;
    std::int32_t  has_qn;
    std::int32_t  has_kn;
    std::int32_t  rope_interleaved;
};

struct VkResFlashPC {
    std::uint32_t B;
    std::uint32_t total_tok;
    std::uint32_t num_heads;
    std::uint32_t num_kv_heads;
    std::uint32_t head_dim;
    std::uint32_t max_seq;
    std::uint32_t layer_idx;
    std::uint32_t num_layers;
    float         scale;
};

struct VkResArgmaxPC {
    std::uint32_t B;
    std::uint32_t V;
};

class VulkanResidentTransformer;

class VulkanBackend final : public IComputeBackend {
public:
    VulkanBackend() {
        caps_.device_class = DeviceClass::GPU;
        caps_.backend      = BackendKind::Vulkan;
        caps_.name         = "Vulkan Compute GPU (not detected)";
    }

    ~VulkanBackend() override { shutdown(); }

    BackendKind            kind() const noexcept override { return BackendKind::Vulkan; }
    DeviceClass            device_class() const noexcept override { return DeviceClass::GPU; }
    const AcceleratorCaps& caps() const noexcept override { return caps_; }
    bool                   is_available() const noexcept override { return available_; }

    Status initialize() override {
        std::lock_guard<std::mutex> lk(mu_);
        if (available_) return {};

        if (!vk_.load()) {
            return fail(ErrorCode::BackendUnavailable, "Vulkan loader library not found");
        }

        VkApplicationInfo app{};
        app.sType      = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "dreX_AI";
        app.pEngineName      = "DREX_v4";
        app.apiVersion       = VK_API_VERSION_1_1;

        VkInstanceCreateInfo ici{};
        ici.sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;

        if (vk_.vkCreateInstance(&ici, nullptr, &inst_) != VK_SUCCESS || !inst_) {
            return fail(ErrorCode::BackendUnavailable, "vkCreateInstance failed");
        }
        if (!vk_.load_instance_fns(inst_)) {
            shutdown_locked();
            return fail(ErrorCode::BackendUnavailable, "Vulkan instance functions missing");
        }

        std::uint32_t dev_cnt = 0;
        if (vk_.vkEnumeratePhysicalDevices(inst_, &dev_cnt, nullptr) != VK_SUCCESS || dev_cnt == 0) {
            shutdown_locked();
            return fail(ErrorCode::BackendUnavailable, "No Vulkan physical devices");
        }
        std::vector<VkPhysicalDevice> devs(dev_cnt);
        vk_.vkEnumeratePhysicalDevices(inst_, &dev_cnt, devs.data());

        // Prefer discrete GPU, then integrated GPU
        VkPhysicalDevice chosen = nullptr;
        VkPhysicalDeviceProperties chosen_props{};
        int best_rank = -1;
        for (auto pd : devs) {
            VkPhysicalDeviceProperties props{};
            vk_.vkGetPhysicalDeviceProperties(pd, &props);
            int rank = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 3
                     : (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 2 : 1;
            if (rank > best_rank) {
                best_rank    = rank;
                chosen       = pd;
                chosen_props = props;
            }
        }
        if (!chosen) {
            shutdown_locked();
            return fail(ErrorCode::BackendUnavailable, "No suitable Vulkan GPU found");
        }
        phys_ = chosen;
        vk_.vkGetPhysicalDeviceMemoryProperties(phys_, &mem_props_);

        std::uint32_t qf_cnt = 0;
        vk_.vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qf_cnt, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_cnt);
        vk_.vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qf_cnt, qfs.data());
        queue_family_ = UINT32_MAX;
        for (std::uint32_t i = 0; i < qf_cnt; ++i) {
            if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
                queue_family_ = i;
                break;
            }
        }
        if (queue_family_ == UINT32_MAX) {
            shutdown_locked();
            return fail(ErrorCode::BackendUnavailable, "No Vulkan compute queue family");
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family_;
        qci.queueCount       = 1;
        qci.pQueuePriorities = &prio;

        VkDeviceCreateInfo dci{};
        dci.sType                = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos    = &qci;

        if (vk_.vkCreateDevice(phys_, &dci, nullptr, &dev_) != VK_SUCCESS || !dev_) {
            shutdown_locked();
            return fail(ErrorCode::BackendUnavailable, "vkCreateDevice failed");
        }
        vk_.vkGetDeviceQueue(dev_, queue_family_, 0, &queue_);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queue_family_;
        if (vk_.vkCreateCommandPool(dev_, &cpci, nullptr, &cmd_pool_) != VK_SUCCESS) {
            shutdown_locked();
            return fail(ErrorCode::InternalError, "vkCreateCommandPool failed");
        }

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.flags         = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        dpci.maxSets       = 64;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes    = &dps;
        if (vk_.vkCreateDescriptorPool(dev_, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
            shutdown_locked();
            return fail(ErrorCode::InternalError, "vkCreateDescriptorPool failed");
        }

        if (!build_pipelines()) {
            shutdown_locked();
            return fail(ErrorCode::InternalError, "Vulkan SPIR-V compute pipeline build failed");
        }

        // Fill caps
        caps_.name       = chosen_props.deviceName;
        caps_.vendor     = vendor_name(chosen_props.vendorID);
        caps_.driver_ver = "vk-" + std::to_string(chosen_props.driverVersion);
        caps_.is_uma     = (chosen_props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
        caps_.supports_zero_copy = caps_.is_uma;
        caps_.memory_domain = caps_.is_uma ? MemoryDomain::UnifiedZeroCopy : MemoryDomain::DeviceLocalVRAM;
        caps_.supports_fp16      = true;
        caps_.supports_int8_dp4a = true;
        caps_.supports_int4      = true;
        std::size_t best_heap = 0;
        for (std::uint32_t i = 0; i < mem_props_.memoryHeapCount; ++i) {
            best_heap = std::max<std::size_t>(best_heap, static_cast<std::size_t>(mem_props_.memoryHeaps[i].size / (1024ULL * 1024ULL)));
        }
        caps_.global_mem_mb = best_heap;
        caps_.available     = true;
        available_          = true;
        return {};
    }

    void shutdown() noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        shutdown_locked();
    }

    Result<double> bench_compute_gflops(std::size_t M, std::size_t N, std::size_t K, int iters) override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "Vulkan not initialized");
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<bf16> hX(M * K, bf16::from_float(0.01f));
        std::vector<bf16> hW(N * K, bf16::from_float(0.02f));
        VkBufAlloc dX = alloc_buf(hX.size() * 2), dW = alloc_buf(hW.size() * 2),
                   dB = alloc_buf(16), dY = alloc_buf(M * N * 4);
        if (!dX.buf || !dW.buf || !dB.buf || !dY.buf) {
            free_buf(dX); free_buf(dW); free_buf(dB); free_buf(dY);
            return fail(ErrorCode::OutOfDeviceMemory, "Vulkan bench alloc failed");
        }
        std::memcpy(dX.mapped, hX.data(), hX.size() * 2);
        std::memcpy(dW.mapped, hW.data(), hW.size() * 2);

        VkLinearPC pc{static_cast<std::uint32_t>(M), static_cast<std::uint32_t>(N), static_cast<std::uint32_t>(K), 0u, 0};
        auto run_once = [&]() -> bool {
            return dispatch_4buf(pipe_bf16_, dX.buf, dW.buf, dB.buf, dY.buf, &pc, sizeof(pc),
                                 static_cast<std::uint32_t>((N + 15) / 16),
                                 static_cast<std::uint32_t>((M + 15) / 16));
        };
        if (!run_once()) {
            free_buf(dX); free_buf(dW); free_buf(dB); free_buf(dY);
            return fail(ErrorCode::DeviceLost, "Vulkan compute bench failed");
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < std::max(1, iters); ++i) run_once();
        auto t1 = std::chrono::steady_clock::now();

        free_buf(dX); free_buf(dW); free_buf(dB); free_buf(dY);
        double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(std::max(1, iters));
        return sec > 0.0 ? (2.0 * static_cast<double>(M) * N * K / sec) / 1e9 : 0.0;
    }

    Result<double> bench_bandwidth_gbps(std::size_t N, std::size_t K, int iters) override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "Vulkan not initialized");
        std::lock_guard<std::mutex> lk(mu_);
        const std::size_t bytes = std::max<std::size_t>(16ULL * 1024 * 1024, N * K * 2);
        const std::uint32_t n4  = static_cast<std::uint32_t>(bytes / 16);
        VkBufAlloc dA = alloc_buf(static_cast<std::size_t>(n4) * 16);
        VkBufAlloc dB = alloc_buf(static_cast<std::size_t>(n4) * 16);
        if (!dA.buf || !dB.buf) { free_buf(dA); free_buf(dB); return fail(ErrorCode::OutOfDeviceMemory, "Vulkan BW alloc failed"); }

        auto run_once = [&]() {
            return dispatch_2buf(pipe_bw_, dA.buf, dB.buf, &n4, sizeof(n4), (n4 + 255u) / 256u);
        };
        run_once();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < std::max(1, iters); ++i) run_once();
        auto t1 = std::chrono::steady_clock::now();
        free_buf(dA); free_buf(dB);

        double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(std::max(1, iters));
        return sec > 0.0 ? (2.0 * static_cast<double>(n4) * 16.0 / sec) / 1e9 : 0.0;
    }

    Result<AcceleratorProfile> profile_device() override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "Vulkan not initialized");
        AcceleratorProfile prof;
        prof.caps = caps_;

        // 1. Launch latency
        {
            std::lock_guard<std::mutex> lk(mu_);
            VkBufAlloc dDum = alloc_buf(16);
            if (!dDum.buf) return fail(ErrorCode::OutOfDeviceMemory, "Vulkan latency buf alloc failed");
            dispatch_1buf(pipe_nop_, dDum.buf, 1);
            constexpr int kReps = 40;
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kReps; ++i) dispatch_1buf(pipe_nop_, dDum.buf, 1);
            auto t1 = std::chrono::steady_clock::now();
            free_buf(dDum);
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kReps);
            prof.launch_latency_us = us * 0.7;
            prof.sync_latency_us   = us * 0.3;
        }

        auto gf = bench_compute_gflops(64, 896, 896, 3);
        auto bw = bench_bandwidth_gbps(4096, 2048, 3);
        prof.peak_fp32_gflops = gf ? *gf : 30.0;
        prof.peak_fp16_gflops = prof.peak_fp32_gflops * 1.5;
        prof.peak_bf16_gflops = prof.peak_fp32_gflops;
        prof.peak_int8_gops   = prof.peak_fp32_gflops * 1.5;
        prof.peak_int4_gops   = prof.peak_fp32_gflops * 1.5;
        prof.mem_bw_gbps      = bw ? *bw : 20.0;
        prof.cache_flush_us   = caps_.is_uma ? 3.0 : 0.0;
        prof.h2d_bw_gbps      = caps_.is_uma ? 0.0 : 12.0;
        prof.d2h_bw_gbps      = caps_.is_uma ? 0.0 : 12.0;
        prof.wg_x = 16; prof.wg_y = 16;
        const double bws = std::max(1.0, prof.mem_bw_gbps);
        prof.ridge_ai_fp16 = prof.peak_fp16_gflops / bws;
        prof.ridge_ai_q8   = prof.peak_int8_gops / bws;
        prof.ridge_ai_q4   = prof.peak_int4_gops / bws;
        return prof;
    }

    Result<DeviceBuffer> upload_weight_shard(
        const QuantLinearWeight& full_weight,
        std::size_t row_begin,
        std::size_t row_count) override
    {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "Vulkan not initialized");
        std::size_t off = 0, len = 0;
        if (!slice_bytes(full_weight, row_begin, row_count, off, len)) {
            return fail(ErrorCode::UnsupportedDtype, "Vulkan shard dtype unsupported");
        }
        std::lock_guard<std::mutex> lk(mu_);
        auto* heap_b = new VkBufAlloc(alloc_buf(len));
        if (!heap_b->buf) { delete heap_b; return fail(ErrorCode::OutOfDeviceMemory, "Vulkan weight alloc failed"); }
        std::memcpy(heap_b->mapped, full_weight.ptr + off, len);

        DeviceBuffer db;
        db.backend       = BackendKind::Vulkan;
        db.domain        = caps_.memory_domain;
        db.host_ptr      = heap_b->mapped;
        db.native_handle = heap_b;
        db.size_bytes    = len;
        return db;
    }

    void free_buffer(DeviceBuffer& buf) noexcept override {
        if (buf.native_handle) {
            std::lock_guard<std::mutex> lk(mu_);
            auto* heap_b = static_cast<VkBufAlloc*>(buf.native_handle);
            free_buf(*heap_b);
            delete heap_b;
            buf.native_handle = nullptr;
        }
        buf.size_bytes = 0;
    }

    Result<AsyncTicket> launch_linear_async(
        const LinearOpDesc& desc,
        const DeviceBuffer* cached_weight_shard) override
    {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "Vulkan not initialized");
        if (!desc.weight || !desc.input_x || !desc.output_y ||
            desc.M == 0 || desc.row_count == 0 || desc.K == 0) {
            return fail(ErrorCode::InvalidArgument, "Invalid Vulkan LinearOpDesc");
        }
        VkPipeline pipe = 0;
        bool use_gemv = false;
        bool is_scaled = false;
        if (!select_linear_pipe(*desc.weight, desc.M, desc.K, pipe, use_gemv, is_scaled)) {
            return fail(ErrorCode::UnsupportedDtype, "Vulkan supports BF16 / F16 / FP8 / INT8 / Q8_0 / Q4_0 / Q5_0 / Q4_K / Q5_K / Q6_K");
        }

        std::lock_guard<std::mutex> lk(mu_);
        auto st = std::make_unique<VkTicketState>();
        const std::size_t x_sz = desc.M * desc.K * sizeof(bf16);
        st->x_b = alloc_buf(x_sz);
        if (!st->x_b.buf) return fail(ErrorCode::OutOfDeviceMemory, "Vulkan X alloc failed");
        std::memcpy(st->x_b.mapped, desc.input_x, x_sz);

        if (cached_weight_shard && cached_weight_shard->native_handle) {
            st->w_b    = *static_cast<VkBufAlloc*>(cached_weight_shard->native_handle);
            st->owns_w = false;
        } else {
            std::size_t off = 0, len = 0;
            if (!slice_bytes(*desc.weight, desc.row_begin, desc.row_count, off, len)) {
                free_buf(st->x_b);
                return fail(ErrorCode::UnsupportedDtype, "Vulkan weight slice failed");
            }
            st->w_b    = alloc_buf(len);
            st->owns_w = true;
            if (!st->w_b.buf) { free_buf(st->x_b); return fail(ErrorCode::OutOfDeviceMemory, "Vulkan W alloc failed"); }
            std::memcpy(st->w_b.mapped, desc.weight->ptr + off, len);
        }

        const bool has_f32_b = (desc.bias_f32 != nullptr);
        const bool has_bf16_b = (!has_f32_b && desc.bias_bf16 != nullptr);
        const int has_bias = (has_f32_b || has_bf16_b) ? 1 : 0;
        st->b_b = alloc_buf(has_bias ? desc.N_total * sizeof(float) : 16);
        if (!st->b_b.buf) { release_ticket(st.get()); return fail(ErrorCode::OutOfDeviceMemory, "Vulkan bias alloc failed"); }
        if (has_f32_b && st->b_b.mapped) {
            std::memcpy(st->b_b.mapped, desc.bias_f32, desc.N_total * sizeof(float));
        } else if (has_bf16_b && st->b_b.mapped) {
            auto* dst = static_cast<float*>(st->b_b.mapped);
            for (std::size_t i = 0; i < desc.N_total; ++i) dst[i] = desc.bias_bf16[i].to_float();
        }

        st->y_b = alloc_buf(desc.M * desc.row_count * sizeof(float));
        if (!st->b_b.buf || !st->y_b.buf) {
            release_ticket(st.get());
            return fail(ErrorCode::OutOfDeviceMemory, "Vulkan Y/B alloc failed");
        }

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, desc_pool_, 1, &dsl_4_};
        if (vk_.vkAllocateDescriptorSets(dev_, &dsai, &st->dset) != VK_SUCCESS) {
            release_ticket(st.get());
            return fail(ErrorCode::OutOfDeviceMemory, "vkAllocateDescriptorSets failed");
        }
        VkDescriptorBufferInfo bi[4] = {
            {st->x_b.buf, 0, st->x_b.sz},
            {st->w_b.buf, 0, st->w_b.sz},
            {st->b_b.buf, 0, st->b_b.sz},
            {st->y_b.buf, 0, st->y_b.sz},
        };
        VkWriteDescriptorSet wds[4]{};
        for (int i = 0; i < 4; ++i) {
            wds[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wds[i].dstSet          = st->dset;
            wds[i].dstBinding      = static_cast<std::uint32_t>(i);
            wds[i].descriptorCount = 1;
            wds[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wds[i].pBufferInfo     = &bi[i];
        }
        vk_.vkUpdateDescriptorSets(dev_, 4, wds, 0, nullptr);

        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmd_pool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        if (vk_.vkAllocateCommandBuffers(dev_, &cbai, &st->cmd) != VK_SUCCESS) {
            release_ticket(st.get());
            return fail(ErrorCode::InternalError, "vkAllocateCommandBuffers failed");
        }
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        if (vk_.vkBeginCommandBuffer(st->cmd, &cbbi) != VK_SUCCESS) {
            release_ticket(st.get());
            return fail(ErrorCode::InternalError, "vkBeginCommandBuffer failed");
        }
        vk_.vkCmdBindPipeline(st->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        if (is_scaled) {
            vk_.vkCmdBindDescriptorSets(st->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_4_scaled_, 0, 1, &st->dset, 0, nullptr);
            VkLinearScaledPC pc{static_cast<std::uint32_t>(desc.M), static_cast<std::uint32_t>(desc.row_count),
                                static_cast<std::uint32_t>(desc.K), static_cast<std::uint32_t>(desc.row_begin),
                                has_bias, desc.weight->tensor_scale};
            vk_.vkCmdPushConstants(st->cmd, pl_4_scaled_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        } else {
            vk_.vkCmdBindDescriptorSets(st->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_4_, 0, 1, &st->dset, 0, nullptr);
            VkLinearPC pc{static_cast<std::uint32_t>(desc.M), static_cast<std::uint32_t>(desc.row_count),
                          static_cast<std::uint32_t>(desc.K), static_cast<std::uint32_t>(desc.row_begin), has_bias};
            vk_.vkCmdPushConstants(st->cmd, pl_4_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        }
        if (use_gemv) {
            vk_.vkCmdDispatch(st->cmd, static_cast<std::uint32_t>(desc.row_count), 1, 1);
        } else {
            vk_.vkCmdDispatch(st->cmd, static_cast<std::uint32_t>((desc.row_count + 15) / 16),
                              static_cast<std::uint32_t>((desc.M + 15) / 16), 1);
        }
        vk_.vkEndCommandBuffer(st->cmd);

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        vk_.vkCreateFence(dev_, &fci, nullptr, &st->fence);
        VkSubmitInfo si{};
        si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers    = &st->cmd;
        if (vk_.vkQueueSubmit(queue_, 1, &si, st->fence) != VK_SUCCESS) {
            release_ticket(st.get());
            return fail(ErrorCode::DeviceLost, "vkQueueSubmit failed");
        }

        st->dst_y     = desc.output_y;
        st->M         = desc.M;
        st->N_total   = desc.N_total;
        st->row_begin = desc.row_begin;
        st->row_count = desc.row_count;

        AsyncTicket t;
        t.backend = BackendKind::Vulkan;
        t.handle  = st.release();
        t.pending = true;
        return t;
    }

    Status wait(AsyncTicket& ticket) override {
        if (!ticket.pending || !ticket.handle) return {};
        std::unique_ptr<VkTicketState> st(static_cast<VkTicketState*>(ticket.handle));
        ticket.handle  = nullptr;
        ticket.pending = false;

        std::lock_guard<std::mutex> lk(mu_);
        VkResult r = vk_.vkWaitForFences(dev_, 1, &st->fence, 1, UINT64_MAX);
        if (r == VK_SUCCESS && st->y_b.mapped && st->dst_y) {
            const auto* src = static_cast<const float*>(st->y_b.mapped);
            for (std::size_t m = 0; m < st->M; ++m) {
                bf16* dst_row = st->dst_y + m * st->N_total + st->row_begin;
                const float* src_row = src + m * st->row_count;
                for (std::size_t c = 0; c < st->row_count; ++c) {
                    dst_row[c] = bf16::from_float(src_row[c]);
                }
            }
        }
        release_ticket(st.get());
        if (r != VK_SUCCESS) return fail(ErrorCode::DeviceLost, "vkWaitForFences failed");
        return {};
    }

    Status execute_flash_gqa(const FlashGqaDesc& desc) override {
        if (!available_ || !pipe_flash_gqa_) {
            return fail(ErrorCode::BackendUnavailable, "Vulkan FlashAttention-2 not initialized");
        }
        if (!desc.Q || !desc.K_cache || !desc.V_cache || !desc.Out ||
            desc.seq_q == 0 || desc.num_heads == 0 || desc.num_kv_heads == 0 ||
            desc.head_dim == 0 || desc.head_dim > 256) {
            return fail(ErrorCode::InvalidArgument, "Invalid FlashGqaDesc for Vulkan (head_dim <= 256)");
        }
        std::lock_guard<std::mutex> lk(mu_);
        const std::size_t q_elems  = desc.seq_q * desc.num_heads * desc.head_dim;
        const std::size_t kv_elems = desc.num_kv_heads * desc.max_seq * desc.head_dim;
        VkBufAlloc dQ = alloc_buf(q_elems * sizeof(bf16));
        VkBufAlloc dK = alloc_buf(kv_elems * sizeof(bf16));
        VkBufAlloc dV = alloc_buf(kv_elems * sizeof(bf16));
        VkBufAlloc dO = alloc_buf(q_elems * sizeof(float));
        if (!dQ.buf || !dK.buf || !dV.buf || !dO.buf) {
            free_buf(dQ); free_buf(dK); free_buf(dV); free_buf(dO);
            return fail(ErrorCode::OutOfDeviceMemory, "Vulkan FlashAttention-2 buffer alloc failed");
        }
        std::memcpy(dQ.mapped, desc.Q, q_elems * sizeof(bf16));
        std::memcpy(dK.mapped, desc.K_cache, kv_elems * sizeof(bf16));
        std::memcpy(dV.mapped, desc.V_cache, kv_elems * sizeof(bf16));

        VkFlashPC pc{
            static_cast<std::uint32_t>(desc.seq_q),
            static_cast<std::uint32_t>(desc.past_len),
            static_cast<std::uint32_t>(desc.max_seq),
            static_cast<std::uint32_t>(desc.num_heads),
            static_cast<std::uint32_t>(desc.num_kv_heads),
            static_cast<std::uint32_t>(desc.head_dim),
            1.0f / std::sqrt(static_cast<float>(desc.head_dim))
        };
        const std::uint32_t gx = static_cast<std::uint32_t>(desc.num_heads * desc.seq_q);

        VkDescriptorSet ds = 0;
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, desc_pool_, 1, &dsl_flash_};
        bool ok = (vk_.vkAllocateDescriptorSets(dev_, &dsai, &ds) == VK_SUCCESS);
        if (ok) {
            VkDescriptorBufferInfo bi[4] = {{dQ.buf, 0, dQ.sz}, {dK.buf, 0, dK.sz}, {dV.buf, 0, dV.sz}, {dO.buf, 0, dO.sz}};
            VkWriteDescriptorSet w[4]{};
            for (int i = 0; i < 4; ++i) {
                w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, static_cast<std::uint32_t>(i), 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[i], nullptr};
            }
            vk_.vkUpdateDescriptorSets(dev_, 4, w, 0, nullptr);
            VkCommandBuffer cmd = nullptr;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmd_pool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            vk_.vkAllocateCommandBuffers(dev_, &cbai, &cmd);
            VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            vk_.vkBeginCommandBuffer(cmd, &cbbi);
            vk_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_flash_gqa_);
            vk_.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_flash_, 0, 1, &ds, 0, nullptr);
            vk_.vkCmdPushConstants(cmd, pl_flash_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vk_.vkCmdDispatch(cmd, gx, 1, 1);
            vk_.vkEndCommandBuffer(cmd);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
            ok = (vk_.vkQueueSubmit(queue_, 1, &si, 0) == VK_SUCCESS) && (vk_.vkQueueWaitIdle(queue_) == VK_SUCCESS);
            vk_.vkFreeCommandBuffers(dev_, cmd_pool_, 1, &cmd);
            vk_.vkFreeDescriptorSets(dev_, desc_pool_, 1, &ds);
        }
        if (ok && dO.mapped) {
            const auto* src = static_cast<const float*>(dO.mapped);
            for (std::size_t i = 0; i < q_elems; ++i) desc.Out[i] = bf16::from_float(src[i]);
        }
        free_buf(dQ); free_buf(dK); free_buf(dV); free_buf(dO);
        return ok ? Status{} : fail(ErrorCode::DeviceLost, "Vulkan FlashAttention-2 dispatch failed");
    }

    Result<std::unique_ptr<IResidentTransformer>> create_resident_transformer(
        const ResidentModelDesc& desc) override;

private:
    friend class VulkanResidentTransformer;
    bool select_linear_pipe(const QuantLinearWeight& w, std::size_t M, std::size_t K,
                            VkPipeline& pipe, bool& use_gemv, bool& is_scaled) const noexcept {
        use_gemv = false;
        is_scaled = false;
        if (w.format == WeightFormat::BF16) {
            if (M == 1 && pipe_gemv_bf16_) { pipe = pipe_gemv_bf16_; use_gemv = true; }
            else pipe = pipe_bf16_;
            return pipe != 0;
        }
        if (w.format == WeightFormat::GGUF_Q8_0) { pipe = pipe_q8_; return pipe != 0; }
        if (w.format == WeightFormat::GGUF_Q4_0) { pipe = pipe_q4_; return pipe != 0; }
        if (w.format == WeightFormat::GGUF_Q5_0) { pipe = pipe_q5_0_; return pipe != 0; }
        if (w.format == WeightFormat::GGUF_Q4_K && (K % 256) == 0) { pipe = pipe_q4k_; return pipe != 0; }
        if (w.format == WeightFormat::GGUF_Q5_K && (K % 256) == 0) { pipe = pipe_q5k_; return pipe != 0; }
        if (w.format == WeightFormat::GGUF_Q6_K && (K % 256) == 0) { pipe = pipe_q6k_; return pipe != 0; }
        if (w.format == WeightFormat::F16) { pipe = pipe_f16_; return pipe != 0; }
        if (w.format == WeightFormat::FP8_E4M3 && !w.row_scales) { pipe = pipe_fp8_; is_scaled = true; return pipe != 0; }
        if (w.format == WeightFormat::INT8_SCALED && !w.row_scales) { pipe = pipe_int8_; is_scaled = true; return pipe != 0; }
        return false;
    }

    static std::string vendor_name(std::uint32_t id) {
        switch (id) {
            case 0x5143: return "Qualcomm";
            case 0x13B5: return "ARM";
            case 0x8086: return "Intel";
            case 0x10DE: return "NVIDIA";
            case 0x1002: return "AMD";
            default:     return "Vulkan";
        }
    }

    static bool slice_bytes(const QuantLinearWeight& W, std::size_t rb, std::size_t rc,
                            std::size_t& off, std::size_t& len) noexcept {
        if (!W.ptr) return false;
        const std::size_t K = W.cols;
        if (W.format == WeightFormat::BF16 || W.format == WeightFormat::F16) { off = rb * K * 2; len = rc * K * 2; return true; }
        if (W.format == WeightFormat::FP8_E4M3 || W.format == WeightFormat::INT8_SCALED) { off = rb * K; len = rc * K; return true; }
        if (W.format == WeightFormat::GGUF_Q8_0) { std::size_t nb = (K + 31) / 32; off = rb * nb * 34; len = rc * nb * 34; return true; }
        if (W.format == WeightFormat::GGUF_Q4_0) { std::size_t nb = (K + 31) / 32; off = rb * nb * 18; len = rc * nb * 18; return true; }
        if (W.format == WeightFormat::GGUF_Q5_0) { std::size_t nb = (K + 31) / 32; off = rb * nb * 22; len = rc * nb * 22; return true; }
        if (W.format == WeightFormat::GGUF_Q4_K && (K % 256) == 0) { std::size_t nb = K / 256; off = rb * nb * 144; len = rc * nb * 144; return true; }
        if (W.format == WeightFormat::GGUF_Q5_K && (K % 256) == 0) { std::size_t nb = K / 256; off = rb * nb * 176; len = rc * nb * 176; return true; }
        if (W.format == WeightFormat::GGUF_Q6_K && (K % 256) == 0) { std::size_t nb = K / 256; off = rb * nb * 210; len = rc * nb * 210; return true; }
        return false;
    }

    std::uint32_t find_mem_type(std::uint32_t bits, VkFlags req) const noexcept {
        for (std::uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) != 0 && (mem_props_.memoryTypes[i].propertyFlags & req) == req) return i;
        }
        return UINT32_MAX;
    }

    VkBufAlloc alloc_buf(std::size_t bytes) {
        VkBufAlloc out{};
        out.sz = std::max<std::size_t>(16, (bytes + 15u) & ~std::size_t(15));
        VkBufferCreateInfo bci{};
        bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size        = out.sz;
        bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vk_.vkCreateBuffer(dev_, &bci, nullptr, &out.buf) != VK_SUCCESS) return {};
        VkMemoryRequirements mr{};
        vk_.vkGetBufferMemoryRequirements(dev_, out.buf, &mr);
        std::uint32_t mt = find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mt == UINT32_MAX) { vk_.vkDestroyBuffer(dev_, out.buf, nullptr); return {}; }
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
        if (vk_.vkAllocateMemory(dev_, &mai, nullptr, &out.mem) != VK_SUCCESS) { vk_.vkDestroyBuffer(dev_, out.buf, nullptr); return {}; }
        vk_.vkBindBufferMemory(dev_, out.buf, out.mem, 0);
        vk_.vkMapMemory(dev_, out.mem, 0, out.sz, 0, &out.mapped);
        return out;
    }

    void free_buf(VkBufAlloc& b) noexcept {
        if (dev_) {
            if (b.mapped && b.mem) { vk_.vkUnmapMemory(dev_, b.mem); b.mapped = nullptr; }
            if (b.buf) { vk_.vkDestroyBuffer(dev_, b.buf, nullptr); b.buf = 0; }
            if (b.mem) { vk_.vkFreeMemory(dev_, b.mem, nullptr); b.mem = 0; }
        }
        b.mapped = nullptr;
        b.buf = 0;
        b.mem = 0;
        b.sz = 0;
    }

    void release_ticket(VkTicketState* st) noexcept {
        if (!st) return;
        if (st->fence) { vk_.vkDestroyFence(dev_, st->fence, nullptr); st->fence = 0; }
        if (st->cmd)   { vk_.vkFreeCommandBuffers(dev_, cmd_pool_, 1, &st->cmd); st->cmd = nullptr; }
        if (st->dset)  { vk_.vkFreeDescriptorSets(dev_, desc_pool_, 1, &st->dset); st->dset = 0; }
        free_buf(st->x_b);
        if (st->owns_w) free_buf(st->w_b);
        free_buf(st->b_b);
        free_buf(st->y_b);
    }

    bool make_layout(int n_bufs, std::uint32_t pc_sz, VkDescriptorSetLayout& dsl, VkPipelineLayout& pl) {
        std::vector<VkDescriptorSetLayoutBinding> b(static_cast<std::size_t>(n_bufs));
        for (int i = 0; i < n_bufs; ++i) {
            b[i] = {static_cast<std::uint32_t>(i), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, static_cast<std::uint32_t>(n_bufs), b.data()};
        if (vk_.vkCreateDescriptorSetLayout(dev_, &dci, nullptr, &dsl) != VK_SUCCESS) return false;
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_sz};
        VkPipelineLayoutCreateInfo pci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, pc_sz > 0 ? 1u : 0u, pc_sz > 0 ? &pcr : nullptr};
        return vk_.vkCreatePipelineLayout(dev_, &pci, nullptr, &pl) == VK_SUCCESS;
    }

    VkPipeline make_pipe(const std::uint32_t* spv, std::size_t bytes, VkPipelineLayout pl) {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, bytes, spv};
        VkShaderModule mod = 0;
        if (vk_.vkCreateShaderModule(dev_, &smci, nullptr, &mod) != VK_SUCCESS) return 0;
        VkComputePipelineCreateInfo cpci{};
        cpci.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName  = "main";
        cpci.layout       = pl;
        VkPipeline p = 0;
        vk_.vkCreateComputePipelines(dev_, 0, 1, &cpci, nullptr, &p);
        vk_.vkDestroyShaderModule(dev_, mod, nullptr);
        return p;
    }

    bool build_pipelines() {
        if (!make_layout(1, 0, dsl_1_, pl_1_)) return false;
        if (!make_layout(2, 4, dsl_2_, pl_2_)) return false;
        if (!make_layout(4, sizeof(VkLinearPC), dsl_4_, pl_4_)) return false;
        {
            VkPushConstantRange pcr_s{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(VkLinearScaledPC)};
            VkPipelineLayoutCreateInfo pci_s{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl_4_, 1u, &pcr_s};
            if (vk_.vkCreatePipelineLayout(dev_, &pci_s, nullptr, &pl_4_scaled_) != VK_SUCCESS) return false;
        }
        if (!make_layout(4, sizeof(VkFlashPC), dsl_flash_, pl_flash_)) return false;
        if (!make_layout(8, sizeof(VkResRopePC), dsl_8_, pl_rope_8_)) return false;
        {
            VkPushConstantRange pcr_e{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(VkResElemPC)};
            VkPipelineLayoutCreateInfo pci_e{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl_4_, 1u, &pcr_e};
            if (vk_.vkCreatePipelineLayout(dev_, &pci_e, nullptr, &pl_elem_) != VK_SUCCESS) return false;

            VkPushConstantRange pcr_f{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(VkResFlashPC)};
            VkPipelineLayoutCreateInfo pci_f{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl_8_, 1u, &pcr_f};
            if (vk_.vkCreatePipelineLayout(dev_, &pci_f, nullptr, &pl_flash_8_) != VK_SUCCESS) return false;

            VkPushConstantRange pcr_a{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(VkResArgmaxPC)};
            VkPipelineLayoutCreateInfo pci_a{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl_2_, 1u, &pcr_a};
            if (vk_.vkCreatePipelineLayout(dev_, &pci_a, nullptr, &pl_argmax_2_) != VK_SUCCESS) return false;
        }
        pipe_nop_       = make_pipe(vkspirv::k_drex_nop, vkspirv::k_drex_nop_bytes, pl_1_);
        pipe_bw_        = make_pipe(vkspirv::k_drex_bw_stream, vkspirv::k_drex_bw_stream_bytes, pl_2_);
        pipe_bf16_      = make_pipe(vkspirv::k_drex_gemm_bf16, vkspirv::k_drex_gemm_bf16_bytes, pl_4_);
        pipe_gemv_bf16_ = make_pipe(vkspirv::k_drex_gemv_bf16, vkspirv::k_drex_gemv_bf16_bytes, pl_4_);
        pipe_q8_        = make_pipe(vkspirv::k_drex_gemm_q8_0, vkspirv::k_drex_gemm_q8_0_bytes, pl_4_);
        pipe_q4_        = make_pipe(vkspirv::k_drex_gemm_q4_0, vkspirv::k_drex_gemm_q4_0_bytes, pl_4_);
        pipe_q5_0_      = make_pipe(vkspirv::k_drex_gemm_q5_0, vkspirv::k_drex_gemm_q5_0_bytes, pl_4_);
        pipe_q4k_       = make_pipe(vkspirv::k_drex_gemm_q4_k, vkspirv::k_drex_gemm_q4_k_bytes, pl_4_);
        pipe_q5k_       = make_pipe(vkspirv::k_drex_gemm_q5_k, vkspirv::k_drex_gemm_q5_k_bytes, pl_4_);
        pipe_q6k_       = make_pipe(vkspirv::k_drex_gemm_q6_k, vkspirv::k_drex_gemm_q6_k_bytes, pl_4_);
        pipe_f16_       = make_pipe(vkspirv::k_drex_gemm_f16, vkspirv::k_drex_gemm_f16_bytes, pl_4_);
        pipe_fp8_       = make_pipe(vkspirv::k_drex_gemm_fp8_e4m3, vkspirv::k_drex_gemm_fp8_e4m3_bytes, pl_4_scaled_);
        pipe_int8_      = make_pipe(vkspirv::k_drex_gemm_int8_scaled, vkspirv::k_drex_gemm_int8_scaled_bytes, pl_4_scaled_);
        pipe_flash_gqa_ = make_pipe(vkspirv::k_drex_flash_gqa_bf16, vkspirv::k_drex_flash_gqa_bf16_bytes, pl_flash_);
        pipe_res_rmsnorm_   = make_pipe(vkspirv::k_drex_res_rmsnorm, vkspirv::k_drex_res_rmsnorm_bytes, pl_4_);
        pipe_res_elemwise_  = make_pipe(vkspirv::k_drex_res_elemwise, vkspirv::k_drex_res_elemwise_bytes, pl_elem_);
        pipe_res_rope_kv_   = make_pipe(vkspirv::k_drex_res_rope_kv, vkspirv::k_drex_res_rope_kv_bytes, pl_rope_8_);
        pipe_res_flash_gqa_ = make_pipe(vkspirv::k_drex_res_flash_gqa, vkspirv::k_drex_res_flash_gqa_bytes, pl_flash_8_);
        pipe_res_argmax_    = make_pipe(vkspirv::k_drex_res_argmax, vkspirv::k_drex_res_argmax_bytes, pl_argmax_2_);
        return pipe_nop_ && pipe_bw_ && pipe_bf16_ && pipe_gemv_bf16_ && pipe_q8_ && pipe_q4_ &&
               pipe_q5_0_ && pipe_q4k_ && pipe_q5k_ && pipe_q6k_ && pipe_f16_ && pipe_fp8_ &&
               pipe_int8_ && pipe_flash_gqa_ && pipe_res_rmsnorm_ && pipe_res_elemwise_ &&
               pipe_res_rope_kv_ && pipe_res_flash_gqa_ && pipe_res_argmax_;
    }

    bool dispatch_1buf(VkPipeline pipe, VkBuffer b0, std::uint32_t gx) {
        VkDescriptorSet ds = 0;
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, desc_pool_, 1, &dsl_1_};
        if (vk_.vkAllocateDescriptorSets(dev_, &dsai, &ds) != VK_SUCCESS) return false;
        VkDescriptorBufferInfo bi{b0, 0, 16};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi, nullptr};
        vk_.vkUpdateDescriptorSets(dev_, 1, &w, 0, nullptr);
        VkCommandBuffer cmd = nullptr;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmd_pool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        vk_.vkAllocateCommandBuffers(dev_, &cbai, &cmd);
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vk_.vkBeginCommandBuffer(cmd, &cbbi);
        vk_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vk_.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_1_, 0, 1, &ds, 0, nullptr);
        vk_.vkCmdDispatch(cmd, gx, 1, 1);
        vk_.vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
        bool ok = (vk_.vkQueueSubmit(queue_, 1, &si, 0) == VK_SUCCESS) && (vk_.vkQueueWaitIdle(queue_) == VK_SUCCESS);
        vk_.vkFreeCommandBuffers(dev_, cmd_pool_, 1, &cmd);
        vk_.vkFreeDescriptorSets(dev_, desc_pool_, 1, &ds);
        return ok;
    }

    bool dispatch_2buf(VkPipeline pipe, VkBuffer b0, VkBuffer b1, const void* pc, std::uint32_t pc_sz, std::uint32_t gx) {
        VkDescriptorSet ds = 0;
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, desc_pool_, 1, &dsl_2_};
        if (vk_.vkAllocateDescriptorSets(dev_, &dsai, &ds) != VK_SUCCESS) return false;
        VkDescriptorBufferInfo bi[2] = {{b0, 0, UINT64_MAX}, {b1, 0, UINT64_MAX}};
        VkWriteDescriptorSet w[2]{};
        for (int i = 0; i < 2; ++i) {
            w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, static_cast<std::uint32_t>(i), 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[i], nullptr};
        }
        vk_.vkUpdateDescriptorSets(dev_, 2, w, 0, nullptr);
        VkCommandBuffer cmd = nullptr;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmd_pool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        vk_.vkAllocateCommandBuffers(dev_, &cbai, &cmd);
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vk_.vkBeginCommandBuffer(cmd, &cbbi);
        vk_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vk_.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_2_, 0, 1, &ds, 0, nullptr);
        if (pc && pc_sz > 0) vk_.vkCmdPushConstants(cmd, pl_2_, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_sz, pc);
        vk_.vkCmdDispatch(cmd, gx, 1, 1);
        vk_.vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
        bool ok = (vk_.vkQueueSubmit(queue_, 1, &si, 0) == VK_SUCCESS) && (vk_.vkQueueWaitIdle(queue_) == VK_SUCCESS);
        vk_.vkFreeCommandBuffers(dev_, cmd_pool_, 1, &cmd);
        vk_.vkFreeDescriptorSets(dev_, desc_pool_, 1, &ds);
        return ok;
    }

    bool dispatch_4buf(VkPipeline pipe, VkBuffer b0, VkBuffer b1, VkBuffer b2, VkBuffer b3,
                       const void* pc, std::uint32_t pc_sz, std::uint32_t gx, std::uint32_t gy) {
        VkDescriptorSet ds = 0;
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, desc_pool_, 1, &dsl_4_};
        if (vk_.vkAllocateDescriptorSets(dev_, &dsai, &ds) != VK_SUCCESS) return false;
        VkDescriptorBufferInfo bi[4] = {{b0, 0, UINT64_MAX}, {b1, 0, UINT64_MAX}, {b2, 0, UINT64_MAX}, {b3, 0, UINT64_MAX}};
        VkWriteDescriptorSet w[4]{};
        for (int i = 0; i < 4; ++i) {
            w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, static_cast<std::uint32_t>(i), 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[i], nullptr};
        }
        vk_.vkUpdateDescriptorSets(dev_, 4, w, 0, nullptr);
        VkCommandBuffer cmd = nullptr;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmd_pool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        vk_.vkAllocateCommandBuffers(dev_, &cbai, &cmd);
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vk_.vkBeginCommandBuffer(cmd, &cbbi);
        vk_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vk_.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_4_, 0, 1, &ds, 0, nullptr);
        if (pc && pc_sz > 0) vk_.vkCmdPushConstants(cmd, pl_4_, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_sz, pc);
        vk_.vkCmdDispatch(cmd, gx, gy, 1);
        vk_.vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
        bool ok = (vk_.vkQueueSubmit(queue_, 1, &si, 0) == VK_SUCCESS) && (vk_.vkQueueWaitIdle(queue_) == VK_SUCCESS);
        vk_.vkFreeCommandBuffers(dev_, cmd_pool_, 1, &cmd);
        vk_.vkFreeDescriptorSets(dev_, desc_pool_, 1, &ds);
        return ok;
    }

    void shutdown_locked() noexcept {
        if (dev_) {
            auto dp = [&](VkPipeline& p) { if (p) { vk_.vkDestroyPipeline(dev_, p, nullptr); p = 0; } };
            dp(pipe_nop_); dp(pipe_bw_); dp(pipe_bf16_); dp(pipe_gemv_bf16_);
            dp(pipe_q8_); dp(pipe_q4_); dp(pipe_q5_0_); dp(pipe_q4k_); dp(pipe_q5k_); dp(pipe_q6k_);
            dp(pipe_f16_); dp(pipe_fp8_); dp(pipe_int8_); dp(pipe_flash_gqa_);
            dp(pipe_res_rmsnorm_); dp(pipe_res_elemwise_); dp(pipe_res_rope_kv_); dp(pipe_res_flash_gqa_); dp(pipe_res_argmax_);
            auto dpl = [&](VkPipelineLayout& l) { if (l) { vk_.vkDestroyPipelineLayout(dev_, l, nullptr); l = 0; } };
            dpl(pl_1_); dpl(pl_2_); dpl(pl_4_); dpl(pl_4_scaled_); dpl(pl_flash_);
            dpl(pl_elem_); dpl(pl_rope_8_); dpl(pl_flash_8_); dpl(pl_argmax_2_);
            auto ddsl = [&](VkDescriptorSetLayout& d) { if (d) { vk_.vkDestroyDescriptorSetLayout(dev_, d, nullptr); d = 0; } };
            ddsl(dsl_1_); ddsl(dsl_2_); ddsl(dsl_4_); ddsl(dsl_flash_); ddsl(dsl_8_);
            if (desc_pool_) { vk_.vkDestroyDescriptorPool(dev_, desc_pool_, nullptr); desc_pool_ = 0; }
            if (cmd_pool_)  { vk_.vkDestroyCommandPool(dev_, cmd_pool_, nullptr); cmd_pool_ = 0; }
            vk_.vkDestroyDevice(dev_, nullptr);
            dev_ = nullptr;
        }
        if (inst_) { vk_.vkDestroyInstance(inst_, nullptr); inst_ = nullptr; }
        vk_.unload();
        available_ = false;
        caps_.available = false;
    }

    std::mutex mu_;
    VulkanLib vk_;
    AcceleratorCaps caps_;
    bool available_ = false;
    VkInstance inst_ = nullptr;
    VkPhysicalDevice phys_ = nullptr;
    VkPhysicalDeviceMemoryProperties mem_props_{};
    VkDevice dev_ = nullptr;
    VkQueue queue_ = nullptr;
    std::uint32_t queue_family_ = 0;
    VkCommandPool cmd_pool_ = 0;
    VkDescriptorPool desc_pool_ = 0;
    VkDescriptorSetLayout dsl_1_ = 0, dsl_2_ = 0, dsl_4_ = 0, dsl_flash_ = 0, dsl_8_ = 0;
    VkPipelineLayout pl_1_ = 0, pl_2_ = 0, pl_4_ = 0, pl_4_scaled_ = 0, pl_flash_ = 0;
    VkPipelineLayout pl_elem_ = 0, pl_rope_8_ = 0, pl_flash_8_ = 0, pl_argmax_2_ = 0;
    VkPipeline pipe_nop_ = 0, pipe_bw_ = 0, pipe_bf16_ = 0, pipe_gemv_bf16_ = 0;
    VkPipeline pipe_q8_ = 0, pipe_q4_ = 0, pipe_q5_0_ = 0, pipe_q4k_ = 0, pipe_q5k_ = 0, pipe_q6k_ = 0;
    VkPipeline pipe_f16_ = 0, pipe_fp8_ = 0, pipe_int8_ = 0, pipe_flash_gqa_ = 0;
    VkPipeline pipe_res_rmsnorm_ = 0, pipe_res_elemwise_ = 0, pipe_res_rope_kv_ = 0;
    VkPipeline pipe_res_flash_gqa_ = 0, pipe_res_argmax_ = 0;
};

class VulkanResidentTransformer final : public IResidentTransformer {
public:
    struct LayerBufs {
        VkBufAlloc attn_norm, ffn_norm;
        VkBufAlloc wq, wk, wv, wo;
        QuantLinearWeight q_meta, k_meta, v_meta, o_meta;
        VkBufAlloc bq, bk, bv;
        VkBufAlloc qk_norm;
        int has_qn = 0, has_kn = 0;
        VkBufAlloc w_gate, w_up, w_down;
        QuantLinearWeight gate_meta, up_meta, down_meta;
        float eps = 1e-6f;
        int zero_centered = 0;
    };

    explicit VulkanResidentTransformer(VulkanBackend& backend) : backend_(backend) {}
    ~VulkanResidentTransformer() override { destroy(); }

    Status init(const ResidentModelDesc& desc) {
        std::lock_guard<std::mutex> lk(backend_.mu_);
        if (!backend_.available_) return fail(ErrorCode::BackendUnavailable, "Vulkan not initialized");
        if (desc.layers.empty() || desc.hidden_size == 0 || desc.num_heads == 0 ||
            desc.num_kv_heads == 0 || desc.head_dim == 0 || desc.head_dim > 256 ||
            (desc.hidden_size % 2) != 0 || (desc.intermediate_size % 2) != 0 ||
            (desc.head_dim % 2) != 0 || (desc.rotary_dim % 4) != 0 ||
            (desc.has_lm_head && (desc.vocab_size == 0 || (desc.vocab_size % 2) != 0))) {
            return fail(ErrorCode::InvalidArgument, "Invalid ResidentModelDesc geometry for Vulkan");
        }

        desc_H_    = desc.hidden_size;
        desc_I_    = desc.intermediate_size;
        desc_V_    = desc.vocab_size;
        desc_nh_   = desc.num_heads;
        desc_nkv_  = desc.num_kv_heads;
        desc_hd_   = desc.head_dim;
        desc_rd_   = desc.rotary_dim;
        desc_max_  = desc.max_seq_len;
        desc_B_max_ = std::max<std::size_t>(1, desc.max_batch_size);
        desc_layers_ = desc.layers.size();
        has_lm_head_ = desc.has_lm_head;
        final_eps_   = desc.final_norm_eps;
        final_zc_    = desc.final_norm_zero_centered ? 1 : 0;
        rope_interleaved_ = desc.rope_interleaved ? 1 : 0;

        auto up_raw = [&](const void* src, std::size_t bytes) -> VkBufAlloc {
            VkBufAlloc b = backend_.alloc_buf(bytes);
            if (b.buf && b.mapped && src && bytes > 0) std::memcpy(b.mapped, src, bytes);
            return b;
        };
        auto up_w = [&](const QuantLinearWeight& w, VkBufAlloc& out_b, QuantLinearWeight& meta) -> bool {
            VkPipeline p = 0; bool ug = false, sc = false;
            if (!backend_.select_linear_pipe(w, 1, w.cols, p, ug, sc)) return false;
            std::size_t off = 0, len = 0;
            if (!VulkanBackend::slice_bytes(w, 0, w.rows, off, len)) return false;
            out_b = up_raw(w.ptr + off, len);
            if (!out_b.buf) return false;
            meta = w;
            meta.ptr = nullptr;
            return true;
        };

        d_dummy_ = backend_.alloc_buf(64);
        if (!d_dummy_.buf) { destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "Vulkan dummy alloc failed"); }
        if (d_dummy_.mapped) std::memset(d_dummy_.mapped, 0, d_dummy_.sz);

        const std::size_t half_rd = desc_rd_ / 2;
        std::vector<float> rope_host(2 * desc_max_ * half_rd, 0.0f);
        if (desc.cos_table) std::memcpy(rope_host.data(), desc.cos_table, desc_max_ * half_rd * sizeof(float));
        if (desc.sin_table) std::memcpy(rope_host.data() + desc_max_ * half_rd, desc.sin_table, desc_max_ * half_rd * sizeof(float));
        d_rope_tbl_ = up_raw(rope_host.data(), rope_host.size() * sizeof(float));
        if (!d_rope_tbl_.buf) { destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "Vulkan RoPE alloc failed"); }

        layers_.reserve(desc_layers_);
        for (const auto& ld : desc.layers) {
            layers_.emplace_back();
            LayerBufs& lb = layers_.back();
            lb.eps = ld.norm_eps;
            lb.zero_centered = ld.norm_zero_centered ? 1 : 0;
            lb.attn_norm = up_raw(ld.in_norm_w, desc_H_ * sizeof(bf16));
            lb.ffn_norm  = up_raw(ld.post_norm_w, desc_H_ * sizeof(bf16));
            if (!lb.attn_norm.buf || !lb.ffn_norm.buf) {
                destroy_locked();
                return fail(ErrorCode::OutOfDeviceMemory, "Vulkan layer norm alloc failed");
            }
            if (!up_w(ld.wq, lb.wq, lb.q_meta) || !up_w(ld.wk, lb.wk, lb.k_meta) ||
                !up_w(ld.wv, lb.wv, lb.v_meta) || !up_w(ld.wo, lb.wo, lb.o_meta) ||
                !up_w(ld.w_gate, lb.w_gate, lb.gate_meta) || !up_w(ld.w_up, lb.w_up, lb.up_meta) ||
                !up_w(ld.w_down, lb.w_down, lb.down_meta)) {
                destroy_locked();
                return fail(ErrorCode::UnsupportedDtype, "Vulkan resident layer weight upload failed");
            }
            if (ld.bq) { lb.bq = up_raw(ld.bq, desc_nh_ * desc_hd_ * sizeof(float)); if (!lb.bq.buf) { destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "Vulkan bq alloc failed"); } }
            if (ld.bk) { lb.bk = up_raw(ld.bk, desc_nkv_ * desc_hd_ * sizeof(float)); if (!lb.bk.buf) { destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "Vulkan bk alloc failed"); } }
            if (ld.bv) { lb.bv = up_raw(ld.bv, desc_nkv_ * desc_hd_ * sizeof(float)); if (!lb.bv.buf) { destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "Vulkan bv alloc failed"); } }
            lb.has_qn = ld.q_norm_w ? 1 : 0;
            lb.has_kn = ld.k_norm_w ? 1 : 0;
            if (lb.has_qn || lb.has_kn) {
                std::vector<bf16> qkn(2 * desc_hd_, bf16::from_float(1.0f));
                if (ld.q_norm_w) std::memcpy(qkn.data(), ld.q_norm_w, desc_hd_ * sizeof(bf16));
                if (ld.k_norm_w) std::memcpy(qkn.data() + desc_hd_, ld.k_norm_w, desc_hd_ * sizeof(bf16));
                lb.qk_norm = up_raw(qkn.data(), qkn.size() * sizeof(bf16));
                if (!lb.qk_norm.buf) { destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "Vulkan qk_norm alloc failed"); }
            }
        }

        if (has_lm_head_) {
            d_final_norm_ = up_raw(desc.final_norm_w, desc_H_ * sizeof(bf16));
            if (!d_final_norm_.buf || !up_w(desc.lm_head_w, d_lm_head_, lm_head_meta_)) {
                destroy_locked();
                return fail(ErrorCode::UnsupportedDtype, "Vulkan lm_head upload failed");
            }
        }

        const std::size_t kv_elems = desc_B_max_ * desc_layers_ * desc_nkv_ * desc_max_ * desc_hd_;
        d_k_cache_ = backend_.alloc_buf(kv_elems * sizeof(bf16));
        d_v_cache_ = backend_.alloc_buf(kv_elems * sizeof(bf16));
        if (!d_k_cache_.buf || !d_v_cache_.buf || !d_k_cache_.mapped || !d_v_cache_.mapped) {
            destroy_locked();
            return fail(ErrorCode::OutOfDeviceMemory, "Vulkan KV cache alloc failed");
        }
        std::memset(d_k_cache_.mapped, 0, d_k_cache_.sz);
        std::memset(d_v_cache_.mapped, 0, d_v_cache_.sz);

        const std::uint32_t max_sets = std::max<std::uint32_t>(512u, static_cast<std::uint32_t>(desc_layers_ * 24 + 32));
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, max_sets * 8u};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, max_sets, 1, &dps};
        if (backend_.vk_.vkCreateDescriptorPool(backend_.dev_, &dpci, nullptr, &res_desc_pool_) != VK_SUCCESS) {
            destroy_locked();
            return fail(ErrorCode::InternalError, "Vulkan resident descriptor pool failed");
        }
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, backend_.cmd_pool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        if (backend_.vk_.vkAllocateCommandBuffers(backend_.dev_, &cbai, &res_cmd_) != VK_SUCCESS) {
            destroy_locked();
            return fail(ErrorCode::InternalError, "Vulkan resident cmd alloc failed");
        }
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        if (backend_.vk_.vkCreateFence(backend_.dev_, &fci, nullptr, &res_fence_) != VK_SUCCESS) {
            destroy_locked();
            return fail(ErrorCode::InternalError, "Vulkan resident fence failed");
        }

        if (!ensure_scratch_locked(std::max<std::size_t>(16, desc_B_max_ * 8), desc_B_max_)) {
            destroy_locked();
            return fail(ErrorCode::OutOfDeviceMemory, "Vulkan resident scratch alloc failed");
        }
        return {};
    }

    std::size_t num_resident_layers() const noexcept override { return desc_layers_; }
    bool has_lm_head() const noexcept override { return has_lm_head_; }
    bool graph_enabled() const noexcept override { return false; }

    void reset() noexcept override {
        std::lock_guard<std::mutex> lk(backend_.mu_);
        if (d_k_cache_.mapped) std::memset(d_k_cache_.mapped, 0, d_k_cache_.sz);
        if (d_v_cache_.mapped) std::memset(d_v_cache_.mapped, 0, d_v_cache_.sz);
    }

    void rewind(std::size_t /*new_seq_len*/, std::size_t /*batch_idx*/) noexcept override {}

    Status ensure_batch_capacity(std::size_t batch_size) override {
        if (batch_size <= desc_B_max_) return {};
        std::lock_guard<std::mutex> lk(backend_.mu_);
        const std::size_t old_b_stride = desc_layers_ * desc_nkv_ * desc_max_ * desc_hd_ * sizeof(bf16);
        const std::size_t new_kv_bytes = batch_size * old_b_stride;
        VkBufAlloc nk = backend_.alloc_buf(new_kv_bytes);
        VkBufAlloc nv = backend_.alloc_buf(new_kv_bytes);
        if (!nk.buf || !nv.buf) {
            backend_.free_buf(nk); backend_.free_buf(nv);
            return fail(ErrorCode::OutOfDeviceMemory, "Vulkan KV resize failed");
        }
        std::memset(nk.mapped, 0, nk.sz);
        std::memset(nv.mapped, 0, nv.sz);
        if (d_k_cache_.mapped) std::memcpy(nk.mapped, d_k_cache_.mapped, desc_B_max_ * old_b_stride);
        if (d_v_cache_.mapped) std::memcpy(nv.mapped, d_v_cache_.mapped, desc_B_max_ * old_b_stride);
        backend_.free_buf(d_k_cache_);
        backend_.free_buf(d_v_cache_);
        d_k_cache_ = nk;
        d_v_cache_ = nv;
        desc_B_max_ = batch_size;
        if (!ensure_scratch_locked(std::max<std::size_t>(tok_cap_, batch_size), batch_size)) {
            return fail(ErrorCode::OutOfDeviceMemory, "Vulkan scratch resize failed");
        }
        return {};
    }

    Result<std::size_t> forward_greedy(
        const bf16* hidden_in, std::size_t seq_len, std::size_t past_len,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_) return fail(ErrorCode::InvalidArgument, "No lm_head on resident transformer");
        std::size_t s = seq_len, p = past_len;
        auto r = forward_batch_greedy(hidden_in, std::span<const std::size_t>(&s, 1),
                                      std::span<const std::size_t>(&p, 1),
                                      out_linear_ops, out_linear_rows);
        if (!r) return fail(r.error().code, r.error().message);
        return (*r)[0];
    }

    Result<std::vector<std::size_t>> forward_batch_greedy(
        const bf16* hidden_in, std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_) return fail(ErrorCode::InvalidArgument, "No lm_head on resident transformer");
        std::vector<std::size_t> tok_out;
        auto st = run_impl(hidden_in, nullptr, seq_lens, past_lens, nullptr, &tok_out, false,
                           out_linear_ops, out_linear_rows);
        if (!st) return fail(st.error().code, st.error().message);
        return tok_out;
    }

    Result<std::vector<std::size_t>> forward_verify_greedy(
        const bf16* hidden_in, std::size_t seq_len, std::size_t past_len,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_) return fail(ErrorCode::InvalidArgument, "No lm_head on resident transformer");
        std::vector<std::size_t> tok_out;
        auto st = run_impl(hidden_in, nullptr, std::span<const std::size_t>(&seq_len, 1),
                           std::span<const std::size_t>(&past_len, 1), nullptr, &tok_out, true,
                           out_linear_ops, out_linear_rows);
        if (!st) return fail(st.error().code, st.error().message);
        return tok_out;
    }

    Status forward_logits(
        const bf16* hidden_in, std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        float* logits_out, std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_) return fail(ErrorCode::InvalidArgument, "No lm_head on resident transformer");
        if (!logits_out) return fail(ErrorCode::InvalidArgument, "Null logits_out");
        return run_impl(hidden_in, nullptr, seq_lens, past_lens, logits_out, nullptr, false,
                        out_linear_ops, out_linear_rows);
    }

    Status forward_layers(
        const bf16* hidden_in, bf16* hidden_out, std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!hidden_out) return fail(ErrorCode::InvalidArgument, "Null hidden_out");
        return run_impl(hidden_in, hidden_out, seq_lens, past_lens, nullptr, nullptr, false,
                        out_linear_ops, out_linear_rows);
    }

private:
    bool ensure_scratch_locked(std::size_t max_tok, std::size_t max_b) {
        if (max_tok <= tok_cap_ && max_b <= b_cap_ && d_hidden_.buf) return true;
        max_tok = std::max(max_tok, tok_cap_);
        max_b   = std::max(max_b, b_cap_);
        free_scratch_locked();

        const std::size_t max_cols = std::max({desc_H_, desc_I_, desc_nh_ * desc_hd_, desc_V_});
        d_hidden_   = backend_.alloc_buf(max_tok * desc_H_ * sizeof(bf16));
        d_normed_   = backend_.alloc_buf(max_tok * desc_H_ * sizeof(bf16));
        d_delta_    = backend_.alloc_buf(max_tok * desc_H_ * sizeof(bf16));
        d_q_        = backend_.alloc_buf(max_tok * desc_nh_ * desc_hd_ * sizeof(bf16));
        d_k_        = backend_.alloc_buf(max_tok * desc_nkv_ * desc_hd_ * sizeof(bf16));
        d_v_        = backend_.alloc_buf(max_tok * desc_nkv_ * desc_hd_ * sizeof(bf16));
        d_attn_     = backend_.alloc_buf(max_tok * desc_nh_ * desc_hd_ * sizeof(bf16));
        d_gate_     = backend_.alloc_buf(max_tok * desc_I_ * sizeof(bf16));
        d_up_       = backend_.alloc_buf(max_tok * desc_I_ * sizeof(bf16));
        d_gather_   = backend_.alloc_buf(max_b * desc_H_ * sizeof(bf16));
        d_tmp_f32_  = backend_.alloc_buf(max_tok * max_cols * sizeof(float));
        d_meta_u32_ = backend_.alloc_buf(max_b * 3 * sizeof(std::uint32_t));
        d_last_idx_ = backend_.alloc_buf(max_b * sizeof(std::uint32_t));
        if (has_lm_head_) {
            d_logits_ = backend_.alloc_buf(max_tok * desc_V_ * sizeof(bf16));
            d_argmax_ = backend_.alloc_buf(max_tok * sizeof(std::uint32_t));
        }
        bool ok = d_hidden_.buf && d_normed_.buf && d_delta_.buf && d_q_.buf && d_k_.buf &&
                  d_v_.buf && d_attn_.buf && d_gate_.buf && d_up_.buf && d_gather_.buf &&
                  d_tmp_f32_.buf && d_meta_u32_.buf && d_last_idx_.buf &&
                  (!has_lm_head_ || (d_logits_.buf && d_argmax_.buf));
        if (!ok) { free_scratch_locked(); return false; }
        tok_cap_ = max_tok;
        b_cap_   = max_b;
        return true;
    }

    void free_scratch_locked() noexcept {
        backend_.free_buf(d_hidden_);
        backend_.free_buf(d_normed_);
        backend_.free_buf(d_delta_);
        backend_.free_buf(d_q_);
        backend_.free_buf(d_k_);
        backend_.free_buf(d_v_);
        backend_.free_buf(d_attn_);
        backend_.free_buf(d_gate_);
        backend_.free_buf(d_up_);
        backend_.free_buf(d_gather_);
        backend_.free_buf(d_tmp_f32_);
        backend_.free_buf(d_meta_u32_);
        backend_.free_buf(d_last_idx_);
        backend_.free_buf(d_logits_);
        backend_.free_buf(d_argmax_);
        tok_cap_ = 0;
        b_cap_   = 0;
    }

    void destroy_locked() noexcept {
        if (backend_.dev_) {
            if (res_fence_)     { backend_.vk_.vkDestroyFence(backend_.dev_, res_fence_, nullptr); res_fence_ = 0; }
            if (res_cmd_)       { backend_.vk_.vkFreeCommandBuffers(backend_.dev_, backend_.cmd_pool_, 1, &res_cmd_); res_cmd_ = nullptr; }
            if (res_desc_pool_) { backend_.vk_.vkDestroyDescriptorPool(backend_.dev_, res_desc_pool_, nullptr); res_desc_pool_ = 0; }
        }
        free_scratch_locked();
        for (auto& l : layers_) {
            backend_.free_buf(l.attn_norm); backend_.free_buf(l.ffn_norm);
            backend_.free_buf(l.wq); backend_.free_buf(l.wk); backend_.free_buf(l.wv); backend_.free_buf(l.wo);
            backend_.free_buf(l.bq); backend_.free_buf(l.bk); backend_.free_buf(l.bv);
            backend_.free_buf(l.qk_norm);
            backend_.free_buf(l.w_gate); backend_.free_buf(l.w_up); backend_.free_buf(l.w_down);
        }
        layers_.clear();
        backend_.free_buf(d_final_norm_);
        backend_.free_buf(d_lm_head_);
        backend_.free_buf(d_k_cache_);
        backend_.free_buf(d_v_cache_);
        backend_.free_buf(d_rope_tbl_);
        backend_.free_buf(d_dummy_);
    }

    void destroy() noexcept {
        std::lock_guard<std::mutex> lk(backend_.mu_);
        destroy_locked();
    }

    Status run_impl(
        const bf16* hidden_in, bf16* hidden_out,
        std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        float* logits_out, std::vector<std::size_t>* tokens_out, bool verify_all,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows)
    {
        if (!hidden_in || seq_lens.empty() || seq_lens.size() != past_lens.size()) {
            return fail(ErrorCode::InvalidArgument, "Invalid Vulkan resident forward args");
        }
        const std::size_t B = seq_lens.size();
        if (B > desc_B_max_) {
            auto st = ensure_batch_capacity(B);
            if (!st) return st;
        }
        std::size_t total_tok = 0;
        for (std::size_t s : seq_lens) {
            if (s == 0) return fail(ErrorCode::InvalidArgument, "Empty seq_len in batch");
            total_tok += s;
        }

        std::lock_guard<std::mutex> lk(backend_.mu_);
        if (!ensure_scratch_locked(total_tok, B)) {
            return fail(ErrorCode::OutOfDeviceMemory, "Vulkan resident scratch expansion failed");
        }

        std::memcpy(d_hidden_.mapped, hidden_in, total_tok * desc_H_ * sizeof(bf16));
        auto* meta = static_cast<std::uint32_t*>(d_meta_u32_.mapped);
        auto* lidx = static_cast<std::uint32_t*>(d_last_idx_.mapped);
        std::uint32_t off = 0;
        for (std::size_t b = 0; b < B; ++b) {
            meta[b]         = static_cast<std::uint32_t>(past_lens[b]);
            meta[B + b]     = off;
            meta[2 * B + b] = static_cast<std::uint32_t>(seq_lens[b]);
            lidx[b]         = off + static_cast<std::uint32_t>(seq_lens[b]) - 1u;
            off += static_cast<std::uint32_t>(seq_lens[b]);
        }

        if (backend_.vk_.vkResetDescriptorPool(backend_.dev_, res_desc_pool_, 0) != VK_SUCCESS ||
            backend_.vk_.vkResetCommandBuffer(res_cmd_, 0) != VK_SUCCESS ||
            backend_.vk_.vkResetFences(backend_.dev_, 1, &res_fence_) != VK_SUCCESS) {
            return fail(ErrorCode::InternalError, "Vulkan resident reset failed");
        }

        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        backend_.vk_.vkBeginCommandBuffer(res_cmd_, &cbbi);

        auto barrier = [&]() {
            VkMemoryBarrier mb{
                VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
            };
            backend_.vk_.vkCmdPipelineBarrier(
                res_cmd_,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &mb, 0, nullptr, 0, nullptr);
        };

        auto alloc_update_dset = [&](VkDescriptorSetLayout dsl, const VkBufAlloc* bufs, int n) -> VkDescriptorSet {
            VkDescriptorSet ds = 0;
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, res_desc_pool_, 1, &dsl};
            if (backend_.vk_.vkAllocateDescriptorSets(backend_.dev_, &dsai, &ds) != VK_SUCCESS) return 0;
            VkDescriptorBufferInfo bi[8]{};
            VkWriteDescriptorSet w[8]{};
            for (int i = 0; i < n; ++i) {
                const VkBufAlloc& src = (bufs[i].buf ? bufs[i] : d_dummy_);
                bi[i] = {src.buf, 0, src.sz};
                w[i]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, static_cast<std::uint32_t>(i),
                         0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[i], nullptr};
            }
            backend_.vk_.vkUpdateDescriptorSets(backend_.dev_, static_cast<std::uint32_t>(n), w, 0, nullptr);
            return ds;
        };

        bool rec_ok = true;
        auto rec_rmsnorm = [&](const VkBufAlloc& res, const VkBufAlloc& delta, const VkBufAlloc& gamma,
                               const VkBufAlloc& out, std::size_t M, float eps, int zc, std::uint32_t mode) {
            if (!rec_ok) return;
            VkBufAlloc b[4] = {res, delta, gamma, out};
            VkDescriptorSet ds = alloc_update_dset(backend_.dsl_4_, b, 4);
            if (!ds) { rec_ok = false; return; }
            backend_.vk_.vkCmdBindPipeline(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pipe_res_rmsnorm_);
            backend_.vk_.vkCmdBindDescriptorSets(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pl_4_, 0, 1, &ds, 0, nullptr);
            VkResNormPC pc{static_cast<std::uint32_t>(M), static_cast<std::uint32_t>(desc_H_), eps, zc, mode};
            backend_.vk_.vkCmdPushConstants(res_cmd_, backend_.pl_4_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            backend_.vk_.vkCmdDispatch(res_cmd_, static_cast<std::uint32_t>(M), 1, 1);
            barrier();
        };

        auto rec_elem = [&](const VkBufAlloc& b0, const VkBufAlloc& b1, const VkBufAlloc& b2, const VkBufAlloc& b3,
                            std::uint32_t n_items, std::uint32_t p1, std::uint32_t mode,
                            std::uint32_t gx, std::uint32_t gy = 1) {
            if (!rec_ok) return;
            VkBufAlloc b[4] = {b0, b1, b2, b3};
            VkDescriptorSet ds = alloc_update_dset(backend_.dsl_4_, b, 4);
            if (!ds) { rec_ok = false; return; }
            backend_.vk_.vkCmdBindPipeline(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pipe_res_elemwise_);
            backend_.vk_.vkCmdBindDescriptorSets(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pl_elem_, 0, 1, &ds, 0, nullptr);
            VkResElemPC pc{n_items, p1, mode};
            backend_.vk_.vkCmdPushConstants(res_cmd_, backend_.pl_elem_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            backend_.vk_.vkCmdDispatch(res_cmd_, gx, gy, 1);
            barrier();
        };

        std::uint64_t ops = 0, rows = 0;
        auto rec_linear = [&](const VkBufAlloc& X, const VkBufAlloc& W, const QuantLinearWeight& wmeta,
                              const VkBufAlloc& bias, const VkBufAlloc* out_bf16, std::size_t M) {
            if (!rec_ok) return;
            VkPipeline pipe = 0; bool use_gemv = false, is_scaled = false;
            if (!backend_.select_linear_pipe(wmeta, M, wmeta.cols, pipe, use_gemv, is_scaled)) {
                rec_ok = false;
                return;
            }
            const std::int32_t hb = bias.buf ? 1 : 0;
            VkBufAlloc b[4] = {X, W, bias, d_tmp_f32_};
            VkDescriptorSet ds = alloc_update_dset(backend_.dsl_4_, b, 4);
            if (!ds) { rec_ok = false; return; }
            backend_.vk_.vkCmdBindPipeline(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            if (is_scaled) {
                backend_.vk_.vkCmdBindDescriptorSets(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pl_4_scaled_, 0, 1, &ds, 0, nullptr);
                VkLinearScaledPC pc{static_cast<std::uint32_t>(M), static_cast<std::uint32_t>(wmeta.rows),
                                    static_cast<std::uint32_t>(wmeta.cols), 0u, hb, wmeta.tensor_scale};
                backend_.vk_.vkCmdPushConstants(res_cmd_, backend_.pl_4_scaled_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            } else {
                backend_.vk_.vkCmdBindDescriptorSets(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pl_4_, 0, 1, &ds, 0, nullptr);
                VkLinearPC pc{static_cast<std::uint32_t>(M), static_cast<std::uint32_t>(wmeta.rows),
                              static_cast<std::uint32_t>(wmeta.cols), 0u, hb};
                backend_.vk_.vkCmdPushConstants(res_cmd_, backend_.pl_4_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            }
            if (use_gemv) {
                backend_.vk_.vkCmdDispatch(res_cmd_, static_cast<std::uint32_t>(wmeta.rows), 1, 1);
            } else {
                backend_.vk_.vkCmdDispatch(res_cmd_, static_cast<std::uint32_t>((wmeta.rows + 15) / 16),
                                           static_cast<std::uint32_t>((M + 15) / 16), 1);
            }
            barrier();
            if (out_bf16) {
                const std::uint32_t np = static_cast<std::uint32_t>((M * wmeta.rows) / 2);
                rec_elem(d_dummy_, d_tmp_f32_, d_dummy_, *out_bf16, np, 0u, 3u, (np + 63u) / 64u);
            }
            ++ops;
            rows += wmeta.rows;
        };

        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(desc_hd_));
        for (std::size_t li = 0; li < desc_layers_ && rec_ok; ++li) {
            const auto& l = layers_[li];
            rec_rmsnorm(d_dummy_, d_hidden_, l.attn_norm, d_normed_, total_tok, l.eps, l.zero_centered, 0u);
            rec_linear(d_normed_, l.wq, l.q_meta, l.bq, &d_q_, total_tok);
            rec_linear(d_normed_, l.wk, l.k_meta, l.bk, &d_k_, total_tok);
            rec_linear(d_normed_, l.wv, l.v_meta, l.bv, &d_v_, total_tok);

            {
                VkBufAlloc b[8] = {d_q_, d_k_, d_v_, d_k_cache_, d_v_cache_, l.qk_norm, d_rope_tbl_, d_meta_u32_};
                VkDescriptorSet ds = alloc_update_dset(backend_.dsl_8_, b, 8);
                if (!ds) { rec_ok = false; break; }
                backend_.vk_.vkCmdBindPipeline(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pipe_res_rope_kv_);
                backend_.vk_.vkCmdBindDescriptorSets(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pl_rope_8_, 0, 1, &ds, 0, nullptr);
                VkResRopePC pc{
                    static_cast<std::uint32_t>(B), static_cast<std::uint32_t>(total_tok),
                    static_cast<std::uint32_t>(desc_nh_), static_cast<std::uint32_t>(desc_nkv_),
                    static_cast<std::uint32_t>(desc_hd_), static_cast<std::uint32_t>(desc_rd_),
                    static_cast<std::uint32_t>(desc_max_), static_cast<std::uint32_t>(li),
                    static_cast<std::uint32_t>(desc_layers_), l.eps, l.zero_centered, l.has_qn, l.has_kn,
                    rope_interleaved_
                };
                backend_.vk_.vkCmdPushConstants(res_cmd_, backend_.pl_rope_8_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                backend_.vk_.vkCmdDispatch(res_cmd_, static_cast<std::uint32_t>(desc_nh_), static_cast<std::uint32_t>(total_tok), 1);
                barrier();
            }

            {
                VkBufAlloc b[8] = {d_q_, d_k_cache_, d_v_cache_, d_attn_, d_meta_u32_, d_dummy_, d_dummy_, d_dummy_};
                VkDescriptorSet ds = alloc_update_dset(backend_.dsl_8_, b, 8);
                if (!ds) { rec_ok = false; break; }
                backend_.vk_.vkCmdBindPipeline(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pipe_res_flash_gqa_);
                backend_.vk_.vkCmdBindDescriptorSets(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pl_flash_8_, 0, 1, &ds, 0, nullptr);
                VkResFlashPC pc{
                    static_cast<std::uint32_t>(B), static_cast<std::uint32_t>(total_tok),
                    static_cast<std::uint32_t>(desc_nh_), static_cast<std::uint32_t>(desc_nkv_),
                    static_cast<std::uint32_t>(desc_hd_), static_cast<std::uint32_t>(desc_max_),
                    static_cast<std::uint32_t>(li), static_cast<std::uint32_t>(desc_layers_), attn_scale
                };
                backend_.vk_.vkCmdPushConstants(res_cmd_, backend_.pl_flash_8_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                backend_.vk_.vkCmdDispatch(res_cmd_, static_cast<std::uint32_t>(desc_nh_), static_cast<std::uint32_t>(total_tok), 1);
                barrier();
            }

            rec_linear(d_attn_, l.wo, l.o_meta, d_dummy_, &d_delta_, total_tok);
            rec_rmsnorm(d_hidden_, d_delta_, l.ffn_norm, d_normed_, total_tok, l.eps, l.zero_centered, 1u);
            rec_linear(d_normed_, l.w_gate, l.gate_meta, d_dummy_, &d_gate_, total_tok);
            rec_linear(d_normed_, l.w_up, l.up_meta, d_dummy_, &d_up_, total_tok);
            {
                const std::uint32_t np = static_cast<std::uint32_t>((total_tok * desc_I_) / 2);
                rec_elem(d_gate_, d_up_, d_dummy_, d_dummy_, np, 0u, 1u, (np + 63u) / 64u);
            }
            rec_linear(d_gate_, l.w_down, l.down_meta, d_dummy_, &d_delta_, total_tok);
            {
                const std::uint32_t np = static_cast<std::uint32_t>((total_tok * desc_H_) / 2);
                rec_elem(d_hidden_, d_delta_, d_dummy_, d_dummy_, np, 0u, 0u, (np + 63u) / 64u);
            }
        }

        const std::size_t n_out = verify_all ? total_tok : B;
        if (has_lm_head_ && rec_ok) {
            const VkBufAlloc* norm_in = &d_hidden_;
            if (!verify_all) {
                const std::uint32_t hp = static_cast<std::uint32_t>(desc_H_ / 2);
                rec_elem(d_dummy_, d_hidden_, d_last_idx_, d_gather_,
                         static_cast<std::uint32_t>(B), static_cast<std::uint32_t>(desc_H_),
                         2u, (hp + 63u) / 64u, static_cast<std::uint32_t>(B));
                norm_in = &d_gather_;
            }
            rec_rmsnorm(d_dummy_, *norm_in, d_final_norm_, d_normed_, n_out, final_eps_, final_zc_, 0u);
            rec_linear(d_normed_, d_lm_head_, lm_head_meta_, d_dummy_,
                       logits_out ? nullptr : &d_logits_, n_out);
            if (!logits_out && rec_ok) {
                VkBufAlloc b[2] = {d_logits_, d_argmax_};
                VkDescriptorSet ds = alloc_update_dset(backend_.dsl_2_, b, 2);
                if (!ds) {
                    rec_ok = false;
                } else {
                    backend_.vk_.vkCmdBindPipeline(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pipe_res_argmax_);
                    backend_.vk_.vkCmdBindDescriptorSets(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pl_argmax_2_, 0, 1, &ds, 0, nullptr);
                    VkResArgmaxPC pc{static_cast<std::uint32_t>(n_out), static_cast<std::uint32_t>(desc_V_)};
                    backend_.vk_.vkCmdPushConstants(res_cmd_, backend_.pl_argmax_2_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    backend_.vk_.vkCmdDispatch(res_cmd_, static_cast<std::uint32_t>(n_out), 1, 1);
                }
            }
        }

        backend_.vk_.vkEndCommandBuffer(res_cmd_);
        if (!rec_ok) {
            return fail(ErrorCode::InternalError, "Vulkan resident command recording failed");
        }

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &res_cmd_, 0, nullptr};
        if (backend_.vk_.vkQueueSubmit(backend_.queue_, 1, &si, res_fence_) != VK_SUCCESS ||
            backend_.vk_.vkWaitForFences(backend_.dev_, 1, &res_fence_, 1, UINT64_MAX) != VK_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "Vulkan resident queue submit/wait failed");
        }

        if (hidden_out) {
            std::memcpy(hidden_out, d_hidden_.mapped, total_tok * desc_H_ * sizeof(bf16));
        }
        if (logits_out) {
            std::memcpy(logits_out, d_tmp_f32_.mapped, n_out * desc_V_ * sizeof(float));
        }
        if (tokens_out) {
            tokens_out->resize(n_out);
            const auto* ids = static_cast<const std::uint32_t*>(d_argmax_.mapped);
            for (std::size_t i = 0; i < n_out; ++i) (*tokens_out)[i] = static_cast<std::size_t>(ids[i]);
        }

        out_linear_ops += ops;
        out_linear_rows += rows;
        return {};
    }

    VulkanBackend& backend_;
    std::size_t desc_H_ = 0, desc_I_ = 0, desc_V_ = 0;
    std::size_t desc_nh_ = 0, desc_nkv_ = 0, desc_hd_ = 0, desc_rd_ = 0;
    std::size_t desc_max_ = 0, desc_B_max_ = 1, desc_layers_ = 0;
    bool has_lm_head_ = false;
    float final_eps_ = 1e-6f;
    int final_zc_ = 0;
    int rope_interleaved_ = 0;

    std::vector<LayerBufs> layers_;
    VkBufAlloc d_final_norm_, d_lm_head_;
    VkBufAlloc d_k_cache_, d_v_cache_, d_rope_tbl_, d_dummy_;

    VkBufAlloc d_hidden_, d_normed_, d_delta_, d_q_, d_k_, d_v_, d_attn_;
    VkBufAlloc d_gate_, d_up_, d_gather_, d_tmp_f32_, d_meta_u32_, d_last_idx_;
    VkBufAlloc d_logits_, d_argmax_;
    std::size_t tok_cap_ = 0, b_cap_ = 0;

    QuantLinearWeight lm_head_meta_{};
    VkDescriptorPool res_desc_pool_ = 0;
    VkCommandBuffer  res_cmd_ = nullptr;
    VkFence          res_fence_ = 0;
};

inline Result<std::unique_ptr<IResidentTransformer>> VulkanBackend::create_resident_transformer(
    const ResidentModelDesc& desc)
{
    if (!available_) return fail(ErrorCode::BackendUnavailable, "Vulkan not initialized");
    if (desc.final_logit_softcap > 0.0f) {
        return fail(ErrorCode::UnsupportedDtype, "Backend resident engine supports standard dense SwiGLU/GQA layers");
    }
    for (const auto& l : desc.layers) {
        if (l.has_output_gate || l.use_geglu || l.sliding_window > 0 ||
            l.attn_logit_softcap > 0.0f || l.attn_scale_override > 0.0f ||
            l.pre_ffn_norm_w != nullptr || l.post_ffn_norm_w != nullptr) {
            return fail(ErrorCode::UnsupportedDtype, "Backend resident engine supports standard dense SwiGLU/GQA layers");
        }
    }
    auto eng = std::make_unique<VulkanResidentTransformer>(*this);
    auto st = eng->init(desc);
    if (!st) return fail(st.error().code, st.error().message);
    return eng;
}

} // namespace

std::unique_ptr<IComputeBackend> create_vulkan_backend() {
    return std::make_unique<VulkanBackend>();
}

} // namespace drex::hal
