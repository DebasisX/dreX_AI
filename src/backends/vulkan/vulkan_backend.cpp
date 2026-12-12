#include "drex/hal/backend.hpp"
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

struct VkFlashPC {
    std::uint32_t seq_q;
    std::uint32_t past_len;
    std::uint32_t max_seq;
    std::uint32_t num_heads;
    std::uint32_t num_kv_heads;
    std::uint32_t head_dim;
    float         scale;
};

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
        VkPipeline pipe = 0;
        bool use_gemv = false;
        if (desc.weight->format == WeightFormat::BF16) {
            if (desc.M == 1 && pipe_gemv_bf16_) {
                pipe = pipe_gemv_bf16_;
                use_gemv = true;
            } else {
                pipe = pipe_bf16_;
            }
        }
        else if (desc.weight->format == WeightFormat::GGUF_Q8_0) pipe = pipe_q8_;
        else if (desc.weight->format == WeightFormat::GGUF_Q4_0) pipe = pipe_q4_;
        else if (desc.weight->format == WeightFormat::GGUF_Q4_K && (desc.K % 256) == 0) pipe = pipe_q4k_;
        else if (desc.weight->format == WeightFormat::GGUF_Q5_K && (desc.K % 256) == 0) pipe = pipe_q5k_;
        else if (desc.weight->format == WeightFormat::GGUF_Q6_K && (desc.K % 256) == 0) pipe = pipe_q6k_;
        else return fail(ErrorCode::UnsupportedDtype, "Vulkan supports BF16 / Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K");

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

        const int has_bias = desc.bias_f32 ? 1 : 0;
        st->b_b = alloc_buf(has_bias ? desc.N_total * sizeof(float) : 16);
        if (has_bias && st->b_b.mapped) std::memcpy(st->b_b.mapped, desc.bias_f32, desc.N_total * sizeof(float));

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
        vk_.vkAllocateCommandBuffers(dev_, &cbai, &st->cmd);
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vk_.vkBeginCommandBuffer(st->cmd, &cbbi);
        vk_.vkCmdBindPipeline(st->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vk_.vkCmdBindDescriptorSets(st->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_4_, 0, 1, &st->dset, 0, nullptr);
        VkLinearPC pc{static_cast<std::uint32_t>(desc.M), static_cast<std::uint32_t>(desc.row_count),
                      static_cast<std::uint32_t>(desc.K), static_cast<std::uint32_t>(desc.row_begin), has_bias};
        vk_.vkCmdPushConstants(st->cmd, pl_4_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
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

private:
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
        if (W.format == WeightFormat::BF16) { off = rb * K * 2; len = rc * K * 2; return true; }
        if (W.format == WeightFormat::GGUF_Q8_0) { std::size_t nb = (K + 31) / 32; off = rb * nb * 34; len = rc * nb * 34; return true; }
        if (W.format == WeightFormat::GGUF_Q4_0) { std::size_t nb = (K + 31) / 32; off = rb * nb * 18; len = rc * nb * 18; return true; }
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
        if (b.mapped && b.mem) { vk_.vkUnmapMemory(dev_, b.mem); b.mapped = nullptr; }
        if (b.buf) { vk_.vkDestroyBuffer(dev_, b.buf, nullptr); b.buf = 0; }
        if (b.mem) { vk_.vkFreeMemory(dev_, b.mem, nullptr); b.mem = 0; }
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
        if (!make_layout(4, sizeof(VkFlashPC), dsl_flash_, pl_flash_)) return false;
        pipe_nop_       = make_pipe(vkspirv::k_drex_nop, vkspirv::k_drex_nop_bytes, pl_1_);
        pipe_bw_        = make_pipe(vkspirv::k_drex_bw_stream, vkspirv::k_drex_bw_stream_bytes, pl_2_);
        pipe_bf16_      = make_pipe(vkspirv::k_drex_gemm_bf16, vkspirv::k_drex_gemm_bf16_bytes, pl_4_);
        pipe_gemv_bf16_ = make_pipe(vkspirv::k_drex_gemv_bf16, vkspirv::k_drex_gemv_bf16_bytes, pl_4_);
        pipe_q8_        = make_pipe(vkspirv::k_drex_gemm_q8_0, vkspirv::k_drex_gemm_q8_0_bytes, pl_4_);
        pipe_q4_        = make_pipe(vkspirv::k_drex_gemm_q4_0, vkspirv::k_drex_gemm_q4_0_bytes, pl_4_);
        pipe_q4k_       = make_pipe(vkspirv::k_drex_gemm_q4_k, vkspirv::k_drex_gemm_q4_k_bytes, pl_4_);
        pipe_q5k_       = make_pipe(vkspirv::k_drex_gemm_q5_k, vkspirv::k_drex_gemm_q5_k_bytes, pl_4_);
        pipe_q6k_       = make_pipe(vkspirv::k_drex_gemm_q6_k, vkspirv::k_drex_gemm_q6_k_bytes, pl_4_);
        pipe_flash_gqa_ = make_pipe(vkspirv::k_drex_flash_gqa_bf16, vkspirv::k_drex_flash_gqa_bf16_bytes, pl_flash_);
        return pipe_nop_ && pipe_bw_ && pipe_bf16_ && pipe_gemv_bf16_ && pipe_q8_ && pipe_q4_ &&
               pipe_q4k_ && pipe_q5k_ && pipe_q6k_ && pipe_flash_gqa_;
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
            dp(pipe_q8_); dp(pipe_q4_); dp(pipe_q4k_); dp(pipe_q5k_); dp(pipe_q6k_); dp(pipe_flash_gqa_);
            auto dpl = [&](VkPipelineLayout& l) { if (l) { vk_.vkDestroyPipelineLayout(dev_, l, nullptr); l = 0; } };
            dpl(pl_1_); dpl(pl_2_); dpl(pl_4_); dpl(pl_flash_);
            auto ddsl = [&](VkDescriptorSetLayout& d) { if (d) { vk_.vkDestroyDescriptorSetLayout(dev_, d, nullptr); d = 0; } };
            ddsl(dsl_1_); ddsl(dsl_2_); ddsl(dsl_4_); ddsl(dsl_flash_);
            if (desc_pool_) { vk_.vkDestroyDescriptorPool(dev_, desc_pool_, nullptr); desc_pool_ = 0; }
            if (cmd_pool_)  { vk_.vkDestroyCommandPool(dev_, cmd_pool_, nullptr); cmd_pool_ = 0; }
            vk_.vkDestroyDevice(dev_, nullptr);
            dev_ = nullptr;
        }
        if (inst_) { vk_.vkDestroyInstance(inst_, nullptr); inst_ = nullptr; }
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
    VkDescriptorSetLayout dsl_1_ = 0, dsl_2_ = 0, dsl_4_ = 0, dsl_flash_ = 0;
    VkPipelineLayout pl_1_ = 0, pl_2_ = 0, pl_4_ = 0, pl_flash_ = 0;
    VkPipeline pipe_nop_ = 0, pipe_bw_ = 0, pipe_bf16_ = 0, pipe_gemv_bf16_ = 0;
    VkPipeline pipe_q8_ = 0, pipe_q4_ = 0, pipe_q4k_ = 0, pipe_q5k_ = 0, pipe_q6k_ = 0, pipe_flash_gqa_ = 0;
};

} // namespace

std::unique_ptr<IComputeBackend> create_vulkan_backend() {
    return std::make_unique<VulkanBackend>();
}

} // namespace drex::hal
