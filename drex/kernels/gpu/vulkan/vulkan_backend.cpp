#include "drex/hal/backend.hpp"
#include "drex/hal/resident_engine.hpp"
#include "vulkan_dyn.hpp"
#include "vulkan_spirv.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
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
    VkBufAlloc      x_b, xq8_b, w_b, b_b, y_b;
    bool            owns_w = false;
    bool            uses_persistent = false;
    bool            out_bf16_packed = false;
    VkDescriptorSet dset    = 0;
    VkDescriptorSet q8_dset = 0;
    VkCommandBuffer cmd     = nullptr;
    VkFence         fence   = 0;
    bf16*           dst_y   = nullptr;
    std::size_t     M = 0, N_total = 0, row_begin = 0, row_count = 0;
};

struct VkLinearPC {
    std::uint32_t M;
    std::uint32_t N_slice;
    std::uint32_t K;
    std::uint32_t row_begin;
    std::int32_t  has_bias;
    std::int32_t  out_bf16 = 0;
};

enum class LinDispatch : std::uint8_t {
    Tile64x64  = 0,
    Tile16x16  = 1,
    Gemv4Row   = 2,
    Gemv1Row   = 3,
    Gemv8Row   = 4,
    Tile64x128 = 5,
    FewRows1   = 6,  // drex_few_rows: 16 outputs, by rows of activations per workgroup
    FewRows4   = 7,
    FewRows8   = 8,
    FewRows16  = 9,
    Matrix0    = 10, // drex_gemm_coopmat, by tile size (kMatrixTiles)
    Matrix1    = 11,
    Matrix2    = 12,
    Matrix3    = 13,
    Matrix4    = 14,
    Matrix5    = 15,
    Matrix6    = 16,
    Matrix7    = 17,
    Matrix8    = 18,
    Matrix9    = 19,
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
    std::uint32_t sliding_window;
    std::uint32_t seq = 0; // drex_res_attention_coopmat: which sequence of the table
    std::uint32_t half_out = 0;
};

struct VkResArgmaxPC {
    std::uint32_t B;
    std::uint32_t V;
};

struct VkQuantQ8PC {
    std::uint32_t M;
    std::uint32_t K;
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
        app.apiVersion       = VK_API_VERSION_1_3;

        VkInstanceCreateInfo ici{};
        ici.sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;

        VkResult inst_res = vk_.vkCreateInstance(&ici, nullptr, &inst_);
        if (inst_res != VK_SUCCESS || !inst_) {
            app.apiVersion = VK_API_VERSION_1_2;
            inst_res = vk_.vkCreateInstance(&ici, nullptr, &inst_);
        }
        if (inst_res != VK_SUCCESS || !inst_) {
            app.apiVersion = VK_API_VERSION_1_1;
            inst_res = vk_.vkCreateInstance(&ici, nullptr, &inst_);
        }
        if (inst_res != VK_SUCCESS || !inst_) {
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

        // Probe VK_KHR_shader_float16_int8 + VK_KHR_16bit_storage + VK_KHR_shader_integer_dot_product
        bool has_ext_f16i8 = false, has_ext_16bit = false, has_ext_dp4a = false;
        int  matrix_exts = 0; // of the three that drex_gemm_coopmat needs
        if (vk_.vkEnumerateDeviceExtensionProperties) {
            std::uint32_t ext_cnt = 0;
            if (vk_.vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ext_cnt, nullptr) == VK_SUCCESS && ext_cnt > 0) {
                std::vector<VkExtensionProperties> exts(ext_cnt);
                if (vk_.vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ext_cnt, exts.data()) == VK_SUCCESS) {
                    for (const auto& ex : exts) {
                        if (std::strcmp(ex.extensionName, "VK_KHR_shader_float16_int8") == 0) has_ext_f16i8 = true;
                        else if (std::strcmp(ex.extensionName, "VK_KHR_16bit_storage") == 0) has_ext_16bit = true;
                        else if (std::strcmp(ex.extensionName, "VK_KHR_shader_integer_dot_product") == 0) has_ext_dp4a = true;
                        else if (std::strcmp(ex.extensionName, "VK_KHR_cooperative_matrix") == 0 || std::strcmp(ex.extensionName, "VK_NV_cooperative_matrix2") == 0 ||
                                 std::strcmp(ex.extensionName, "VK_KHR_shader_bfloat16") == 0) ++matrix_exts;
                    }
                }
            }
        }

        VkPhysicalDeviceShaderIntegerDotProductFeatures dot_feats{};
        dot_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
        VkPhysicalDeviceShaderFloat16Int8Features f16_feats{};
        f16_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
        f16_feats.pNext = &dot_feats;
        VkPhysicalDevice16BitStorageFeatures s16_feats{};
        s16_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        s16_feats.pNext = &f16_feats;

        VkPhysicalDeviceCooperativeMatrix2FeaturesNV cm2_feats{};
        cm2_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV;
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm_feats{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &cm2_feats, 0, 0};
        VkPhysicalDeviceBufferDeviceAddressFeatures address_feats{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, &cm_feats, 0, 0, 0};
        VkPhysicalDeviceVulkanMemoryModelFeatures memory_feats{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES, &address_feats, 0, 0, 0};
        VkPhysicalDevice8BitStorageFeatures s8_feats{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES, &memory_feats, 0, 0, 0};
        VkPhysicalDeviceShaderBfloat16FeaturesKHR bf16_feats{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR, &s8_feats, 0, 0, 0};
        const bool ask_matrix = matrix_exts == 3 && chosen_props.apiVersion >= VK_API_VERSION_1_3;
        if (ask_matrix) dot_feats.pNext = &bf16_feats;

        if (vk_.vkGetPhysicalDeviceFeatures2 &&
            ((chosen_props.apiVersion >= VK_API_VERSION_1_2) || (has_ext_f16i8 && has_ext_16bit) || has_ext_dp4a)) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &s16_feats;
            vk_.vkGetPhysicalDeviceFeatures2(phys_, &f2);
            if (f16_feats.shaderFloat16 != 0 && s16_feats.storageBuffer16BitAccess != 0) {
                has_fp16_compute_ = true;
                has_coopmat_ = ask_matrix && dot_feats.shaderIntegerDotProduct && f16_feats.shaderInt8 && bf16_feats.shaderBFloat16Type &&
                    bf16_feats.shaderBFloat16CooperativeMatrix && s8_feats.storageBuffer8BitAccess && memory_feats.vulkanMemoryModel &&
                    address_feats.bufferDeviceAddress && cm_feats.cooperativeMatrix && cm2_feats.cooperativeMatrixWorkgroupScope &&
                    cm2_feats.cooperativeMatrixFlexibleDimensions && cm2_feats.cooperativeMatrixPerElementOperations &&
                    cm2_feats.cooperativeMatrixTensorAddressing && cm2_feats.cooperativeMatrixBlockLoads;
                f16_feats.shaderFloat16 = VK_TRUE;
                f16_feats.shaderInt8 = has_coopmat_ ? VK_TRUE : VK_FALSE;
                s16_feats.storageBuffer16BitAccess = VK_TRUE;
                s16_feats.uniformAndStorageBuffer16BitAccess = VK_FALSE;
                s16_feats.storagePushConstant16 = VK_FALSE;
                s16_feats.storageInputOutput16 = VK_FALSE;
            }
            if (dot_feats.shaderIntegerDotProduct != 0) {
                has_dp4a_ = true;
                dot_feats.shaderIntegerDotProduct = VK_TRUE;
            }
        }
        if (has_fp16_compute_) {
            s16_feats.pNext = &f16_feats;
            f16_feats.pNext = has_dp4a_ ? &dot_feats : nullptr;
            dot_feats.pNext = has_coopmat_ ? &bf16_feats : nullptr;
            cm_feats.cooperativeMatrixRobustBufferAccess = VK_FALSE;
            has_matrix_attention_ = has_coopmat_ && cm2_feats.cooperativeMatrixReductions && cm2_feats.cooperativeMatrixConversions;
            address_feats.bufferDeviceAddressCaptureReplay = address_feats.bufferDeviceAddressMultiDevice = VK_FALSE;
            s8_feats.uniformAndStorageBuffer8BitAccess = s8_feats.storagePushConstant8 = VK_FALSE;
        } else if (has_dp4a_) {
            dot_feats.pNext = nullptr;
        }

        std::vector<const char*> dev_exts;
        if (has_fp16_compute_ && chosen_props.apiVersion < VK_API_VERSION_1_2) {
            if (has_ext_16bit) dev_exts.push_back("VK_KHR_16bit_storage");
            if (has_ext_f16i8) dev_exts.push_back("VK_KHR_shader_float16_int8");
        }
        if (has_dp4a_ && chosen_props.apiVersion < VK_API_VERSION_1_3 && has_ext_dp4a) {
            dev_exts.push_back("VK_KHR_shader_integer_dot_product");
        }
        if (has_coopmat_)
            for (const char* e : {"VK_KHR_cooperative_matrix", "VK_NV_cooperative_matrix2", "VK_KHR_shader_bfloat16"}) dev_exts.push_back(e);

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family_;
        qci.queueCount       = 1;
        qci.pQueuePriorities = &prio;

        VkDeviceCreateInfo dci{};
        dci.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext                   = has_fp16_compute_ ? static_cast<void*>(&s16_feats)
                                                        : (has_dp4a_ ? static_cast<void*>(&dot_feats) : nullptr);
        dci.queueCreateInfoCount    = 1;
        dci.pQueueCreateInfos       = &qci;
        dci.enabledExtensionCount   = static_cast<std::uint32_t>(dev_exts.size());
        dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();

        if (vk_.vkCreateDevice(phys_, &dci, nullptr, &dev_) != VK_SUCCESS || !dev_) {
            if (has_fp16_compute_ || has_dp4a_) {
                has_fp16_compute_ = false;
                has_dp4a_ = false;
                has_coopmat_ = has_matrix_attention_ = false;
                dci.pNext = nullptr;
                dci.enabledExtensionCount = 0;
                dci.ppEnabledExtensionNames = nullptr;
            }
            if (vk_.vkCreateDevice(phys_, &dci, nullptr, &dev_) != VK_SUCCESS || !dev_) {
                shutdown_locked();
                return fail(ErrorCode::BackendUnavailable, "vkCreateDevice failed");
            }
        }
        vk_.vkGetDeviceQueue(dev_, queue_family_, 0, &queue_);
        matrix_dims_.clear();
        if (std::uint32_t n = 0; has_coopmat_ && vk_.vkGetMatrixDimensionsNV && vk_.vkGetMatrixDimensionsNV(phys_, &n, nullptr) == VK_SUCCESS && n > 0) {
            VkCooperativeMatrixFlexibleDimensionsPropertiesNV empty{};
            empty.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV;
            matrix_dims_.assign(n, empty);
            if (vk_.vkGetMatrixDimensionsNV(phys_, &n, matrix_dims_.data()) != VK_SUCCESS) matrix_dims_.clear();
        }

        VkCommandPoolCreateInfo cpci{};
        cpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queue_family_;
        if (vk_.vkCreateCommandPool(dev_, &cpci, nullptr, &cmd_pool_) != VK_SUCCESS) {
            shutdown_locked();
            return fail(ErrorCode::InternalError, "vkCreateCommandPool failed");
        }

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 512};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.flags         = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        dpci.maxSets       = 128;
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
        caps_.driver_ver = "vk-" + std::to_string(chosen_props.driverVersion)
                         + (has_fp16_compute_ && has_dp4a_ ? " [fp16+dp4a]"
                            : (has_fp16_compute_ ? " [fp16]"
                               : (has_dp4a_ ? " [dp4a]" : " [fp32]")));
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
        {
            // VkPhysicalDeviceLimits holds 64-bit values, so it starts at a multiple of 8; maxStorageBufferRange is its eighth number
            static_assert(offsetof(VkPhysicalDeviceProperties, limits_and_sparse) % 8 == 4);
            VkPhysicalDeviceProperties props{};
            vk_.vkGetPhysicalDeviceProperties(phys_, &props);
            std::uint32_t range = 0;
            std::memcpy(&range, props.limits_and_sparse + 4 + 7 * sizeof(std::uint32_t), sizeof(range));
            if (range >= (128u << 20)) max_storage_range_ = range; // every device has at least 128 MB
        }
        caps_.available     = true;
        available_          = true;
        return {};
    }

    void shutdown() noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        shutdown_locked();
    }

    Result<double> bench_compute_gflops(std::size_t M, std::size_t N, std::size_t K, int iters) override {
        return bench_compute_gflops_pipe(M, N, K, iters, (has_fp16_compute_ && pipe_bf16_f16_) ? pipe_bf16_f16_ : pipe_bf16_);
    }

    Result<double> bench_compute_gflops_pipe(std::size_t M, std::size_t N, std::size_t K, int iters, VkPipeline pipe) {
        if (!available_ || !pipe) return fail(ErrorCode::BackendUnavailable, "Vulkan not initialized");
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

        VkLinearPC pc{static_cast<std::uint32_t>(M), static_cast<std::uint32_t>(N), static_cast<std::uint32_t>(K), 0u, 0, 0};
        VkDescriptorSet ds = 0;
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, desc_pool_, 1, &dsl_4_};
        if (vk_.vkAllocateDescriptorSets(dev_, &dsai, &ds) != VK_SUCCESS) {
            free_buf(dX); free_buf(dW); free_buf(dB); free_buf(dY);
            return fail(ErrorCode::OutOfDeviceMemory, "Vulkan bench dset failed");
        }
        VkDescriptorBufferInfo bi[4] = {{dX.buf, 0, dX.sz}, {dW.buf, 0, dW.sz}, {dB.buf, 0, dB.sz}, {dY.buf, 0, dY.sz}};
        VkWriteDescriptorSet w[4]{};
        for (int i = 0; i < 4; ++i) {
            w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, static_cast<std::uint32_t>(i),
                    0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[i], nullptr};
        }
        vk_.vkUpdateDescriptorSets(dev_, 4, w, 0, nullptr);

        VkCommandBuffer cmd = nullptr;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmd_pool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        vk_.vkAllocateCommandBuffers(dev_, &cbai, &cmd);
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
        vk_.vkBeginCommandBuffer(cmd, &cbbi);
        vk_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vk_.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_4_, 0, 1, &ds, 0, nullptr);
        vk_.vkCmdPushConstants(cmd, pl_4_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vk_.vkCmdDispatch(cmd, static_cast<std::uint32_t>((N + 63) / 64),
                          static_cast<std::uint32_t>((M + 63) / 64), 1);
        vk_.vkEndCommandBuffer(cmd);

        VkFence fence = 0;
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        vk_.vkCreateFence(dev_, &fci, nullptr, &fence);

        auto submit_wait = [&]() -> bool {
            vk_.vkResetFences(dev_, 1, &fence);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
            return (vk_.vkQueueSubmit(queue_, 1, &si, fence) == VK_SUCCESS) &&
                   (vk_.vkWaitForFences(dev_, 1, &fence, 1, UINT64_MAX) == VK_SUCCESS);
        };
        bool ok = submit_wait();
        auto t0 = std::chrono::steady_clock::now();
        if (ok) {
            for (int i = 0; i < std::max(1, iters); ++i) {
                if (!submit_wait()) { ok = false; break; }
            }
        }
        auto t1 = std::chrono::steady_clock::now();

        if (fence) vk_.vkDestroyFence(dev_, fence, nullptr);
        if (cmd)   vk_.vkFreeCommandBuffers(dev_, cmd_pool_, 1, &cmd);
        if (ds)    vk_.vkFreeDescriptorSets(dev_, desc_pool_, 1, &ds);
        free_buf(dX); free_buf(dW); free_buf(dB); free_buf(dY);
        if (!ok) return fail(ErrorCode::DeviceLost, "Vulkan compute bench failed");
        double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(std::max(1, iters));
        return sec > 0.0 ? (2.0 * static_cast<double>(M) * N * K / sec) / 1e9 : 0.0;
    }

    Result<double> bench_quant_prefill_gflops(
        WeightFormat fmt, std::size_t M, std::size_t N, std::size_t K, int iters) override
    {
        if (!available_ || !has_dp4a_ || !pipe_quant_q8_1_ || M == 0 || N == 0 || K == 0 || (K % 32) != 0) {
            return fail(ErrorCode::UnsupportedDtype, "Vulkan resident quant bench unavailable");
        }
        VkPipeline lin_pipe = 0;
        if (fmt == WeightFormat::GGUF_Q8_0)      lin_pipe = pipe_q8_dp4a_;
        else if (fmt == WeightFormat::GGUF_Q4_0) lin_pipe = pipe_q4_dp4a_;
        if (!lin_pipe) return fail(ErrorCode::UnsupportedDtype, "Vulkan DP4A pipeline unavailable");

        std::lock_guard<std::mutex> lk(mu_);
        const std::size_t nb = K / 32;
        const std::size_t w_row_bytes = nb * ((fmt == WeightFormat::GGUF_Q8_0) ? 34ull : 18ull);
        VkBufAlloc dX   = alloc_buf(M * K * sizeof(bf16));
        VkBufAlloc dXq8 = alloc_buf(M * nb * 36);
        VkBufAlloc dW   = alloc_buf(N * w_row_bytes);
        VkBufAlloc dB   = alloc_buf(16);
        VkBufAlloc dY   = alloc_buf(M * N * sizeof(float));
        if (!dX.buf || !dXq8.buf || !dW.buf || !dB.buf || !dY.buf) {
            free_buf(dX); free_buf(dXq8); free_buf(dW); free_buf(dB); free_buf(dY);
            return fail(ErrorCode::OutOfDeviceMemory, "Vulkan resident quant bench alloc failed");
        }
        std::fill_n(static_cast<bf16*>(dX.mapped), M * K, bf16::from_float(0.01f));
        std::memset(dW.mapped, 0, dW.sz);
        std::memset(dB.mapped, 0, dB.sz);

        VkDescriptorSet ds_q = 0, ds_l = 0;
        VkDescriptorSetAllocateInfo dsai2{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, desc_pool_, 1, &dsl_2_};
        VkDescriptorSetAllocateInfo dsai4{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, desc_pool_, 1, &dsl_4_};
        if (vk_.vkAllocateDescriptorSets(dev_, &dsai2, &ds_q) != VK_SUCCESS ||
            vk_.vkAllocateDescriptorSets(dev_, &dsai4, &ds_l) != VK_SUCCESS) {
            if (ds_q) vk_.vkFreeDescriptorSets(dev_, desc_pool_, 1, &ds_q);
            if (ds_l) vk_.vkFreeDescriptorSets(dev_, desc_pool_, 1, &ds_l);
            free_buf(dX); free_buf(dXq8); free_buf(dW); free_buf(dB); free_buf(dY);
            return fail(ErrorCode::OutOfDeviceMemory, "Vulkan resident quant bench dset failed");
        }
        VkDescriptorBufferInfo bi2[2] = {{dX.buf, 0, dX.sz}, {dXq8.buf, 0, dXq8.sz}};
        VkWriteDescriptorSet w2[2]{};
        for (int i = 0; i < 2; ++i) {
            w2[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_q, static_cast<std::uint32_t>(i),
                     0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi2[i], nullptr};
        }
        vk_.vkUpdateDescriptorSets(dev_, 2, w2, 0, nullptr);

        VkDescriptorBufferInfo bi4[4] = {{dXq8.buf, 0, dXq8.sz}, {dW.buf, 0, dW.sz}, {dB.buf, 0, dB.sz}, {dY.buf, 0, dY.sz}};
        VkWriteDescriptorSet w4[4]{};
        for (int i = 0; i < 4; ++i) {
            w4[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_l, static_cast<std::uint32_t>(i),
                     0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi4[i], nullptr};
        }
        vk_.vkUpdateDescriptorSets(dev_, 4, w4, 0, nullptr);

        VkCommandBuffer cmd = nullptr;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmd_pool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        vk_.vkAllocateCommandBuffers(dev_, &cbai, &cmd);
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
        vk_.vkBeginCommandBuffer(cmd, &cbbi);
        vk_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_quant_q8_1_);
        vk_.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_argmax_2_, 0, 1, &ds_q, 0, nullptr);
        VkQuantQ8PC qpc{static_cast<std::uint32_t>(M), static_cast<std::uint32_t>(K)};
        vk_.vkCmdPushConstants(cmd, pl_argmax_2_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qpc), &qpc);
        vk_.vkCmdDispatch(cmd, static_cast<std::uint32_t>((M * nb + 15u) / 16u), 1, 1);

        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        vk_.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);

        vk_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lin_pipe);
        vk_.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_4_, 0, 1, &ds_l, 0, nullptr);
        VkLinearPC lpc{static_cast<std::uint32_t>(M), static_cast<std::uint32_t>(N), static_cast<std::uint32_t>(K), 0u, 0, 0};
        vk_.vkCmdPushConstants(cmd, pl_4_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(lpc), &lpc);
        dispatch_linear_grid(cmd, LinDispatch::Tile64x64, N, M);
        vk_.vkEndCommandBuffer(cmd);

        VkFence fence = 0;
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        vk_.vkCreateFence(dev_, &fci, nullptr, &fence);
        auto submit_wait = [&]() -> bool {
            vk_.vkResetFences(dev_, 1, &fence);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
            return (vk_.vkQueueSubmit(queue_, 1, &si, fence) == VK_SUCCESS) &&
                   (vk_.vkWaitForFences(dev_, 1, &fence, 1, UINT64_MAX) == VK_SUCCESS);
        };

        bool ok = submit_wait() && submit_wait();
        const int n_reps = std::max(1, iters);
        auto t0 = std::chrono::steady_clock::now();
        if (ok) {
            for (int i = 0; i < n_reps; ++i) {
                if (!submit_wait()) { ok = false; break; }
            }
        }
        auto t1 = std::chrono::steady_clock::now();

        if (fence) vk_.vkDestroyFence(dev_, fence, nullptr);
        if (cmd)   vk_.vkFreeCommandBuffers(dev_, cmd_pool_, 1, &cmd);
        if (ds_q)  vk_.vkFreeDescriptorSets(dev_, desc_pool_, 1, &ds_q);
        if (ds_l)  vk_.vkFreeDescriptorSets(dev_, desc_pool_, 1, &ds_l);
        free_buf(dX); free_buf(dXq8); free_buf(dW); free_buf(dB); free_buf(dY);
        if (!ok) return fail(ErrorCode::DeviceLost, "Vulkan resident quant bench failed");
        double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(n_reps);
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

    Result<std::pair<double, double>> bench_kv_sync_overhead(int iters) override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "Vulkan not initialized");
        std::lock_guard<std::mutex> lk(mu_);
        constexpr std::size_t kSmall = 64ull * 1024ull;
        constexpr std::size_t kLarge = 4ull * 1024ull * 1024ull;
        VkBufAlloc d_src   = alloc_buf(kLarge, false);
        VkBufAlloc d_stage = alloc_buf(kLarge, true);
        if (!d_src.buf || !d_stage.buf || !d_stage.mapped) {
            free_buf(d_src);
            free_buf(d_stage);
            return fail(ErrorCode::OutOfDeviceMemory, "Vulkan KV sync bench alloc failed");
        }
        std::vector<std::uint8_t> host_dst(kLarge, 0);

        VkCommandBuffer cmd = nullptr;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmd_pool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        vk_.vkAllocateCommandBuffers(dev_, &cbai, &cmd);
        VkFence fence = 0;
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        vk_.vkCreateFence(dev_, &fci, nullptr, &fence);

        auto time_export = [&](std::size_t bytes) -> Result<double> {
            if (!cmd || !fence || !vk_.vkCmdCopyBuffer) {
                return fail(ErrorCode::InternalError, "Vulkan copy unavailable");
            }
            double best = 1e30;
            const int reps = std::max(1, iters) + 1;
            for (int r = 0; r < reps; ++r) {
                vk_.vkResetCommandBuffer(cmd, 0);
                vk_.vkResetFences(dev_, 1, &fence);
                VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                vk_.vkBeginCommandBuffer(cmd, &cbbi);
                VkBufferCopy region{0, 0, static_cast<VkDeviceSize>(bytes)};
                vk_.vkCmdCopyBuffer(cmd, d_src.buf, d_stage.buf, 1, &region);
                vk_.vkEndCommandBuffer(cmd);
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
                const auto t0 = std::chrono::steady_clock::now();
                if (vk_.vkQueueSubmit(queue_, 1, &si, fence) != VK_SUCCESS ||
                    vk_.vkWaitForFences(dev_, 1, &fence, 1, UINT64_MAX) != VK_SUCCESS) {
                    return fail(ErrorCode::DeviceLost, "Vulkan KV sync copy failed");
                }
                std::memcpy(host_dst.data(), d_stage.mapped, bytes);
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (r > 0 && s > 0.0 && s < best) best = s;
            }
            return best;
        };

        auto ts = time_export(kSmall);
        auto tl = time_export(kLarge);
        if (fence) vk_.vkDestroyFence(dev_, fence, nullptr);
        if (cmd)   vk_.vkFreeCommandBuffers(dev_, cmd_pool_, 1, &cmd);
        free_buf(d_src);
        free_buf(d_stage);
        if (!ts) return std::unexpected(ts.error());
        if (!tl) return std::unexpected(tl.error());

        const double dbytes   = static_cast<double>(kLarge - kSmall);
        const double dt       = std::max(1e-7, *tl - *ts);
        const double bw       = std::clamp(dbytes / dt / 1e9, 1.0, 200.0);
        const double fixed_us = std::max(0.0, *ts * 1e6 - static_cast<double>(kSmall) / (bw * 1e3));
        return std::make_pair(fixed_us, bw);
    }

    Result<double> bench_flash_gqa_gflops(std::size_t head_dim, std::size_t seq, int iters) override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "Vulkan not initialized");
        if (head_dim == 0 || head_dim > 256 || seq == 0 || !pipe_res_flash_gqa_prefill_) {
            return IComputeBackend::bench_flash_gqa_gflops(head_dim, seq, iters);
        }
        std::lock_guard<std::mutex> lk(mu_);
        constexpr std::size_t kHeads = 16, kKvHeads = 4;
        const bool use_f16_tiled = (head_dim == 64 && pipe_res_flash_gqa_prefill_f16_ != 0);
        const bool use_hd_tiled  = (!use_f16_tiled && head_dim > 64 && pipe_res_flash_gqa_prefill_hd_ != 0);
        VkPipeline flash_pipe = use_f16_tiled
            ? pipe_res_flash_gqa_prefill_f16_
            : (use_hd_tiled ? pipe_res_flash_gqa_prefill_hd_ : pipe_res_flash_gqa_prefill_);
        const std::uint32_t gy = use_f16_tiled
            ? static_cast<std::uint32_t>((seq + 63) / 64)
            : (use_hd_tiled ? static_cast<std::uint32_t>((seq + 31) / 32)
                            : static_cast<std::uint32_t>((seq + 15) / 16));

        const std::size_t q_bytes  = seq * kHeads * head_dim * sizeof(bf16);
        const std::size_t kv_bytes = kKvHeads * seq * head_dim * sizeof(bf16);
        VkBufAlloc dQ    = alloc_buf(q_bytes);
        VkBufAlloc dK    = alloc_buf(kv_bytes, false);
        VkBufAlloc dV    = alloc_buf(kv_bytes, false);
        VkBufAlloc dOut  = alloc_buf(q_bytes, false);
        VkBufAlloc dMeta = alloc_buf(16);
        VkBufAlloc dDum  = alloc_buf(64);
        if (!dQ.buf || !dK.buf || !dV.buf || !dOut.buf || !dMeta.buf || !dDum.buf) {
            free_buf(dQ); free_buf(dK); free_buf(dV); free_buf(dOut); free_buf(dMeta); free_buf(dDum);
            return fail(ErrorCode::OutOfDeviceMemory, "Vulkan resident FlashGQA bench alloc failed");
        }
        if (dQ.mapped) {
            auto* qp = static_cast<bf16*>(dQ.mapped);
            std::fill(qp, qp + seq * kHeads * head_dim, bf16::from_float(0.01f));
        }
        if (dMeta.mapped) std::memset(dMeta.mapped, 0, 16);

        VkDescriptorSet dset = 0;
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, desc_pool_, 1, &dsl_8_};
        if (vk_.vkAllocateDescriptorSets(dev_, &dsai, &dset) != VK_SUCCESS) {
            free_buf(dQ); free_buf(dK); free_buf(dV); free_buf(dOut); free_buf(dMeta); free_buf(dDum);
            return fail(ErrorCode::InternalError, "Vulkan FlashGQA bench descriptor alloc failed");
        }
        const VkBufAlloc* b8[8] = {&dQ, &dK, &dV, &dOut, &dMeta, &dDum, &dDum, &dDum};
        VkDescriptorBufferInfo bi8[8]{};
        VkWriteDescriptorSet w8[8]{};
        for (int i = 0; i < 8; ++i) {
            bi8[i] = {b8[i]->buf, 0, b8[i]->sz};
            w8[i]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, static_cast<std::uint32_t>(i),
                      0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi8[i], nullptr};
        }
        vk_.vkUpdateDescriptorSets(dev_, 8, w8, 0, nullptr);

        VkCommandBuffer cmd = nullptr;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmd_pool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        vk_.vkAllocateCommandBuffers(dev_, &cbai, &cmd);
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
        vk_.vkBeginCommandBuffer(cmd, &cbbi);
        vk_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, flash_pipe);
        vk_.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_flash_8_, 0, 1, &dset, 0, nullptr);
        VkResFlashPC pc{
            1u, static_cast<std::uint32_t>(seq), static_cast<std::uint32_t>(kHeads), static_cast<std::uint32_t>(kKvHeads),
            static_cast<std::uint32_t>(head_dim), static_cast<std::uint32_t>(seq), 0u, 1u,
            1.0f / std::sqrt(static_cast<float>(head_dim)), 0u
        };
        vk_.vkCmdPushConstants(cmd, pl_flash_8_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vk_.vkCmdDispatch(cmd, static_cast<std::uint32_t>(kHeads), gy, 1);
        vk_.vkEndCommandBuffer(cmd);

        VkFence fence = 0;
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        vk_.vkCreateFence(dev_, &fci, nullptr, &fence);
        auto submit_wait = [&]() -> bool {
            vk_.vkResetFences(dev_, 1, &fence);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
            return (vk_.vkQueueSubmit(queue_, 1, &si, fence) == VK_SUCCESS) &&
                   (vk_.vkWaitForFences(dev_, 1, &fence, 1, UINT64_MAX) == VK_SUCCESS);
        };

        bool ok = submit_wait() && submit_wait();
        double best = 1e30;
        if (ok) {
            const int reps = std::max(1, iters);
            for (int r = 0; r < reps; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                if (!submit_wait()) { ok = false; break; }
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (s > 0.0 && s < best) best = s;
            }
        }
        if (fence) vk_.vkDestroyFence(dev_, fence, nullptr);
        if (cmd)   vk_.vkFreeCommandBuffers(dev_, cmd_pool_, 1, &cmd);
        if (dset)  vk_.vkFreeDescriptorSets(dev_, desc_pool_, 1, &dset);
        free_buf(dQ); free_buf(dK); free_buf(dV); free_buf(dOut); free_buf(dMeta); free_buf(dDum);
        if (!ok || best >= 1e29) return fail(ErrorCode::DeviceLost, "Vulkan resident FlashGQA bench failed");
        const double flops = 4.0 * static_cast<double>(head_dim) * static_cast<double>(kHeads)
                           * static_cast<double>(seq) * static_cast<double>(seq + 1) * 0.5;
        return flops / best / 1e9;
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

        auto gf32 = bench_compute_gflops_pipe(256, 1024, 1024, 3, pipe_bf16_);
        auto gf16 = (has_fp16_compute_ && pipe_bf16_f16_)
            ? bench_compute_gflops_pipe(256, 1024, 1024, 3, pipe_bf16_f16_)
            : gf32;
        auto bw = bench_bandwidth_gbps(4096, 2048, 3);
        prof.peak_fp32_gflops = gf32 ? *gf32 : 30.0;
        prof.peak_fp16_gflops = gf16 ? std::max(prof.peak_fp32_gflops, *gf16) : (prof.peak_fp32_gflops * 1.5);
        prof.peak_bf16_gflops = prof.peak_fp16_gflops;
        prof.peak_int8_gops   = prof.peak_fp16_gflops;
        prof.peak_int4_gops   = prof.peak_fp16_gflops;
        if (has_dp4a_) {
            if (auto q8 = bench_quant_prefill_gflops(WeightFormat::GGUF_Q8_0, 512, 2048, 2048, 4)) {
                prof.peak_int8_gops = std::max(prof.peak_int8_gops, *q8);
            }
            if (auto q4 = bench_quant_prefill_gflops(WeightFormat::GGUF_Q4_0, 512, 2048, 2048, 4)) {
                prof.peak_int4_gops = std::max(prof.peak_int4_gops, *q4);
            }
        }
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

    // ---- Schema v6: tuned-profile persistence & deep probing ----
    Status apply_tuned_profile(const TunedAccelConfig& cfg) override {
        // Pipeline choice reads tuned_policy() per dtype at launch; shader workgroups are
        // compile-time SPIR-V specialisations, so only the dtype policies need storing.
        return IComputeBackend::apply_tuned_profile(cfg);
    }

    std::vector<std::string> kernel_variants(WeightFormat fmt, bool decode) const override {
        std::vector<std::string> v;
        switch (fmt) {
            case WeightFormat::GGUF_Q4_0:
            case WeightFormat::GGUF_Q8_0: {
                const bool q4 = fmt == WeightFormat::GGUF_Q4_0;
                if (decode) {
                    if (has_dp4a_ && pipe_quant_q8_1_ && (q4 ? pipe_gemv_q4_q8_dp4a_ : pipe_gemv_q8_q8_dp4a_)) v.push_back("gemv_dp4a");
                    if (q4 ? pipe_gemv_q4_ : pipe_gemv_q8_) v.push_back("gemv_fp");
                    v.push_back("tile");
                } else {
                    if (has_dp4a_ && pipe_quant_q8_1_ && (q4 ? pipe_q4_dp4a_ : pipe_q8_dp4a_)) v.push_back("dp4a");
                    if (q4 && has_fp16_compute_ && pipe_q4_f16_) v.push_back("fp16");
                    v.push_back("fp32");
                }
                break;
            }
            case WeightFormat::BF16:
            case WeightFormat::F16: {
                const bool bf = fmt == WeightFormat::BF16;
                if (decode) {
                    if (bf ? pipe_gemv_bf16_ : pipe_gemv_f16_) v.push_back("gemv");
                    v.push_back("tile");
                } else {
                    if (has_fp16_compute_ && (bf ? pipe_bf16_f16_ : pipe_f16_f16_)) v.push_back("fp16");
                    v.push_back("fp32");
                }
                break;
            }
            default: break;
        }
        return v;
    }

    // Real host->device upload bandwidth (discrete GPUs) and UMA cache-maintenance cost,
    // replacing the static 12 GB/s / 3 us defaults of profile_device().
    Status profile_device_deep(const DeepProfileOptions& opts, AcceleratorProfile& prof) override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "Vulkan not initialized");
        const std::size_t rows = opts.quick ? 4096 : 8192, cols = 2048;   // 16 / 32 MB of BF16
        std::vector<bf16> host(rows * cols, bf16::from_float(0.01f));
        QuantLinearWeight w(mdspan2d<const bf16>(host.data(), rows, cols));
        double best = 1e30;
        for (int i = 0; i < 3; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            auto sh = upload_weight_shard(w, 0, rows);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (!sh) break;
            free_buffer(*sh);
            best = std::min(best, s);
        }
        if (best < 1e29) {
            const double gbps = static_cast<double>(rows * cols * sizeof(bf16)) / best / 1e9;
            if (!caps_.is_uma) prof.h2d_bw_gbps = gbps;
        }
        if (auto kv = bench_kv_sync_overhead(opts.quick ? 2 : 4)) {
            if (!caps_.is_uma) prof.d2h_bw_gbps = kv->second;
            // UMA: the fixed readback cost beyond a bare dispatch is the cache clean / invalidate
            else prof.cache_flush_us = std::max(0.0, kv->first - prof.launch_latency_us - prof.sync_latency_us);
        }
        return {};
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
        LinDispatch disp = LinDispatch::Tile16x16;
        bool is_scaled = false;
        bool supports_out_bf16 = false;
        bool needs_q8_x = false;
        if (!select_linear_pipe(*desc.weight, desc.M, desc.K, pipe, disp, is_scaled, supports_out_bf16, needs_q8_x)) {
            return fail(ErrorCode::UnsupportedDtype, "Vulkan supports BF16 / F16 / FP8 / INT8 / Q8_0 / Q4_0 / Q5_0 / Q4_K / Q5_K / Q6_K");
        }

        std::lock_guard<std::mutex> lk(mu_);
        const std::size_t x_sz = desc.M * desc.K * sizeof(bf16);
        const std::size_t nb = (desc.K + 31u) / 32u;
        const std::size_t xq8_sz = needs_q8_x ? (desc.M * nb * 36u) : 16u;
        const bool has_f32_b = (desc.bias_f32 != nullptr);
        const bool has_bf16_b = (!has_f32_b && desc.bias_bf16 != nullptr);
        const int has_bias = (has_f32_b || has_bf16_b) ? 1 : 0;
        const std::size_t b_sz = has_bias ? desc.N_total * sizeof(float) : 16;
        const bool pack_bf16 = supports_out_bf16 && ((desc.row_count & 1u) == 0u);
        const std::size_t y_sz = pack_bf16
            ? (desc.M * desc.row_count * sizeof(bf16))
            : (desc.M * desc.row_count * sizeof(float));

        const bool use_persistent = !op_in_flight_;
        auto st = std::make_unique<VkTicketState>();
        st->uses_persistent = use_persistent;
        st->out_bf16_packed = pack_bf16;

        if (use_persistent) {
            if (!ensure_op_scratch_locked(x_sz, xq8_sz, b_sz, y_sz)) {
                return fail(ErrorCode::OutOfDeviceMemory, "Vulkan persistent scratch alloc failed");
            }
            st->x_b     = op_x_;
            st->xq8_b   = op_xq8_;
            st->b_b     = op_b_;
            st->y_b     = op_y_;
            st->dset    = op_dset_;
            st->q8_dset = op_q8_dset_;
            st->cmd     = op_cmd_;
            st->fence   = op_fence_;
        } else {
            st->x_b = alloc_buf(x_sz);
            if (!st->x_b.buf) return fail(ErrorCode::OutOfDeviceMemory, "Vulkan X alloc failed");
            if (needs_q8_x) {
                st->xq8_b = alloc_buf(xq8_sz, false);
                if (!st->xq8_b.buf) {
                    release_ticket(st.get());
                    return fail(ErrorCode::OutOfDeviceMemory, "Vulkan X_q8 alloc failed");
                }
                VkDescriptorSetAllocateInfo q8ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, desc_pool_, 1, &dsl_2_};
                if (vk_.vkAllocateDescriptorSets(dev_, &q8ai, &st->q8_dset) != VK_SUCCESS) {
                    release_ticket(st.get());
                    return fail(ErrorCode::OutOfDeviceMemory, "vkAllocateDescriptorSets (q8) failed");
                }
            }
            st->b_b = alloc_buf(b_sz);
            st->y_b = alloc_buf(y_sz, pack_bf16);
            if (!st->b_b.buf || !st->y_b.buf) {
                release_ticket(st.get());
                return fail(ErrorCode::OutOfDeviceMemory, "Vulkan Y/B alloc failed");
            }
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, desc_pool_, 1, &dsl_4_};
            if (vk_.vkAllocateDescriptorSets(dev_, &dsai, &st->dset) != VK_SUCCESS) {
                release_ticket(st.get());
                return fail(ErrorCode::OutOfDeviceMemory, "vkAllocateDescriptorSets failed");
            }
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmd_pool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (vk_.vkAllocateCommandBuffers(dev_, &cbai, &st->cmd) != VK_SUCCESS) {
                release_ticket(st.get());
                return fail(ErrorCode::InternalError, "vkAllocateCommandBuffers failed");
            }
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
            vk_.vkCreateFence(dev_, &fci, nullptr, &st->fence);
        }

        std::memcpy(st->x_b.mapped, desc.input_x, x_sz);

        if (cached_weight_shard && cached_weight_shard->native_handle) {
            st->w_b    = *static_cast<VkBufAlloc*>(cached_weight_shard->native_handle);
            st->owns_w = false;
        } else {
            std::size_t off = 0, len = 0;
            if (!slice_bytes(*desc.weight, desc.row_begin, desc.row_count, off, len)) {
                release_ticket(st.get());
                return fail(ErrorCode::UnsupportedDtype, "Vulkan weight slice failed");
            }
            st->w_b    = alloc_buf(len);
            st->owns_w = true;
            if (!st->w_b.buf) { release_ticket(st.get()); return fail(ErrorCode::OutOfDeviceMemory, "Vulkan W alloc failed"); }
            std::memcpy(st->w_b.mapped, desc.weight->ptr + off, len);
        }

        if (has_f32_b && st->b_b.mapped) {
            std::memcpy(st->b_b.mapped, desc.bias_f32, desc.N_total * sizeof(float));
        } else if (has_bf16_b && st->b_b.mapped) {
            auto* dst = static_cast<float*>(st->b_b.mapped);
            for (std::size_t i = 0; i < desc.N_total; ++i) dst[i] = desc.bias_bf16[i].to_float();
        }

        if (needs_q8_x) {
            VkDescriptorBufferInfo qbi[2] = {
                {st->x_b.buf, 0, x_sz},
                {st->xq8_b.buf, 0, xq8_sz},
            };
            VkWriteDescriptorSet qwds[2]{};
            for (int i = 0; i < 2; ++i) {
                qwds[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                qwds[i].dstSet          = st->q8_dset;
                qwds[i].dstBinding      = static_cast<std::uint32_t>(i);
                qwds[i].descriptorCount = 1;
                qwds[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                qwds[i].pBufferInfo     = &qbi[i];
            }
            vk_.vkUpdateDescriptorSets(dev_, 2, qwds, 0, nullptr);
        }

        VkDescriptorBufferInfo bi[4] = {
            {needs_q8_x ? st->xq8_b.buf : st->x_b.buf, 0, needs_q8_x ? xq8_sz : x_sz},
            {st->w_b.buf, 0, st->w_b.sz},
            {st->b_b.buf, 0, b_sz},
            {st->y_b.buf, 0, y_sz},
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

        if (use_persistent) {
            vk_.vkResetCommandBuffer(st->cmd, 0);
            vk_.vkResetFences(dev_, 1, &st->fence);
        }
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        if (vk_.vkBeginCommandBuffer(st->cmd, &cbbi) != VK_SUCCESS) {
            release_ticket(st.get());
            return fail(ErrorCode::InternalError, "vkBeginCommandBuffer failed");
        }
        if (needs_q8_x) {
            vk_.vkCmdBindPipeline(st->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_quant_q8_1_);
            vk_.vkCmdBindDescriptorSets(st->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_argmax_2_, 0, 1, &st->q8_dset, 0, nullptr);
            VkQuantQ8PC qpc{static_cast<std::uint32_t>(desc.M), static_cast<std::uint32_t>(desc.K)};
            vk_.vkCmdPushConstants(st->cmd, pl_argmax_2_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qpc), &qpc);
            const std::uint32_t total_blks = static_cast<std::uint32_t>(desc.M * nb);
            vk_.vkCmdDispatch(st->cmd, (total_blks + 15u) / 16u, 1, 1);
            VkMemoryBarrier mb{
                VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
            };
            vk_.vkCmdPipelineBarrier(
                st->cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &mb, 0, nullptr, 0, nullptr);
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
                          static_cast<std::uint32_t>(desc.K), static_cast<std::uint32_t>(desc.row_begin),
                          has_bias, pack_bf16 ? 1 : 0};
            vk_.vkCmdPushConstants(st->cmd, pl_4_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        }
        dispatch_linear_grid(st->cmd, disp, desc.row_count, desc.M);
        vk_.vkEndCommandBuffer(st->cmd);

        VkSubmitInfo si{};
        si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers    = &st->cmd;
        if (vk_.vkQueueSubmit(queue_, 1, &si, st->fence) != VK_SUCCESS) {
            release_ticket(st.get());
            return fail(ErrorCode::DeviceLost, "vkQueueSubmit failed");
        }
        if (use_persistent) op_in_flight_ = true;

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
            if (st->out_bf16_packed) {
                const auto* src = static_cast<const bf16*>(st->y_b.mapped);
                if (st->row_begin == 0 && st->row_count == st->N_total) {
                    std::memcpy(st->dst_y, src, st->M * st->row_count * sizeof(bf16));
                } else {
                    for (std::size_t m = 0; m < st->M; ++m) {
                        std::memcpy(st->dst_y + m * st->N_total + st->row_begin,
                                    src + m * st->row_count,
                                    st->row_count * sizeof(bf16));
                    }
                }
            } else {
                const auto* src = static_cast<const float*>(st->y_b.mapped);
                for (std::size_t m = 0; m < st->M; ++m) {
                    bf16* dst_row = st->dst_y + m * st->N_total + st->row_begin;
                    const float* src_row = src + m * st->row_count;
                    for (std::size_t c = 0; c < st->row_count; ++c) {
                        dst_row[c] = bf16::from_float(src_row[c]);
                    }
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
        VkBufAlloc dO = alloc_buf(q_elems * sizeof(float), true);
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
    // GEMV shaders' row capacity per dtype: Q4_0 / Q8_0 GEMV handle up to 4 activation rows,
    // BF16 / F16 GEMV exactly one. The probed `gemv_max_m` is clamped to it.
    static std::size_t gemv_row_cap(WeightFormat f) noexcept {
        return (f == WeightFormat::GGUF_Q4_0 || f == WeightFormat::GGUF_Q8_0) ? 4 : 1;
    }
    // Largest M served by a GEMV shader: drex_probe's measured GEMV->GEMM crossover, else the
    // shader capacity (the pre-v6 static cutoff: M <= 4 for Q4/Q8, M == 1 for BF16/F16).
    std::size_t gemv_max_m_for(WeightFormat f) const noexcept {
        const std::size_t cap = gemv_row_cap(f);
        if (const auto* pol = tuned_policy(f)) return std::clamp<std::size_t>(pol->gemv_max_m, 1, cap);
        return cap;
    }

    // Profile-driven pipeline selection: decode = GEMV shader up to the measured `gemv_max_m`
    // (or the tiled GEMM when "tile" won the decode sweep); prefill = the measured fastest of
    // DP4A / FP16 / FP32 tiles. Without a tuned profile: DP4A > FP16 > FP32 as before.
    bool select_linear_pipe(const QuantLinearWeight& w, std::size_t M, std::size_t K,
                            VkPipeline& pipe, LinDispatch& disp, bool& is_scaled,
                            bool& supports_out_bf16, bool& needs_q8_x) const noexcept {
        disp = LinDispatch::Tile16x16;
        is_scaled = false;
        supports_out_bf16 = false;
        needs_q8_x = false;
        const GpuDtypeKernelPolicy* pol = tuned_policy(w.format);
        const std::string dec_v = pol ? pol->decode_variant : std::string();
        const std::string pre_v = pol ? pol->prefill_variant : std::string();
        const bool use_gemv = (M <= gemv_max_m_for(w.format)) && dec_v != "tile";
        // Prefill preference order: profiled variant first, then DP4A > FP16 > FP32
        auto want = [&](const char* v) { return pre_v.empty() || pre_v == v; };

        if (w.format == WeightFormat::BF16) {
            if (use_gemv && M == 1 && pipe_gemv_bf16_) {
                pipe = pipe_gemv_bf16_;
                disp = LinDispatch::Gemv1Row;
                supports_out_bf16 = false;
            } else if (has_fp16_compute_ && pipe_bf16_f16_ && want("fp16")) {
                pipe = pipe_bf16_f16_;
                disp = LinDispatch::Tile64x64;
                supports_out_bf16 = true;
            } else {
                pipe = pipe_bf16_;
                disp = LinDispatch::Tile64x64;
                supports_out_bf16 = true;
            }
            return pipe != 0;
        }
        if (w.format == WeightFormat::GGUF_Q4_0) {
            const bool dp4a_dec = has_dp4a_ && pipe_quant_q8_1_ && pipe_gemv_q4_q8_dp4a_ && dec_v != "gemv_fp";
            if (use_gemv && (dp4a_dec || pipe_gemv_q4_)) {
                if (dp4a_dec) {
                    pipe = pipe_gemv_q4_q8_dp4a_;
                    needs_q8_x = true;
                } else {
                    pipe = pipe_gemv_q4_;
                }
                disp = LinDispatch::Gemv8Row;
                supports_out_bf16 = true;
            } else if (has_dp4a_ && pipe_quant_q8_1_ && pipe_q4_dp4a_ && want("dp4a")) {
                pipe = pipe_q4_dp4a_;
                disp = LinDispatch::Tile64x64;
                supports_out_bf16 = true;
                needs_q8_x = true;
            } else if (has_fp16_compute_ && pipe_q4_f16_ && (want("fp16") || pre_v == "dp4a")) {
                pipe = pipe_q4_f16_;
                disp = LinDispatch::Tile64x64;
                supports_out_bf16 = true;
            } else {
                pipe = pipe_q4_;
                disp = LinDispatch::Tile64x64;
                supports_out_bf16 = true;
            }
            return pipe != 0;
        }
        if (w.format == WeightFormat::GGUF_Q8_0) {
            const bool dp4a_dec = has_dp4a_ && pipe_quant_q8_1_ && pipe_gemv_q8_q8_dp4a_ && dec_v != "gemv_fp";
            if (use_gemv && (dp4a_dec || pipe_gemv_q8_)) {
                if (dp4a_dec) {
                    pipe = pipe_gemv_q8_q8_dp4a_;
                    needs_q8_x = true;
                } else {
                    pipe = pipe_gemv_q8_;
                }
                disp = LinDispatch::Gemv8Row;
                supports_out_bf16 = true;
            } else if (has_dp4a_ && pipe_quant_q8_1_ && pipe_q8_dp4a_ && want("dp4a")) {
                pipe = pipe_q8_dp4a_;
                disp = LinDispatch::Tile64x64;
                supports_out_bf16 = true;
                needs_q8_x = true;
            } else {
                pipe = pipe_q8_;
                disp = LinDispatch::Tile64x64;
                supports_out_bf16 = true;
            }
            return pipe != 0;
        }
        if (w.format == WeightFormat::GGUF_Q5_0) { pipe = pipe_q5_0_; return pipe != 0; }
        if (w.format == WeightFormat::GGUF_Q4_K && (K % 256) == 0) { pipe = pipe_q4k_; return pipe != 0; }
        if (w.format == WeightFormat::GGUF_Q5_K && (K % 256) == 0) { pipe = pipe_q5k_; return pipe != 0; }
        if (w.format == WeightFormat::GGUF_Q6_K && (K % 256) == 0) { pipe = pipe_q6k_; return pipe != 0; }
        if (w.format == WeightFormat::F16) {
            if (use_gemv && M == 1 && pipe_gemv_f16_) {
                pipe = pipe_gemv_f16_;
                disp = LinDispatch::Gemv4Row;
                supports_out_bf16 = true;
            } else if (has_fp16_compute_ && pipe_f16_f16_ && want("fp16")) {
                pipe = pipe_f16_f16_;
                disp = LinDispatch::Tile64x64;
                supports_out_bf16 = true;
            } else {
                pipe = pipe_f16_;
            }
            return pipe != 0;
        }
        if (w.format == WeightFormat::FP8_E4M3 && !w.row_scales) { pipe = pipe_fp8_; is_scaled = true; return pipe != 0; }
        if (w.format == WeightFormat::INT8_SCALED && !w.row_scales) { pipe = pipe_int8_; is_scaled = true; return pipe != 0; }
        return false;
    }

    // drex_gemm_coopmat for a weight format and tile size, 0 = not available. Built when first asked for: a driver compiles them for some
    // tenths of a second, and most models need one format.
    struct MatrixTile { std::size_t rows, outputs; bool half_sums; std::uint32_t lanes, cols, dense_cols; }; // dense: F16 and BF16
    static constexpr MatrixTile kMatrixTiles[] = {{16, 16, false, 64, 64, 64},     {16, 64, false, 128, 64, 128}, {32, 64, false, 128, 64, 64}, {128, 128, false, 256, 32, 32},
                                                  {128, 128, true, 128, 64, 64},   {128, 128, true, 128, 32, 32}, {256, 128, true, 128, 32, 32},
                                                  {64, 128, true, 128, 64, 64},   {128, 256, true, 128, 32, 32},
                                                  {64, 64, true, 128, 64, 64}};
    // Does the driver allow this tile? A shader that breaks its rules is accepted, and computes wrong numbers.
    bool matrix_tile_allowed(const MatrixTile& t, bool dense, bool bf16) const noexcept { // weights * activations^T
        return matrix_product_allowed(t.lanes, t.outputs, t.rows, dense ? t.dense_cols : t.cols, bf16 ? VK_COMPONENT_TYPE_BFLOAT16_KHR : VK_COMPONENT_TYPE_FLOAT16_KHR,
                                      t.half_sums && !bf16 ? VK_COMPONENT_TYPE_FLOAT16_KHR : VK_COMPONENT_TYPE_FLOAT32_KHR);
    }
    // [m x k] * [k x n]
    bool matrix_product_allowed(std::uint32_t lanes, std::size_t m, std::size_t n, std::size_t k, std::int32_t in, std::int32_t sums) const noexcept {
        return std::any_of(matrix_dims_.begin(), matrix_dims_.end(), [&](const VkCooperativeMatrixFlexibleDimensionsPropertiesNV& d) {
            return d.scope == VK_SCOPE_WORKGROUP_KHR && d.workgroupInvocations == lanes && d.AType == in && d.BType == in &&
                   d.CType == sums && d.ResultType == sums && !d.saturatingAccumulation && d.MGranularity && d.NGranularity && d.KGranularity &&
                   m % d.MGranularity == 0 && n % d.NGranularity == 0 && k % d.KGranularity == 0;
        });
    }
    // `unpacked`: for weights that drex_unpack_f16 wrote to a buffer
    struct AttentionTile { std::uint32_t head_dim, queries, tokens, lanes; };
    static constexpr AttentionTile kAttentionTiles[] = {{64, 64, 64, 128}, {128, 64, 64, 128}, {256, 32, 64, 128}};
    static const AttentionTile* attention_tile(std::size_t head_dim) noexcept {
        for (const AttentionTile& t : kAttentionTiles) if (t.head_dim == head_dim) return &t;
        return nullptr;
    }
    // drex_res_attention_coopmat for a head size, 0 = not available
    VkPipeline matrix_attention_pipe(std::size_t head_dim) noexcept {
        const AttentionTile* t = attention_tile(head_dim);
        if (!t || !has_matrix_attention_) return 0;
        const std::size_t i = static_cast<std::size_t>(t - kAttentionTiles);
        if (attention_built_[i]) return pipe_attention_[i];
        attention_built_[i] = true;
        const auto ok = [&](std::size_t n, std::size_t k) { return matrix_product_allowed(t->lanes, t->queries, n, k, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR); };
        if (!ok(t->tokens, t->head_dim) || !ok(t->head_dim, t->tokens)) return 0; // Q K^T and P V
        struct Code { const std::uint32_t* words; std::size_t bytes; };
        static constexpr Code kCode[] = {{vkspirv::k_drex_res_attention_coopmat_64, vkspirv::k_drex_res_attention_coopmat_64_bytes},
                                         {vkspirv::k_drex_res_attention_coopmat_128, vkspirv::k_drex_res_attention_coopmat_128_bytes},
                                         {vkspirv::k_drex_res_attention_coopmat_256, vkspirv::k_drex_res_attention_coopmat_256_bytes}};
        return pipe_attention_[i] = make_pipe(kCode[i].words, kCode[i].bytes, pl_flash_8_);
    }

    VkPipeline matrix_pipe(const QuantLinearWeight& w, std::size_t i, bool half_sums, bool unpacked = false) noexcept {
        half_sums = half_sums && pipe_all_finite_;
        if (!has_coopmat_ || (i < std::size(kMatrixTiles) && kMatrixTiles[i].half_sums && !half_sums) || w.row_scales || w.tensor_scale != 1.0f || i >= std::size(kMatrixTiles)) return 0;
        std::size_t f = 0;
        switch (unpacked ? WeightFormat::F16 : w.format) {
            case WeightFormat::GGUF_Q8_0: if (w.cols % 32) return 0; f = 0; break;
            case WeightFormat::GGUF_Q4_0: if (w.cols % 32) return 0; f = 1; break;
            case WeightFormat::F16:       f = 2; break;
            case WeightFormat::BF16:      f = 3; break;
            default:                      return 0;
        }
        if (matrix_built_[f][i]) return pipe_matrix_[f][i];
        matrix_built_[f][i] = true;
        if (!matrix_tile_allowed(kMatrixTiles[i], f >= 2, f == 3)) return 0;
        struct Code { const std::uint32_t* words; std::size_t bytes; };
#define DREX_MATRIX(fmt, tile) {vkspirv::k_drex_gemm_coopmat_##fmt##_##tile, vkspirv::k_drex_gemm_coopmat_##fmt##_##tile##_bytes}
#define DREX_MATRICES(fmt) {DREX_MATRIX(fmt, 0), DREX_MATRIX(fmt, 1), DREX_MATRIX(fmt, 2), DREX_MATRIX(fmt, 3), DREX_MATRIX(fmt, 4), DREX_MATRIX(fmt, 5), DREX_MATRIX(fmt, 6), DREX_MATRIX(fmt, 7), DREX_MATRIX(fmt, 8), DREX_MATRIX(fmt, 9)}
        static constexpr Code kCode[4][std::size(kMatrixTiles)] = {DREX_MATRICES(q8_0), DREX_MATRICES(q4_0), DREX_MATRICES(f16), DREX_MATRICES(bf16)};
#undef DREX_MATRICES
#undef DREX_MATRIX
        return pipe_matrix_[f][i] = make_pipe(kCode[f][i].words, kCode[f][i].bytes, pl_4_);
    }

    // The same for activations in F16, only for the tiles that sum in F16
    VkPipeline matrix_half_input_pipe(const QuantLinearWeight& w, std::size_t i, bool unpacked) noexcept {
        constexpr std::size_t kFirst = 4, kCount = std::size(kMatrixTiles) - kFirst;
        static_assert(!kMatrixTiles[kFirst - 1].half_sums && kMatrixTiles[kFirst].half_sums);
        if (i < kFirst || i >= std::size(kMatrixTiles) || !matrix_pipe(w, i, true, unpacked)) return 0;
        const WeightFormat f = unpacked ? WeightFormat::F16 : w.format;
        const std::size_t at = f == WeightFormat::GGUF_Q8_0 ? 0 : f == WeightFormat::GGUF_Q4_0 ? 1 : f == WeightFormat::F16 ? 2 : 3;
        if (at == 3) return 0;
        if (half_input_built_[at][i - kFirst]) return pipe_half_input_[at][i - kFirst];
        half_input_built_[at][i - kFirst] = true;
        struct Code { const std::uint32_t* words; std::size_t bytes; };
#define DREX_MATRIX(fmt, tile) {vkspirv::k_drex_gemm_coopmat_##fmt##_##tile, vkspirv::k_drex_gemm_coopmat_##fmt##_##tile##_bytes}
#define DREX_MATRICES(fmt) {DREX_MATRIX(fmt, 4h), DREX_MATRIX(fmt, 5h), DREX_MATRIX(fmt, 6h), DREX_MATRIX(fmt, 7h), DREX_MATRIX(fmt, 8h), DREX_MATRIX(fmt, 9h)}
        static constexpr Code kCode[3][kCount] = {DREX_MATRICES(q8_0), DREX_MATRICES(q4_0), DREX_MATRICES(f16)};
#undef DREX_MATRICES
#undef DREX_MATRIX
        return pipe_half_input_[at][i - kFirst] = make_pipe(kCode[at][i - kFirst].words, kCode[at][i - kFirst].bytes, pl_4_);
    }

    // drex_few_rows for a weight format and its variant i (kFewRows[i] rows at a time), 0 = not available
    static constexpr std::size_t kFewRows[] = {1, 4, 8, 16};
    VkPipeline few_rows_pipe(const QuantLinearWeight& w, std::size_t i) const noexcept {
        if (w.row_scales || w.tensor_scale != 1.0f || i >= std::size(kFewRows)) return 0;
        switch (w.format) {
            case WeightFormat::GGUF_Q8_0: return w.cols % 32 == 0 ? pipe_few_rows_[0][i] : 0;
            case WeightFormat::GGUF_Q4_0: return w.cols % 32 == 0 ? pipe_few_rows_[1][i] : 0;
            case WeightFormat::F16:       return w.cols % 8 == 0 ? pipe_few_rows_[2][i] : 0;
            case WeightFormat::BF16:      return w.cols % 8 == 0 ? pipe_few_rows_[3][i] : 0;
            default:                      return 0;
        }
    }

    void dispatch_linear_grid(VkCommandBuffer cmd, LinDispatch disp, std::size_t N, std::size_t M) const noexcept {
        switch (disp) {
            case LinDispatch::Tile64x128:
                vk_.vkCmdDispatch(cmd, static_cast<std::uint32_t>((N + 127) / 128),
                                  static_cast<std::uint32_t>((M + 63) / 64), 1);
                break;
            case LinDispatch::Tile64x64:
                vk_.vkCmdDispatch(cmd, static_cast<std::uint32_t>((N + 63) / 64),
                                  static_cast<std::uint32_t>((M + 63) / 64), 1);
                break;
            case LinDispatch::Gemv8Row:
                vk_.vkCmdDispatch(cmd, static_cast<std::uint32_t>((N + 7) / 8), 1, 1);
                break;
            case LinDispatch::Gemv4Row:
                vk_.vkCmdDispatch(cmd, static_cast<std::uint32_t>((N + 3) / 4), 1, 1);
                break;
            case LinDispatch::Gemv1Row:
                vk_.vkCmdDispatch(cmd, static_cast<std::uint32_t>(N), 1, 1);
                break;
            case LinDispatch::FewRows1:
            case LinDispatch::FewRows4:
            case LinDispatch::FewRows8:
            case LinDispatch::FewRows16: {
                const std::size_t rows = kFewRows[static_cast<std::size_t>(disp) - static_cast<std::size_t>(LinDispatch::FewRows1)];
                vk_.vkCmdDispatch(cmd, static_cast<std::uint32_t>((N + 15) / 16), static_cast<std::uint32_t>((M + rows - 1) / rows), 1);
                break;
            }
            case LinDispatch::Matrix0:
            case LinDispatch::Matrix1:
            case LinDispatch::Matrix2:
            case LinDispatch::Matrix3:
            case LinDispatch::Matrix4:
            case LinDispatch::Matrix5:
            case LinDispatch::Matrix6:
            case LinDispatch::Matrix7:
            case LinDispatch::Matrix8:
            case LinDispatch::Matrix9: {
                const MatrixTile& t = kMatrixTiles[static_cast<std::size_t>(disp) - static_cast<std::size_t>(LinDispatch::Matrix0)];
                vk_.vkCmdDispatch(cmd, static_cast<std::uint32_t>((M + t.rows - 1) / t.rows), static_cast<std::uint32_t>((N + t.outputs - 1) / t.outputs), 1);
                break;
            }
            case LinDispatch::Tile16x16:
            default:
                vk_.vkCmdDispatch(cmd, static_cast<std::uint32_t>((N + 15) / 16),
                                  static_cast<std::uint32_t>((M + 15) / 16), 1);
                break;
        }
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

    std::uint32_t find_mem_type(std::uint32_t bits, VkFlags req, VkFlags forbid = 0) const noexcept {
        for (std::uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            const VkFlags pf = mem_props_.memoryTypes[i].propertyFlags;
            if ((bits & (1u << i)) != 0 && (pf & req) == req && (pf & forbid) == 0) return i;
        }
        return UINT32_MAX;
    }

    VkBufAlloc alloc_buf(std::size_t bytes, bool host_cached = false) {
        VkBufAlloc out{};
        out.sz = std::max<std::size_t>(16, (bytes + 15u) & ~std::size_t(15));
        VkBufferCreateInfo bci{};
        bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size        = out.sz;
        bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vk_.vkCreateBuffer(dev_, &bci, nullptr, &out.buf) != VK_SUCCESS) return {};
        VkMemoryRequirements mr{};
        vk_.vkGetBufferMemoryRequirements(dev_, out.buf, &mr);
        const VkFlags vis_coh = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkFlags dev_loc = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        const VkFlags cached  = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        std::uint32_t mt = UINT32_MAX;
        if (host_cached) {
            mt = find_mem_type(mr.memoryTypeBits, dev_loc | vis_coh | cached);
            if (mt == UINT32_MAX) mt = find_mem_type(mr.memoryTypeBits, vis_coh | cached);
        } else {
            mt = find_mem_type(mr.memoryTypeBits, dev_loc | vis_coh, cached);
            if (mt == UINT32_MAX) mt = find_mem_type(mr.memoryTypeBits, dev_loc | vis_coh);
        }
        if (mt == UINT32_MAX) mt = find_mem_type(mr.memoryTypeBits, vis_coh);
        if (mt == UINT32_MAX) { vk_.vkDestroyBuffer(dev_, out.buf, nullptr); return {}; }
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
        if (vk_.vkAllocateMemory(dev_, &mai, nullptr, &out.mem) != VK_SUCCESS) { vk_.vkDestroyBuffer(dev_, out.buf, nullptr); return {}; }
        vk_.vkBindBufferMemory(dev_, out.buf, out.mem, 0);
        vk_.vkMapMemory(dev_, out.mem, 0, out.sz, 0, &out.mapped);
        return out;
    }

    bool ensure_op_scratch_locked(std::size_t x_sz, std::size_t xq8_sz, std::size_t b_sz, std::size_t y_sz) {
        if (op_x_.buf && op_x_.sz < x_sz) free_buf(op_x_);
        if (!op_x_.buf) {
            op_x_ = alloc_buf(std::max<std::size_t>(x_sz, 256ULL * 1024ULL), true);
            if (!op_x_.buf) return false;
        }
        if (op_xq8_.buf && op_xq8_.sz < xq8_sz) free_buf(op_xq8_);
        if (!op_xq8_.buf) {
            op_xq8_ = alloc_buf(std::max<std::size_t>(xq8_sz, 256ULL * 1024ULL), false);
            if (!op_xq8_.buf) return false;
        }
        if (op_b_.buf && op_b_.sz < b_sz) free_buf(op_b_);
        if (!op_b_.buf) {
            op_b_ = alloc_buf(std::max<std::size_t>(b_sz, 32ULL * 1024ULL), true);
            if (!op_b_.buf) return false;
        }
        if (op_y_.buf && op_y_.sz < y_sz) free_buf(op_y_);
        if (!op_y_.buf) {
            op_y_ = alloc_buf(std::max<std::size_t>(y_sz, 2ULL * 1024ULL * 1024ULL), true);
            if (!op_y_.buf) return false;
        }
        if (!op_dset_) {
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, desc_pool_, 1, &dsl_4_};
            if (vk_.vkAllocateDescriptorSets(dev_, &dsai, &op_dset_) != VK_SUCCESS) return false;
        }
        if (!op_q8_dset_) {
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, desc_pool_, 1, &dsl_2_};
            if (vk_.vkAllocateDescriptorSets(dev_, &dsai, &op_q8_dset_) != VK_SUCCESS) return false;
        }
        if (!op_cmd_) {
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmd_pool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (vk_.vkAllocateCommandBuffers(dev_, &cbai, &op_cmd_) != VK_SUCCESS) return false;
        }
        if (!op_fence_) {
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
            if (vk_.vkCreateFence(dev_, &fci, nullptr, &op_fence_) != VK_SUCCESS) return false;
        }
        return true;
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
        if (st->uses_persistent) {
            op_in_flight_ = false;
            if (st->owns_w) free_buf(st->w_b);
            return;
        }
        if (st->fence)   { vk_.vkDestroyFence(dev_, st->fence, nullptr); st->fence = 0; }
        if (st->cmd)     { vk_.vkFreeCommandBuffers(dev_, cmd_pool_, 1, &st->cmd); st->cmd = nullptr; }
        if (st->dset)    { vk_.vkFreeDescriptorSets(dev_, desc_pool_, 1, &st->dset); st->dset = 0; }
        if (st->q8_dset) { vk_.vkFreeDescriptorSets(dev_, desc_pool_, 1, &st->q8_dset); st->q8_dset = 0; }
        free_buf(st->x_b);
        free_buf(st->xq8_b);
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
        pipe_gemv_q8_   = make_pipe(vkspirv::k_drex_gemv_q8_0, vkspirv::k_drex_gemv_q8_0_bytes, pl_4_);
        pipe_q4_        = make_pipe(vkspirv::k_drex_gemm_q4_0, vkspirv::k_drex_gemm_q4_0_bytes, pl_4_);
        pipe_gemv_q4_   = make_pipe(vkspirv::k_drex_gemv_q4_0, vkspirv::k_drex_gemv_q4_0_bytes, pl_4_);
        if (has_fp16_compute_) {
            pipe_bf16_f16_ = make_pipe(vkspirv::k_drex_gemm_bf16_f16, vkspirv::k_drex_gemm_bf16_f16_bytes, pl_4_);
            pipe_q4_f16_   = make_pipe(vkspirv::k_drex_gemm_q4_0_f16, vkspirv::k_drex_gemm_q4_0_f16_bytes, pl_4_);
            pipe_f16_f16_  = make_pipe(vkspirv::k_drex_gemm_f16_f16,  vkspirv::k_drex_gemm_f16_f16_bytes,  pl_4_);
            if (!pipe_bf16_f16_ || !pipe_q4_f16_) {
                if (pipe_bf16_f16_) { vk_.vkDestroyPipeline(dev_, pipe_bf16_f16_, nullptr); pipe_bf16_f16_ = 0; }
                if (pipe_q4_f16_)   { vk_.vkDestroyPipeline(dev_, pipe_q4_f16_, nullptr);   pipe_q4_f16_ = 0; }
                if (pipe_f16_f16_)  { vk_.vkDestroyPipeline(dev_, pipe_f16_f16_, nullptr);  pipe_f16_f16_ = 0; }
                has_fp16_compute_ = false;
            }
        }
        pipe_all_finite_ = make_pipe(vkspirv::k_drex_all_finite, vkspirv::k_drex_all_finite_bytes, pl_argmax_2_);
        pipe_unpack_f16_ = make_pipe(vkspirv::k_drex_unpack_f16, vkspirv::k_drex_unpack_f16_bytes, pl_argmax_2_);
        pipe_quant_q8_1_ = make_pipe(vkspirv::k_drex_quantize_q8_1, vkspirv::k_drex_quantize_q8_1_bytes, pl_argmax_2_);
        if (has_dp4a_) {
            pipe_q4_dp4a_         = make_pipe(vkspirv::k_drex_gemm_q4_0_dp4a, vkspirv::k_drex_gemm_q4_0_dp4a_bytes, pl_4_);
            pipe_gemv_q4_q8_dp4a_ = make_pipe(vkspirv::k_drex_gemv_q4_0_q8_dp4a, vkspirv::k_drex_gemv_q4_0_q8_dp4a_bytes, pl_4_);
            pipe_q8_dp4a_         = make_pipe(vkspirv::k_drex_gemm_q8_0_dp4a, vkspirv::k_drex_gemm_q8_0_dp4a_bytes, pl_4_);
            pipe_gemv_q8_q8_dp4a_ = make_pipe(vkspirv::k_drex_gemv_q8_0_q8_dp4a, vkspirv::k_drex_gemv_q8_0_q8_dp4a_bytes, pl_4_);
            if (!pipe_quant_q8_1_ || !pipe_q4_dp4a_ || !pipe_gemv_q4_q8_dp4a_ ||
                !pipe_q8_dp4a_ || !pipe_gemv_q8_q8_dp4a_) {
                if (pipe_q4_dp4a_)         { vk_.vkDestroyPipeline(dev_, pipe_q4_dp4a_, nullptr);         pipe_q4_dp4a_ = 0; }
                if (pipe_gemv_q4_q8_dp4a_) { vk_.vkDestroyPipeline(dev_, pipe_gemv_q4_q8_dp4a_, nullptr); pipe_gemv_q4_q8_dp4a_ = 0; }
                if (pipe_q8_dp4a_)         { vk_.vkDestroyPipeline(dev_, pipe_q8_dp4a_, nullptr);         pipe_q8_dp4a_ = 0; }
                if (pipe_gemv_q8_q8_dp4a_) { vk_.vkDestroyPipeline(dev_, pipe_gemv_q8_q8_dp4a_, nullptr); pipe_gemv_q8_q8_dp4a_ = 0; }
                has_dp4a_ = false;
            }
        }
#define DREX_FEW_ROWS(at, fmt) \
        pipe_few_rows_[at][0] = make_pipe(vkspirv::k_drex_few_rows_##fmt##_1, vkspirv::k_drex_few_rows_##fmt##_1_bytes, pl_4_); \
        pipe_few_rows_[at][1] = make_pipe(vkspirv::k_drex_few_rows_##fmt##_4, vkspirv::k_drex_few_rows_##fmt##_4_bytes, pl_4_); \
        pipe_few_rows_[at][2] = make_pipe(vkspirv::k_drex_few_rows_##fmt##_8, vkspirv::k_drex_few_rows_##fmt##_8_bytes, pl_4_); \
        pipe_few_rows_[at][3] = make_pipe(vkspirv::k_drex_few_rows_##fmt##_16, vkspirv::k_drex_few_rows_##fmt##_16_bytes, pl_4_);
        if (has_dp4a_ && pipe_quant_q8_1_) { DREX_FEW_ROWS(0, q8_0) DREX_FEW_ROWS(1, q4_0) }
        DREX_FEW_ROWS(2, f16)
        DREX_FEW_ROWS(3, bf16)
#undef DREX_FEW_ROWS
        pipe_q5_0_      = make_pipe(vkspirv::k_drex_gemm_q5_0, vkspirv::k_drex_gemm_q5_0_bytes, pl_4_);
        pipe_q4k_       = make_pipe(vkspirv::k_drex_gemm_q4_k, vkspirv::k_drex_gemm_q4_k_bytes, pl_4_);
        pipe_q5k_       = make_pipe(vkspirv::k_drex_gemm_q5_k, vkspirv::k_drex_gemm_q5_k_bytes, pl_4_);
        pipe_q6k_       = make_pipe(vkspirv::k_drex_gemm_q6_k, vkspirv::k_drex_gemm_q6_k_bytes, pl_4_);
        pipe_f16_       = make_pipe(vkspirv::k_drex_gemm_f16, vkspirv::k_drex_gemm_f16_bytes, pl_4_);
        pipe_gemv_f16_  = make_pipe(vkspirv::k_drex_gemv_f16, vkspirv::k_drex_gemv_f16_bytes, pl_4_);
        pipe_fp8_       = make_pipe(vkspirv::k_drex_gemm_fp8_e4m3, vkspirv::k_drex_gemm_fp8_e4m3_bytes, pl_4_scaled_);
        pipe_int8_      = make_pipe(vkspirv::k_drex_gemm_int8_scaled, vkspirv::k_drex_gemm_int8_scaled_bytes, pl_4_scaled_);
        pipe_flash_gqa_ = make_pipe(vkspirv::k_drex_flash_gqa_bf16, vkspirv::k_drex_flash_gqa_bf16_bytes, pl_flash_);
        pipe_res_rmsnorm_   = make_pipe(vkspirv::k_drex_res_rmsnorm, vkspirv::k_drex_res_rmsnorm_bytes, pl_4_);
        pipe_res_elemwise_  = make_pipe(vkspirv::k_drex_res_elemwise, vkspirv::k_drex_res_elemwise_bytes, pl_elem_);
        pipe_res_rope_kv_           = make_pipe(vkspirv::k_drex_res_rope_kv, vkspirv::k_drex_res_rope_kv_bytes, pl_rope_8_);
        pipe_res_flash_gqa_         = make_pipe(vkspirv::k_drex_res_flash_gqa, vkspirv::k_drex_res_flash_gqa_bytes, pl_flash_8_);
        pipe_res_flash_gqa_prefill_     = make_pipe(vkspirv::k_drex_res_flash_gqa_prefill, vkspirv::k_drex_res_flash_gqa_prefill_bytes, pl_flash_8_);
        pipe_res_flash_gqa_prefill_f16_ = make_pipe(vkspirv::k_drex_res_flash_gqa_prefill_f16, vkspirv::k_drex_res_flash_gqa_prefill_f16_bytes, pl_flash_8_);
        pipe_res_flash_gqa_prefill_hd_  = make_pipe(vkspirv::k_drex_res_flash_gqa_prefill_hd, vkspirv::k_drex_res_flash_gqa_prefill_hd_bytes, pl_flash_8_);
        pipe_res_argmax_                = make_pipe(vkspirv::k_drex_res_argmax, vkspirv::k_drex_res_argmax_bytes, pl_argmax_2_);
        return pipe_nop_ && pipe_bw_ && pipe_bf16_ && pipe_gemv_bf16_ && pipe_q8_ && pipe_gemv_q8_ &&
               pipe_q4_ && pipe_gemv_q4_ &&
               pipe_q5_0_ && pipe_q4k_ && pipe_q5k_ && pipe_q6k_ && pipe_f16_ && pipe_fp8_ &&
               pipe_int8_ && pipe_flash_gqa_ && pipe_res_rmsnorm_ && pipe_res_elemwise_ &&
               pipe_res_rope_kv_ && pipe_res_flash_gqa_ && pipe_res_flash_gqa_prefill_ && pipe_res_argmax_;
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
            if (op_fence_)   { vk_.vkDestroyFence(dev_, op_fence_, nullptr); op_fence_ = 0; }
            if (op_cmd_)     { vk_.vkFreeCommandBuffers(dev_, cmd_pool_, 1, &op_cmd_); op_cmd_ = nullptr; }
            if (op_dset_)    { vk_.vkFreeDescriptorSets(dev_, desc_pool_, 1, &op_dset_); op_dset_ = 0; }
            if (op_q8_dset_) { vk_.vkFreeDescriptorSets(dev_, desc_pool_, 1, &op_q8_dset_); op_q8_dset_ = 0; }
            free_buf(op_x_); free_buf(op_xq8_); free_buf(op_b_); free_buf(op_y_);
            op_in_flight_ = false;
            auto dp = [&](VkPipeline& p) { if (p) { vk_.vkDestroyPipeline(dev_, p, nullptr); p = 0; } };
            dp(pipe_nop_); dp(pipe_bw_); dp(pipe_bf16_); dp(pipe_bf16_f16_); dp(pipe_gemv_bf16_);
            dp(pipe_q8_); dp(pipe_q8_dp4a_); dp(pipe_gemv_q8_); dp(pipe_gemv_q8_q8_dp4a_);
            dp(pipe_q4_); dp(pipe_q4_f16_); dp(pipe_q4_dp4a_);
            dp(pipe_gemv_q4_); dp(pipe_gemv_q4_q8_dp4a_); dp(pipe_quant_q8_1_);
            dp(pipe_q5_0_); dp(pipe_q4k_); dp(pipe_q5k_); dp(pipe_q6k_);
            for (auto& format : pipe_few_rows_) for (VkPipeline& p : format) dp(p);
            dp(pipe_unpack_f16_); dp(pipe_all_finite_);
            for (VkPipeline& p : pipe_attention_) dp(p);
            for (bool& b : attention_built_) b = false;
            for (auto& format : pipe_matrix_) for (VkPipeline& p : format) dp(p);
            for (auto& format : matrix_built_) for (bool& b : format) b = false;
            for (auto& format : pipe_half_input_) for (VkPipeline& p : format) dp(p);
            for (auto& format : half_input_built_) for (bool& b : format) b = false;
            dp(pipe_f16_); dp(pipe_f16_f16_); dp(pipe_gemv_f16_); dp(pipe_fp8_); dp(pipe_int8_); dp(pipe_flash_gqa_);
            dp(pipe_res_rmsnorm_); dp(pipe_res_elemwise_); dp(pipe_res_rope_kv_); dp(pipe_res_flash_gqa_); dp(pipe_res_flash_gqa_prefill_); dp(pipe_res_flash_gqa_prefill_f16_); dp(pipe_res_flash_gqa_prefill_hd_); dp(pipe_res_argmax_);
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
        has_fp16_compute_ = false;
        has_dp4a_ = false;
        caps_.available = false;
    }

    std::mutex mu_;
    VulkanLib vk_;
    AcceleratorCaps caps_;
    std::size_t max_storage_range_ = 128u << 20; // largest part of a buffer a shader can see
    bool available_ = false;
    bool has_fp16_compute_ = false;
    bool has_dp4a_ = false;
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
    VkPipeline pipe_nop_ = 0, pipe_bw_ = 0, pipe_bf16_ = 0, pipe_bf16_f16_ = 0, pipe_gemv_bf16_ = 0;
    VkPipeline pipe_q8_ = 0, pipe_q8_dp4a_ = 0, pipe_gemv_q8_ = 0, pipe_gemv_q8_q8_dp4a_ = 0;
    VkPipeline pipe_q4_ = 0, pipe_q4_f16_ = 0, pipe_q4_dp4a_ = 0, pipe_gemv_q4_ = 0;
    VkPipeline pipe_gemv_q4_q8_dp4a_ = 0, pipe_quant_q8_1_ = 0;
    VkPipeline pipe_q5_0_ = 0, pipe_q4k_ = 0, pipe_q5k_ = 0, pipe_q6k_ = 0;
    VkPipeline pipe_few_rows_[4][4] = {}; // [Q8_0, Q4_0, F16, BF16][kFewRows]
    VkPipeline pipe_unpack_f16_     = 0, pipe_all_finite_ = 0;
    VkPipeline pipe_attention_[3]   = {}; // [kAttentionTiles]
    bool       attention_built_[3]  = {};
    bool       has_matrix_attention_ = false;
    VkPipeline pipe_matrix_[4][10]  = {}; // [the same][kMatrixTiles]
    bool       matrix_built_[4][10] = {};
    VkPipeline pipe_half_input_[3][6]  = {}; // [Q8_0, Q4_0, F16][the tiles that sum in F16]
    bool       half_input_built_[3][6] = {};
    std::vector<VkCooperativeMatrixFlexibleDimensionsPropertiesNV> matrix_dims_; // what the driver allows
    bool       has_coopmat_         = false; // VK_NV_cooperative_matrix2 with all that drex_gemm_coopmat uses
    VkPipeline pipe_f16_ = 0, pipe_f16_f16_ = 0, pipe_gemv_f16_ = 0, pipe_fp8_ = 0, pipe_int8_ = 0, pipe_flash_gqa_ = 0;
    VkPipeline pipe_res_rmsnorm_ = 0, pipe_res_elemwise_ = 0, pipe_res_rope_kv_ = 0;
    VkPipeline pipe_res_flash_gqa_ = 0, pipe_res_flash_gqa_prefill_ = 0, pipe_res_flash_gqa_prefill_f16_ = 0, pipe_res_flash_gqa_prefill_hd_ = 0, pipe_res_argmax_ = 0;

    VkBufAlloc op_x_{}, op_xq8_{}, op_b_{}, op_y_{};
    VkDescriptorSet op_dset_ = 0;
    VkDescriptorSet op_q8_dset_ = 0;
    VkCommandBuffer op_cmd_ = nullptr;
    VkFence op_fence_ = 0;
    bool op_in_flight_ = false;
};

class VulkanResidentTransformer final : public IResidentTransformer {
public:
    struct LayerBufs {
        VkBufAlloc attn_norm, ffn_norm, pre_ffn_norm, post_ffn_norm;
        VkBufAlloc wq, wk, wv, wo;
        QuantLinearWeight q_meta, k_meta, v_meta, o_meta;
        VkBufAlloc bq, bk, bv;
        VkBufAlloc qk_norm;
        int has_qn = 0, has_kn = 0;
        int has_pre_ffn_norm = 0, has_post_ffn_norm = 0;
        VkBufAlloc w_gate, w_up, w_down;
        QuantLinearWeight gate_meta, up_meta, down_meta;
        float eps = 1e-6f;
        int zero_centered = 0;
        bool use_geglu = false;
        std::uint32_t sliding_window = 0;
        float attn_scale_override = 0.0f;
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

        search_    = desc.kernel_search;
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

        auto up_raw = [&](const void* src, std::size_t bytes, bool host_cached = false) -> VkBufAlloc {
            VkBufAlloc b = backend_.alloc_buf(bytes, host_cached);
            if (b.buf && b.mapped && src && bytes > 0) std::memcpy(b.mapped, src, bytes);
            return b;
        };
        auto up_w = [&](const QuantLinearWeight& w, VkBufAlloc& out_b, QuantLinearWeight& meta) -> bool {
            VkPipeline p = 0; LinDispatch disp = LinDispatch::Tile16x16; bool sc = false, ob = false, nq8 = false;
            if (!backend_.select_linear_pipe(w, 1, w.cols, p, disp, sc, ob, nq8)) return false;
            std::size_t off = 0, len = 0;
            if (!VulkanBackend::slice_bytes(w, 0, w.rows, off, len)) return false;
            out_b = up_raw(w.ptr + off, len, false);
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
        if (desc.cos_table_local || desc.sin_table_local) {
            std::vector<float> lrope_host(2 * desc_max_ * half_rd, 0.0f);
            if (desc.cos_table_local) std::memcpy(lrope_host.data(), desc.cos_table_local, desc_max_ * half_rd * sizeof(float));
            if (desc.sin_table_local) std::memcpy(lrope_host.data() + desc_max_ * half_rd, desc.sin_table_local, desc_max_ * half_rd * sizeof(float));
            d_rope_local_tbl_ = up_raw(lrope_host.data(), lrope_host.size() * sizeof(float));
            if (!d_rope_local_tbl_.buf) { destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "Vulkan local RoPE alloc failed"); }
        }

        layers_.reserve(desc_layers_);
        for (const auto& ld : desc.layers) {
            layers_.emplace_back();
            LayerBufs& lb = layers_.back();
            lb.eps = ld.norm_eps;
            lb.zero_centered = ld.norm_zero_centered ? 1 : 0;
            lb.use_geglu = ld.use_geglu;
            lb.sliding_window = static_cast<std::uint32_t>(ld.sliding_window);
            lb.attn_scale_override = ld.attn_scale_override;
            lb.attn_norm = up_raw(ld.in_norm_w, desc_H_ * sizeof(bf16));
            lb.ffn_norm  = up_raw(ld.post_norm_w, desc_H_ * sizeof(bf16));
            if (!lb.attn_norm.buf || !lb.ffn_norm.buf) {
                destroy_locked();
                return fail(ErrorCode::OutOfDeviceMemory, "Vulkan layer norm alloc failed");
            }
            if (ld.pre_ffn_norm_w) {
                lb.has_pre_ffn_norm = 1;
                lb.pre_ffn_norm = up_raw(ld.pre_ffn_norm_w, desc_H_ * sizeof(bf16));
                if (!lb.pre_ffn_norm.buf) { destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "Vulkan pre_ffn_norm alloc failed"); }
            }
            if (ld.post_ffn_norm_w) {
                lb.has_post_ffn_norm = 1;
                lb.post_ffn_norm = up_raw(ld.post_ffn_norm_w, desc_H_ * sizeof(bf16));
                if (!lb.post_ffn_norm.buf) { destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "Vulkan post_ffn_norm alloc failed"); }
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

        if (backend_.has_coopmat_) prove_half_sums(desc);

        if (has_lm_head_) {
            d_final_norm_ = up_raw(desc.final_norm_w, desc_H_ * sizeof(bf16));
            if (!d_final_norm_.buf || !up_w(desc.lm_head_w, d_lm_head_, lm_head_meta_)) {
                destroy_locked();
                return fail(ErrorCode::UnsupportedDtype, "Vulkan lm_head upload failed");
            }
        }

        const std::size_t kv_elems = desc_B_max_ * desc_layers_ * desc_nkv_ * desc_max_ * desc_hd_;
        d_k_cache_ = backend_.alloc_buf(kv_elems * sizeof(bf16), false);
        d_v_cache_ = backend_.alloc_buf(kv_elems * sizeof(bf16), false);
        if (!d_k_cache_.buf || !d_v_cache_.buf || !d_k_cache_.mapped || !d_v_cache_.mapped) {
            destroy_locked();
            return fail(ErrorCode::OutOfDeviceMemory, "Vulkan KV cache alloc failed");
        }
        std::memset(d_k_cache_.mapped, 0, d_k_cache_.sz);
        std::memset(d_v_cache_.mapped, 0, d_v_cache_.sz);

        if (!make_desc_pool_locked(0)) {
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

        copy_weights_locked();
        if (!ensure_scratch_locked(std::max<std::size_t>(16, desc_B_max_ * 8), desc_B_max_)) {
            destroy_locked();
            return fail(ErrorCode::OutOfDeviceMemory, "Vulkan resident scratch alloc failed");
        }
        return {};
    }

    std::size_t num_resident_layers() const noexcept override { return desc_layers_; }
    bool has_lm_head() const noexcept override { return has_lm_head_; }
    bool graph_enabled() const noexcept override { return false; }
    bool supports_kv_sync() const noexcept override { return true; }

    void reset() noexcept override {
        std::lock_guard<std::mutex> lk(backend_.mu_);
        if (d_k_cache_.mapped) std::memset(d_k_cache_.mapped, 0, d_k_cache_.sz);
        if (d_v_cache_.mapped) std::memset(d_v_cache_.mapped, 0, d_v_cache_.sz);
    }

    void rewind(std::size_t /*new_seq_len*/, std::size_t /*batch_idx*/) noexcept override {}

    Status export_kv_to_host(KVCache& dst, std::size_t seq_begin, std::size_t seq_count, std::size_t batch_idx) override {
        if (seq_count == 0) return {};
        if (dst.dtype() != KvCacheDtype::BF16 || batch_idx >= desc_B_max_ || batch_idx >= dst.batch_size() ||
            dst.num_layers() < desc_layers_ || dst.num_kv_heads() != desc_nkv_ ||
            dst.head_dim() != desc_hd_ || dst.max_seq_len() != desc_max_ ||
            seq_begin + seq_count > desc_max_) {
            return fail(ErrorCode::InvalidDimension, "KV cache layout mismatch on Vulkan export");
        }
        std::lock_guard<std::mutex> lk(backend_.mu_);
        if (!d_k_cache_.buf || !d_v_cache_.buf) {
            return fail(ErrorCode::InternalError, "Vulkan KV cache not allocated");
        }
        const std::size_t copy_bytes = seq_count * desc_hd_ * sizeof(bf16);
        const std::size_t l_stride = desc_nkv_ * desc_max_ * desc_hd_;
        const std::size_t b_off    = batch_idx * desc_layers_ * l_stride;

        if (backend_.vk_.vkCmdCopyBuffer != nullptr && res_cmd_ && res_fence_) {
            const std::size_t half_stage_bytes = desc_layers_ * desc_nkv_ * copy_bytes;
            const std::size_t need_stage_bytes = 2 * half_stage_bytes;
            if (d_kv_stage_.buf && d_kv_stage_.sz < need_stage_bytes) backend_.free_buf(d_kv_stage_);
            if (!d_kv_stage_.buf) d_kv_stage_ = backend_.alloc_buf(need_stage_bytes, true);
            if (d_kv_stage_.buf && d_kv_stage_.mapped) {
                std::vector<VkBufferCopy> k_copies, v_copies;
                k_copies.reserve(desc_layers_ * desc_nkv_);
                v_copies.reserve(desc_layers_ * desc_nkv_);
                for (std::size_t li = 0; li < desc_layers_; ++li) {
                    for (std::size_t kvh = 0; kvh < desc_nkv_; ++kvh) {
                        const std::size_t local_off = (kvh * desc_max_ + seq_begin) * desc_hd_;
                        const std::size_t src_byte  = (b_off + li * l_stride + local_off) * sizeof(bf16);
                        const std::size_t st_idx    = (li * desc_nkv_ + kvh) * copy_bytes;
                        k_copies.push_back(VkBufferCopy{static_cast<VkDeviceSize>(src_byte), static_cast<VkDeviceSize>(st_idx), static_cast<VkDeviceSize>(copy_bytes)});
                        v_copies.push_back(VkBufferCopy{static_cast<VkDeviceSize>(src_byte), static_cast<VkDeviceSize>(half_stage_bytes + st_idx), static_cast<VkDeviceSize>(copy_bytes)});
                    }
                }
                if (backend_.vk_.vkResetCommandBuffer(res_cmd_, 0) == VK_SUCCESS &&
                    backend_.vk_.vkResetFences(backend_.dev_, 1, &res_fence_) == VK_SUCCESS) {
                    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                    backend_.vk_.vkBeginCommandBuffer(res_cmd_, &cbbi);
                    backend_.vk_.vkCmdCopyBuffer(res_cmd_, d_k_cache_.buf, d_kv_stage_.buf, static_cast<std::uint32_t>(k_copies.size()), k_copies.data());
                    backend_.vk_.vkCmdCopyBuffer(res_cmd_, d_v_cache_.buf, d_kv_stage_.buf, static_cast<std::uint32_t>(v_copies.size()), v_copies.data());
                    backend_.vk_.vkEndCommandBuffer(res_cmd_);
                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &res_cmd_, 0, nullptr};
                    if (backend_.vk_.vkQueueSubmit(backend_.queue_, 1, &si, res_fence_) == VK_SUCCESS &&
                        backend_.vk_.vkWaitForFences(backend_.dev_, 1, &res_fence_, 1, UINT64_MAX) == VK_SUCCESS) {
                        const auto* stage_bytes = static_cast<const std::uint8_t*>(d_kv_stage_.mapped);
                        for (std::size_t li = 0; li < desc_layers_; ++li) {
                            auto dk = dst.k_layer(li, batch_idx);
                            auto dv = dst.v_layer(li, batch_idx);
                            for (std::size_t kvh = 0; kvh < desc_nkv_; ++kvh) {
                                const std::size_t local_off = (kvh * desc_max_ + seq_begin) * desc_hd_;
                                const std::size_t st_idx    = (li * desc_nkv_ + kvh) * copy_bytes;
                                std::memcpy(dk.data_handle() + local_off, stage_bytes + st_idx, copy_bytes);
                                std::memcpy(dv.data_handle() + local_off, stage_bytes + half_stage_bytes + st_idx, copy_bytes);
                            }
                        }
                        return {};
                    }
                }
            }
        }

        if (!d_k_cache_.mapped || !d_v_cache_.mapped) {
            return fail(ErrorCode::InternalError, "Vulkan KV cache not mapped");
        }
        const auto* src_k = static_cast<const bf16*>(d_k_cache_.mapped);
        const auto* src_v = static_cast<const bf16*>(d_v_cache_.mapped);
        for (std::size_t li = 0; li < desc_layers_; ++li) {
            auto dk = dst.k_layer(li, batch_idx);
            auto dv = dst.v_layer(li, batch_idx);
            for (std::size_t kvh = 0; kvh < desc_nkv_; ++kvh) {
                const std::size_t local_off = (kvh * desc_max_ + seq_begin) * desc_hd_;
                const std::size_t src_off   = b_off + li * l_stride + local_off;
                std::memcpy(dk.data_handle() + local_off, src_k + src_off, copy_bytes);
                std::memcpy(dv.data_handle() + local_off, src_v + src_off, copy_bytes);
            }
        }
        return {};
    }

    Status import_kv_from_host(const KVCache& src, std::size_t seq_begin, std::size_t seq_count, std::size_t batch_idx) override {
        if (seq_count == 0) return {};
        if (src.dtype() != KvCacheDtype::BF16 || batch_idx >= desc_B_max_ || batch_idx >= src.batch_size() ||
            src.num_layers() < desc_layers_ || src.num_kv_heads() != desc_nkv_ ||
            src.head_dim() != desc_hd_ || src.max_seq_len() != desc_max_ ||
            seq_begin + seq_count > desc_max_) {
            return fail(ErrorCode::InvalidDimension, "KV cache layout mismatch on Vulkan import");
        }
        std::lock_guard<std::mutex> lk(backend_.mu_);
        if (!d_k_cache_.mapped || !d_v_cache_.mapped) {
            return fail(ErrorCode::InternalError, "Vulkan KV cache not mapped");
        }
        auto* dst_k = static_cast<bf16*>(d_k_cache_.mapped);
        auto* dst_v = static_cast<bf16*>(d_v_cache_.mapped);
        const std::size_t copy_bytes = seq_count * desc_hd_ * sizeof(bf16);
        const std::size_t l_stride = desc_nkv_ * desc_max_ * desc_hd_;
        const std::size_t b_off    = batch_idx * desc_layers_ * l_stride;
        for (std::size_t li = 0; li < desc_layers_; ++li) {
            auto sk = src.k_layer_const(li, batch_idx);
            auto sv = src.v_layer_const(li, batch_idx);
            for (std::size_t kvh = 0; kvh < desc_nkv_; ++kvh) {
                const std::size_t local_off = (kvh * desc_max_ + seq_begin) * desc_hd_;
                const std::size_t dst_off   = b_off + li * l_stride + local_off;
                std::memcpy(dst_k + dst_off, sk.data_handle() + local_off, copy_bytes);
                std::memcpy(dst_v + dst_off, sv.data_handle() + local_off, copy_bytes);
            }
        }
        return {};
    }

    // ---- Serving: the batch index of the shaders is the slot, and a slot that sits out a step has length 0 there ----
    std::size_t reserve_slots(std::size_t wanted) override {
        if (!has_lm_head_ || wanted == 0) return 0;
        std::lock_guard<std::mutex> lk(backend_.mu_);
        if (wanted > desc_B_max_) {
            const std::size_t total = backend_.caps_.global_mem_mb << 20;
            std::size_t copies = 0;
            for (const auto& [w, b] : copies_) copies += b.sz;
            const auto slots_with = [&](std::size_t used) { return total == 0 ? wanted : (std::max(total, used) - used) / (2 * slot_bytes()); };
            std::size_t fit = slots_with(weight_bytes() + reserved_bytes() + copies);
            if (copies > 0 && fit < wanted) { // more requests at once are worth more than faster prompts
                free_scratch_locked();
                drop_copies_locked();
                if (!make_desc_pool_locked(num_slots_) || !ensure_scratch_locked(std::max<std::size_t>(16, tok_cap_), desc_B_max_)) return 0;
                chosen_.clear();
                fit = slots_with(weight_bytes() + reserved_bytes());
            }
            fit = std::min(fit, backend_.max_storage_range_ / slot_bytes()); // all slots are one buffer
            const std::size_t n = std::min(wanted, std::max(fit, desc_B_max_));
            if (n < std::min<std::size_t>(wanted, 4)) return 0;
            if (n > desc_B_max_ && !resize_kv_locked(n)) return 0;
        }
        const std::size_t n = std::min(wanted, desc_B_max_);
        if (n != num_slots_) {
            num_slots_ = 0;
            free_scratch_locked();
            if (!make_desc_pool_locked(n)) return 0;
            num_slots_ = n;
        }
        if (!ensure_scratch_locked(std::max<std::size_t>(step_tokens(), tok_cap_), num_slots_, 4 * num_slots_)) num_slots_ = 0;
        // No client waits for a measurement
        for (std::size_t m = 1; num_slots_ > 0 && m <= step_tokens(); m *= 2) {
            choose_kernels_locked(m, false);
            if (m <= 4 * num_slots_) choose_kernels_locked(m, true);
        }
        return num_slots_;
    }

    Status copy_slot(std::size_t from, std::size_t to, std::size_t tokens) override {
        if (from >= num_slots_ || to >= num_slots_ || tokens > desc_max_) return fail(ErrorCode::InvalidArgument, "Invalid Vulkan slot copy");
        if (from == to || tokens == 0) return {};
        std::lock_guard<std::mutex> lk(backend_.mu_);
        const std::size_t heads = desc_layers_ * desc_nkv_, stride = desc_max_ * desc_hd_ * sizeof(bf16);
        std::vector<VkBufferCopy> parts(heads);
        for (std::size_t h = 0; h < heads; ++h)
            parts[h] = {static_cast<VkDeviceSize>((from * heads + h) * stride), static_cast<VkDeviceSize>((to * heads + h) * stride),
                        static_cast<VkDeviceSize>(tokens * desc_hd_ * sizeof(bf16))};
        if (!begin_locked()) return fail(ErrorCode::InternalError, "Vulkan slot copy failed");
        for (const VkBufAlloc* b : {&d_k_cache_, &d_v_cache_})
            backend_.vk_.vkCmdCopyBuffer(res_cmd_, b->buf, b->buf, static_cast<std::uint32_t>(parts.size()), parts.data());
        backend_.vk_.vkEndCommandBuffer(res_cmd_);
        if (!submit_locked()) return fail(ErrorCode::DeviceLost, "Vulkan slot copy failed");
        return {};
    }

    Result<SlotOutput> forward_slots(const SlotStep& step, std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override {
        const std::size_t n = step.slots.size(), outputs = step.out_rows.size();
        if (!has_lm_head_ || n == 0 || step.seq_lens.size() != n || step.past_lens.size() != n || !step.hidden)
            return fail(ErrorCode::InvalidArgument, "Invalid Vulkan forward_slots args");
        std::size_t total = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (step.slots[i] >= num_slots_ || step.seq_lens[i] == 0 || step.past_lens[i] + step.seq_lens[i] > desc_max_)
                return fail(ErrorCode::InvalidArgument, "Invalid slot or length in Vulkan forward_slots");
            total += step.seq_lens[i];
        }
        if (total != step.tokens.size() || outputs > total || (outputs > 0 && step.out_rows.back() >= total))
            return fail(ErrorCode::InvalidArgument, "Invalid tokens in Vulkan forward_slots");

        // Windows resets a GPU that works on one submission for two seconds, so a long step becomes several
        SlotOutput out;
        out.best.reserve(outputs);
        const std::size_t limit = step_tokens();
        const bool whole = total <= limit;
        if (!whole && step.want_logits) slot_logits_.resize(outputs * desc_V_);
        std::vector<std::size_t> slots, lens, pasts, rows;
        for (std::size_t seq = 0, done = 0, at = 0, row = 0; at < total;) { // `done`: tokens of sequence `seq` that already ran
            slots.clear(); lens.clear(); pasts.clear(); rows.clear();
            std::size_t count = 0;
            while (seq < n && count < limit) {
                const std::size_t take = std::min(limit - count, step.seq_lens[seq] - done);
                slots.push_back(step.slots[seq]); lens.push_back(take); pasts.push_back(step.past_lens[seq] + done);
                count += take;
                done  += take;
                if (done == step.seq_lens[seq]) { ++seq; done = 0; }
            }
            const std::size_t first = row;
            for (; row < outputs && step.out_rows[row] < at + count; ++row) rows.push_back(step.out_rows[row] - at);
            const SlotRun run{slots, rows, step.want_logits && whole ? &out.logits : nullptr};
            if (auto st = run_impl(step.hidden + at * desc_H_, nullptr, lens, pasts, step.want_logits && !whole ? slot_logits_.data() + first * desc_V_ : nullptr,
                                   &out.best, false, out_linear_ops, out_linear_rows, &run); !st) return std::unexpected(st.error());
            at += count;
        }
        if (step.want_logits && !whole) out.logits = slot_logits_.data();
        return out;
    }

    Status ensure_batch_capacity(std::size_t batch_size) override {
        if (batch_size <= desc_B_max_) return {};
        std::lock_guard<std::mutex> lk(backend_.mu_);
        const std::size_t old_b_stride = desc_layers_ * desc_nkv_ * desc_max_ * desc_hd_ * sizeof(bf16);
        const std::size_t new_kv_bytes = batch_size * old_b_stride;
        VkBufAlloc nk = backend_.alloc_buf(new_kv_bytes, false);
        VkBufAlloc nv = backend_.alloc_buf(new_kv_bytes, false);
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
    // One submission of a serving step
    struct SlotRun {
        std::span<const std::size_t> slots, out_rows;
        const float**                mapped_logits = nullptr; // set to the logits in the device's own buffer
    };

    // ---- Choice of kernels ----
    // Each shape of the model has several kernels that could be the fastest: the older shaders for single rows and for tiles, drex_few_rows
    // for 1, 4, 8 or 16 rows at a time, and drex_gemm_coopmat with four tile sizes. Which one is depends on the GPU, so they are timed when a
    // number of rows (rounded up to a power of two) is first met, and the choice is stored with the other kernels of the model.
    // Without time for that a rule of thumb decides.
    static constexpr std::size_t kMostFewRows = 64, kLargestBucket = 1024, kFewFirst = 1, kMatrixFirst = kFewFirst + std::size(VulkanBackend::kFewRows),
                                 kUnpackFirst = kMatrixFirst + std::size(VulkanBackend::kMatrixTiles);
    static bool unpacks(const QuantLinearWeight& w) noexcept {
        return (w.format == WeightFormat::GGUF_Q8_0 || w.format == WeightFormat::GGUF_Q4_0) && w.cols % 32 == 0 && !w.row_scales && w.tensor_scale == 1.0f;
    }
    static std::size_t row_bucket(std::size_t M) noexcept { return std::min(kLargestBucket, std::bit_ceil(std::max<std::size_t>(1, M))); }
    // ---- F16 copies of quantized weights ----
    // Prompts multiply Q8_0 and Q4_0 weights in F16, and unpacking them takes as long as multiplying a few hundred rows. So the matrices are unpacked once
    // when the model is loaded, and stay in video memory next to the original, which single tokens read (fewer bytes). At most half of the memory that is
    // left after the model, its cache and a reserve goes into copies. The matrices without one are unpacked in every step (d_unpacked_).
    bool copied(const QuantLinearWeight& w) const noexcept { return copies_.count(&w) != 0; }
    std::size_t weight_bytes() const noexcept {
        std::size_t bytes = d_lm_head_.sz;
        for (const auto& l : layers_)
            for (const VkBufAlloc* b : {&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down}) bytes += b->sz;
        return bytes;
    }
    std::size_t reserved_bytes() const noexcept { // for the working buffers and for other programs; memory shared with the CPU has more users
        const std::size_t total = backend_.caps_.global_mem_mb << 20;
        return backend_.caps_.is_uma ? total / 2 : std::max<std::size_t>(total / 6, 512u << 20);
    }
    void copy_weights_locked() {
        const std::size_t total = backend_.caps_.global_mem_mb << 20, used = weight_bytes() + reserved_bytes() + 2 * desc_B_max_ * slot_bytes();
        if (!backend_.has_coopmat_ || !backend_.pipe_unpack_f16_ || total <= used) return;
        std::size_t left = (total - used) / 2;
        struct Job { const QuantLinearWeight* w; const VkBufAlloc* from; VkBufAlloc to; VkDescriptorSet ds; };
        std::vector<Job> jobs;
        for (int which = 0; which < 7; ++which) // widest first: they gain most
            for (const LayerBufs& l : layers_) {
                const QuantLinearWeight* const w[7] = {&l.down_meta, &l.gate_meta, &l.up_meta, &l.o_meta, &l.q_meta, &l.k_meta, &l.v_meta};
                const VkBufAlloc* const from[7]     = {&l.w_down, &l.w_gate, &l.w_up, &l.wo, &l.wq, &l.wk, &l.wv};
                const std::size_t bytes = w[which]->rows * w[which]->cols * sizeof(std::uint16_t);
                if (!unpacks(*w[which]) || bytes > left) continue;
                VkBufAlloc to = backend_.alloc_buf(bytes, false);
                if (!to.buf) { left = 0; continue; }
                left -= bytes;
                jobs.push_back({w[which], from[which], to, 0});
            }
        if (jobs.empty()) return;
        VkDescriptorPool pool = 0;
        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, static_cast<std::uint32_t>(2 * jobs.size())};
        const VkDescriptorPoolCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, static_cast<std::uint32_t>(jobs.size()), 1, &size};
        bool ok = backend_.vk_.vkCreateDescriptorPool(backend_.dev_, &info, nullptr, &pool) == VK_SUCCESS;
        for (std::size_t i = 0; i < jobs.size() && ok; ++i) {
            const VkDescriptorSetAllocateInfo one{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool, 1, &backend_.dsl_2_};
            ok = backend_.vk_.vkAllocateDescriptorSets(backend_.dev_, &one, &jobs[i].ds) == VK_SUCCESS;
            const VkDescriptorBufferInfo bufs[2] = {{jobs[i].from->buf, 0, UINT64_MAX}, {jobs[i].to.buf, 0, UINT64_MAX}};
            VkWriteDescriptorSet w[2]{};
            for (std::uint32_t b = 0; b < 2; ++b) w[b] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, jobs[i].ds, b, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufs[b], nullptr};
            if (ok) backend_.vk_.vkUpdateDescriptorSets(backend_.dev_, 2, w, 0, nullptr);
        }
        constexpr std::size_t kAtOnce = std::size_t{1} << 30; // bytes per submission
        for (std::size_t i = 0; i < jobs.size() && ok;) {
            ok = begin_locked();
            for (std::size_t bytes = 0; i < jobs.size() && ok && bytes < kAtOnce; bytes += jobs[i++].to.sz) unpack_locked(*jobs[i].w, jobs[i].ds);
            if (ok) { backend_.vk_.vkEndCommandBuffer(res_cmd_); ok = submit_locked(); }
        }
        if (pool) backend_.vk_.vkDestroyDescriptorPool(backend_.dev_, pool, nullptr);
        for (Job& j : jobs) { if (ok) copies_[j.w] = j.to; else backend_.free_buf(j.to); }
    }
    void drop_copies_locked() noexcept {
        for (auto& [w, b] : copies_) backend_.free_buf(b);
        copies_.clear();
    }

    // ---- Sums in F16 ----
    // The tiles for long prompts can sum products in F16, which is up to twice as fast as F32, but ends at 65504. A sum beyond that becomes infinite, and
    // what follows infinite or not a number, up to the hidden state after the last layer. drex_all_finite looks there after every such step. If it finds
    // something, the step runs again with sums in F32, and so does everything after it.
    // Only Q and K could hide it: a score of minus infinity just removes a token. They need a proof. Their inputs are normalized, so the length of an input
    // is at most sqrt(H) times the largest weight of the norm, and no sum, complete or not, exceeds that length times the length of the weight row.
    bool half_sums(const QuantLinearWeight& w) const noexcept { return proven_.count(&w) != 0 || (!overflowed_ && unproven_.count(&w) == 0); }
    void prove_half_sums(const ResidentModelDesc& desc) {
        constexpr double kLargest = 60000.0; // the rest is for rounding
        const std::size_t H = desc.hidden_size, L = std::min(layers_.size(), desc.layers.size());
        std::vector<std::array<char, 2>> safe(L);
        const auto one = [&](std::size_t i) {
            const auto& d = desc.layers[i];
            double most = 0.0;
            for (std::size_t k = 0; d.in_norm_w && k < H; ++k) most = std::max(most, std::abs((d.norm_zero_centered ? 1.0 : 0.0) + static_cast<double>(d.in_norm_w[k].to_float())));
            const auto check = [&](const QuantLinearWeight& used, const QuantLinearWeight& file, const float* bias) {
                double extra = 0.0;
                for (std::size_t n = 0; bias && n < file.rows; ++n) extra = std::max(extra, std::abs(static_cast<double>(bias[n])));
                return d.in_norm_w && file.ptr && file.format == used.format && file.cols == H && !file.row_scales && file.tensor_scale == 1.0f &&
                       most * std::sqrt(static_cast<double>(H)) * longest_row(file) + extra < kLargest;
            };
            safe[i] = {check(layers_[i].q_meta, d.wq, d.bq), check(layers_[i].k_meta, d.wk, d.bk)};
        };
        std::atomic<std::size_t> next{0};
        std::vector<std::thread> team;
        const auto work = [&] { for (std::size_t i; (i = next.fetch_add(1)) < L;) one(i); };
        for (std::size_t t = 1; t < std::min<std::size_t>({8, L, std::max(1u, std::thread::hardware_concurrency())}); ++t) team.emplace_back(work);
        work();
        for (std::thread& t : team) t.join();
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            (i < L && safe[i][0] ? proven_ : unproven_).insert(&layers_[i].q_meta);
            (i < L && safe[i][1] ? proven_ : unproven_).insert(&layers_[i].k_meta);
        }
        unproven_.insert(&lm_head_meta_); // nothing looks at logits
    }
    // At least the length of the longest row; infinite for formats that the matrix shaders do not read. Q8_0 and Q4_0: from the scales alone.
    static double longest_row(const QuantLinearWeight& w) noexcept {
        double longest = 0.0;
        if (unpacks(w)) {
            const bool eight = w.format == WeightFormat::GGUF_Q8_0;
            const std::size_t block = eight ? 34 : 18, blocks = w.cols / 32;
            for (std::size_t n = 0; n < w.rows; ++n) {
                double sum = 0.0;
                for (std::size_t b = 0; b < blocks; ++b) {
                    std::uint16_t bits;
                    std::memcpy(&bits, w.ptr + (n * blocks + b) * block, 2);
                    const double d = fp16_to_f32(bits);
                    sum += d * d;
                }
                longest = std::max(longest, sum);
            }
            return std::sqrt(longest * 32.0) * (eight ? 128.0 : 8.0); // no value is larger, in units of the scale
        }
        if (w.format != WeightFormat::F16 && w.format != WeightFormat::BF16) return std::numeric_limits<double>::infinity();
        for (std::size_t n = 0; n < w.rows; ++n) {
            const auto* row = reinterpret_cast<const std::uint16_t*>(w.ptr) + n * w.cols;
            float sum = 0.0f;
            for (std::size_t k = 0; k < w.cols; ++k) {
                const float v = w.format == WeightFormat::F16 ? fp16_to_f32(row[k]) : std::bit_cast<float>(static_cast<std::uint32_t>(row[k]) << 16);
                sum += v * v;
            }
            longest = std::max(longest, static_cast<double>(sum));
        }
        return 1.01 * std::sqrt(longest);
    }

    std::uint64_t shape_key(const QuantLinearWeight& w, std::size_t bucket) const noexcept {
        return static_cast<std::uint64_t>(half_sums(w)) << 25 | static_cast<std::uint64_t>(copied(w)) << 24 | static_cast<std::uint64_t>(w.format) << 58 | static_cast<std::uint64_t>(std::countr_zero(bucket)) << 52 |
               static_cast<std::uint64_t>(w.rows) << 26 | static_cast<std::uint64_t>(w.cols);
    }
    // 0 = the older shaders, then kFewRows, then kMatrixTiles, then the same on unpacked weights
    int kernel_choice(const QuantLinearWeight& w, std::size_t M) const noexcept {
        if (const auto it = kernels_.find(shape_key(w, row_bucket(M))); it != kernels_.end() && (it->second < static_cast<int>(kUnpackFirst) || d_unpacked_.buf || copied(w))) return it->second;
        if (M > 32 && copied(w) && backend_.matrix_pipe(w, 3, false, true)) return static_cast<int>(kUnpackFirst + 3);
        if (M == 1) return 0;
        const bool blocks = w.format == WeightFormat::GGUF_Q8_0 || w.format == WeightFormat::GGUF_Q4_0;
        const std::size_t tile = M > 32 ? 3 : M > 16 ? 2 : blocks ? 0 : 1; // blocks: unpacking favours small tiles
        if (backend_.matrix_pipe(w, tile, half_sums(w))) return static_cast<int>(kMatrixFirst + tile);
        if (M > 16) return 0;
        for (std::size_t i = 0; i < std::size(VulkanBackend::kFewRows); ++i)
            if (VulkanBackend::kFewRows[i] >= M) return backend_.few_rows_pipe(w, i) ? static_cast<int>(i + 1) : 0;
        return 0;
    }
    bool pipe_of(int choice, const QuantLinearWeight& w, std::size_t M, VkPipeline& pipe, LinDispatch& disp, bool& is_scaled,
                 bool& supports_out_bf16, bool& needs_q8) const noexcept {
        if (choice >= static_cast<int>(kMatrixFirst)) {
            const bool unpacked = choice >= static_cast<int>(kUnpackFirst);
            const std::size_t tile = static_cast<std::size_t>(choice) - (unpacked ? kUnpackFirst : kMatrixFirst);
            if (const VkPipeline p = backend_.matrix_pipe(w, tile, half_sums(w), unpacked); p) {
                pipe = p;
                disp = static_cast<LinDispatch>(static_cast<std::size_t>(LinDispatch::Matrix0) + tile);
                is_scaled = needs_q8 = false;
                supports_out_bf16 = true;
                return true;
            }
        } else if (choice > 0) {
            if (const VkPipeline p = backend_.few_rows_pipe(w, static_cast<std::size_t>(choice - 1)); p) {
                pipe = p;
                disp = static_cast<LinDispatch>(static_cast<int>(LinDispatch::FewRows1) + choice - 1);
                is_scaled = false;
                supports_out_bf16 = true;
                needs_q8 = w.format == WeightFormat::GGUF_Q8_0 || w.format == WeightFormat::GGUF_Q4_0;
                return true;
            }
        }
        return backend_.select_linear_pipe(w, M, w.cols, pipe, disp, is_scaled, supports_out_bf16, needs_q8);
    }
    bool select_pipe(const QuantLinearWeight& w, std::size_t M, VkPipeline& pipe, LinDispatch& disp, bool& is_scaled, bool& supports_out_bf16,
                     bool& needs_q8) const noexcept {
        return pipe_of(kernel_choice(w, M), w, M, pipe, disp, is_scaled, supports_out_bf16, needs_q8);
    }

    bool unpacks_first(const QuantLinearWeight& w, std::size_t M) const noexcept { return kernel_choice(w, M) >= static_cast<int>(kUnpackFirst); }
    // Records drex_unpack_f16 and the wait for it
    void unpack_locked(const QuantLinearWeight& w, VkDescriptorSet ds) {
        const std::uint32_t blocks = static_cast<std::uint32_t>(w.rows * w.cols / 32);
        const VkQuantQ8PC pc{blocks, w.format == WeightFormat::GGUF_Q8_0 ? 1u : 0u};
        backend_.vk_.vkCmdBindPipeline(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pipe_unpack_f16_);
        backend_.vk_.vkCmdBindDescriptorSets(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pl_argmax_2_, 0, 1, &ds, 0, nullptr);
        backend_.vk_.vkCmdPushConstants(res_cmd_, backend_.pl_argmax_2_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        backend_.vk_.vkCmdDispatch(res_cmd_, (blocks + 63u) / 64u, 1, 1);
        const VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        backend_.vk_.vkCmdPipelineBarrier(res_cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    // The shader for activations in F16 that goes with the choice for w, 0 = it wants BF16
    VkPipeline half_input_pipe(const QuantLinearWeight& w, std::size_t M) const noexcept {
        const int choice = kernel_choice(w, M);
        if (M <= kMostFewRows || choice < static_cast<int>(kMatrixFirst) || !half_sums(w)) return 0;
        const bool unpacked = choice >= static_cast<int>(kUnpackFirst);
        return backend_.matrix_half_input_pipe(w, static_cast<std::size_t>(choice) - (unpacked ? kUnpackFirst : kMatrixFirst), unpacked);
    }

    struct TrialWeight { const QuantLinearWeight* w; VkDescriptorSet bf16, f32, q8_bf16, q8_f32, unpack = 0, product = 0; };
    // Seconds for one pass over `weights` (all of one shape) with M rows; negative = not possible
    double time_kernel_locked(std::span<const TrialWeight> weights, std::size_t M, int choice, int repeat) {
        VkPipeline pipe = 0; LinDispatch disp = LinDispatch::Tile16x16;
        bool is_scaled = false, out_bf16 = false, needs_q8 = false;
        if (!pipe_of(choice, *weights[0].w, M, pipe, disp, is_scaled, out_bf16, needs_q8) || is_scaled || !begin_locked()) return -1.0;
        for (int r = 0; r < repeat; ++r)
            for (const TrialWeight& t : weights) {
                const bool unpacked = choice >= static_cast<int>(kUnpackFirst);
                if (unpacked && t.unpack) unpack_locked(*t.w, t.unpack);
                const VkDescriptorSet ds = unpacked ? t.product : needs_q8 ? (out_bf16 ? t.q8_bf16 : t.q8_f32) : (out_bf16 ? t.bf16 : t.f32);
                const VkLinearPC pc{static_cast<std::uint32_t>(M), static_cast<std::uint32_t>(t.w->rows), static_cast<std::uint32_t>(t.w->cols), 0u, 0, out_bf16 ? 1 : 0};
                backend_.vk_.vkCmdBindPipeline(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                backend_.vk_.vkCmdBindDescriptorSets(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pl_4_, 0, 1, &ds, 0, nullptr);
                backend_.vk_.vkCmdPushConstants(res_cmd_, backend_.pl_4_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                backend_.dispatch_linear_grid(res_cmd_, disp, t.w->rows, M);
                const VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
                backend_.vk_.vkCmdPipelineBarrier(res_cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            }
        backend_.vk_.vkEndCommandBuffer(res_cmd_);
        const auto t0 = std::chrono::steady_clock::now();
        if (!submit_locked()) return -1.0;
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / repeat;
    }

    // Times the kernels of every shape of the layers (or of the output layer) for the bucket of M, once. Scratch must hold that many rows.
    void choose_kernels_locked(std::size_t M, bool head) {
        const std::size_t bucket = row_bucket(M);
        if ((head ? !has_lm_head_ : layers_.empty()) || !chosen_.insert(bucket * 2 + (head ? 1 : 0)).second) return;
        std::map<std::uint64_t, std::vector<TrialWeight>> shapes;
        const auto add = [&](const QuantLinearWeight& w, VkDescriptorSet bf, VkDescriptorSet f, VkDescriptorSet qb, VkDescriptorSet qf, VkDescriptorSet unpack = 0, VkDescriptorSet product = 0) {
            if (auto& v = shapes[shape_key(w, bucket)]; v.size() < (bucket > kMostFewRows ? 2u : 6u)) v.push_back({&w, bf, f, qb, qf, unpack, product});
        };
        if (head) add(lm_head_meta_, ds_lm_head_bf16_, ds_lm_head_f32_, ds_lm_head_q8_bf16_, ds_lm_head_q8_f32_);
        else for (std::size_t i = 0; i < layers_.size(); ++i) {
            const auto& l = layers_[i]; const auto& d = layer_dsets_[i];
            add(l.q_meta, d.wq_bf16, d.wq_f32, d.wq_q8_bf16, d.wq_q8_f32, d.unpack[0], d.product[0]);
            add(l.k_meta, d.wk_bf16, d.wk_f32, d.wk_q8_bf16, d.wk_q8_f32, d.unpack[1], d.product[1]);
            add(l.v_meta, d.wv_bf16, d.wv_f32, d.wv_q8_bf16, d.wv_q8_f32, d.unpack[2], d.product[2]);
            add(l.o_meta, d.wo_bf16, d.wo_f32, d.wo_q8_bf16, d.wo_q8_f32, d.unpack[3], d.product[3]);
            add(l.gate_meta, d.w_gate_bf16, d.w_gate_f32, d.w_gate_q8_bf16, d.w_gate_q8_f32, d.unpack[4], d.product[4]);
            add(l.up_meta, d.w_up_bf16, d.w_up_f32, d.w_up_q8_bf16, d.w_up_q8_f32, d.unpack[5], d.product[5]);
            add(l.down_meta, d.w_down_bf16, d.w_down_f32, d.w_down_q8_bf16, d.w_down_q8_f32, d.unpack[6], d.product[6]);
        }
        for (const auto& [key, weights] : shapes) {
            const QuantLinearWeight& w = *weights[0].w;
            const std::string id = "vulkan." + std::to_string(backend_.caps_.device_index) + "." + std::to_string(static_cast<int>(w.format)) + "." +
                                   std::to_string(w.rows) + "." + std::to_string(w.cols) + "." + std::to_string(bucket) + (half_sums(w) ? ".half" : "") + (copied(w) ? ".copy" : "");
            std::vector<int> cands{0};
            for (std::size_t i = 0; bucket <= kMostFewRows && i < std::size(VulkanBackend::kFewRows); ++i)
                if (backend_.few_rows_pipe(w, i) && (VulkanBackend::kFewRows[i] == 1) == (bucket == 1) && (i < 2 || VulkanBackend::kFewRows[i - 1] < bucket))
                    cands.push_back(static_cast<int>(kFewFirst + i));
            for (std::size_t i = 0; bucket > 1 && i < std::size(VulkanBackend::kMatrixTiles); ++i) // neither mostly empty tiles nor tiny ones for long prompts
                if (VulkanBackend::kMatrixTiles[i].rows <= std::max<std::size_t>(16, bucket) && VulkanBackend::kMatrixTiles[i].rows * 16 >= bucket && backend_.matrix_pipe(w, i, bucket > kMostFewRows && half_sums(w))) cands.push_back(static_cast<int>(kMatrixFirst + i));
            const bool copy = copied(w);
            for (std::size_t i = 0; bucket >= (copy ? 32 : 2 * kMostFewRows) && weights[0].product && i < std::size(VulkanBackend::kMatrixTiles); ++i)
                if (VulkanBackend::kMatrixTiles[i].rows >= (copy ? 16 : 64) && VulkanBackend::kMatrixTiles[i].rows * 16 >= bucket && VulkanBackend::kMatrixTiles[i].rows <= bucket && backend_.matrix_pipe(w, i, bucket > kMostFewRows && half_sums(w), true)) cands.push_back(static_cast<int>(kUnpackFirst + i));
            if (cands.size() == 1 || !search_) continue;
            if (const int stored = search_->lookup(id); std::find(cands.begin(), cands.end(), stored) != cands.end()) { kernels_[key] = stored; forget_recorded_locked(); continue; }
            if (!search_->can_tune()) { chosen_.erase(bucket * 2 + (head ? 1 : 0)); return; }
            // Long enough for the clock of the host, then in turns
            const std::size_t rows = std::min(bucket, head ? verify_cap_ : tok_cap_);
            const double once = std::max(1e-6, time_kernel_locked(weights, rows, cands.back(), 1));
            const int repeat = std::clamp(static_cast<int>(1.5e-3 / once), 1, 32);
            std::vector<double> total(cands.size(), 0.0);
            for (int round = 0; round < 4; ++round)
                for (std::size_t i = 0; i < cands.size(); ++i) {
                    const double s = time_kernel_locked(weights, rows, cands[i], repeat);
                    ++search_->trials;
                    if (s < 0.0) total[i] = 1e9;
                    else if (round > 0) total[i] += s; // the first round wakes the GPU up
                }
            const std::size_t best = static_cast<std::size_t>(std::min_element(total.begin(), total.end()) - total.begin());
            kernels_[key] = search_->choices[id] = cands[best];
            forget_recorded_locked(); // steps of this many rows may have been recorded with the rule of thumb
            if (std::getenv("DREX_VULKAN_TUNE_LOG")) {
                std::fprintf(stderr, "[DREX Vulkan Tune] %3zu rows, format %d, %6zu x %5zu:", bucket, static_cast<int>(w.format), w.rows, w.cols);
                for (std::size_t i = 0; i < cands.size(); ++i) std::fprintf(stderr, "  %s%zu %.0f us%s", cands[i] == 0 ? "old" : cands[i] < static_cast<int>(kMatrixFirst) ? "few" : cands[i] < static_cast<int>(kUnpackFirst) ? "matrix" : "unpack",
                                                                            cands[i] == 0 ? 0 : cands[i] < static_cast<int>(kMatrixFirst) ? VulkanBackend::kFewRows[cands[i] - 1] : 1000 * VulkanBackend::kMatrixTiles[(cands[i] - kMatrixFirst) % std::size(VulkanBackend::kMatrixTiles)].rows + VulkanBackend::kMatrixTiles[(cands[i] - kMatrixFirst) % std::size(VulkanBackend::kMatrixTiles)].outputs,
                                                                            1e6 * total[i] / 3 / static_cast<double>(weights.size()), i == best ? "*" : "");
                std::fprintf(stderr, "\n");
            }
        }
    }

    std::size_t slot_bytes() const noexcept { return desc_layers_ * desc_nkv_ * desc_max_ * desc_hd_ * sizeof(bf16); } // of keys, and again of values

    // Tokens that one submission takes. Windows resets a GPU that works on one for two seconds, and the desktop stutters long before that, so
    // it follows the measured speed: a sixth of a second, at most 1024 tokens. Small pieces are slow, because they do not fill a large GPU. Until
    // a step was measured, the size of the model decides.
    std::size_t step_tokens() const noexcept {
        if (tokens_per_s_ > 0.0) return std::clamp<std::size_t>(static_cast<std::size_t>(tokens_per_s_ / 6.0) / 256 * 256, 256, 1024);
        const double lin_flops_per_tok = 2.0 * static_cast<double>(desc_layers_) * (
            static_cast<double>(desc_H_) * static_cast<double>(desc_nh_ + 2 * desc_nkv_) * static_cast<double>(desc_hd_) +
            static_cast<double>(desc_H_) * static_cast<double>(desc_H_) +
            3.0 * static_cast<double>(desc_H_) * static_cast<double>(desc_I_));
        const auto n = static_cast<std::size_t>(750e9 / std::max(1.0, lin_flops_per_tok));
        return std::clamp<std::size_t>((n / 64) * 64, 256, 1024);
    }

    bool make_desc_pool_locked(std::size_t slots) {
        forget_recorded_locked();
        if (res_desc_pool_) backend_.vk_.vkDestroyDescriptorPool(backend_.dev_, res_desc_pool_, nullptr);
        res_desc_pool_ = 0;
        const std::uint32_t max_sets = std::max<std::uint32_t>(1024u, static_cast<std::uint32_t>(desc_layers_ * (58 + 2 * slots) + 48));
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, max_sets * 8u};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, max_sets, 1, &dps};
        return backend_.vk_.vkCreateDescriptorPool(backend_.dev_, &dpci, nullptr, &res_desc_pool_) == VK_SUCCESS;
    }

    // Another number of sequences; what the cache held is lost
    bool resize_kv_locked(std::size_t sequences) {
        free_scratch_locked(); // its descriptor sets name the old buffers
        const std::size_t before = desc_B_max_;
        for (const std::size_t n : {sequences, before}) {
            backend_.free_buf(d_k_cache_);
            backend_.free_buf(d_v_cache_);
            d_k_cache_ = backend_.alloc_buf(n * slot_bytes(), false);
            d_v_cache_ = backend_.alloc_buf(n * slot_bytes(), false);
            if (d_k_cache_.mapped && d_v_cache_.mapped) { desc_B_max_ = n; return n == sequences; }
        }
        return false;
    }

    bool begin_locked(bool once = true) {
        if (backend_.vk_.vkResetCommandBuffer(res_cmd_, 0) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, once ? VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT : 0u, nullptr};
        return backend_.vk_.vkBeginCommandBuffer(res_cmd_, &cbbi) == VK_SUCCESS;
    }

    // ---- Recorded steps ----
    // Recording a step costs the CPU more than half a millisecond, for every token. The commands of two steps with the same shape are the same,
    // because everything that depends on the position is in the table of the step (d_meta_u32_). So they are kept and submitted again.
    // They name descriptor sets and pipelines: forget them when those change.
    struct Recorded { VkCommandBuffer cmd = nullptr; std::uint64_t ops = 0, rows = 0; const void* readable = nullptr; };
    static constexpr std::size_t kMostRecorded = 64;
    std::map<std::vector<std::uint32_t>, Recorded> recorded_;
    void forget_recorded_locked() noexcept {
        for (auto& [key, r] : recorded_)
            if (r.cmd) backend_.vk_.vkFreeCommandBuffers(backend_.dev_, backend_.cmd_pool_, 1, &r.cmd);
        recorded_.clear();
    }
    VkCommandBuffer new_command_buffer_locked() {
        VkCommandBuffer cmd = nullptr;
        const VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, backend_.cmd_pool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        return backend_.vk_.vkAllocateCommandBuffers(backend_.dev_, &info, &cmd) == VK_SUCCESS ? cmd : nullptr;
    }

    bool submit_locked(bool watch = false) {
        if (backend_.vk_.vkResetFences(backend_.dev_, 1, &res_fence_) != VK_SUCCESS) return false;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &res_cmd_, 0, nullptr};
        if (backend_.vk_.vkQueueSubmit(backend_.queue_, 1, &si, res_fence_) != VK_SUCCESS) return false;
        // Short steps, which are single tokens: look at the fence again and again instead of sleeping, because the system takes a while to wake a
        // thread (4 to 5% of a token on a laptop with an RTX 5050). Not for prompts and not for
        // integrated GPUs: there the busy core only takes power from the GPU.
        const auto give_up = std::chrono::steady_clock::now() + std::chrono::milliseconds(30);
        for (int i = 1; watch; ++i) {
            const VkResult r = backend_.vk_.vkWaitForFences(backend_.dev_, 1, &res_fence_, 1, 0);
            if (r == VK_SUCCESS) return true;
            if (r < 0) return false;
            if (i % 16 == 0 && std::chrono::steady_clock::now() > give_up) break;
            std::this_thread::yield();
        }
        return backend_.vk_.vkWaitForFences(backend_.dev_, 1, &res_fence_, 1, UINT64_MAX) == VK_SUCCESS;
    }

    struct SlotDescSets { VkDescriptorSet rope_kv = 0, flash_gqa = 0; };

    struct LayerDescSets {
        VkDescriptorSet rmsnorm_in = 0;
        VkDescriptorSet wq_f32 = 0, wq_bf16 = 0, wq_q8_f32 = 0, wq_q8_bf16 = 0;
        VkDescriptorSet wk_f32 = 0, wk_bf16 = 0, wk_q8_f32 = 0, wk_q8_bf16 = 0;
        VkDescriptorSet wv_f32 = 0, wv_bf16 = 0, wv_q8_f32 = 0, wv_q8_bf16 = 0;
        VkDescriptorSet rope_kv = 0;
        VkDescriptorSet flash_gqa = 0;
        VkDescriptorSet wo_f32 = 0, wo_bf16 = 0, wo_q8_f32 = 0, wo_q8_bf16 = 0;
        VkDescriptorSet rmsnorm_ffn = 0, rmsnorm_post_attn = 0, rmsnorm_pre_ffn = 0;
        VkDescriptorSet w_gate_f32 = 0, w_gate_bf16 = 0, w_gate_q8_f32 = 0, w_gate_q8_bf16 = 0;
        VkDescriptorSet w_up_f32 = 0, w_up_bf16 = 0, w_up_q8_f32 = 0, w_up_q8_bf16 = 0;
        VkDescriptorSet swiglu = 0;
        VkDescriptorSet w_down_f32 = 0, w_down_bf16 = 0, w_down_q8_f32 = 0, w_down_q8_bf16 = 0;
        VkDescriptorSet res_add = 0, rmsnorm_post_ffn = 0, res_add_post_ffn = 0;
        VkDescriptorSet res_add_next_norm = 0; // the end of this layer and the first norm of the next one in one pass; 0 for the last layer
        // Weights that are unpacked first: q, k, v, o, gate, up, down -> d_unpacked_, and the products with them
        VkDescriptorSet unpack[7] = {}, product[7] = {};
    };

    bool rebuild_desc_sets_locked() {
        if (!res_desc_pool_) return false;
        forget_recorded_locked();
        if (backend_.vk_.vkResetDescriptorPool(backend_.dev_, res_desc_pool_, 0) != VK_SUCCESS) return false;

        auto alloc_update = [&](VkDescriptorSetLayout dsl, const VkBufAlloc* bufs, int n) -> VkDescriptorSet {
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

        auto mk2 = [&](const VkBufAlloc& b0, const VkBufAlloc& b1) {
            VkBufAlloc b[2] = {b0, b1};
            return alloc_update(backend_.dsl_2_, b, 2);
        };
        auto mk4 = [&](const VkBufAlloc& b0, const VkBufAlloc& b1, const VkBufAlloc& b2, const VkBufAlloc& b3) {
            VkBufAlloc b[4] = {b0, b1, b2, b3};
            return alloc_update(backend_.dsl_4_, b, 4);
        };

        layer_dsets_.resize(desc_layers_);
        for (std::size_t li = 0; li < desc_layers_; ++li) {
            const auto& l = layers_[li];
            auto& ds = layer_dsets_[li];
            ds.rmsnorm_in  = mk4(d_dummy_, d_hidden_, l.attn_norm, d_normed_);
            ds.wq_f32      = mk4(d_normed_, l.wq, l.bq, d_tmp_f32_);
            ds.wq_bf16     = mk4(d_normed_, l.wq, l.bq, d_q_);
            ds.wq_q8_f32   = mk4(d_xq8_,    l.wq, l.bq, d_tmp_f32_);
            ds.wq_q8_bf16  = mk4(d_xq8_,    l.wq, l.bq, d_q_);
            ds.wk_f32      = mk4(d_normed_, l.wk, l.bk, d_tmp_f32_);
            ds.wk_bf16     = mk4(d_normed_, l.wk, l.bk, d_k_);
            ds.wk_q8_f32   = mk4(d_xq8_,    l.wk, l.bk, d_tmp_f32_);
            ds.wk_q8_bf16  = mk4(d_xq8_,    l.wk, l.bk, d_k_);
            ds.wv_f32      = mk4(d_normed_, l.wv, l.bv, d_tmp_f32_);
            ds.wv_bf16     = mk4(d_normed_, l.wv, l.bv, d_v_);
            ds.wv_q8_f32   = mk4(d_xq8_,    l.wv, l.bv, d_tmp_f32_);
            ds.wv_q8_bf16  = mk4(d_xq8_,    l.wv, l.bv, d_v_);
            {
                const VkBufAlloc& layer_rope = (l.sliding_window > 0u && d_rope_local_tbl_.buf) ? d_rope_local_tbl_ : d_rope_tbl_;
                VkBufAlloc b[8] = {d_q_, d_k_, d_v_, d_k_cache_, d_v_cache_, l.qk_norm, layer_rope, d_meta_u32_};
                ds.rope_kv = alloc_update(backend_.dsl_8_, b, 8);
            }
            {
                VkBufAlloc b[8] = {d_q_, d_k_cache_, d_v_cache_, d_attn_, d_meta_u32_, d_dummy_, d_dummy_, d_dummy_};
                ds.flash_gqa = alloc_update(backend_.dsl_8_, b, 8);
            }
            ds.wo_f32         = mk4(d_attn_,   l.wo,     d_dummy_,    d_tmp_f32_);
            ds.wo_bf16        = mk4(d_attn_,   l.wo,     d_dummy_,    d_delta_);
            ds.wo_q8_f32      = mk4(d_xq8_,    l.wo,     d_dummy_,    d_tmp_f32_);
            ds.wo_q8_bf16     = mk4(d_xq8_,    l.wo,     d_dummy_,    d_delta_);
            ds.rmsnorm_ffn    = mk4(d_hidden_, d_delta_, l.ffn_norm,  d_normed_);
            if (l.has_pre_ffn_norm) {
                ds.rmsnorm_post_attn = mk4(d_dummy_,  d_delta_,   l.ffn_norm,     d_tmp_f32_);
                ds.rmsnorm_pre_ffn   = mk4(d_hidden_, d_tmp_f32_, l.pre_ffn_norm, d_normed_);
            }
            ds.w_gate_f32     = mk4(d_normed_, l.w_gate, d_dummy_,    d_tmp_f32_);
            ds.w_gate_bf16    = mk4(d_normed_, l.w_gate, d_dummy_,    d_gate_);
            ds.w_gate_q8_f32  = mk4(d_xq8_,    l.w_gate, d_dummy_,    d_tmp_f32_);
            ds.w_gate_q8_bf16 = mk4(d_xq8_,    l.w_gate, d_dummy_,    d_gate_);
            ds.w_up_f32       = mk4(d_normed_, l.w_up,   d_dummy_,    d_tmp_f32_);
            ds.w_up_bf16      = mk4(d_normed_, l.w_up,   d_dummy_,    d_up_);
            ds.w_up_q8_f32    = mk4(d_xq8_,    l.w_up,   d_dummy_,    d_tmp_f32_);
            ds.w_up_q8_bf16   = mk4(d_xq8_,    l.w_up,   d_dummy_,    d_up_);
            if (d_unpacked_.buf || !copies_.empty()) {
                const VkBufAlloc* from[7] = {&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down};
                const VkBufAlloc* in[7]   = {&d_normed_, &d_normed_, &d_normed_, &d_attn_, &d_normed_, &d_normed_, &d_gate_};
                const VkBufAlloc* add[7]  = {&l.bq, &l.bk, &l.bv, &d_dummy_, &d_dummy_, &d_dummy_, &d_dummy_};
                const VkBufAlloc* to[7]   = {&d_q_, &d_k_, &d_v_, &d_delta_, &d_gate_, &d_up_, &d_delta_};
                const QuantLinearWeight* w[7] = {&l.q_meta, &l.k_meta, &l.v_meta, &l.o_meta, &l.gate_meta, &l.up_meta, &l.down_meta};
                for (int i = 0; i < 7; ++i) {
                    const auto copy = copies_.find(w[i]);
                    if (copy == copies_.end() && (!d_unpacked_.buf || !unpacks(*w[i]))) continue;
                    if (copy == copies_.end() && !(ds.unpack[i] = mk2(*from[i], d_unpacked_))) return false;
                    if (!(ds.product[i] = mk4(*in[i], copy == copies_.end() ? d_unpacked_ : copy->second, *add[i], *to[i]))) return false;
                }
            }
            ds.swiglu         = mk4(d_gate_,   d_up_,    d_dummy_,    d_dummy_);
            ds.w_down_f32     = mk4(d_gate_,   l.w_down, d_dummy_,    d_tmp_f32_);
            ds.w_down_bf16    = mk4(d_gate_,   l.w_down, d_dummy_,    d_delta_);
            ds.w_down_q8_f32  = mk4(d_xq8_,    l.w_down, d_dummy_,    d_tmp_f32_);
            ds.w_down_q8_bf16 = mk4(d_xq8_,    l.w_down, d_dummy_,    d_delta_);
            ds.res_add        = mk4(d_hidden_, d_delta_, d_dummy_,    d_dummy_);
            if (li + 1 < layers_.size() && !(ds.res_add_next_norm = mk4(d_hidden_, l.has_post_ffn_norm ? d_tmp_f32_ : d_delta_, layers_[li + 1].attn_norm, d_normed_))) return false;
            if (l.has_post_ffn_norm) {
                ds.rmsnorm_post_ffn = mk4(d_dummy_,  d_delta_,   l.post_ffn_norm, d_tmp_f32_);
                ds.res_add_post_ffn = mk4(d_hidden_, d_tmp_f32_, d_dummy_,        d_dummy_);
            }
            if (!ds.rmsnorm_in || !ds.wq_f32 || !ds.wq_bf16 || !ds.wq_q8_f32 || !ds.wq_q8_bf16 ||
                !ds.wk_f32 || !ds.wk_bf16 || !ds.wk_q8_f32 || !ds.wk_q8_bf16 ||
                !ds.wv_f32 || !ds.wv_bf16 || !ds.wv_q8_f32 || !ds.wv_q8_bf16 ||
                !ds.rope_kv || !ds.flash_gqa ||
                !ds.wo_f32 || !ds.wo_bf16 || !ds.wo_q8_f32 || !ds.wo_q8_bf16 ||
                !ds.rmsnorm_ffn ||
                (l.has_pre_ffn_norm && (!ds.rmsnorm_post_attn || !ds.rmsnorm_pre_ffn)) ||
                !ds.w_gate_f32 || !ds.w_gate_bf16 || !ds.w_gate_q8_f32 || !ds.w_gate_q8_bf16 ||
                !ds.w_up_f32 || !ds.w_up_bf16 || !ds.w_up_q8_f32 || !ds.w_up_q8_bf16 ||
                !ds.swiglu ||
                !ds.w_down_f32 || !ds.w_down_bf16 || !ds.w_down_q8_f32 || !ds.w_down_q8_bf16 ||
                !ds.res_add ||
                (l.has_post_ffn_norm && (!ds.rmsnorm_post_ffn || !ds.res_add_post_ffn))) {
                return false;
            }
        }

        // A step of one sequence runs as a batch of one on its own part of the cache, which the faster prompt shaders need
        slot_dsets_.clear();
        if (num_slots_ > 0 && slot_bytes() % 256 == 0) { // no device asks for more than 256 aligned bytes
            slot_dsets_.resize(num_slots_ * desc_layers_);
            for (std::size_t i = 0; i < slot_dsets_.size(); ++i) {
                const std::size_t li = i % desc_layers_;
                const VkDeviceSize at = static_cast<VkDeviceSize>(i / desc_layers_ * slot_bytes());
                VkBufAlloc rope[8] = {d_q_, d_k_, d_v_, d_k_cache_, d_v_cache_, layers_[li].qk_norm,
                                      layers_[li].sliding_window > 0u && d_rope_local_tbl_.buf ? d_rope_local_tbl_ : d_rope_tbl_, d_meta_u32_};
                VkBufAlloc attn[8] = {d_q_, d_k_cache_, d_v_cache_, d_attn_, d_meta_u32_, d_dummy_, d_dummy_, d_dummy_};
                auto& ds = slot_dsets_[i];
                ds.rope_kv   = alloc_update(backend_.dsl_8_, rope, 8);
                ds.flash_gqa = alloc_update(backend_.dsl_8_, attn, 8);
                if (!ds.rope_kv || !ds.flash_gqa) return false;
                const VkDescriptorBufferInfo keys{d_k_cache_.buf, at, static_cast<VkDeviceSize>(slot_bytes())}, values{d_v_cache_.buf, at, static_cast<VkDeviceSize>(slot_bytes())};
                const auto part = [](VkDescriptorSet set, std::uint32_t binding, const VkDescriptorBufferInfo& info) {
                    return VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, binding, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &info, nullptr};
                };
                const VkWriteDescriptorSet w[] = {part(ds.rope_kv, 3, keys), part(ds.rope_kv, 4, values), part(ds.flash_gqa, 1, keys), part(ds.flash_gqa, 2, values)};
                backend_.vk_.vkUpdateDescriptorSets(backend_.dev_, 4, w, 0, nullptr);
            }
        }

        ds_quant_normed_ = mk2(d_normed_, d_xq8_);
        ds_quant_attn_   = mk2(d_attn_,   d_xq8_);
        ds_quant_gate_   = mk2(d_gate_,   d_xq8_);
        ds_overflow_     = mk2(d_hidden_, d_overflow_);
        if (!ds_overflow_) return false;
        ds_cvt_q_        = mk4(d_dummy_, d_tmp_f32_, d_dummy_, d_q_);
        ds_cvt_k_        = mk4(d_dummy_, d_tmp_f32_, d_dummy_, d_k_);
        ds_cvt_v_        = mk4(d_dummy_, d_tmp_f32_, d_dummy_, d_v_);
        ds_cvt_delta_    = mk4(d_dummy_, d_tmp_f32_, d_dummy_, d_delta_);
        ds_cvt_gate_     = mk4(d_dummy_, d_tmp_f32_, d_dummy_, d_gate_);
        ds_cvt_up_       = mk4(d_dummy_, d_tmp_f32_, d_dummy_, d_up_);
        if (!ds_quant_normed_ || !ds_quant_attn_ || !ds_quant_gate_ ||
            !ds_cvt_q_ || !ds_cvt_k_ || !ds_cvt_v_ || !ds_cvt_delta_ || !ds_cvt_gate_ || !ds_cvt_up_) {
            return false;
        }

        if (has_lm_head_) {
            ds_gather_last_       = mk4(d_dummy_, d_hidden_, d_last_idx_, d_gather_);
            ds_final_norm_gather_ = mk4(d_dummy_, d_gather_, d_final_norm_, d_normed_);
            ds_final_norm_all_    = mk4(d_dummy_, d_hidden_, d_final_norm_, d_normed_);
            ds_lm_head_f32_       = mk4(d_normed_, d_lm_head_, d_dummy_, d_tmp_f32_);
            ds_lm_head_bf16_      = mk4(d_normed_, d_lm_head_, d_dummy_, d_logits_);
            ds_lm_head_q8_f32_    = mk4(d_xq8_,    d_lm_head_, d_dummy_, d_tmp_f32_);
            ds_lm_head_q8_bf16_   = mk4(d_xq8_,    d_lm_head_, d_dummy_, d_logits_);
            ds_cvt_logits_        = mk4(d_dummy_, d_tmp_f32_, d_dummy_, d_logits_);
            ds_argmax_            = mk2(d_logits_, d_argmax_);
            if (!ds_gather_last_ || !ds_final_norm_gather_ || !ds_final_norm_all_ ||
                !ds_lm_head_f32_ || !ds_lm_head_bf16_ || !ds_lm_head_q8_f32_ || !ds_lm_head_q8_bf16_ ||
                !ds_cvt_logits_ || !ds_argmax_) {
                return false;
            }
        }
        return true;
    }

    bool ensure_scratch_locked(std::size_t max_tok, std::size_t max_b, std::size_t min_logits_tok = 0) {
        if (min_logits_tok == 0) min_logits_tok = max_b;
        if (max_tok <= tok_cap_ && max_b <= b_cap_ && min_logits_tok <= verify_cap_ && d_hidden_.buf) return true;
        max_tok        = std::max(max_tok, tok_cap_);
        max_b          = std::max(max_b, b_cap_);
        min_logits_tok = std::max({min_logits_tok, max_b, verify_cap_});
        free_scratch_locked();

        const std::size_t max_layer_cols = std::max({desc_H_, desc_I_, desc_nh_ * desc_hd_});
        const std::size_t max_q8_blks = (max_layer_cols + 31u) / 32u;
        const std::size_t tmp_elems = has_lm_head_
            ? std::max(max_tok * max_layer_cols, min_logits_tok * desc_V_)
            : (max_tok * max_layer_cols);

        // Every layer reads and writes these: on a graphics card they belong into its own memory, not behind the bus. What the CPU wants to
        // read is copied to d_host_ at the end of a step, because reading video memory from the CPU is slow.
        const bool shared = backend_.caps_.is_uma;
        d_hidden_   = backend_.alloc_buf(max_tok * desc_H_ * sizeof(bf16), shared);
        if (!shared) d_host_ = backend_.alloc_buf(std::max(max_tok * desc_H_ * sizeof(bf16), (has_lm_head_ ? min_logits_tok * desc_V_ : 0) * sizeof(float)), true);
        d_normed_   = backend_.alloc_buf(max_tok * desc_H_ * sizeof(bf16), false);
        d_xq8_      = backend_.alloc_buf(max_tok * max_q8_blks * 36u, false);
        d_delta_    = backend_.alloc_buf(max_tok * desc_H_ * sizeof(bf16), false);
        d_q_        = backend_.alloc_buf(max_tok * desc_nh_ * desc_hd_ * sizeof(bf16), false);
        d_k_        = backend_.alloc_buf(max_tok * desc_nkv_ * desc_hd_ * sizeof(bf16), false);
        d_v_        = backend_.alloc_buf(max_tok * desc_nkv_ * desc_hd_ * sizeof(bf16), false);
        d_attn_     = backend_.alloc_buf(max_tok * desc_nh_ * desc_hd_ * sizeof(bf16), false);
        d_gate_     = backend_.alloc_buf(max_tok * desc_I_ * sizeof(bf16), false);
        d_up_       = backend_.alloc_buf(max_tok * desc_I_ * sizeof(bf16), false);
        if (std::size_t largest = 0; backend_.has_coopmat_ && max_tok > kMostFewRows) {
            for (const auto& l : layers_)
                for (const QuantLinearWeight* w : {&l.q_meta, &l.k_meta, &l.v_meta, &l.o_meta, &l.gate_meta, &l.up_meta, &l.down_meta})
                    if (unpacks(*w) && !copied(*w)) largest = std::max(largest, w->rows * w->cols * sizeof(std::uint16_t));
            if (largest > 0) d_unpacked_ = backend_.alloc_buf(largest, false); // without it the weights are unpacked in the tiles
        }
        d_gather_   = backend_.alloc_buf(min_logits_tok * desc_H_ * sizeof(bf16), false);
        d_tmp_f32_  = backend_.alloc_buf(tmp_elems * sizeof(float), shared);
        d_meta_u32_ = backend_.alloc_buf(max_b * 3 * sizeof(std::uint32_t), shared);
        d_last_idx_ = backend_.alloc_buf(min_logits_tok * sizeof(std::uint32_t), shared);
        d_overflow_ = backend_.alloc_buf(sizeof(std::uint32_t), true);
        if (has_lm_head_) {
            d_logits_ = backend_.alloc_buf(min_logits_tok * desc_V_ * sizeof(bf16), false);
            d_argmax_ = backend_.alloc_buf(min_logits_tok * sizeof(std::uint32_t), true);
        }
        bool ok = d_hidden_.buf && d_normed_.buf && d_xq8_.buf && d_delta_.buf && d_q_.buf && d_k_.buf &&
                  d_v_.buf && d_attn_.buf && d_gate_.buf && d_up_.buf && d_gather_.buf &&
                  (shared || d_host_.mapped) && d_tmp_f32_.buf && d_meta_u32_.buf && d_last_idx_.buf && d_overflow_.mapped &&
                  (!has_lm_head_ || (d_logits_.buf && d_argmax_.buf));
        if (!ok) { free_scratch_locked(); return false; }
        tok_cap_    = max_tok;
        b_cap_      = max_b;
        verify_cap_ = min_logits_tok;
        if (!rebuild_desc_sets_locked()) {
            free_scratch_locked();
            return false;
        }
        return true;
    }

    void free_scratch_locked() noexcept {
        if (backend_.dev_) forget_recorded_locked();
        backend_.free_buf(d_hidden_);
        backend_.free_buf(d_host_);
        backend_.free_buf(d_overflow_);
        backend_.free_buf(d_unpacked_);
        backend_.free_buf(d_normed_);
        backend_.free_buf(d_xq8_);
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
        tok_cap_    = 0;
        b_cap_      = 0;
        verify_cap_ = 0;
    }

    void destroy_locked() noexcept {
        if (backend_.dev_) {
            forget_recorded_locked();
            if (res_fence_)     { backend_.vk_.vkDestroyFence(backend_.dev_, res_fence_, nullptr); res_fence_ = 0; }
            if (res_cmd_)       { backend_.vk_.vkFreeCommandBuffers(backend_.dev_, backend_.cmd_pool_, 1, &res_cmd_); res_cmd_ = nullptr; }
            if (res_desc_pool_) { backend_.vk_.vkDestroyDescriptorPool(backend_.dev_, res_desc_pool_, nullptr); res_desc_pool_ = 0; }
        }
        free_scratch_locked();
        for (auto& l : layers_) {
            backend_.free_buf(l.attn_norm); backend_.free_buf(l.ffn_norm);
            backend_.free_buf(l.pre_ffn_norm); backend_.free_buf(l.post_ffn_norm);
            backend_.free_buf(l.wq); backend_.free_buf(l.wk); backend_.free_buf(l.wv); backend_.free_buf(l.wo);
            backend_.free_buf(l.bq); backend_.free_buf(l.bk); backend_.free_buf(l.bv);
            backend_.free_buf(l.qk_norm);
            backend_.free_buf(l.w_gate); backend_.free_buf(l.w_up); backend_.free_buf(l.w_down);
        }
        layers_.clear();
        drop_copies_locked();
        backend_.free_buf(d_final_norm_);
        backend_.free_buf(d_lm_head_);
        backend_.free_buf(d_k_cache_);
        backend_.free_buf(d_v_cache_);
        backend_.free_buf(d_kv_stage_);
        backend_.free_buf(d_rope_tbl_);
        backend_.free_buf(d_rope_local_tbl_);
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
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows, const SlotRun* run = nullptr)
    {
        bool again = false; // a sum left the range of F16: nothing was given out yet, and the same keys and values are written again
        auto st = run_once(hidden_in, hidden_out, seq_lens, past_lens, logits_out, tokens_out, verify_all, out_linear_ops, out_linear_rows, run, again);
        if (st && again) st = run_once(hidden_in, hidden_out, seq_lens, past_lens, logits_out, tokens_out, verify_all, out_linear_ops, out_linear_rows, run, again);
        return st;
    }

    Status run_once(
        const bf16* hidden_in, bf16* hidden_out,
        std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        float* logits_out, std::vector<std::size_t>* tokens_out, bool verify_all,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows, const SlotRun* run, bool& again)
    {
        if (!hidden_in || seq_lens.empty() || seq_lens.size() != past_lens.size()) {
            return fail(ErrorCode::InvalidArgument, "Invalid Vulkan resident forward args");
        }
        const bool alone = run && run->slots.size() == 1 && !slot_dsets_.empty();
        const std::size_t B = !run ? seq_lens.size() : alone ? 1 : num_slots_;
        if (B > desc_B_max_) {
            auto st = ensure_batch_capacity(B);
            if (!st) return st;
        }
        std::size_t total_tok = 0;
        for (std::size_t s : seq_lens) {
            if (s == 0) return fail(ErrorCode::InvalidArgument, "Empty seq_len in batch");
            total_tok += s;
        }

        // FLOP-aware chunked prefill for B=1 prevents Windows 2s WDDM TDR on long prompts (2048..8192)
        // and keeps peak transient activation buffers bounded.
        if (B == 1 && !verify_all && !run) {
            const std::size_t chunk_tok = step_tokens();
            if (total_tok > chunk_tok) {
                std::size_t off_tok = 0;
                std::uint64_t sum_ops = 0, sum_rows = 0;
                while (off_tok < total_tok) {
                    const std::size_t cur = std::min(chunk_tok, total_tok - off_tok);
                    const bool is_last = (off_tok + cur == total_tok);
                    std::size_t s1 = cur, p1 = past_lens[0] + off_tok;
                    std::uint64_t cops = 0, crows = 0;
                    auto st = run_impl(
                        hidden_in + off_tok * desc_H_,
                        hidden_out ? (hidden_out + off_tok * desc_H_) : nullptr,
                        std::span<const std::size_t>(&s1, 1),
                        std::span<const std::size_t>(&p1, 1),
                        is_last ? logits_out : nullptr,
                        is_last ? tokens_out : nullptr,
                        false, cops, crows);
                    if (!st) return st;
                    sum_ops += cops;
                    sum_rows += crows;
                    off_tok += cur;
                }
                out_linear_ops += sum_ops;
                out_linear_rows += sum_rows;
                return {};
            }
        }

        std::lock_guard<std::mutex> lk(backend_.mu_);
        const std::size_t n_out = run ? run->out_rows.size() : verify_all ? total_tok : B;
        if (!ensure_scratch_locked(total_tok, B, std::max<std::size_t>(1, n_out))) {
            return fail(ErrorCode::OutOfDeviceMemory, "Vulkan resident scratch expansion failed");
        }
        choose_kernels_locked(total_tok, false);
        if (n_out > 0) choose_kernels_locked(n_out, true);

        std::memcpy(d_hidden_.mapped, hidden_in, total_tok * desc_H_ * sizeof(bf16));
        auto* meta = static_cast<std::uint32_t*>(d_meta_u32_.mapped);
        auto* lidx = static_cast<std::uint32_t*>(d_last_idx_.mapped);
        std::uint32_t off = 0;
        if (run) std::fill(meta, meta + 3 * B, 0u);
        for (std::size_t i = 0; i < seq_lens.size(); ++i) {
            const std::size_t b = run && !alone ? run->slots[i] : i;
            meta[b]         = static_cast<std::uint32_t>(past_lens[i]);
            meta[B + b]     = off;
            meta[2 * B + b] = static_cast<std::uint32_t>(seq_lens[i]);
            off += static_cast<std::uint32_t>(seq_lens[i]);
            if (!run) lidx[i] = off - 1u;
        }
        for (std::size_t i = 0; run && i < n_out; ++i) lidx[i] = static_cast<std::uint32_t>(run->out_rows[i]);

        const bool guarded = total_tok > 64 && !overflowed_ && backend_.has_coopmat_ && backend_.pipe_all_finite_;
        auto* overflow = static_cast<volatile std::uint32_t*>(d_overflow_.mapped);
        *overflow = 0u;
        // The shape of this step
        std::vector<std::uint32_t> key{static_cast<std::uint32_t>(B), static_cast<std::uint32_t>(n_out),
                                       (hidden_out ? 1u : 0u) | (logits_out || (run && run->mapped_logits) ? 2u : 0u) | (tokens_out ? 4u : 0u) | (verify_all ? 8u : 0u) | (alone ? 16u : 0u) | (run ? 32u : 0u)};
        for (std::size_t i = 0; i < seq_lens.size(); ++i) {
            key.push_back(static_cast<std::uint32_t>(seq_lens[i]));
            if (run) key.push_back(static_cast<std::uint32_t>(run->slots[i]));
        }
        Recorded step;
        bool replay = false;
        if (const auto it = recorded_.find(key); it != recorded_.end()) { step = it->second; replay = true; }
        // Records into a command buffer of its own; res_cmd_ is what every helper writes to
        struct Swap {
            VkCommandBuffer& slot; VkCommandBuffer own;
            ~Swap() { slot = own; }
        } swap{res_cmd_, res_cmd_};
        if (!replay) {
            if (recorded_.size() >= kMostRecorded) forget_recorded_locked();
            step.cmd = new_command_buffer_locked();
            if (step.cmd) recorded_[key] = step; // owned by the cache from here on
        }
        if (step.cmd) res_cmd_ = step.cmd;
        if (!replay && !begin_locked(step.cmd == nullptr)) { forget_recorded_locked(); return fail(ErrorCode::InternalError, "Vulkan resident reset failed"); }
        if (!replay) {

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

        bool rec_ok = true;
        auto rec_rmsnorm = [&](VkDescriptorSet ds, std::size_t M, float eps, int zc, std::uint32_t mode) {
            if (!rec_ok || !ds) { rec_ok = false; return; }
            backend_.vk_.vkCmdBindPipeline(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pipe_res_rmsnorm_);
            backend_.vk_.vkCmdBindDescriptorSets(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pl_4_, 0, 1, &ds, 0, nullptr);
            VkResNormPC pc{static_cast<std::uint32_t>(M), static_cast<std::uint32_t>(desc_H_), eps, zc, mode};
            backend_.vk_.vkCmdPushConstants(res_cmd_, backend_.pl_4_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            backend_.vk_.vkCmdDispatch(res_cmd_, static_cast<std::uint32_t>(M), 1, 1);
            barrier();
        };

        auto rec_elem = [&](VkDescriptorSet ds, std::uint32_t n_items, std::uint32_t p1, std::uint32_t mode,
                            std::uint32_t gx, std::uint32_t gy = 1) {
            if (!rec_ok || !ds) { rec_ok = false; return; }
            backend_.vk_.vkCmdBindPipeline(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pipe_res_elemwise_);
            backend_.vk_.vkCmdBindDescriptorSets(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pl_elem_, 0, 1, &ds, 0, nullptr);
            VkResElemPC pc{n_items, p1, mode};
            backend_.vk_.vkCmdPushConstants(res_cmd_, backend_.pl_elem_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            backend_.vk_.vkCmdDispatch(res_cmd_, gx, gy, 1);
            barrier();
        };

        std::uint64_t ops = 0, rows = 0;
        auto op_needs_q8 = [&](const QuantLinearWeight& wmeta, std::size_t M) -> bool {
            VkPipeline pipe = 0; LinDispatch disp = LinDispatch::Tile16x16;
            bool is_scaled = false, supports_out_bf16 = false, needs_q8 = false;
            return select_pipe(wmeta, M, pipe, disp, is_scaled, supports_out_bf16, needs_q8) && needs_q8;
        };
        auto rec_quant_q8 = [&](VkDescriptorSet ds, std::size_t M, std::size_t K) {
            if (!rec_ok || !ds || !backend_.pipe_quant_q8_1_) { rec_ok = false; return; }
            backend_.vk_.vkCmdBindPipeline(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pipe_quant_q8_1_);
            backend_.vk_.vkCmdBindDescriptorSets(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pl_argmax_2_, 0, 1, &ds, 0, nullptr);
            VkQuantQ8PC pc{static_cast<std::uint32_t>(M), static_cast<std::uint32_t>(K)};
            backend_.vk_.vkCmdPushConstants(res_cmd_, backend_.pl_argmax_2_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            const std::uint32_t nb = static_cast<std::uint32_t>((K + 31u) / 32u);
            const std::uint32_t total_blks = static_cast<std::uint32_t>(M) * nb;
            backend_.vk_.vkCmdDispatch(res_cmd_, (total_blks + 15u) / 16u, 1, 1);
            barrier();
        };
        auto rec_linear = [&](const QuantLinearWeight& wmeta, const VkBufAlloc& bias,
                              VkDescriptorSet ds_bf16, VkDescriptorSet ds_f32,
                              VkDescriptorSet ds_q8_bf16, VkDescriptorSet ds_q8_f32,
                              VkDescriptorSet ds_cvt,
                              bool want_bf16_out, std::size_t M, bool emit_barrier,
                              VkDescriptorSet ds_unpack = 0, VkDescriptorSet ds_product = 0, bool half_input = false) {
            if (!rec_ok) return;
            VkPipeline pipe = 0; LinDispatch disp = LinDispatch::Tile16x16;
            bool is_scaled = false, supports_out_bf16 = false, needs_q8 = false;
            if (!select_pipe(wmeta, M, pipe, disp, is_scaled, supports_out_bf16, needs_q8)) {
                rec_ok = false;
                return;
            }
            if (half_input) pipe = half_input_pipe(wmeta, M);
            const bool direct_bf16 = want_bf16_out && supports_out_bf16;
            const bool unpacked = ds_product && unpacks_first(wmeta, M);
            if (unpacked && ds_unpack) {
                barrier(); // the buffer may still be read by the product before
                unpack_locked(wmeta, ds_unpack);
            }
            VkDescriptorSet ds = unpacked ? ds_product : needs_q8
                ? (direct_bf16 ? ds_q8_bf16 : ds_q8_f32)
                : (direct_bf16 ? ds_bf16    : ds_f32);
            if (!ds) { rec_ok = false; return; }
            const std::int32_t hb = bias.buf ? 1 : 0;
            backend_.vk_.vkCmdBindPipeline(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            if (is_scaled) {
                backend_.vk_.vkCmdBindDescriptorSets(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pl_4_scaled_, 0, 1, &ds, 0, nullptr);
                VkLinearScaledPC pc{static_cast<std::uint32_t>(M), static_cast<std::uint32_t>(wmeta.rows),
                                    static_cast<std::uint32_t>(wmeta.cols), 0u, hb, wmeta.tensor_scale};
                backend_.vk_.vkCmdPushConstants(res_cmd_, backend_.pl_4_scaled_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            } else {
                backend_.vk_.vkCmdBindDescriptorSets(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pl_4_, 0, 1, &ds, 0, nullptr);
                VkLinearPC pc{static_cast<std::uint32_t>(M), static_cast<std::uint32_t>(wmeta.rows),
                              static_cast<std::uint32_t>(wmeta.cols), 0u, hb, direct_bf16 ? 1 : 0};
                backend_.vk_.vkCmdPushConstants(res_cmd_, backend_.pl_4_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            }
            backend_.dispatch_linear_grid(res_cmd_, disp, wmeta.rows, M);
            if (!direct_bf16 && want_bf16_out) {
                barrier();
                const std::uint32_t np = static_cast<std::uint32_t>((M * wmeta.rows) / 2);
                rec_elem(ds_cvt, np, 0u, 3u, (np + 63u) / 64u);
            } else if (emit_barrier) {
                barrier();
            }
            ++ops;
            rows += wmeta.rows;
        };

        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(desc_hd_));
        for (std::size_t li = 0; li < desc_layers_ && rec_ok; ++li) {
            const auto& l   = layers_[li];
            const auto& dsl = layer_dsets_[li];
            // What comes before a matrix writes F16 if the shaders of all that read it want that
            const auto want_half = [&](std::initializer_list<const QuantLinearWeight*> readers) {
                return std::all_of(readers.begin(), readers.end(), [&](const QuantLinearWeight* w) { return half_input_pipe(*w, total_tok) != 0; });
            };
            const bool half_qkv = want_half({&l.q_meta, &l.k_meta, &l.v_meta}), half_ffn = want_half({&l.gate_meta, &l.up_meta}), half_down = want_half({&l.down_meta});
            bool half_o = false;
            if (li == 0) rec_rmsnorm(dsl.rmsnorm_in, total_tok, l.eps, l.zero_centered, half_qkv ? 2u : 0u); // else at the end of the layer before
            if (op_needs_q8(l.q_meta, total_tok) || op_needs_q8(l.k_meta, total_tok) || op_needs_q8(l.v_meta, total_tok)) {
                rec_quant_q8(ds_quant_normed_, total_tok, l.q_meta.cols);
            }
            // Q, K, V read the same d_normed_ / d_xq8_ and write disjoint d_q_, d_k_, d_v_ -> share one barrier after Wv!
            rec_linear(l.q_meta, l.bq, dsl.wq_bf16, dsl.wq_f32, dsl.wq_q8_bf16, dsl.wq_q8_f32, ds_cvt_q_, true, total_tok, false, dsl.unpack[0], dsl.product[0], half_qkv);
            rec_linear(l.k_meta, l.bk, dsl.wk_bf16, dsl.wk_f32, dsl.wk_q8_bf16, dsl.wk_q8_f32, ds_cvt_k_, true, total_tok, false, dsl.unpack[1], dsl.product[1], half_qkv);
            rec_linear(l.v_meta, l.bv, dsl.wv_bf16, dsl.wv_f32, dsl.wv_q8_bf16, dsl.wv_q8_f32, ds_cvt_v_, true, total_tok, true, dsl.unpack[2], dsl.product[2], half_qkv);

            {
                backend_.vk_.vkCmdBindPipeline(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pipe_res_rope_kv_);
                backend_.vk_.vkCmdBindDescriptorSets(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pl_rope_8_, 0, 1, alone ? &slot_dsets_[run->slots[0] * desc_layers_ + li].rope_kv : &dsl.rope_kv, 0, nullptr);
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
                const float layer_scale = (l.attn_scale_override > 0.0f) ? l.attn_scale_override : attn_scale;
                // Prompts, or pieces of prompts, of one or more sequences
                constexpr std::size_t kLeastQueries = 16;
                const bool long_enough = std::all_of(seq_lens.begin(), seq_lens.end(), [](std::size_t n) { return n >= kLeastQueries; });
                const bool in_range = static_cast<std::uint64_t>(B) * desc_layers_ * desc_nkv_ * desc_max_ * desc_hd_ < (std::uint64_t{1} << 32);
                if (const VkPipeline p = long_enough && in_range ? backend_.matrix_attention_pipe(desc_hd_) : 0; p) {
                    const std::size_t tile = VulkanBackend::attention_tile(desc_hd_)->queries;
                    half_o = want_half({&l.o_meta});
                    backend_.vk_.vkCmdBindPipeline(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p);
                    backend_.vk_.vkCmdBindDescriptorSets(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pl_flash_8_, 0, 1, alone ? &slot_dsets_[run->slots[0] * desc_layers_ + li].flash_gqa : &dsl.flash_gqa, 0, nullptr);
                    for (std::size_t i = 0; i < seq_lens.size(); ++i) { // they write different rows: no waiting in between
                        const VkResFlashPC pc{
                            static_cast<std::uint32_t>(B), static_cast<std::uint32_t>(total_tok), static_cast<std::uint32_t>(desc_nh_), static_cast<std::uint32_t>(desc_nkv_),
                            static_cast<std::uint32_t>(desc_hd_), static_cast<std::uint32_t>(desc_max_), static_cast<std::uint32_t>(li), static_cast<std::uint32_t>(desc_layers_),
                            layer_scale, l.sliding_window, static_cast<std::uint32_t>(run && !alone ? run->slots[i] : i), half_o ? 1u : 0u
                        };
                        backend_.vk_.vkCmdPushConstants(res_cmd_, backend_.pl_flash_8_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                        backend_.vk_.vkCmdDispatch(res_cmd_, static_cast<std::uint32_t>(desc_nh_), static_cast<std::uint32_t>((seq_lens[i] + tile - 1) / tile), 1);
                    }
                    barrier();
                } else {
                const bool use_f16_tiled     = (B == 1u && total_tok >= 32u && desc_hd_ == 64u && l.sliding_window == 0u && backend_.pipe_res_flash_gqa_prefill_f16_ != 0);
                const bool use_hd_tiled      = (!use_f16_tiled && B == 1u && total_tok >= 16u && (desc_hd_ == 128u || desc_hd_ == 256u) && backend_.pipe_res_flash_gqa_prefill_hd_ != 0);
                const bool use_tiled_prefill = (!use_f16_tiled && !use_hd_tiled && B == 1u && total_tok >= 16u && desc_hd_ <= 256u && backend_.pipe_res_flash_gqa_prefill_ != 0);
                VkPipeline flash_pipe = use_f16_tiled
                    ? backend_.pipe_res_flash_gqa_prefill_f16_
                    : (use_hd_tiled
                        ? backend_.pipe_res_flash_gqa_prefill_hd_
                        : (use_tiled_prefill ? backend_.pipe_res_flash_gqa_prefill_ : backend_.pipe_res_flash_gqa_));
                const std::uint32_t gy = use_f16_tiled
                    ? static_cast<std::uint32_t>((total_tok + 63u) / 64u)
                    : (use_hd_tiled
                        ? static_cast<std::uint32_t>((total_tok + 31u) / 32u)
                        : static_cast<std::uint32_t>(use_tiled_prefill ? ((total_tok + 15u) / 16u) : total_tok));
                backend_.vk_.vkCmdBindPipeline(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, flash_pipe);
                backend_.vk_.vkCmdBindDescriptorSets(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pl_flash_8_, 0, 1, alone ? &slot_dsets_[run->slots[0] * desc_layers_ + li].flash_gqa : &dsl.flash_gqa, 0, nullptr);
                VkResFlashPC pc{
                    static_cast<std::uint32_t>(B), static_cast<std::uint32_t>(total_tok),
                    static_cast<std::uint32_t>(desc_nh_), static_cast<std::uint32_t>(desc_nkv_),
                    static_cast<std::uint32_t>(desc_hd_), static_cast<std::uint32_t>(desc_max_),
                    static_cast<std::uint32_t>(li), static_cast<std::uint32_t>(desc_layers_),
                    layer_scale, l.sliding_window
                };
                backend_.vk_.vkCmdPushConstants(res_cmd_, backend_.pl_flash_8_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                backend_.vk_.vkCmdDispatch(res_cmd_, static_cast<std::uint32_t>(desc_nh_), gy, 1);
                barrier();
                }
            }

            if (op_needs_q8(l.o_meta, total_tok)) {
                rec_quant_q8(ds_quant_attn_, total_tok, l.o_meta.cols);
            }
            rec_linear(l.o_meta, d_dummy_, dsl.wo_bf16, dsl.wo_f32, dsl.wo_q8_bf16, dsl.wo_q8_f32, ds_cvt_delta_, true, total_tok, true, dsl.unpack[3], dsl.product[3], half_o);
            if (l.has_pre_ffn_norm) {
                rec_rmsnorm(dsl.rmsnorm_post_attn, total_tok, l.eps, l.zero_centered, 0u);
                rec_rmsnorm(dsl.rmsnorm_pre_ffn,   total_tok, l.eps, l.zero_centered, half_ffn ? 3u : 1u);
            } else {
                rec_rmsnorm(dsl.rmsnorm_ffn, total_tok, l.eps, l.zero_centered, half_ffn ? 3u : 1u);
            }
            if (op_needs_q8(l.gate_meta, total_tok) || op_needs_q8(l.up_meta, total_tok)) {
                rec_quant_q8(ds_quant_normed_, total_tok, l.gate_meta.cols);
            }
            // Gate and Up share d_normed_ / d_xq8_ and write disjoint d_gate_ / d_up_ -> share one barrier after w_up!
            rec_linear(l.gate_meta, d_dummy_, dsl.w_gate_bf16, dsl.w_gate_f32, dsl.w_gate_q8_bf16, dsl.w_gate_q8_f32, ds_cvt_gate_, true, total_tok, false, dsl.unpack[4], dsl.product[4], half_ffn);
            rec_linear(l.up_meta,   d_dummy_, dsl.w_up_bf16,   dsl.w_up_f32,   dsl.w_up_q8_bf16,   dsl.w_up_q8_f32,   ds_cvt_up_,   true, total_tok, true, dsl.unpack[5], dsl.product[5], half_ffn);
            {
                const std::uint32_t np = static_cast<std::uint32_t>((total_tok * desc_I_) / 2);
                rec_elem(dsl.swiglu, np, 0u, l.use_geglu ? (half_down ? 7u : 5u) : (half_down ? 6u : 1u), (np + 63u) / 64u);
            }
            if (op_needs_q8(l.down_meta, total_tok)) {
                rec_quant_q8(ds_quant_gate_, total_tok, l.down_meta.cols);
            }
            rec_linear(l.down_meta, d_dummy_, dsl.w_down_bf16, dsl.w_down_f32, dsl.w_down_q8_bf16, dsl.w_down_q8_f32, ds_cvt_delta_, true, total_tok, true, dsl.unpack[6], dsl.product[6], half_down);
            if (l.has_post_ffn_norm) rec_rmsnorm(dsl.rmsnorm_post_ffn, total_tok, l.eps, l.zero_centered, 0u);
            if (dsl.res_add_next_norm) {
                const auto& next = layers_[li + 1];
                const bool half = want_half({&next.q_meta, &next.k_meta, &next.v_meta});
                rec_rmsnorm(dsl.res_add_next_norm, total_tok, next.eps, next.zero_centered, half ? 3u : 1u);
            } else if (l.has_post_ffn_norm) {
                const std::uint32_t np = static_cast<std::uint32_t>((total_tok * desc_H_) / 2);
                rec_elem(dsl.res_add_post_ffn, np, 0u, 0u, (np + 63u) / 64u);
            } else {
                const std::uint32_t np = static_cast<std::uint32_t>((total_tok * desc_H_) / 2);
                rec_elem(dsl.res_add, np, 0u, 0u, (np + 63u) / 64u);
            }
        }

        // Tiles that sum in F16 are only tried for more than 64 rows
        if (guarded && rec_ok) {
            const VkResArgmaxPC pc{static_cast<std::uint32_t>(total_tok * desc_H_ / 2), 0u};
            backend_.vk_.vkCmdBindPipeline(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pipe_all_finite_);
            backend_.vk_.vkCmdBindDescriptorSets(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pl_argmax_2_, 0, 1, &ds_overflow_, 0, nullptr);
            backend_.vk_.vkCmdPushConstants(res_cmd_, backend_.pl_argmax_2_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            backend_.vk_.vkCmdDispatch(res_cmd_, (pc.B + 1023u) / 1024u, 1, 1);
        }

        const bool want_logits = logits_out != nullptr || (run && run->mapped_logits);
        const bool run_lm_head = has_lm_head_ && n_out > 0 && (want_logits || tokens_out != nullptr);
        if (run_lm_head && rec_ok) {
            if (!verify_all) {
                const std::uint32_t hp = static_cast<std::uint32_t>(desc_H_ / 2);
                rec_elem(ds_gather_last_, static_cast<std::uint32_t>(n_out), static_cast<std::uint32_t>(desc_H_),
                         2u, (hp + 63u) / 64u, static_cast<std::uint32_t>(n_out));
                rec_rmsnorm(ds_final_norm_gather_, n_out, final_eps_, final_zc_, 0u);
            } else {
                rec_rmsnorm(ds_final_norm_all_, n_out, final_eps_, final_zc_, 0u);
            }
            if (op_needs_q8(lm_head_meta_, n_out)) {
                rec_quant_q8(ds_quant_normed_, n_out, lm_head_meta_.cols);
            }
            const bool want_bf16_logits = !want_logits;
            rec_linear(lm_head_meta_, d_dummy_, ds_lm_head_bf16_, ds_lm_head_f32_,
                       ds_lm_head_q8_bf16_, ds_lm_head_q8_f32_, ds_cvt_logits_,
                       want_bf16_logits, n_out, true);
            if (want_bf16_logits && rec_ok) {
                backend_.vk_.vkCmdBindPipeline(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pipe_res_argmax_);
                backend_.vk_.vkCmdBindDescriptorSets(res_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, backend_.pl_argmax_2_, 0, 1, &ds_argmax_, 0, nullptr);
                VkResArgmaxPC pc{static_cast<std::uint32_t>(n_out), static_cast<std::uint32_t>(desc_V_)};
                backend_.vk_.vkCmdPushConstants(res_cmd_, backend_.pl_argmax_2_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                backend_.vk_.vkCmdDispatch(res_cmd_, static_cast<std::uint32_t>(n_out), 1, 1);
            }
        }

        const void*& readable = step.readable; // hidden states or logits
        if (hidden_out || (run_lm_head && want_logits)) {
            const VkBufAlloc& from = hidden_out ? d_hidden_ : d_tmp_f32_;
            readable = from.mapped;
            if (d_host_.buf) {
                const VkBufferCopy all{0, 0, static_cast<VkDeviceSize>(hidden_out ? total_tok * desc_H_ * sizeof(bf16) : n_out * desc_V_ * sizeof(float))};
                const VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
                backend_.vk_.vkCmdPipelineBarrier(res_cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                backend_.vk_.vkCmdCopyBuffer(res_cmd_, from.buf, d_host_.buf, 1, &all);
                readable = d_host_.mapped;
            }
        }
        backend_.vk_.vkEndCommandBuffer(res_cmd_);
        step.ops = ops;
        step.rows = rows;
        if (!rec_ok) {
            if (step.cmd) backend_.vk_.vkFreeCommandBuffers(backend_.dev_, backend_.cmd_pool_, 1, &step.cmd);
            recorded_.erase(key);
            return fail(ErrorCode::InternalError, "Vulkan resident command recording failed");
        }
        if (step.cmd) recorded_[key] = step;
        }
        const void* const readable = step.readable;
        const bool want_logits = logits_out != nullptr || (run && run->mapped_logits);

        const auto started = std::chrono::steady_clock::now();
        if (!submit_locked(total_tok <= 16 && !backend_.caps_.is_uma)) return fail(ErrorCode::DeviceLost, "Vulkan resident queue submit/wait failed");
        if (total_tok >= 256) {
            const double speed = static_cast<double>(total_tok) / std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
            tokens_per_s_ = tokens_per_s_ > 0.0 ? 0.5 * (tokens_per_s_ + speed) : speed;
        }

        if (guarded && *overflow != 0u) {
            overflowed_ = again = true;
            if (std::getenv("DREX_VULKAN_TUNE_LOG")) std::fprintf(stderr, "[DREX Vulkan Tune] a sum left the range of F16: sums in F32 from now on\n");
            chosen_.clear();
            forget_recorded_locked();
            return {};
        }

        if (hidden_out) {
            std::memcpy(hidden_out, readable, total_tok * desc_H_ * sizeof(bf16));
        }
        if (logits_out) {
            std::memcpy(logits_out, readable, n_out * desc_V_ * sizeof(float));
        }
        if (run) {
            const auto* logits = static_cast<const float*>(readable);
            const auto* ids    = static_cast<const std::uint32_t*>(d_argmax_.mapped);
            if (run->mapped_logits) *run->mapped_logits = logits;
            for (std::size_t i = 0; i < n_out; ++i)
                tokens_out->push_back(want_logits ? static_cast<std::size_t>(std::max_element(logits + i * desc_V_, logits + (i + 1) * desc_V_) - (logits + i * desc_V_)) : ids[i]);
        } else if (tokens_out) {
            tokens_out->resize(n_out);
            const auto* ids = static_cast<const std::uint32_t*>(d_argmax_.mapped);
            for (std::size_t i = 0; i < n_out; ++i) (*tokens_out)[i] = static_cast<std::size_t>(ids[i]);
        }

        out_linear_ops += step.ops;
        out_linear_rows += step.rows;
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
    VkBufAlloc d_k_cache_, d_v_cache_, d_kv_stage_, d_rope_tbl_, d_rope_local_tbl_, d_dummy_;

    VkBufAlloc d_unpacked_; // the weights of one layer as F16, while a prompt runs
    VkBufAlloc d_overflow_; // written by drex_all_finite
    VkBufAlloc d_host_; // for the CPU to read; unused where memory is shared
    VkBufAlloc d_hidden_, d_normed_, d_xq8_, d_delta_, d_q_, d_k_, d_v_, d_attn_;
    VkBufAlloc d_gate_, d_up_, d_gather_, d_tmp_f32_, d_meta_u32_, d_last_idx_;
    VkBufAlloc d_logits_, d_argmax_;
    std::size_t tok_cap_ = 0, b_cap_ = 0, verify_cap_ = 0;

    QuantLinearWeight lm_head_meta_{};
    std::shared_ptr<strategy::KernelSearch> search_;
    std::unordered_map<const QuantLinearWeight*, VkBufAlloc> copies_; // the same weights in F16
    std::set<const QuantLinearWeight*>      proven_, unproven_;  // see half_sums()
    bool                                    overflowed_ = false; // a sum left the range of F16: F32 from then on
    double                                  tokens_per_s_ = 0.0; // of the last long steps, see step_tokens()
    std::unordered_map<std::uint64_t, int>  kernels_;   // shape and rows -> kernel_choice()
    std::set<std::size_t>                   chosen_;    // buckets that were measured, times two, plus one for the output layer
    std::vector<LayerDescSets> layer_dsets_;
    std::vector<SlotDescSets>  slot_dsets_;    // [slots, layers]; empty = every step runs as a batch of all slots
    std::size_t                num_slots_ = 0;
    std::vector<float>         slot_logits_;   // of steps that take several submissions
    VkDescriptorSet ds_quant_normed_ = 0, ds_quant_attn_ = 0, ds_quant_gate_ = 0;
    VkDescriptorSet ds_overflow_ = 0;
    VkDescriptorSet ds_cvt_q_ = 0, ds_cvt_k_ = 0, ds_cvt_v_ = 0;
    VkDescriptorSet ds_cvt_delta_ = 0, ds_cvt_gate_ = 0, ds_cvt_up_ = 0;
    VkDescriptorSet ds_gather_last_ = 0, ds_final_norm_gather_ = 0, ds_final_norm_all_ = 0;
    VkDescriptorSet ds_lm_head_f32_ = 0, ds_lm_head_bf16_ = 0;
    VkDescriptorSet ds_lm_head_q8_f32_ = 0, ds_lm_head_q8_bf16_ = 0;
    VkDescriptorSet ds_cvt_logits_ = 0, ds_argmax_ = 0;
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
        if (l.has_output_gate || l.attn_logit_softcap > 0.0f) {
            return fail(ErrorCode::UnsupportedDtype, "Backend resident engine does not support gated attention or attn logit softcap");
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
