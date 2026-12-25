#pragma once

// ============================================================================
// Zero-Dependency Dynamic Vulkan 1.1 Compute Loader (Windows / Linux / Android)
// Loads vulkan-1.dll / libvulkan.so via LoadLibrary / dlopen at runtime.
// Works on Adreno 830, Mali, Xclipse, Intel Arc, AMD RDNA, NVIDIA RTX!
// ============================================================================

#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  define DREX_VK_CALL __stdcall
#else
#  include <dlfcn.h>
#  define DREX_VK_CALL
#endif

namespace drex::hal::vkdyn {

using VkFlags        = std::uint32_t;
using VkBool32       = std::uint32_t;
using VkDeviceSize   = std::uint64_t;
using VkResult       = std::int32_t;
using VkStructureType = std::uint32_t;

using VkInstance            = struct VkInstance_T*;
using VkPhysicalDevice      = struct VkPhysicalDevice_T*;
using VkDevice              = struct VkDevice_T*;
using VkQueue               = struct VkQueue_T*;
using VkCommandBuffer       = struct VkCommandBuffer_T*;

// 64-bit non-dispatchable handles on all platforms
using VkBuffer              = std::uint64_t;
using VkDeviceMemory        = std::uint64_t;
using VkShaderModule        = std::uint64_t;
using VkPipeline            = std::uint64_t;
using VkPipelineLayout      = std::uint64_t;
using VkDescriptorSetLayout = std::uint64_t;
using VkDescriptorPool      = std::uint64_t;
using VkDescriptorSet       = std::uint64_t;
using VkCommandPool         = std::uint64_t;
using VkFence               = std::uint64_t;
using VkPipelineCache       = std::uint64_t;

inline constexpr VkResult VK_SUCCESS = 0;
inline constexpr std::uint32_t VK_API_VERSION_1_1 = (1u << 22) | (1u << 12);
inline constexpr std::uint32_t VK_API_VERSION_1_2 = (1u << 22) | (2u << 12);
inline constexpr std::uint32_t VK_API_VERSION_1_3 = (1u << 22) | (3u << 12);
inline constexpr VkBool32 VK_FALSE = 0u;
inline constexpr VkBool32 VK_TRUE  = 1u;

inline constexpr VkStructureType VK_STRUCTURE_TYPE_APPLICATION_INFO                  = 0;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO              = 1;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO          = 2;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO                = 3;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_SUBMIT_INFO                       = 4;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO              = 5;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_FENCE_CREATE_INFO                 = 8;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO                = 12;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_MEMORY_BARRIER                    = 46;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO         = 16;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO      = 29;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO       = 30;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO       = 33;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO      = 34;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET              = 35;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO          = 39;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO      = 40;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO         = 42;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2        = 1000059000u;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES = 1000082000u;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES = 1000083000u;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES = 1000280000u;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR = 1000141000u;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES = 1000177000u;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES = 1000211000u;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES = 1000257000u;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR = 1000506000u;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV = 1000593000u;
inline constexpr VkStructureType VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV = 1000593001u;
inline constexpr std::int32_t VK_COMPONENT_TYPE_FLOAT16_KHR = 0, VK_COMPONENT_TYPE_FLOAT32_KHR = 1, VK_COMPONENT_TYPE_BFLOAT16_KHR = 1000141000;
inline constexpr std::int32_t VK_SCOPE_WORKGROUP_KHR = 2;

inline constexpr VkFlags VK_QUEUE_COMPUTE_BIT                 = 0x00000002u;
inline constexpr VkFlags VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT  = 0x00000001u;
inline constexpr VkFlags VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT  = 0x00000002u;
inline constexpr VkFlags VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004u;
inline constexpr VkFlags VK_MEMORY_PROPERTY_HOST_CACHED_BIT   = 0x00000008u;
inline constexpr VkFlags VK_BUFFER_USAGE_TRANSFER_SRC_BIT     = 0x00000001u;
inline constexpr VkFlags VK_BUFFER_USAGE_TRANSFER_DST_BIT     = 0x00000002u;
inline constexpr VkFlags VK_BUFFER_USAGE_STORAGE_BUFFER_BIT   = 0x00000020u;
inline constexpr VkFlags VK_SHADER_STAGE_COMPUTE_BIT          = 0x00000020u;
inline constexpr std::uint32_t VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7u;
inline constexpr std::uint32_t VK_SHARING_MODE_EXCLUSIVE      = 0u;
inline constexpr std::uint32_t VK_PIPELINE_BIND_POINT_COMPUTE = 1u;
inline constexpr std::uint32_t VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0u;
inline constexpr VkFlags VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x00000001u;
inline constexpr VkFlags VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x00000002u;
inline constexpr VkFlags VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT = 0x00000001u;
inline constexpr VkFlags VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT              = 0x00000800u;
inline constexpr VkFlags VK_ACCESS_SHADER_READ_BIT                         = 0x00000020u;
inline constexpr VkFlags VK_ACCESS_SHADER_WRITE_BIT                        = 0x00000040u;
inline constexpr VkFlags VK_PIPELINE_STAGE_TRANSFER_BIT = 0x00001000u;
inline constexpr VkFlags VK_ACCESS_TRANSFER_READ_BIT = 0x00000800u;
inline constexpr std::uint32_t VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1u;
inline constexpr std::uint32_t VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU   = 2u;

struct VkApplicationInfo {
    VkStructureType sType;
    const void*     pNext;
    const char*     pApplicationName;
    std::uint32_t   applicationVersion;
    const char*     pEngineName;
    std::uint32_t   engineVersion;
    std::uint32_t   apiVersion;
};

struct VkInstanceCreateInfo {
    VkStructureType          sType;
    const void*              pNext;
    VkFlags                  flags;
    const VkApplicationInfo* pApplicationInfo;
    std::uint32_t            enabledLayerCount;
    const char* const*       ppEnabledLayerNames;
    std::uint32_t            enabledExtensionCount;
    const char* const*       ppEnabledExtensionNames;
};

struct VkPhysicalDeviceProperties {
    std::uint32_t apiVersion;
    std::uint32_t driverVersion;
    std::uint32_t vendorID;
    std::uint32_t deviceID;
    std::uint32_t deviceType;
    char          deviceName[256];
    std::uint8_t  pipelineCacheUUID[16];
    std::uint8_t  limits_and_sparse[1024]; // Safe oversize buffer for VkPhysicalDeviceLimits + SparseProps
};

struct VkQueueFamilyProperties {
    VkFlags       queueFlags;
    std::uint32_t queueCount;
    std::uint32_t timestampValidBits;
    std::uint32_t minImageTransferGranularity[3];
};

struct VkMemoryType {
    VkFlags       propertyFlags;
    std::uint32_t heapIndex;
};

struct VkMemoryHeap {
    VkDeviceSize size;
    VkFlags      flags;
};

struct VkPhysicalDeviceMemoryProperties {
    std::uint32_t memoryTypeCount;
    VkMemoryType  memoryTypes[32];
    std::uint32_t memoryHeapCount;
    VkMemoryHeap  memoryHeaps[16];
};

struct VkDeviceQueueCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    std::uint32_t   queueFamilyIndex;
    std::uint32_t   queueCount;
    const float*    pQueuePriorities;
};

struct VkDeviceCreateInfo {
    VkStructureType                sType;
    const void*                    pNext;
    VkFlags                        flags;
    std::uint32_t                  queueCreateInfoCount;
    const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    std::uint32_t                  enabledLayerCount;
    const char* const*             ppEnabledLayerNames;
    std::uint32_t                  enabledExtensionCount;
    const char* const*             ppEnabledExtensionNames;
    const void*                    pEnabledFeatures;
};

struct VkBufferCreateInfo {
    VkStructureType      sType;
    const void*          pNext;
    VkFlags              flags;
    VkDeviceSize         size;
    VkFlags              usage;
    std::uint32_t        sharingMode;
    std::uint32_t        queueFamilyIndexCount;
    const std::uint32_t* pQueueFamilyIndices;
};

struct VkMemoryRequirements {
    VkDeviceSize  size;
    VkDeviceSize  alignment;
    std::uint32_t memoryTypeBits;
};

struct VkMemoryAllocateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkDeviceSize    allocationSize;
    std::uint32_t   memoryTypeIndex;
};

struct VkShaderModuleCreateInfo {
    VkStructureType      sType;
    const void*          pNext;
    VkFlags              flags;
    std::size_t          codeSize;
    const std::uint32_t* pCode;
};

struct VkDescriptorSetLayoutBinding {
    std::uint32_t binding;
    std::uint32_t descriptorType;
    std::uint32_t descriptorCount;
    VkFlags       stageFlags;
    const void*   pImmutableSamplers;
};

struct VkDescriptorSetLayoutCreateInfo {
    VkStructureType                     sType;
    const void*                         pNext;
    VkFlags                             flags;
    std::uint32_t                       bindingCount;
    const VkDescriptorSetLayoutBinding* pBindings;
};

struct VkPushConstantRange {
    VkFlags       stageFlags;
    std::uint32_t offset;
    std::uint32_t size;
};

struct VkPipelineLayoutCreateInfo {
    VkStructureType              sType;
    const void*                  pNext;
    VkFlags                      flags;
    std::uint32_t                setLayoutCount;
    const VkDescriptorSetLayout* pSetLayouts;
    std::uint32_t                pushConstantRangeCount;
    const VkPushConstantRange*   pPushConstantRanges;
};

struct VkPipelineShaderStageCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    VkFlags         stage;
    VkShaderModule  module;
    const char*     pName;
    const void*     pSpecializationInfo;
};

struct VkComputePipelineCreateInfo {
    VkStructureType                 sType;
    const void*                     pNext;
    VkFlags                         flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout                layout;
    VkPipeline                      basePipelineHandle;
    std::int32_t                    basePipelineIndex;
};

struct VkDescriptorPoolSize {
    std::uint32_t type;
    std::uint32_t descriptorCount;
};

struct VkDescriptorPoolCreateInfo {
    VkStructureType             sType;
    const void*                 pNext;
    VkFlags                     flags;
    std::uint32_t               maxSets;
    std::uint32_t               poolSizeCount;
    const VkDescriptorPoolSize* pPoolSizes;
};

struct VkDescriptorSetAllocateInfo {
    VkStructureType              sType;
    const void*                  pNext;
    VkDescriptorPool             descriptorPool;
    std::uint32_t                descriptorSetCount;
    const VkDescriptorSetLayout* pSetLayouts;
};

struct VkDescriptorBufferInfo {
    VkBuffer     buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
};

struct VkWriteDescriptorSet {
    VkStructureType               sType;
    const void*                   pNext;
    VkDescriptorSet               dstSet;
    std::uint32_t                 dstBinding;
    std::uint32_t                 dstArrayElement;
    std::uint32_t                 descriptorCount;
    std::uint32_t                 descriptorType;
    const void*                   pImageInfo;
    const VkDescriptorBufferInfo* pBufferInfo;
    const void*                   pTexelBufferView;
};

struct VkCommandPoolCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    std::uint32_t   queueFamilyIndex;
};

struct VkCommandBufferAllocateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkCommandPool   commandPool;
    std::uint32_t   level;
    std::uint32_t   commandBufferCount;
};

struct VkCommandBufferBeginInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    const void*     pInheritanceInfo;
};

struct VkFenceCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
};

struct VkSubmitInfo {
    VkStructureType        sType;
    const void*            pNext;
    std::uint32_t          waitSemaphoreCount;
    const std::uint64_t*   pWaitSemaphores;
    const VkFlags*         pWaitDstStageMask;
    std::uint32_t          commandBufferCount;
    const VkCommandBuffer* pCommandBuffers;
    std::uint32_t          signalSemaphoreCount;
    const std::uint64_t*   pSignalSemaphores;
};

struct VkMemoryBarrier {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         srcAccessMask;
    VkFlags         dstAccessMask;
};

struct VkExtensionProperties {
    char          extensionName[256];
    std::uint32_t specVersion;
};

struct VkPhysicalDeviceFeatures2 {
    VkStructureType sType;
    void*           pNext;
    std::uint32_t   features[55];
};

struct VkPhysicalDeviceShaderFloat16Int8Features {
    VkStructureType sType;
    void*           pNext;
    VkBool32        shaderFloat16;
    VkBool32        shaderInt8;
};

struct VkPhysicalDeviceShaderBfloat16FeaturesKHR {
    VkStructureType sType;
    void*           pNext;
    VkBool32        shaderBFloat16Type;
    VkBool32        shaderBFloat16DotProduct;
    VkBool32        shaderBFloat16CooperativeMatrix;
};

struct VkPhysicalDevice8BitStorageFeatures {
    VkStructureType sType;
    void*           pNext;
    VkBool32        storageBuffer8BitAccess;
    VkBool32        uniformAndStorageBuffer8BitAccess;
    VkBool32        storagePushConstant8;
};

struct VkPhysicalDeviceVulkanMemoryModelFeatures {
    VkStructureType sType;
    void*           pNext;
    VkBool32        vulkanMemoryModel;
    VkBool32        vulkanMemoryModelDeviceScope;
    VkBool32        vulkanMemoryModelAvailabilityVisibilityChains;
};

struct VkPhysicalDeviceBufferDeviceAddressFeatures {
    VkStructureType sType;
    void*           pNext;
    VkBool32        bufferDeviceAddress;
    VkBool32        bufferDeviceAddressCaptureReplay;
    VkBool32        bufferDeviceAddressMultiDevice;
};

struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
    VkStructureType sType;
    void*           pNext;
    VkBool32        cooperativeMatrix;
    VkBool32        cooperativeMatrixRobustBufferAccess;
};

struct VkCooperativeMatrixFlexibleDimensionsPropertiesNV {
    VkStructureType sType;
    void*           pNext;
    std::uint32_t   MGranularity;
    std::uint32_t   NGranularity;
    std::uint32_t   KGranularity;
    std::int32_t    AType;
    std::int32_t    BType;
    std::int32_t    CType;
    std::int32_t    ResultType;
    VkBool32        saturatingAccumulation;
    std::int32_t    scope;
    std::uint32_t   workgroupInvocations;
};

struct VkPhysicalDeviceCooperativeMatrix2FeaturesNV {
    VkStructureType sType;
    void*           pNext;
    VkBool32        cooperativeMatrixWorkgroupScope;
    VkBool32        cooperativeMatrixFlexibleDimensions;
    VkBool32        cooperativeMatrixReductions;
    VkBool32        cooperativeMatrixConversions;
    VkBool32        cooperativeMatrixPerElementOperations;
    VkBool32        cooperativeMatrixTensorAddressing;
    VkBool32        cooperativeMatrixBlockLoads;
};

struct VkPhysicalDevice16BitStorageFeatures {
    VkStructureType sType;
    void*           pNext;
    VkBool32        storageBuffer16BitAccess;
    VkBool32        uniformAndStorageBuffer16BitAccess;
    VkBool32        storagePushConstant16;
    VkBool32        storageInputOutput16;
};

struct VkPhysicalDeviceShaderIntegerDotProductFeatures {
    VkStructureType sType;
    void*           pNext;
    VkBool32        shaderIntegerDotProduct;
};

struct VkBufferCopy {
    VkDeviceSize srcOffset;
    VkDeviceSize dstOffset;
    VkDeviceSize size;
};

using PFN_vkVoidFunction = void (DREX_VK_CALL*)();
using PFN_vkGetInstanceProcAddr = PFN_vkVoidFunction (DREX_VK_CALL*)(VkInstance, const char*);
using PFN_vkCreateInstance = VkResult (DREX_VK_CALL*)(const VkInstanceCreateInfo*, const void*, VkInstance*);
using PFN_vkDestroyInstance = void (DREX_VK_CALL*)(VkInstance, const void*);
using PFN_vkEnumeratePhysicalDevices = VkResult (DREX_VK_CALL*)(VkInstance, std::uint32_t*, VkPhysicalDevice*);
using PFN_vkGetPhysicalDeviceProperties = void (DREX_VK_CALL*)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
using PFN_vkGetPhysicalDeviceQueueFamilyProperties = void (DREX_VK_CALL*)(VkPhysicalDevice, std::uint32_t*, VkQueueFamilyProperties*);
using PFN_vkGetPhysicalDeviceMemoryProperties = void (DREX_VK_CALL*)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
using PFN_vkEnumerateDeviceExtensionProperties = VkResult (DREX_VK_CALL*)(VkPhysicalDevice, const char*, std::uint32_t*, VkExtensionProperties*);
using PFN_vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV =
    VkResult (DREX_VK_CALL*)(VkPhysicalDevice, std::uint32_t*, VkCooperativeMatrixFlexibleDimensionsPropertiesNV*);
using PFN_vkGetPhysicalDeviceFeatures2 = void (DREX_VK_CALL*)(VkPhysicalDevice, VkPhysicalDeviceFeatures2*);
using PFN_vkCreateDevice = VkResult (DREX_VK_CALL*)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);
using PFN_vkDestroyDevice = void (DREX_VK_CALL*)(VkDevice, const void*);
using PFN_vkGetDeviceQueue = void (DREX_VK_CALL*)(VkDevice, std::uint32_t, std::uint32_t, VkQueue*);
using PFN_vkCreateBuffer = VkResult (DREX_VK_CALL*)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*);
using PFN_vkDestroyBuffer = void (DREX_VK_CALL*)(VkDevice, VkBuffer, const void*);
using PFN_vkGetBufferMemoryRequirements = void (DREX_VK_CALL*)(VkDevice, VkBuffer, VkMemoryRequirements*);
using PFN_vkAllocateMemory = VkResult (DREX_VK_CALL*)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*);
using PFN_vkFreeMemory = void (DREX_VK_CALL*)(VkDevice, VkDeviceMemory, const void*);
using PFN_vkBindBufferMemory = VkResult (DREX_VK_CALL*)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
using PFN_vkMapMemory = VkResult (DREX_VK_CALL*)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
using PFN_vkUnmapMemory = void (DREX_VK_CALL*)(VkDevice, VkDeviceMemory);
using PFN_vkCreateShaderModule = VkResult (DREX_VK_CALL*)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*);
using PFN_vkDestroyShaderModule = void (DREX_VK_CALL*)(VkDevice, VkShaderModule, const void*);
using PFN_vkCreateDescriptorSetLayout = VkResult (DREX_VK_CALL*)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*);
using PFN_vkDestroyDescriptorSetLayout = void (DREX_VK_CALL*)(VkDevice, VkDescriptorSetLayout, const void*);
using PFN_vkCreatePipelineLayout = VkResult (DREX_VK_CALL*)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*);
using PFN_vkDestroyPipelineLayout = void (DREX_VK_CALL*)(VkDevice, VkPipelineLayout, const void*);
using PFN_vkCreateComputePipelines = VkResult (DREX_VK_CALL*)(VkDevice, VkPipelineCache, std::uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*);
using PFN_vkDestroyPipeline = void (DREX_VK_CALL*)(VkDevice, VkPipeline, const void*);
using PFN_vkCreateDescriptorPool = VkResult (DREX_VK_CALL*)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*);
using PFN_vkDestroyDescriptorPool = void (DREX_VK_CALL*)(VkDevice, VkDescriptorPool, const void*);
using PFN_vkResetDescriptorPool = VkResult (DREX_VK_CALL*)(VkDevice, VkDescriptorPool, VkFlags);
using PFN_vkAllocateDescriptorSets = VkResult (DREX_VK_CALL*)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*);
using PFN_vkFreeDescriptorSets = VkResult (DREX_VK_CALL*)(VkDevice, VkDescriptorPool, std::uint32_t, const VkDescriptorSet*);
using PFN_vkUpdateDescriptorSets = void (DREX_VK_CALL*)(VkDevice, std::uint32_t, const VkWriteDescriptorSet*, std::uint32_t, const void*);
using PFN_vkCreateCommandPool = VkResult (DREX_VK_CALL*)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*);
using PFN_vkDestroyCommandPool = void (DREX_VK_CALL*)(VkDevice, VkCommandPool, const void*);
using PFN_vkAllocateCommandBuffers = VkResult (DREX_VK_CALL*)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
using PFN_vkFreeCommandBuffers = void (DREX_VK_CALL*)(VkDevice, VkCommandPool, std::uint32_t, const VkCommandBuffer*);
using PFN_vkBeginCommandBuffer = VkResult (DREX_VK_CALL*)(VkCommandBuffer, const VkCommandBufferBeginInfo*);
using PFN_vkEndCommandBuffer = VkResult (DREX_VK_CALL*)(VkCommandBuffer);
using PFN_vkResetCommandBuffer = VkResult (DREX_VK_CALL*)(VkCommandBuffer, VkFlags);
using PFN_vkCmdBindPipeline = void (DREX_VK_CALL*)(VkCommandBuffer, std::uint32_t, VkPipeline);
using PFN_vkCmdBindDescriptorSets = void (DREX_VK_CALL*)(VkCommandBuffer, std::uint32_t, VkPipelineLayout, std::uint32_t, std::uint32_t, const VkDescriptorSet*, std::uint32_t, const std::uint32_t*);
using PFN_vkCmdPushConstants = void (DREX_VK_CALL*)(VkCommandBuffer, VkPipelineLayout, VkFlags, std::uint32_t, std::uint32_t, const void*);
using PFN_vkCmdDispatch = void (DREX_VK_CALL*)(VkCommandBuffer, std::uint32_t, std::uint32_t, std::uint32_t);
using PFN_vkCmdCopyBuffer = void (DREX_VK_CALL*)(VkCommandBuffer, VkBuffer, VkBuffer, std::uint32_t, const VkBufferCopy*);
using PFN_vkCmdPipelineBarrier = void (DREX_VK_CALL*)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, std::uint32_t, const VkMemoryBarrier*, std::uint32_t, const void*, std::uint32_t, const void*);
using PFN_vkCreateFence = VkResult (DREX_VK_CALL*)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*);
using PFN_vkDestroyFence = void (DREX_VK_CALL*)(VkDevice, VkFence, const void*);
using PFN_vkResetFences = VkResult (DREX_VK_CALL*)(VkDevice, std::uint32_t, const VkFence*);
using PFN_vkWaitForFences = VkResult (DREX_VK_CALL*)(VkDevice, std::uint32_t, const VkFence*, VkBool32, std::uint64_t);
using PFN_vkQueueSubmit = VkResult (DREX_VK_CALL*)(VkQueue, std::uint32_t, const VkSubmitInfo*, VkFence);
using PFN_vkQueueWaitIdle = VkResult (DREX_VK_CALL*)(VkQueue);

struct VulkanLib {
    void* handle = nullptr;
    PFN_vkGetInstanceProcAddr                  vkGetInstanceProcAddr = nullptr;
    PFN_vkCreateInstance                       vkCreateInstance = nullptr;
    PFN_vkDestroyInstance                      vkDestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices             vkEnumeratePhysicalDevices = nullptr;
    PFN_vkGetPhysicalDeviceProperties          vkGetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties    vkGetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties   vkEnumerateDeviceExtensionProperties = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2           vkGetPhysicalDeviceFeatures2 = nullptr;
    PFN_vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV vkGetMatrixDimensionsNV = nullptr; // optional
    PFN_vkCreateDevice                         vkCreateDevice = nullptr;
    PFN_vkDestroyDevice                        vkDestroyDevice = nullptr;
    PFN_vkGetDeviceQueue                       vkGetDeviceQueue = nullptr;
    PFN_vkCreateBuffer                         vkCreateBuffer = nullptr;
    PFN_vkDestroyBuffer                        vkDestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements          vkGetBufferMemoryRequirements = nullptr;
    PFN_vkAllocateMemory                       vkAllocateMemory = nullptr;
    PFN_vkFreeMemory                           vkFreeMemory = nullptr;
    PFN_vkBindBufferMemory                     vkBindBufferMemory = nullptr;
    PFN_vkMapMemory                            vkMapMemory = nullptr;
    PFN_vkUnmapMemory                          vkUnmapMemory = nullptr;
    PFN_vkCreateShaderModule                   vkCreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule                  vkDestroyShaderModule = nullptr;
    PFN_vkCreateDescriptorSetLayout            vkCreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout           vkDestroyDescriptorSetLayout = nullptr;
    PFN_vkCreatePipelineLayout                 vkCreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout                vkDestroyPipelineLayout = nullptr;
    PFN_vkCreateComputePipelines               vkCreateComputePipelines = nullptr;
    PFN_vkDestroyPipeline                      vkDestroyPipeline = nullptr;
    PFN_vkCreateDescriptorPool                 vkCreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool                vkDestroyDescriptorPool = nullptr;
    PFN_vkResetDescriptorPool                  vkResetDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets               vkAllocateDescriptorSets = nullptr;
    PFN_vkFreeDescriptorSets                   vkFreeDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets                 vkUpdateDescriptorSets = nullptr;
    PFN_vkCreateCommandPool                    vkCreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool                   vkDestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers               vkAllocateCommandBuffers = nullptr;
    PFN_vkFreeCommandBuffers                   vkFreeCommandBuffers = nullptr;
    PFN_vkBeginCommandBuffer                   vkBeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer                     vkEndCommandBuffer = nullptr;
    PFN_vkResetCommandBuffer                   vkResetCommandBuffer = nullptr;
    PFN_vkCmdBindPipeline                      vkCmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets                vkCmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants                     vkCmdPushConstants = nullptr;
    PFN_vkCmdDispatch                          vkCmdDispatch = nullptr;
    PFN_vkCmdCopyBuffer                        vkCmdCopyBuffer = nullptr;
    PFN_vkCmdPipelineBarrier                   vkCmdPipelineBarrier = nullptr;
    PFN_vkCreateFence                          vkCreateFence = nullptr;
    PFN_vkDestroyFence                         vkDestroyFence = nullptr;
    PFN_vkResetFences                          vkResetFences = nullptr;
    PFN_vkWaitForFences                        vkWaitForFences = nullptr;
    PFN_vkQueueSubmit                          vkQueueSubmit = nullptr;
    PFN_vkQueueWaitIdle                        vkQueueWaitIdle = nullptr;

    bool load() noexcept {
        if (handle) return true;
#if defined(_WIN32)
        handle = static_cast<void*>(LoadLibraryA("vulkan-1.dll"));
#else
        const char* paths[] = {"libvulkan.so.1", "libvulkan.so"};
        for (const char* p : paths) { handle = dlopen(p, RTLD_NOW | RTLD_LOCAL); if (handle) break; }
#endif
        if (!handle) return false;
        auto sym = [&](const char* n) -> void* {
#if defined(_WIN32)
            return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), n));
#else
            return dlsym(handle, n);
#endif
        };
        vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(sym("vkGetInstanceProcAddr"));
        if (!vkGetInstanceProcAddr) { unload(); return false; }
        vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(vkGetInstanceProcAddr(nullptr, "vkCreateInstance"));
        if (!vkCreateInstance) { unload(); return false; }
        return true;
    }

    void unload() noexcept {
        if (handle) {
#if defined(_WIN32)
            FreeLibrary(static_cast<HMODULE>(handle));
#else
            dlclose(handle);
#endif
            handle = nullptr;
        }
        vkGetInstanceProcAddr = nullptr;
        vkCreateInstance = nullptr;
    }

    bool load_instance_fns(VkInstance inst) noexcept {
#define LOAD_VK(fn) fn = reinterpret_cast<PFN_##fn>(vkGetInstanceProcAddr(inst, #fn)); if (!fn) return false;
        LOAD_VK(vkDestroyInstance);
        LOAD_VK(vkEnumeratePhysicalDevices);
        LOAD_VK(vkGetPhysicalDeviceProperties);
        LOAD_VK(vkGetPhysicalDeviceQueueFamilyProperties);
        LOAD_VK(vkGetPhysicalDeviceMemoryProperties);
        vkEnumerateDeviceExtensionProperties = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
            vkGetInstanceProcAddr(inst, "vkEnumerateDeviceExtensionProperties"));
        vkGetMatrixDimensionsNV = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV>(
            vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV"));
        vkGetPhysicalDeviceFeatures2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
            vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceFeatures2"));
        if (!vkGetPhysicalDeviceFeatures2) {
            vkGetPhysicalDeviceFeatures2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
                vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceFeatures2KHR"));
        }
        LOAD_VK(vkCreateDevice);
        LOAD_VK(vkDestroyDevice);
        LOAD_VK(vkGetDeviceQueue);
        LOAD_VK(vkCreateBuffer);
        LOAD_VK(vkDestroyBuffer);
        LOAD_VK(vkGetBufferMemoryRequirements);
        LOAD_VK(vkAllocateMemory);
        LOAD_VK(vkFreeMemory);
        LOAD_VK(vkBindBufferMemory);
        LOAD_VK(vkMapMemory);
        LOAD_VK(vkUnmapMemory);
        LOAD_VK(vkCreateShaderModule);
        LOAD_VK(vkDestroyShaderModule);
        LOAD_VK(vkCreateDescriptorSetLayout);
        LOAD_VK(vkDestroyDescriptorSetLayout);
        LOAD_VK(vkCreatePipelineLayout);
        LOAD_VK(vkDestroyPipelineLayout);
        LOAD_VK(vkCreateComputePipelines);
        LOAD_VK(vkDestroyPipeline);
        LOAD_VK(vkCreateDescriptorPool);
        LOAD_VK(vkDestroyDescriptorPool);
        LOAD_VK(vkResetDescriptorPool);
        LOAD_VK(vkAllocateDescriptorSets);
        LOAD_VK(vkFreeDescriptorSets);
        LOAD_VK(vkUpdateDescriptorSets);
        LOAD_VK(vkCreateCommandPool);
        LOAD_VK(vkDestroyCommandPool);
        LOAD_VK(vkAllocateCommandBuffers);
        LOAD_VK(vkFreeCommandBuffers);
        LOAD_VK(vkBeginCommandBuffer);
        LOAD_VK(vkEndCommandBuffer);
        LOAD_VK(vkResetCommandBuffer);
        LOAD_VK(vkCmdBindPipeline);
        LOAD_VK(vkCmdBindDescriptorSets);
        LOAD_VK(vkCmdPushConstants);
        LOAD_VK(vkCmdDispatch);
        vkCmdCopyBuffer = reinterpret_cast<PFN_vkCmdCopyBuffer>(vkGetInstanceProcAddr(inst, "vkCmdCopyBuffer"));
        LOAD_VK(vkCmdPipelineBarrier);
        LOAD_VK(vkCreateFence);
        LOAD_VK(vkDestroyFence);
        LOAD_VK(vkResetFences);
        LOAD_VK(vkWaitForFences);
        LOAD_VK(vkQueueSubmit);
        LOAD_VK(vkQueueWaitIdle);
#undef LOAD_VK
        return true;
    }
};

} // namespace drex::hal::vkdyn
