#pragma once

// ============================================================================
// Zero-Dependency Dynamic OpenCL 1.2/2.0/3.0 Loader (Windows / Linux / Android)
// Loads OpenCL.dll or libOpenCL.so via LoadLibrary / dlopen at runtime.
// Works out-of-the-box on Qualcomm Adreno 830 (S25 Ultra), Mali, Intel, AMD, NVIDIA!
// ============================================================================

#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  define DREX_CL_API_CALL __stdcall
#else
#  include <dlfcn.h>
#  define DREX_CL_API_CALL
#endif

namespace drex::hal::cldyn {

using cl_int               = std::int32_t;
using cl_uint              = std::uint32_t;
using cl_ulong             = std::uint64_t;
using cl_bool              = cl_uint;
using cl_bitfield          = cl_ulong;
using cl_device_type       = cl_bitfield;
using cl_platform_info     = cl_uint;
using cl_device_info       = cl_uint;
using cl_mem_flags         = cl_bitfield;
using cl_mem_object_type   = cl_uint;
using cl_channel_order     = cl_uint;
using cl_channel_type      = cl_uint;
using cl_program_info      = cl_uint;
using cl_command_queue_properties = cl_bitfield;
using cl_context_properties = std::intptr_t;

struct cl_image_format {
    cl_channel_order image_channel_order;
    cl_channel_type  image_channel_data_type;
};

struct cl_image_desc {
    cl_mem_object_type image_type;
    std::size_t        image_width;
    std::size_t        image_height;
    std::size_t        image_depth;
    std::size_t        image_array_size;
    std::size_t        image_row_pitch;
    std::size_t        image_slice_pitch;
    cl_uint            num_mip_levels;
    cl_uint            num_samples;
    void*              buffer;
};

using cl_platform_id       = struct _cl_platform_id*;
using cl_device_id         = struct _cl_device_id*;
using cl_context           = struct _cl_context*;
using cl_command_queue     = struct _cl_command_queue*;
using cl_mem               = struct _cl_mem*;
using cl_program           = struct _cl_program*;
using cl_kernel            = struct _cl_kernel*;
using cl_event             = struct _cl_event*;

inline constexpr cl_int         CL_SUCCESS                     = 0;
inline constexpr cl_bool        CL_FALSE                       = 0;
inline constexpr cl_bool        CL_TRUE                        = 1;
inline constexpr cl_device_type CL_DEVICE_TYPE_GPU             = (1ULL << 2);
inline constexpr cl_device_type CL_DEVICE_TYPE_CPU             = (1ULL << 1);
inline constexpr cl_device_type CL_DEVICE_TYPE_ACCELERATOR     = (1ULL << 3);

inline constexpr cl_platform_info CL_PLATFORM_NAME             = 0x0902;
inline constexpr cl_platform_info CL_PLATFORM_VENDOR           = 0x0903;
inline constexpr cl_platform_info CL_PLATFORM_VERSION          = 0x0901;

inline constexpr cl_device_info CL_DEVICE_MAX_COMPUTE_UNITS    = 0x1002;
inline constexpr cl_device_info CL_DEVICE_MAX_WORK_GROUP_SIZE  = 0x1004;
inline constexpr cl_device_info CL_DEVICE_MAX_CLOCK_FREQUENCY  = 0x100C;
inline constexpr cl_device_info CL_DEVICE_IMAGE_SUPPORT        = 0x1016;
inline constexpr cl_device_info CL_DEVICE_GLOBAL_MEM_SIZE      = 0x101F;
inline constexpr cl_device_info CL_DEVICE_LOCAL_MEM_SIZE       = 0x1023;
inline constexpr cl_device_info CL_DEVICE_NAME                 = 0x102B;
inline constexpr cl_device_info CL_DEVICE_VENDOR               = 0x102C;
inline constexpr cl_device_info CL_DRIVER_VERSION              = 0x102D;
inline constexpr cl_device_info CL_DEVICE_EXTENSIONS           = 0x1030;
inline constexpr cl_device_info CL_DEVICE_HOST_UNIFIED_MEMORY  = 0x1035;

inline constexpr cl_mem_flags   CL_MEM_READ_WRITE              = (1ULL << 0);
inline constexpr cl_mem_flags   CL_MEM_WRITE_ONLY              = (1ULL << 1);
inline constexpr cl_mem_flags   CL_MEM_READ_ONLY               = (1ULL << 2);
inline constexpr cl_mem_flags   CL_MEM_USE_HOST_PTR            = (1ULL << 3);
inline constexpr cl_mem_flags   CL_MEM_ALLOC_HOST_PTR          = (1ULL << 4);
inline constexpr cl_mem_flags   CL_MEM_COPY_HOST_PTR           = (1ULL << 5);
inline constexpr cl_mem_object_type CL_MEM_OBJECT_IMAGE2D      = 0x10F1;
inline constexpr cl_channel_order   CL_RGBA                    = 0x10B5;
inline constexpr cl_channel_type    CL_UNSIGNED_INT16          = 0x10DB;
inline constexpr cl_program_info    CL_PROGRAM_BINARY_SIZES    = 0x1165;
inline constexpr cl_program_info    CL_PROGRAM_BINARIES        = 0x1166;

using pfn_clGetPlatformIDs = cl_int (DREX_CL_API_CALL*)(cl_uint, cl_platform_id*, cl_uint*);
using pfn_clGetPlatformInfo = cl_int (DREX_CL_API_CALL*)(cl_platform_id, cl_platform_info, std::size_t, void*, std::size_t*);
using pfn_clGetDeviceIDs = cl_int (DREX_CL_API_CALL*)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
using pfn_clGetDeviceInfo = cl_int (DREX_CL_API_CALL*)(cl_device_id, cl_device_info, std::size_t, void*, std::size_t*);
using pfn_clCreateContext = cl_context (DREX_CL_API_CALL*)(const cl_context_properties*, cl_uint, const cl_device_id*, void (DREX_CL_API_CALL*)(const char*, const void*, std::size_t, void*), void*, cl_int*);
using pfn_clReleaseContext = cl_int (DREX_CL_API_CALL*)(cl_context);
using pfn_clCreateCommandQueue = cl_command_queue (DREX_CL_API_CALL*)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*);
using pfn_clReleaseCommandQueue = cl_int (DREX_CL_API_CALL*)(cl_command_queue);
using pfn_clCreateBuffer = cl_mem (DREX_CL_API_CALL*)(cl_context, cl_mem_flags, std::size_t, void*, cl_int*);
using pfn_clCreateImage = cl_mem (DREX_CL_API_CALL*)(cl_context, cl_mem_flags, const cl_image_format*, const cl_image_desc*, void*, cl_int*);
using pfn_clReleaseMemObject = cl_int (DREX_CL_API_CALL*)(cl_mem);
using pfn_clEnqueueWriteBuffer = cl_int (DREX_CL_API_CALL*)(cl_command_queue, cl_mem, cl_bool, std::size_t, std::size_t, const void*, cl_uint, const cl_event*, cl_event*);
using pfn_clEnqueueReadBuffer = cl_int (DREX_CL_API_CALL*)(cl_command_queue, cl_mem, cl_bool, std::size_t, std::size_t, void*, cl_uint, const cl_event*, cl_event*);
using pfn_clEnqueueCopyBuffer = cl_int (DREX_CL_API_CALL*)(cl_command_queue, cl_mem, cl_mem, std::size_t, std::size_t, std::size_t, cl_uint, const cl_event*, cl_event*);
using pfn_clCreateProgramWithSource = cl_program (DREX_CL_API_CALL*)(cl_context, cl_uint, const char**, const std::size_t*, cl_int*);
using pfn_clCreateProgramWithBinary = cl_program (DREX_CL_API_CALL*)(cl_context, cl_uint, const cl_device_id*, const std::size_t*, const unsigned char**, cl_int*, cl_int*);
using pfn_clGetProgramInfo = cl_int (DREX_CL_API_CALL*)(cl_program, cl_program_info, std::size_t, void*, std::size_t*);
using pfn_clBuildProgram = cl_int (DREX_CL_API_CALL*)(cl_program, cl_uint, const cl_device_id*, const char*, void (DREX_CL_API_CALL*)(cl_program, void*), void*);
using pfn_clReleaseProgram = cl_int (DREX_CL_API_CALL*)(cl_program);
using pfn_clCreateKernel = cl_kernel (DREX_CL_API_CALL*)(cl_program, const char*, cl_int*);
using pfn_clReleaseKernel = cl_int (DREX_CL_API_CALL*)(cl_kernel);
using pfn_clSetKernelArg = cl_int (DREX_CL_API_CALL*)(cl_kernel, cl_uint, std::size_t, const void*);
using pfn_clEnqueueNDRangeKernel = cl_int (DREX_CL_API_CALL*)(cl_command_queue, cl_kernel, cl_uint, const std::size_t*, const std::size_t*, const std::size_t*, cl_uint, const cl_event*, cl_event*);
using pfn_clFlush = cl_int (DREX_CL_API_CALL*)(cl_command_queue);
using pfn_clFinish = cl_int (DREX_CL_API_CALL*)(cl_command_queue);
using pfn_clWaitForEvents = cl_int (DREX_CL_API_CALL*)(cl_uint, const cl_event*);
using pfn_clReleaseEvent = cl_int (DREX_CL_API_CALL*)(cl_event);

struct OpenCLLib {
    void* handle = nullptr;
    pfn_clGetPlatformIDs          clGetPlatformIDs = nullptr;
    pfn_clGetPlatformInfo         clGetPlatformInfo = nullptr;
    pfn_clGetDeviceIDs            clGetDeviceIDs = nullptr;
    pfn_clGetDeviceInfo           clGetDeviceInfo = nullptr;
    pfn_clCreateContext           clCreateContext = nullptr;
    pfn_clReleaseContext          clReleaseContext = nullptr;
    pfn_clCreateCommandQueue      clCreateCommandQueue = nullptr;
    pfn_clReleaseCommandQueue     clReleaseCommandQueue = nullptr;
    pfn_clCreateBuffer            clCreateBuffer = nullptr;
    pfn_clCreateImage             clCreateImage = nullptr;
    pfn_clReleaseMemObject        clReleaseMemObject = nullptr;
    pfn_clEnqueueWriteBuffer      clEnqueueWriteBuffer = nullptr;
    pfn_clEnqueueReadBuffer       clEnqueueReadBuffer = nullptr;
    pfn_clEnqueueCopyBuffer       clEnqueueCopyBuffer = nullptr;
    pfn_clCreateProgramWithSource clCreateProgramWithSource = nullptr;
    pfn_clCreateProgramWithBinary clCreateProgramWithBinary = nullptr;
    pfn_clGetProgramInfo          clGetProgramInfo = nullptr;
    pfn_clBuildProgram            clBuildProgram = nullptr;
    pfn_clReleaseProgram          clReleaseProgram = nullptr;
    pfn_clCreateKernel            clCreateKernel = nullptr;
    pfn_clReleaseKernel           clReleaseKernel = nullptr;
    pfn_clSetKernelArg            clSetKernelArg = nullptr;
    pfn_clEnqueueNDRangeKernel    clEnqueueNDRangeKernel = nullptr;
    pfn_clFlush                   clFlush = nullptr;
    pfn_clFinish                  clFinish = nullptr;
    pfn_clWaitForEvents           clWaitForEvents = nullptr;
    pfn_clReleaseEvent            clReleaseEvent = nullptr;

    bool load() noexcept {
        if (handle) return true;
#if defined(_WIN32)
        handle = static_cast<void*>(LoadLibraryA("OpenCL.dll"));
#elif defined(__ANDROID__)
        const char* paths[] = {
            "/vendor/lib64/libOpenCL.so",
            "/system/vendor/lib64/libOpenCL.so",
            "libOpenCL.so",
            "/vendor/lib64/egl/libGLES_mali.so",
            "/system/lib64/libOpenCL.so",
        };
        for (const char* p : paths) {
            handle = dlopen(p, RTLD_NOW | RTLD_LOCAL);
            if (handle) break;
        }
#else
        const char* paths[] = {"libOpenCL.so.1", "libOpenCL.so"};
        for (const char* p : paths) {
            handle = dlopen(p, RTLD_NOW | RTLD_LOCAL);
            if (handle) break;
        }
#endif
        if (!handle) return false;

        auto sym = [&](const char* name) -> void* {
#if defined(_WIN32)
            return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), name));
#else
            return dlsym(handle, name);
#endif
        };

#define DREX_LOAD_CL(fn) fn = reinterpret_cast<pfn_##fn>(sym(#fn)); if (!fn) { unload(); return false; }
        DREX_LOAD_CL(clGetPlatformIDs);
        DREX_LOAD_CL(clGetPlatformInfo);
        DREX_LOAD_CL(clGetDeviceIDs);
        DREX_LOAD_CL(clGetDeviceInfo);
        DREX_LOAD_CL(clCreateContext);
        DREX_LOAD_CL(clReleaseContext);
        DREX_LOAD_CL(clCreateCommandQueue);
        DREX_LOAD_CL(clReleaseCommandQueue);
        DREX_LOAD_CL(clCreateBuffer);
        clCreateImage             = reinterpret_cast<pfn_clCreateImage>(sym("clCreateImage"));
        DREX_LOAD_CL(clReleaseMemObject);
        DREX_LOAD_CL(clEnqueueWriteBuffer);
        DREX_LOAD_CL(clEnqueueReadBuffer);
        clEnqueueCopyBuffer       = reinterpret_cast<pfn_clEnqueueCopyBuffer>(sym("clEnqueueCopyBuffer"));
        DREX_LOAD_CL(clCreateProgramWithSource);
        clCreateProgramWithBinary = reinterpret_cast<pfn_clCreateProgramWithBinary>(sym("clCreateProgramWithBinary"));
        clGetProgramInfo          = reinterpret_cast<pfn_clGetProgramInfo>(sym("clGetProgramInfo"));
        DREX_LOAD_CL(clBuildProgram);
        DREX_LOAD_CL(clReleaseProgram);
        DREX_LOAD_CL(clCreateKernel);
        DREX_LOAD_CL(clReleaseKernel);
        DREX_LOAD_CL(clSetKernelArg);
        DREX_LOAD_CL(clEnqueueNDRangeKernel);
        DREX_LOAD_CL(clFlush);
        DREX_LOAD_CL(clFinish);
        DREX_LOAD_CL(clWaitForEvents);
        DREX_LOAD_CL(clReleaseEvent);
#undef DREX_LOAD_CL
        return true;
    }

    void unload() noexcept {
        if (!handle) return;
#if defined(_WIN32)
        FreeLibrary(static_cast<HMODULE>(handle));
#else
        dlclose(handle);
#endif
        handle = nullptr;
    }
};

} // namespace drex::hal::cldyn
