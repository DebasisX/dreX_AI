#pragma once

#include "drex/profiler/compiled_config.hpp"
#include "drex/common/numa_mem.hpp"
#include "drex/common/status.hpp"

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>

#if defined(_WIN32)
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace drex {

// Take the pages of a read-only file mapping out of this process's memory. The contents stay valid: the next access
// reads them again from the operating system's file cache or the disk.
inline void release_file_pages(const void* p, std::size_t bytes) noexcept {
    constexpr std::uintptr_t kPage = 4096;
    const std::uintptr_t a = (reinterpret_cast<std::uintptr_t>(p) + kPage - 1) & ~(kPage - 1);
    const std::uintptr_t b = (reinterpret_cast<std::uintptr_t>(p) + bytes) & ~(kPage - 1);
    if (b <= a) return;
#if defined(_WIN32)
    (void)VirtualUnlock(reinterpret_cast<void*>(a), b - a); // pages that are not locked leave the working set
#elif defined(MADV_DONTNEED)
    (void)::madvise(reinterpret_cast<void*>(a), b - a, MADV_DONTNEED);
#endif
}

// ============================================================================
// Zero-Copy Read-Only Memory-Mapped File (Windows + POSIX)
// Maps weights directly from disk into virtual memory: ZERO heap copies!
// ============================================================================
class MmapFile {
public:
    MmapFile() noexcept = default;
    ~MmapFile() noexcept { close(); }

    MmapFile(const MmapFile&) = delete;
    MmapFile& operator=(const MmapFile&) = delete;

    MmapFile(MmapFile&& other) noexcept
        : data_(other.data_), size_(other.size_)
#if defined(_WIN32)
          , file_handle_(other.file_handle_), map_handle_(other.map_handle_)
#else
          , fd_(other.fd_)
#endif
    {
        other.data_ = nullptr;
        other.size_ = 0;
#if defined(_WIN32)
        other.file_handle_ = INVALID_HANDLE_VALUE;
        other.map_handle_  = nullptr;
#else
        other.fd_ = -1;
#endif
    }

    MmapFile& operator=(MmapFile&& other) noexcept {
        if (this != &other) {
            close();
            data_ = other.data_;
            size_ = other.size_;
#if defined(_WIN32)
            file_handle_ = other.file_handle_;
            map_handle_  = other.map_handle_;
            other.file_handle_ = INVALID_HANDLE_VALUE;
            other.map_handle_  = nullptr;
#else
            fd_ = other.fd_;
            other.fd_ = -1;
#endif
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    static Result<MmapFile> open(const std::filesystem::path& path, bool prefetch = true) {
        MmapFile f;
#if defined(_WIN32)
        f.file_handle_ = CreateFileW(
            path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (f.file_handle_ == INVALID_HANDLE_VALUE) {
            return fail(ErrorCode::IoError, "CreateFile failed: " + path.string());
        }
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(f.file_handle_, &li) || li.QuadPart <= 0) {
            f.close();
            return fail(ErrorCode::IoError, "Invalid or empty file: " + path.string());
        }
        f.size_ = static_cast<std::size_t>(li.QuadPart);
        f.map_handle_ = CreateFileMappingW(f.file_handle_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!f.map_handle_) {
            f.close();
            return fail(ErrorCode::IoError, "CreateFileMapping failed: " + path.string());
        }
        f.data_ = static_cast<const std::uint8_t*>(
            MapViewOfFile(f.map_handle_, FILE_MAP_READ, 0, 0, 0));
        if (!f.data_) {
            f.close();
            return fail(ErrorCode::IoError, "MapViewOfFile failed: " + path.string());
        }
#if defined(_WIN32_WINNT) && (_WIN32_WINNT >= 0x0602)
        if (prefetch) {
            WIN32_MEMORY_RANGE_ENTRY range{const_cast<std::uint8_t*>(f.data_), f.size_};
            PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0);
        }
#else
        (void)prefetch;
#endif
#else
        f.fd_ = ::open(path.c_str(), O_RDONLY);
        if (f.fd_ < 0) {
            return fail(ErrorCode::IoError, "open() failed: " + path.string());
        }
        struct stat st{};
        if (::fstat(f.fd_, &st) != 0 || st.st_size <= 0) {
            f.close();
            return fail(ErrorCode::IoError, "Invalid or empty file: " + path.string());
        }
        f.size_ = static_cast<std::size_t>(st.st_size);
        void* mapped = ::mmap(nullptr, f.size_, PROT_READ, MAP_PRIVATE, f.fd_, 0);
        if (mapped == MAP_FAILED) {
            f.close();
            return fail(ErrorCode::IoError, "mmap() failed: " + path.string());
        }
        f.data_ = static_cast<const std::uint8_t*>(mapped);
#ifdef MADV_HUGEPAGE
        ::madvise(mapped, f.size_, MADV_HUGEPAGE);
#endif
        {
            const char* nv = std::getenv("DREX_NUMA");
            bool use_numa = cfg::kNumaAware;
            if (nv && nv[0] != '\0') {
                std::string_view sv(nv);
                use_numa = (sv == "1" || sv == "true" || sv == "TRUE" || sv == "on" || sv == "ON" || sv == "yes" || sv == "YES");
            }
            if (use_numa) numa::advise_interleave(mapped, f.size_);
        }
        if (prefetch) {
#ifdef MADV_WILLNEED
            ::madvise(mapped, f.size_, MADV_WILLNEED);
#endif
        }
#endif
        return f;
    }

    void close() noexcept {
#if defined(_WIN32)
        if (data_) { UnmapViewOfFile(data_); data_ = nullptr; }
        if (map_handle_) { CloseHandle(map_handle_); map_handle_ = nullptr; }
        if (file_handle_ != INVALID_HANDLE_VALUE) { CloseHandle(file_handle_); file_handle_ = INVALID_HANDLE_VALUE; }
#else
        if (data_) { ::munmap(const_cast<std::uint8_t*>(data_), size_); data_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
        size_ = 0;
    }

    const std::uint8_t* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    bool contains(const std::uint8_t* p, std::size_t bytes) const noexcept {
        const auto a = reinterpret_cast<std::uintptr_t>(p), base = reinterpret_cast<std::uintptr_t>(data_);
        return data_ != nullptr && a >= base && bytes <= size_ && a - base <= size_ - bytes;
    }
    bool valid() const noexcept { return data_ != nullptr && size_ > 0; }

private:
    const std::uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
#if defined(_WIN32)
    HANDLE file_handle_ = INVALID_HANDLE_VALUE;
    HANDLE map_handle_  = nullptr;
#else
    int fd_ = -1;
#endif
};

} // namespace drex
