#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <utility>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <malloc.h>
#else
#  include <sys/mman.h>
#  if defined(__linux__) && !defined(__ANDROID__) // Android kills apps for system calls it does not expect
#    include <sys/syscall.h>
#    include <unistd.h>
#    if defined(SYS_mbind) && defined(SYS_get_mempolicy)
#      define DREX_HAS_MBIND 1
#    endif
#  endif
#endif

namespace drex {

// Physical memory that can be used without swapping (0 = unknown)
inline std::size_t available_ram_bytes() noexcept {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    // The second limit is memory that can still be committed
    return GlobalMemoryStatusEx(&ms) ? static_cast<std::size_t>(std::min(ms.ullAvailPhys, ms.ullAvailPageFile)) : 0;
#elif defined(__linux__)
    std::size_t kb = 0;
    if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[128];
        while (std::fgets(line, sizeof(line), f))
            if (std::sscanf(line, "MemAvailable: %zu kB", &kb) == 1) break;
        std::fclose(f);
    }
    return kb * 1024;
#else
    return 0;
#endif
}

// Memory this process occupies right now (0 = unknown): its own, and pages of mapped files
struct ResidentMemory { std::size_t own = 0, files = 0; };
inline ResidentMemory resident_memory() noexcept {
    ResidentMemory m;
#if defined(__linux__)
    if (std::FILE* f = std::fopen("/proc/self/status", "r")) {
        char line[128];
        std::size_t kb = 0;
        while (std::fgets(line, sizeof(line), f)) {
            if (std::sscanf(line, "RssAnon: %zu kB", &kb) == 1) m.own = kb * 1024;
            if (std::sscanf(line, "RssFile: %zu kB", &kb) == 1) m.files = kb * 1024;
        }
        std::fclose(f);
    }
#endif
    return m;
}

} // namespace drex

namespace drex::numa {

// ============================================================================
// Cross-Platform NUMA-Aware Allocation, Binding & First-Touch Sharding
//
// - Windows: `VirtualAllocExNuma` when numa_node >= 0 (page-aligned >=4KB),
//            else `_aligned_malloc`.
// - Linux: `mmap` & `mbind` (`MPOL_BIND` / `MPOL_INTERLEAVE`) as system calls, so libnuma is not needed; else `posix_memalign`.
// - `shard_buffer_by_workers`: partitions buffers along worker `[b0, b1)`
//            ranges, binds each worker's pages (Linux), and touches 1 byte per
//            4KB page from each pinned worker thread for deterministic OS
//            local-socket first-touch physical placement.
// ============================================================================

#if defined(DREX_HAS_MBIND)
// linux/mempolicy.h
struct NodeMask { unsigned long bits[16] = {}; static constexpr unsigned long kNodes = sizeof(bits) * 8; };
inline constexpr int kMpolBind = 2, kMpolInterleave = 3, kMpolMemsAllowed = 4, kMpolMove = 2;

inline bool mempolicy_available() noexcept { // containers may forbid it, kernels may lack it
    static const bool ok = syscall(SYS_get_mempolicy, nullptr, nullptr, 0UL, nullptr, 0UL) == 0;
    return ok;
}
// Whole pages only; a failure leaves the pages where they are
inline void set_policy(void* ptr, std::size_t bytes, int mode, const NodeMask& nodes, int flags) noexcept {
    const std::uintptr_t beg = reinterpret_cast<std::uintptr_t>(ptr) & ~std::uintptr_t{4095};
    const std::uintptr_t end = (reinterpret_cast<std::uintptr_t>(ptr) + bytes + 4095) & ~std::uintptr_t{4095};
    (void)syscall(SYS_mbind, beg, static_cast<unsigned long>(end - beg), mode, nodes.bits, NodeMask::kNodes + 1, flags);
}
inline bool one_node(int node, NodeMask& mask) noexcept {
    if (node < 0 || static_cast<unsigned long>(node) >= NodeMask::kNodes) return false;
    mask.bits[static_cast<std::size_t>(node) / (8 * sizeof(long))] |= 1UL << (static_cast<std::size_t>(node) % (8 * sizeof(long)));
    return true;
}
#endif

inline void* alloc_on_node(std::size_t bytes, std::size_t alignment, int numa_node) {
    if (bytes == 0) return nullptr;
    const std::size_t align = std::max<std::size_t>(64, alignment);
    if (bytes > std::numeric_limits<std::size_t>::max() - align - 4096) throw std::bad_alloc();
    const std::size_t aligned_bytes = (bytes + align - 1) & ~(align - 1);

#if defined(DREX_HAS_MBIND)
    if (NodeMask node; numa_node >= 0 && align <= 4096 && mempolicy_available() && one_node(numa_node, node)) {
        void* p = ::mmap(nullptr, aligned_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
        set_policy(p, aligned_bytes, kMpolBind, node, 0);
        return p;
    }
#endif
#if defined(_WIN32)
    if (numa_node >= 0) {
        constexpr std::size_t kPageSize = 4096;
        const std::size_t page_bytes = (aligned_bytes + kPageSize - 1) & ~(kPageSize - 1);
        void* p = VirtualAllocExNuma(GetCurrentProcess(), nullptr, page_bytes,
                                     MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE,
                                     static_cast<DWORD>(numa_node));
        if (p) return p;
    }
    void* p = _aligned_malloc(aligned_bytes, align);
    if (!p) throw std::bad_alloc();
    return p;
#else
    void* p = nullptr;
    if (posix_memalign(&p, align, aligned_bytes) != 0 || !p) {
        throw std::bad_alloc();
    }
    return p;
#endif
}

inline void free_on_node(void* p, std::size_t bytes, std::size_t alignment, int numa_node) noexcept {
    if (!p) return;
#if defined(DREX_HAS_MBIND)
    const std::size_t align = std::max<std::size_t>(64, alignment);
    if (NodeMask node; numa_node >= 0 && align <= 4096 && mempolicy_available() && one_node(numa_node, node)) {
        ::munmap(p, (bytes + align - 1) & ~(align - 1));
        return;
    }
#else
    (void)bytes;
    (void)alignment;
#endif
#if defined(_WIN32)
    if (numa_node >= 0) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (VirtualQuery(p, &mbi, sizeof(mbi)) == sizeof(mbi) && mbi.AllocationBase == p &&
            mbi.Type == MEM_PRIVATE && mbi.State != MEM_FREE) {
            // Confirm it came from VirtualAllocExNuma rather than CRT _aligned_malloc before calling VirtualFree
            if (VirtualFree(p, 0, MEM_RELEASE)) return;
        }
    }
    _aligned_free(p);
#else
    (void)numa_node;
    std::free(p);
#endif
}

inline void advise_interleave(void* ptr, std::size_t bytes) noexcept {
#if defined(DREX_HAS_MBIND)
    if (!ptr || bytes < 4096 || !mempolicy_available()) return;
    NodeMask allowed;
    if (syscall(SYS_get_mempolicy, nullptr, allowed.bits, NodeMask::kNodes + 1, nullptr, static_cast<unsigned long>(kMpolMemsAllowed)) == 0)
        set_policy(ptr, bytes, kMpolInterleave, allowed, 0);
#else
    (void)ptr;
    (void)bytes;
#endif
}

inline void bind_range_to_node(void* ptr, std::size_t bytes, std::uint32_t numa_node) noexcept {
#if defined(DREX_HAS_MBIND)
    if (NodeMask node; ptr && bytes >= 4096 && mempolicy_available() && one_node(static_cast<int>(numa_node), node))
        set_policy(ptr, bytes, kMpolBind, node, kMpolMove);
#else
    (void)ptr;
    (void)bytes;
    (void)numa_node;
#endif
}

// First-touch and bind `[0, total_bytes)` partitions across active worker threads
// so each NUMA socket holds physical pages matching its `[n0, n1)` static slice.
template <typename Pool>
inline void shard_buffer_by_workers(void* ptr, std::size_t total_bytes, Pool& pool) noexcept {
    if (!ptr || total_bytes < 4096 || !pool.numa_aware() || pool.num_workers() <= 1) return;
    std::uint8_t* base = static_cast<std::uint8_t*>(ptr);
    pool.parallel_for_static(total_bytes, 4096, pool.num_workers(),
        [&](std::size_t b0, std::size_t b1, std::size_t wid) {
            if (b1 <= b0) return;
            bind_range_to_node(base + b0, b1 - b0, pool.worker_numa_node(wid));
            volatile std::uint8_t* vbase = base;
            for (std::size_t off = b0; off < b1; off += 4096) {
                std::uint8_t tmp = vbase[off];
                vbase[off] = tmp;
            }
        });
}

// Linux mbind per-row sharding for zero-copy mmap weight tensors (read-only pages).
template <typename Pool>
inline void bind_tensor_rows_by_workers(const void* ptr, std::size_t rows, std::size_t row_bytes, Pool& pool) noexcept {
#if defined(DREX_HAS_MBIND)
    if (!ptr || rows == 0 || row_bytes == 0 || !pool.numa_aware() || pool.numa_nodes() <= 1) return;
    if (rows * row_bytes < 8192 || pool.num_workers() <= 1) return;
    std::uint8_t* base = const_cast<std::uint8_t*>(static_cast<const std::uint8_t*>(ptr));
    pool.parallel_for_static(rows, 1, pool.num_workers(),
        [&](std::size_t r0, std::size_t r1, std::size_t wid) {
            if (r1 <= r0) return;
            bind_range_to_node(base + r0 * row_bytes, (r1 - r0) * row_bytes, pool.worker_numa_node(wid));
        });
#else
    (void)ptr; (void)rows; (void)row_bytes; (void)pool;
#endif
}

// ============================================================================
// Virtual-Reserve / NUMA-Sharded Contiguous Buffer (`NumaBuffer<T>`)
// Eliminates Worker-0 zero-init bottleneck on BOTH Windows & Linux:
//   - reserve_only = true: reserves VA (`VirtualAlloc(MEM_RESERVE)` / `mmap`)
//     with ZERO physical page faults on Worker 0!
//   - commit_sharded(pool) / commit_by_kv_head(...): commits & faults each
//     page directly onto the target worker's local NUMA node via
//     `VirtualAllocExNuma(MEM_COMMIT)` (Windows) or `mbind(MPOL_BIND)` (Linux).
// ============================================================================
template <typename T>
class NumaBuffer {
public:
    NumaBuffer() noexcept = default;

    explicit NumaBuffer(std::size_t count, bool reserve_only = false)
        : size_(count) {
        if (count == 0) return;
        if (count > (std::numeric_limits<std::size_t>::max() - 4096) / sizeof(T)) {
            throw std::bad_alloc();
        }
        const std::size_t raw_bytes = count * sizeof(T);
        constexpr std::size_t kPage = 4096;
        const std::size_t page_bytes = (raw_bytes + kPage - 1) & ~(kPage - 1);
        if (reserve_only && raw_bytes >= kPage) {
#if defined(_WIN32)
            void* p = VirtualAlloc(nullptr, page_bytes, MEM_RESERVE, PAGE_READWRITE);
            if (p) {
                data_ = static_cast<T*>(p);
                capacity_bytes_ = page_bytes;
                os_vm_ = true;
                return;
            }
#else
            void* p = ::mmap(nullptr, page_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p != MAP_FAILED) {
                data_ = static_cast<T*>(p);
                capacity_bytes_ = page_bytes;
                os_vm_ = true;
                return;
            }
#endif
        }
        capacity_bytes_ = (raw_bytes + 63) & ~std::size_t(63);
        data_ = static_cast<T*>(alloc_on_node(capacity_bytes_, 64, -1));
        if (!reserve_only) {
            std::memset(data_, 0, raw_bytes);
        }
    }

    ~NumaBuffer() noexcept { release(); }

    NumaBuffer(const NumaBuffer&) = delete;
    NumaBuffer& operator=(const NumaBuffer&) = delete;

    NumaBuffer(NumaBuffer&& o) noexcept
        : data_(o.data_), size_(o.size_), capacity_bytes_(o.capacity_bytes_), os_vm_(o.os_vm_) {
        o.data_ = nullptr; o.size_ = 0; o.capacity_bytes_ = 0; o.os_vm_ = false;
    }

    NumaBuffer& operator=(NumaBuffer&& o) noexcept {
        if (this != &o) {
            release();
            data_ = o.data_; size_ = o.size_; capacity_bytes_ = o.capacity_bytes_; os_vm_ = o.os_vm_;
            o.data_ = nullptr; o.size_ = 0; o.capacity_bytes_ = 0; o.os_vm_ = false;
        }
        return *this;
    }

    void release() noexcept {
        if (!data_) return;
        if (os_vm_) {
#if defined(_WIN32)
            VirtualFree(data_, 0, MEM_RELEASE);
#else
            ::munmap(data_, capacity_bytes_);
#endif
        } else {
            free_on_node(data_, capacity_bytes_, 64, -1);
        }
        data_ = nullptr; size_ = 0; capacity_bytes_ = 0; os_vm_ = false;
    }

    void commit_all() noexcept {
        if (!data_ || capacity_bytes_ == 0 || !os_vm_) return;
#if defined(_WIN32)
        (void)VirtualAlloc(data_, capacity_bytes_, MEM_COMMIT, PAGE_READWRITE);
#endif
    }

    template <typename Pool>
    void commit_sharded(Pool& pool) noexcept {
        if (!data_ || capacity_bytes_ == 0) return;
        if (!pool.numa_aware() || pool.num_workers() <= 1 || capacity_bytes_ < 4096) {
            commit_all();
            return;
        }
        std::uint8_t* base = reinterpret_cast<std::uint8_t*>(data_);
        pool.parallel_for_static(capacity_bytes_, 4096, pool.num_workers(),
            [&](std::size_t b0, std::size_t b1, std::size_t wid) {
                if (b1 <= b0) return;
                const std::uint32_t node = pool.worker_numa_node(wid);
#if defined(_WIN32)
                if (os_vm_) {
                    if (!VirtualAllocExNuma(GetCurrentProcess(), base + b0, b1 - b0,
                                            MEM_COMMIT, PAGE_READWRITE, static_cast<DWORD>(node))) {
                        (void)VirtualAlloc(base + b0, b1 - b0, MEM_COMMIT, PAGE_READWRITE);
                    }
                }
#else
                bind_range_to_node(base + b0, b1 - b0, node);
#endif
                volatile std::uint8_t* vbase = base;
                for (std::size_t off = b0; off < b1; off += 4096) {
                    vbase[off] = 0;
                }
            });
    }

    template <typename Pool>
    void commit_by_kv_head(std::size_t batch_size,
                           std::size_t num_layers,
                           std::size_t num_kv_heads,
                           std::size_t head_bytes,
                           Pool& pool) noexcept {
        if (!data_ || capacity_bytes_ == 0) return;
        if (!pool.numa_aware() || pool.num_workers() <= 1 || num_kv_heads == 0 || head_bytes == 0) {
            commit_all();
            return;
        }

        const std::size_t active = pool.num_workers();
        std::uint8_t* base = reinterpret_cast<std::uint8_t*>(data_);
        const std::size_t layer_bytes = num_kv_heads * head_bytes;
        const std::size_t batch_bytes = num_layers * layer_bytes;

        pool.parallel_workers(active, [&](std::size_t wid, std::size_t n_act) {
            const std::uint32_t node = pool.worker_numa_node(wid);
            for (std::size_t b = 0; b < batch_size; ++b) {
                for (std::size_t l = 0; l < num_layers; ++l) {
                    for (std::size_t h = 0; h < num_kv_heads; ++h) {
                        const std::size_t owner = std::min(n_act - 1, (h * n_act) / num_kv_heads);
                        if (owner != wid) continue;
                        const std::size_t off_beg = b * batch_bytes + l * layer_bytes + h * head_bytes;
                        const std::size_t off_end = std::min(capacity_bytes_, off_beg + head_bytes);
                        const std::size_t pg_beg  = (off_beg + 4095) & ~std::size_t(4095);
                        const std::size_t pg_end  = (h + 1 < num_kv_heads) ? (off_end & ~std::size_t(4095)) : off_end;
                        if (pg_end > pg_beg) {
#if defined(_WIN32)
                            if (os_vm_) {
                                if (!VirtualAllocExNuma(GetCurrentProcess(), base + pg_beg, pg_end - pg_beg,
                                                        MEM_COMMIT, PAGE_READWRITE, static_cast<DWORD>(node))) {
                                    (void)VirtualAlloc(base + pg_beg, pg_end - pg_beg, MEM_COMMIT, PAGE_READWRITE);
                                }
                            }
#else
                            bind_range_to_node(base + pg_beg, pg_end - pg_beg, node);
#endif
                            volatile std::uint8_t* vbase = base;
                            for (std::size_t off = pg_beg; off < pg_end; off += 4096) {
                                vbase[off] = 0;
                            }
                        }
                    }
                }
            }
        });
        // Commit any sub-page straddling boundaries cleanly after node-local commits
        commit_all();
    }

    void resize(std::size_t new_count) {
        if (new_count <= size_) { size_ = new_count; return; }
        const std::size_t new_bytes = new_count * sizeof(T);
        if (data_ && new_bytes <= capacity_bytes_) {
            commit_all();
            std::memset(reinterpret_cast<std::uint8_t*>(data_) + size_ * sizeof(T), 0,
                        new_bytes - size_ * sizeof(T));
            size_ = new_count;
            return;
        }
        NumaBuffer grown(new_count, false);
        if (data_ && size_ > 0) {
            commit_all();
            std::memcpy(grown.data_, data_, size_ * sizeof(T));
        }
        *this = std::move(grown);
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    std::size_t capacity_bytes() const noexcept { return capacity_bytes_; }
    bool empty() const noexcept { return size_ == 0; }
    bool is_os_vm() const noexcept { return os_vm_; }

private:
    T*          data_           = nullptr;
    std::size_t size_           = 0;
    std::size_t capacity_bytes_ = 0;
    bool        os_vm_          = false;
};

// Zeroed bytes in 2 MB pages where the system offers them (Linux). Large pages need no privileges there; other
// systems get ordinary pages.
class LargePageBuffer {
public:
    LargePageBuffer() = default;
    explicit LargePageBuffer(std::size_t bytes) : size_(bytes) {
        if (bytes == 0) return;
#if defined(_WIN32)
        p_ = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (p_ == nullptr) throw std::bad_alloc();
#else
        constexpr std::size_t kLarge = std::size_t{2} << 20, kPage = 4096;
        mapped_ = (bytes + kPage - 1) / kPage * kPage + kLarge;
        void* m = ::mmap(nullptr, mapped_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) throw std::bad_alloc();
        base_ = m;
        p_ = reinterpret_cast<void*>((reinterpret_cast<std::uintptr_t>(m) + kLarge - 1) & ~(kLarge - 1));
#  ifdef MADV_HUGEPAGE
        (void)::madvise(p_, bytes, MADV_HUGEPAGE);
#  endif
#endif
    }
    ~LargePageBuffer() { release(); }
    LargePageBuffer(LargePageBuffer&& o) noexcept { swap(o); }
    LargePageBuffer& operator=(LargePageBuffer&& o) noexcept { if (this != &o) { release(); swap(o); } return *this; }
    LargePageBuffer(const LargePageBuffer&) = delete;
    LargePageBuffer& operator=(const LargePageBuffer&) = delete;

    std::uint8_t* data() const noexcept { return static_cast<std::uint8_t*>(p_); }
    std::size_t size() const noexcept { return size_; }

private:
    void swap(LargePageBuffer& o) noexcept { std::swap(p_, o.p_); std::swap(size_, o.size_); std::swap(base_, o.base_); std::swap(mapped_, o.mapped_); }
    void release() noexcept {
#if defined(_WIN32)
        if (p_ != nullptr) (void)VirtualFree(p_, 0, MEM_RELEASE);
#else
        if (base_ != nullptr) (void)::munmap(base_, mapped_);
#endif
        p_ = base_ = nullptr;
        size_ = mapped_ = 0;
    }
    void* p_ = nullptr;
    std::size_t size_ = 0;
    void* base_ = nullptr;
    std::size_t mapped_ = 0;
};

} // namespace drex::numa
