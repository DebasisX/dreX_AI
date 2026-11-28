#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <span>
#include <type_traits>
#include <vector>

#if defined(__has_include)
#if __has_include(<mdspan>)
#include <mdspan>
#endif
#endif

#if defined(KAI_HAS_LIBNUMA) && defined(__linux__)
#include <numa.h>
#endif

namespace kai {

// ============================================================================
// Portable BF16 type (exact 2-byte storage, zero-overhead bit representation)
// ============================================================================
struct bf16 {
    std::uint16_t bits = 0;

    constexpr bf16() noexcept = default;
    explicit constexpr bf16(std::uint16_t raw) noexcept : bits(raw) {}

    static inline bf16 from_float(float v) noexcept {
        std::uint32_t u = std::bit_cast<std::uint32_t>(v);
        if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
            return bf16{static_cast<std::uint16_t>(0x7FC0U)}; // canonical qNaN
        }
        // Round-to-nearest-even (RNE)
        std::uint32_t lsb = (u >> 16) & 1U;
        std::uint32_t rounded = u + 0x7FFFU + lsb;
        return bf16{static_cast<std::uint16_t>(rounded >> 16)};
    }

    inline float to_float() const noexcept {
        std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
        return std::bit_cast<float>(u);
    }

    explicit inline operator float() const noexcept { return to_float(); }
};

static_assert(sizeof(bf16) == 2, "bf16 must be exactly 2 bytes");
static_assert(std::is_trivially_copyable_v<bf16>, "bf16 must be trivially copyable");

// ============================================================================
// 64-byte Cache-Line Aligned + Optional NUMA-Aware Allocator for std::vector
// ============================================================================
template <typename T, std::size_t Alignment = 64>
struct AlignedAllocator {
    using value_type = T;
    int numa_node = -1; // -1 = local / first-touch

    constexpr AlignedAllocator() noexcept = default;
    explicit constexpr AlignedAllocator(int node) noexcept : numa_node(node) {}

    template <typename U>
    constexpr AlignedAllocator(const AlignedAllocator<U, Alignment>& other) noexcept
        : numa_node(other.numa_node) {}

    [[nodiscard]] T* allocate(std::size_t n) {
        if (n == 0) return nullptr;
        std::size_t bytes = n * sizeof(T);
        std::size_t aligned_bytes = (bytes + Alignment - 1) & ~(Alignment - 1);

#if defined(KAI_HAS_LIBNUMA) && defined(__linux__)
        if (numa_node >= 0 && numa_available() != -1) {
            void* p = numa_alloc_onnode(aligned_bytes, numa_node);
            if (!p) throw std::bad_alloc();
            return static_cast<T*>(p);
        }
#endif
#if defined(_WIN32)
        void* p = _aligned_malloc(aligned_bytes, Alignment);
        if (!p) throw std::bad_alloc();
        return static_cast<T*>(p);
#else
        void* p = nullptr;
        if (posix_memalign(&p, Alignment, aligned_bytes) != 0 || !p) {
            throw std::bad_alloc();
        }
        return static_cast<T*>(p);
#endif
    }

    void deallocate(T* p, std::size_t n) noexcept {
        if (!p) return;
#if defined(KAI_HAS_LIBNUMA) && defined(__linux__)
        if (numa_node >= 0 && numa_available() != -1) {
            std::size_t bytes = n * sizeof(T);
            std::size_t aligned_bytes = (bytes + Alignment - 1) & ~(Alignment - 1);
            numa_free(p, aligned_bytes);
            return;
        }
#endif
#if defined(_WIN32)
        _aligned_free(p);
#else
        std::free(p);
#endif
    }

    template <typename U>
    struct rebind {
        using other = AlignedAllocator<U, Alignment>;
    };

    bool operator==(const AlignedAllocator& o) const noexcept {
        return numa_node == o.numa_node;
    }
};

// Simple vector alias: NO matrix class!
template <typename T>
using aligned_vector = std::vector<T, AlignedAllocator<T, 64>>;

// ============================================================================
// C++23 std::mdspan (with lightweight zero-overhead fallback if stdlib lacks it)
// ============================================================================
#if defined(__cpp_lib_mdspan) && __cpp_lib_mdspan >= 202207L

template <typename T>
using mdspan1d = std::mdspan<T, std::dextents<std::size_t, 1>>;

template <typename T>
using mdspan2d = std::mdspan<T, std::dextents<std::size_t, 2>>;

template <typename T>
using mdspan3d = std::mdspan<T, std::dextents<std::size_t, 3>>;

template <typename T>
using mdspan4d = std::mdspan<T, std::dextents<std::size_t, 4>>;

template <typename T>
using mdspan2d_strided = std::mdspan<T, std::dextents<std::size_t, 2>, std::layout_stride>;

template <typename T>
inline mdspan2d_strided<T> make_strided_2d(T* ptr, std::size_t rows, std::size_t cols,
                                           std::size_t row_stride, std::size_t col_stride = 1) noexcept {
    using ext_t = std::dextents<std::size_t, 2>;
    std::array<std::size_t, 2> strides{row_stride, col_stride};
    std::layout_stride::mapping<ext_t> mapping{ext_t{rows, cols}, strides};
    return mdspan2d_strided<T>(ptr, mapping);
}

#else

// Minimal C++23-compatible mdspan shim (exact same API: extent(d), data_handle(), operator[](i,j))
template <std::size_t Rank>
struct dextents {
    std::array<std::size_t, Rank> dims{};
    constexpr dextents() noexcept = default;
    template <typename... Ts>
        requires (sizeof...(Ts) == Rank)
    constexpr dextents(Ts... ds) noexcept : dims{static_cast<std::size_t>(ds)...} {}
    constexpr std::size_t extent(std::size_t r) const noexcept { return dims[r]; }
    static constexpr std::size_t rank() noexcept { return Rank; }
};

template <typename T>
class mdspan1d {
public:
    using element_type = T;
    constexpr mdspan1d() noexcept = default;
    constexpr mdspan1d(T* p, std::size_t d0) noexcept : ptr_(p), d0_(d0) {}
    constexpr T* data_handle() const noexcept { return ptr_; }
    constexpr std::size_t extent(std::size_t r) const noexcept { return r == 0 ? d0_ : 0; }
    constexpr std::size_t size() const noexcept { return d0_; }
    constexpr bool empty() const noexcept { return d0_ == 0; }
    constexpr T& operator[](std::size_t i) const noexcept { return ptr_[i]; }
private:
    T* ptr_ = nullptr;
    std::size_t d0_ = 0;
};

template <typename T>
class mdspan2d {
public:
    using element_type = T;
    constexpr mdspan2d() noexcept = default;
    constexpr mdspan2d(T* p, std::size_t r, std::size_t c) noexcept : ptr_(p), d0_(r), d1_(c) {}
    constexpr T* data_handle() const noexcept { return ptr_; }
    constexpr std::size_t extent(std::size_t r) const noexcept { return r == 0 ? d0_ : d1_; }
    constexpr std::size_t size() const noexcept { return d0_ * d1_; }
    constexpr bool empty() const noexcept { return d0_ == 0 || d1_ == 0; }
    constexpr T& operator[](std::size_t i, std::size_t j) const noexcept { return ptr_[i * d1_ + j]; }
private:
    T* ptr_ = nullptr;
    std::size_t d0_ = 0;
    std::size_t d1_ = 0;
};

template <typename T>
class mdspan3d {
public:
    using element_type = T;
    constexpr mdspan3d() noexcept = default;
    constexpr mdspan3d(T* p, std::size_t d0, std::size_t d1, std::size_t d2) noexcept
        : ptr_(p), d0_(d0), d1_(d1), d2_(d2) {}
    constexpr T* data_handle() const noexcept { return ptr_; }
    constexpr std::size_t extent(std::size_t r) const noexcept {
        return r == 0 ? d0_ : (r == 1 ? d1_ : d2_);
    }
    constexpr std::size_t size() const noexcept { return d0_ * d1_ * d2_; }
    constexpr T& operator[](std::size_t i, std::size_t j, std::size_t k) const noexcept {
        return ptr_[(i * d1_ + j) * d2_ + k];
    }
private:
    T* ptr_ = nullptr;
    std::size_t d0_ = 0, d1_ = 0, d2_ = 0;
};

template <typename T>
class mdspan4d {
public:
    using element_type = T;
    constexpr mdspan4d() noexcept = default;
    constexpr mdspan4d(T* p, std::size_t d0, std::size_t d1, std::size_t d2, std::size_t d3) noexcept
        : ptr_(p), d0_(d0), d1_(d1), d2_(d2), d3_(d3) {}
    constexpr T* data_handle() const noexcept { return ptr_; }
    constexpr std::size_t extent(std::size_t r) const noexcept {
        return r == 0 ? d0_ : (r == 1 ? d1_ : (r == 2 ? d2_ : d3_));
    }
    constexpr std::size_t size() const noexcept { return d0_ * d1_ * d2_ * d3_; }
    constexpr T& operator[](std::size_t i, std::size_t j, std::size_t k, std::size_t l) const noexcept {
        return ptr_[((i * d1_ + j) * d2_ + k) * d3_ + l];
    }
private:
    T* ptr_ = nullptr;
    std::size_t d0_ = 0, d1_ = 0, d2_ = 0, d3_ = 0;
};

template <typename T>
class mdspan2d_strided {
public:
    using element_type = T;
    constexpr mdspan2d_strided() noexcept = default;
    constexpr mdspan2d_strided(T* p, std::size_t r, std::size_t c,
                               std::size_t s0, std::size_t s1) noexcept
        : ptr_(p), d0_(r), d1_(c), s0_(s0), s1_(s1) {}
    constexpr T* data_handle() const noexcept { return ptr_; }
    constexpr std::size_t extent(std::size_t r) const noexcept { return r == 0 ? d0_ : d1_; }
    constexpr std::size_t stride(std::size_t r) const noexcept { return r == 0 ? s0_ : s1_; }
    constexpr T& operator[](std::size_t i, std::size_t j) const noexcept {
        return ptr_[i * s0_ + j * s1_];
    }
private:
    T* ptr_ = nullptr;
    std::size_t d0_ = 0, d1_ = 0, s0_ = 0, s1_ = 1;
};

template <typename T>
inline mdspan2d_strided<T> make_strided_2d(T* ptr, std::size_t rows, std::size_t cols,
                                           std::size_t row_stride, std::size_t col_stride = 1) noexcept {
    return mdspan2d_strided<T>(ptr, rows, cols, row_stride, col_stride);
}

#endif

// Convenience row-slice helper over mdspan2d (zero copy!)
template <typename T>
inline std::span<T> row_span(mdspan2d<T> m, std::size_t r) noexcept {
    return std::span<T>(m.data_handle() + r * m.extent(1), m.extent(1));
}

template <typename T>
inline mdspan2d<T> subrows(mdspan2d<T> m, std::size_t r0, std::size_t count) noexcept {
    return mdspan2d<T>(m.data_handle() + r0 * m.extent(1), count, m.extent(1));
}

} // namespace kai
