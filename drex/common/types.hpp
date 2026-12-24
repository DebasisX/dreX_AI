#pragma once

#include "drex/common/numa_mem.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <type_traits>
#include <vector>

#if defined(__has_include)
#if __has_include(<mdspan>)
#include <mdspan>
#endif
#endif

namespace drex {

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
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::bad_alloc();
        }
        return static_cast<T*>(numa::alloc_on_node(n * sizeof(T), Alignment, numa_node));
    }

    void deallocate(T* p, std::size_t n) noexcept {
        if (!p) return;
        numa::free_on_node(p, n * sizeof(T), Alignment, numa_node);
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

#else

// As strict as the standard: f({pointer, rows, cols}) does not compile, name the type
template <typename T>
class mdspan1d {
public:
    using element_type = T;
    constexpr mdspan1d() noexcept = default;
    constexpr explicit mdspan1d(T* p, std::size_t d0) noexcept : ptr_(p), d0_(d0) {}
    // Implicit mutable -> const view conversion (mirrors std::mdspan semantics).
    template <typename U>
        requires(std::is_same_v<std::remove_const_t<T>, U> && std::is_const_v<T>)
    constexpr mdspan1d(const mdspan1d<U>& o) noexcept : mdspan1d(o.data_handle(), o.extent(0)) {}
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
    constexpr explicit mdspan2d(T* p, std::size_t r, std::size_t c) noexcept : ptr_(p), d0_(r), d1_(c) {}
    // Implicit mutable -> const view conversion (mirrors std::mdspan semantics).
    template <typename U>
        requires(std::is_same_v<std::remove_const_t<T>, U> && std::is_const_v<T>)
    constexpr mdspan2d(const mdspan2d<U>& o) noexcept : mdspan2d(o.data_handle(), o.extent(0), o.extent(1)) {}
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
    constexpr explicit mdspan3d(T* p, std::size_t d0, std::size_t d1, std::size_t d2) noexcept
        : ptr_(p), d0_(d0), d1_(d1), d2_(d2) {}
    template <typename U>
        requires(std::is_same_v<std::remove_const_t<T>, U> && std::is_const_v<T>)
    constexpr mdspan3d(const mdspan3d<U>& o) noexcept : mdspan3d(o.data_handle(), o.extent(0), o.extent(1), o.extent(2)) {}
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
    constexpr explicit mdspan4d(T* p, std::size_t d0, std::size_t d1, std::size_t d2, std::size_t d3) noexcept
        : ptr_(p), d0_(d0), d1_(d1), d2_(d2), d3_(d3) {}
    template <typename U>
        requires(std::is_same_v<std::remove_const_t<T>, U> && std::is_const_v<T>)
    constexpr mdspan4d(const mdspan4d<U>& o) noexcept : mdspan4d(o.data_handle(), o.extent(0), o.extent(1), o.extent(2), o.extent(3)) {}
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

#endif

// Convenience row-slice helper over mdspan2d (zero copy!)
template <typename T>
inline std::span<T> row_span(mdspan2d<T> m, std::size_t r) noexcept {
    return std::span<T>(m.data_handle() + r * m.extent(1), m.extent(1));
}

} // namespace drex
