#pragma once

#include "platform.hpp"

#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>

namespace qinfer {

class Arena {
public:
    explicit Arena(std::size_t capacity)
        : storage_(capacity, 64), capacity_(capacity) {}

    void* allocate_bytes(std::size_t size, std::size_t alignment = 64) {
        if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
            throw std::invalid_argument("alignment must be a power of two");
        }
        const std::uintptr_t base =
            reinterpret_cast<std::uintptr_t>(storage_.data());
        const std::uintptr_t current = base + offset_;
        const std::uintptr_t aligned =
            (current + alignment - 1) & ~(static_cast<std::uintptr_t>(alignment) - 1);
        const std::size_t padding = static_cast<std::size_t>(aligned - current);
        if (padding > capacity_ - offset_ || size > capacity_ - offset_ - padding) {
            throw std::bad_alloc();
        }
        offset_ += padding + size;
        return reinterpret_cast<void*>(aligned);
    }

    template <typename T>
    T* allocate(std::size_t count = 1) {
        static_assert(std::is_trivially_destructible<T>::value,
                      "arena allocations must be trivially destructible");
        if (count > static_cast<std::size_t>(-1) / sizeof(T)) {
            throw std::bad_alloc();
        }
        return static_cast<T*>(allocate_bytes(count * sizeof(T), alignof(T)));
    }

    void reset() noexcept {
        offset_ = 0;
    }

    std::size_t used() const noexcept {
        return offset_;
    }

    std::size_t capacity() const noexcept {
        return capacity_;
    }

private:
    AlignedBuffer storage_;
    std::size_t capacity_;
    std::size_t offset_ = 0;
};

}
