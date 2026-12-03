#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace qinfer {

class MappedFile {
public:
    explicit MappedFile(const std::string& path) {
#if defined(_WIN32)
        file_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) {
            file_ = nullptr;
            throw_error("file open failed");
        }

        LARGE_INTEGER file_size;
        if (GetFileSizeEx(file_, &file_size) == 0 || file_size.QuadPart <= 0) {
            close();
            throw_error("file size query failed or file is empty");
        }
        size_ = static_cast<std::size_t>(file_size.QuadPart);
        mapping_ = CreateFileMappingA(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (mapping_ == nullptr) {
            close();
            throw_error("file mapping creation failed");
        }
        data_ = static_cast<const std::uint8_t*>(
            MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0));
        if (data_ == nullptr) {
            close();
            throw_error("file mapping view failed");
        }
#else
        fd_ = open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw_error("file open failed");
        }

        struct stat file_info;
        if (fstat(fd_, &file_info) != 0 || file_info.st_size <= 0) {
            close();
            throw_error("file status query failed or file is empty");
        }
        size_ = static_cast<std::size_t>(file_info.st_size);
        void* mapping = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mapping == MAP_FAILED) {
            close();
            throw_error("file mapping failed");
        }
        data_ = static_cast<const std::uint8_t*>(mapping);
#endif
    }

    ~MappedFile() {
        close();
    }

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    MappedFile(MappedFile&& other) noexcept {
        move_from(other);
    }

    MappedFile& operator=(MappedFile&& other) noexcept {
        if (this != &other) {
            close();
            move_from(other);
        }
        return *this;
    }

    const std::uint8_t* data() const noexcept {
        return data_;
    }

    std::size_t size() const noexcept {
        return size_;
    }

private:
    void close() noexcept {
#if defined(_WIN32)
        if (data_ != nullptr) {
            UnmapViewOfFile(data_);
            data_ = nullptr;
        }
        if (mapping_ != nullptr) {
            CloseHandle(mapping_);
            mapping_ = nullptr;
        }
        if (file_ != nullptr) {
            CloseHandle(file_);
            file_ = nullptr;
        }
#else
        if (data_ != nullptr) {
            munmap(const_cast<std::uint8_t*>(data_), size_);
            data_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        size_ = 0;
    }

    void move_from(MappedFile& other) noexcept {
        data_ = other.data_;
        size_ = other.size_;
#if defined(_WIN32)
        file_ = other.file_;
        mapping_ = other.mapping_;
        other.file_ = nullptr;
        other.mapping_ = nullptr;
#else
        fd_ = other.fd_;
        other.fd_ = -1;
#endif
        other.data_ = nullptr;
        other.size_ = 0;
    }

    [[noreturn]] static void throw_error(const char* message) {
        throw std::runtime_error(message);
    }

    const std::uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
#if defined(_WIN32)
    HANDLE file_ = nullptr;
    HANDLE mapping_ = nullptr;
#else
    int fd_ = -1;
#endif
};

class AlignedBuffer {
public:
    explicit AlignedBuffer(std::size_t size, std::size_t alignment = 64)
        : size_(size), alignment_(alignment) {
        if (alignment_ < sizeof(void*) || (alignment_ & (alignment_ - 1)) != 0) {
            throw std::invalid_argument("alignment must be a power of two");
        }
#if defined(_WIN32)
        data_ = static_cast<std::uint8_t*>(_aligned_malloc(size_, alignment_));
        if (data_ == nullptr) {
            throw std::bad_alloc();
        }
#else
        if (posix_memalign(reinterpret_cast<void**>(&data_), alignment_, size_) != 0) {
            throw std::bad_alloc();
        }
#endif
    }

    ~AlignedBuffer() {
#if defined(_WIN32)
        _aligned_free(data_);
#else
        std::free(data_);
#endif
    }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : data_(other.data_), size_(other.size_), alignment_(other.alignment_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
#if defined(_WIN32)
            _aligned_free(data_);
#else
            std::free(data_);
#endif
            data_ = other.data_;
            size_ = other.size_;
            alignment_ = other.alignment_;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    std::uint8_t* data() noexcept {
        return data_;
    }

    const std::uint8_t* data() const noexcept {
        return data_;
    }

    std::size_t size() const noexcept {
        return size_;
    }

private:
    std::uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t alignment_ = 64;
};

}
