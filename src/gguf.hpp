#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace qinfer {

enum class GgufValueType : std::uint32_t {
    UInt8 = 0,
    Int8 = 1,
    UInt16 = 2,
    Int16 = 3,
    UInt32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    UInt64 = 10,
    Int64 = 11,
    Float64 = 12
};

struct GgufValue {
    GgufValueType type = GgufValueType::UInt8;
    GgufValueType array_type = GgufValueType::UInt8;
    std::uint64_t unsigned_value = 0;
    std::int64_t signed_value = 0;
    double floating_value = 0.0;
    bool bool_value = false;
    std::string string_value;
    std::vector<GgufValue> array_values;

    bool as_u64(std::uint64_t& value) const noexcept;
    bool as_i64(std::int64_t& value) const noexcept;
    bool as_f64(double& value) const noexcept;
    bool as_string(const std::string*& value) const noexcept;
};

struct GgufMetadata {
    std::string key;
    GgufValue value;
};

struct GgufTensor {
    std::string name;
    std::uint32_t n_dims = 0;
    std::uint64_t dims[4] = {0, 0, 0, 0};
    std::uint32_t ggml_type = 0;
    std::uint64_t offset = 0;
};

struct ModelHyperparameters {
    std::uint64_t n_embd = 0;
    std::uint64_t n_layers = 0;
    std::uint64_t n_heads = 0;
    std::uint64_t n_kv_heads = 0;
    std::uint64_t n_ff = 0;
    std::uint64_t max_seq_len = 0;
    float rms_eps = 1.0e-5f;
    float rope_theta = 10000.0f;
    std::string architecture;
};

class GgufFile {
public:
    static constexpr std::uint32_t kMagic = 0x46554747U;
    static constexpr std::uint32_t kVersion = 3U;

    explicit GgufFile(std::span<const std::uint8_t> bytes);

    std::uint32_t version() const noexcept;
    std::uint64_t tensor_count() const noexcept;
    std::uint64_t metadata_count() const noexcept;
    std::uint32_t alignment() const noexcept;
    std::size_t data_offset() const noexcept;
    const std::vector<GgufMetadata>& metadata() const noexcept;
    const std::vector<GgufTensor>& tensors() const noexcept;
    const ModelHyperparameters& hyperparameters() const noexcept;

    const GgufValue* find_metadata(const std::string& key) const noexcept;
    const GgufTensor* find_tensor(const std::string& name) const noexcept;
    const std::uint8_t* tensor_data(const std::uint8_t* mapped_base,
                                    std::size_t mapped_size,
                                    const GgufTensor& tensor) const;

private:
    std::uint32_t version_ = 0;
    std::uint64_t tensor_count_ = 0;
    std::uint64_t metadata_count_ = 0;
    std::uint32_t alignment_ = 32;
    std::size_t data_offset_ = 0;
    std::vector<GgufMetadata> metadata_;
    std::vector<GgufTensor> tensors_;
    ModelHyperparameters hyperparameters_;
};

std::size_t gguf_align_up(std::size_t value, std::size_t alignment);

}
