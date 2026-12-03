#include "gguf.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace qinfer {
namespace {

class Reader {
public:
    explicit Reader(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}

    std::uint8_t read_u8() {
        require(1);
        return bytes_[position_++];
    }

    std::uint16_t read_u16() {
        return static_cast<std::uint16_t>(read_unsigned(2));
    }

    std::uint32_t read_u32() {
        return static_cast<std::uint32_t>(read_unsigned(4));
    }

    std::uint64_t read_u64() {
        return read_unsigned(8);
    }

    std::int8_t read_i8() {
        return static_cast<std::int8_t>(read_u8());
    }

    std::int16_t read_i16() {
        return static_cast<std::int16_t>(read_u16());
    }

    std::int32_t read_i32() {
        return static_cast<std::int32_t>(read_u32());
    }

    std::int64_t read_i64() {
        return static_cast<std::int64_t>(read_u64());
    }

    float read_f32() {
        const std::uint32_t bits = read_u32();
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    double read_f64() {
        const std::uint64_t bits = read_u64();
        double value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    std::string read_string() {
        const std::uint64_t length = read_u64();
        if (length > static_cast<std::uint64_t>(remaining()) ||
            length > static_cast<std::uint64_t>(
                         std::numeric_limits<std::size_t>::max())) {
            throw std::runtime_error("gguf string length exceeds input");
        }
        const char* text = reinterpret_cast<const char*>(bytes_.data() + position_);
        std::string value(text, static_cast<std::size_t>(length));
        position_ += static_cast<std::size_t>(length);
        return value;
    }

    std::size_t position() const noexcept {
        return position_;
    }

    std::size_t remaining() const noexcept {
        return bytes_.size() - position_;
    }

private:
    std::uint64_t read_unsigned(std::size_t width) {
        require(width);
        std::uint64_t value = 0;
        for (std::size_t i = 0; i < width; ++i) {
            value |= static_cast<std::uint64_t>(bytes_[position_ + i]) << (8U * i);
        }
        position_ += width;
        return value;
    }

    void require(std::size_t count) const {
        if (count > remaining()) {
            throw std::runtime_error("truncated gguf input");
        }
    }

    std::span<const std::uint8_t> bytes_;
    std::size_t position_ = 0;
};

bool valid_value_type(std::uint32_t type) {
    return type <= static_cast<std::uint32_t>(GgufValueType::Float64);
}

GgufValue read_value(Reader& reader, GgufValueType type, std::size_t depth) {
    if (depth > 64) {
        throw std::runtime_error("gguf metadata array nesting is too deep");
    }

    GgufValue value;
    value.type = type;
    switch (type) {
    case GgufValueType::UInt8:
        value.unsigned_value = reader.read_u8();
        break;
    case GgufValueType::Int8:
        value.signed_value = reader.read_i8();
        break;
    case GgufValueType::UInt16:
        value.unsigned_value = reader.read_u16();
        break;
    case GgufValueType::Int16:
        value.signed_value = reader.read_i16();
        break;
    case GgufValueType::UInt32:
        value.unsigned_value = reader.read_u32();
        break;
    case GgufValueType::Int32:
        value.signed_value = reader.read_i32();
        break;
    case GgufValueType::Float32:
        value.floating_value = reader.read_f32();
        break;
    case GgufValueType::Bool: {
        const std::uint8_t boolean = reader.read_u8();
        if (boolean > 1) {
            throw std::runtime_error("invalid gguf boolean value");
        }
        value.bool_value = boolean != 0;
        break;
    }
    case GgufValueType::String:
        value.string_value = reader.read_string();
        break;
    case GgufValueType::Array: {
        const std::uint32_t element_type = reader.read_u32();
        if (!valid_value_type(element_type)) {
            throw std::runtime_error("invalid gguf array element type");
        }
        value.array_type = static_cast<GgufValueType>(element_type);
        const std::uint64_t count = reader.read_u64();
        if (count > static_cast<std::uint64_t>(reader.remaining()) ||
            count > static_cast<std::uint64_t>(
                        std::numeric_limits<std::size_t>::max())) {
            throw std::runtime_error("gguf array length exceeds input");
        }
        value.array_values.reserve(static_cast<std::size_t>(count));
        for (std::uint64_t i = 0; i < count; ++i) {
            value.array_values.push_back(read_value(reader, value.array_type, depth + 1));
        }
        break;
    }
    case GgufValueType::UInt64:
        value.unsigned_value = reader.read_u64();
        break;
    case GgufValueType::Int64:
        value.signed_value = reader.read_i64();
        break;
    case GgufValueType::Float64:
        value.floating_value = reader.read_f64();
        break;
    default:
        throw std::runtime_error("unsupported gguf metadata type");
    }
    return value;
}

const GgufValue* find_suffix(const std::vector<GgufMetadata>& metadata,
                             const char* suffix) {
    const std::string ending(suffix);
    for (const GgufMetadata& entry : metadata) {
        if (entry.key.size() >= ending.size() &&
            entry.key.compare(entry.key.size() - ending.size(), ending.size(),
                              ending) == 0) {
            return &entry.value;
        }
    }
    return nullptr;
}

void assign_unsigned(const std::vector<GgufMetadata>& metadata, const char* suffix,
                     std::uint64_t& destination) {
    const GgufValue* value = find_suffix(metadata, suffix);
    if (value != nullptr) {
        std::uint64_t parsed = 0;
        if (value->as_u64(parsed)) {
            destination = parsed;
        }
    }
}

void assign_float(const std::vector<GgufMetadata>& metadata, const char* suffix,
                  float& destination) {
    const GgufValue* value = find_suffix(metadata, suffix);
    if (value != nullptr) {
        double parsed = 0.0;
        if (value->as_f64(parsed) && std::isfinite(parsed)) {
            destination = static_cast<float>(parsed);
        }
    }
}

}

bool GgufValue::as_u64(std::uint64_t& value) const noexcept {
    switch (type) {
    case GgufValueType::UInt8:
    case GgufValueType::UInt16:
    case GgufValueType::UInt32:
    case GgufValueType::UInt64:
        value = unsigned_value;
        return true;
    case GgufValueType::Int8:
    case GgufValueType::Int16:
    case GgufValueType::Int32:
    case GgufValueType::Int64:
        if (signed_value >= 0) {
            value = static_cast<std::uint64_t>(signed_value);
            return true;
        }
        return false;
    default:
        return false;
    }
}

bool GgufValue::as_i64(std::int64_t& value) const noexcept {
    switch (type) {
    case GgufValueType::UInt8:
    case GgufValueType::UInt16:
    case GgufValueType::UInt32:
    case GgufValueType::UInt64:
        if (unsigned_value <=
            static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            value = static_cast<std::int64_t>(unsigned_value);
            return true;
        }
        return false;
    case GgufValueType::Int8:
    case GgufValueType::Int16:
    case GgufValueType::Int32:
    case GgufValueType::Int64:
        value = signed_value;
        return true;
    default:
        return false;
    }
}

bool GgufValue::as_f64(double& value) const noexcept {
    switch (type) {
    case GgufValueType::Float32:
    case GgufValueType::Float64:
        value = floating_value;
        return true;
    case GgufValueType::UInt8:
    case GgufValueType::UInt16:
    case GgufValueType::UInt32:
    case GgufValueType::UInt64:
        value = static_cast<double>(unsigned_value);
        return true;
    case GgufValueType::Int8:
    case GgufValueType::Int16:
    case GgufValueType::Int32:
    case GgufValueType::Int64:
        value = static_cast<double>(signed_value);
        return true;
    default:
        return false;
    }
}

bool GgufValue::as_string(const std::string*& value) const noexcept {
    if (type != GgufValueType::String) {
        return false;
    }
    value = &string_value;
    return true;
}

std::size_t gguf_align_up(std::size_t value, std::size_t alignment) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        throw std::invalid_argument("gguf alignment must be a power of two");
    }
    if (value > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
        throw std::overflow_error("gguf alignment overflow");
    }
    return (value + alignment - 1) & ~(alignment - 1);
}

GgufFile::GgufFile(std::span<const std::uint8_t> bytes) {
    Reader reader(bytes);
    const std::uint32_t magic = reader.read_u32();
    if (magic != kMagic) {
        throw std::runtime_error("invalid gguf magic");
    }
    version_ = reader.read_u32();
    if (version_ != kVersion) {
        throw std::runtime_error("unsupported gguf version");
    }
    tensor_count_ = reader.read_u64();
    metadata_count_ = reader.read_u64();
    if (tensor_count_ > static_cast<std::uint64_t>(
                            std::numeric_limits<std::size_t>::max()) ||
        metadata_count_ > static_cast<std::uint64_t>(
                              std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("gguf item count exceeds address space");
    }

    metadata_.reserve(static_cast<std::size_t>(metadata_count_));
    for (std::uint64_t i = 0; i < metadata_count_; ++i) {
        GgufMetadata entry;
        entry.key = reader.read_string();
        const std::uint32_t raw_type = reader.read_u32();
        if (!valid_value_type(raw_type)) {
            throw std::runtime_error("invalid gguf metadata value type");
        }
        entry.value = read_value(reader, static_cast<GgufValueType>(raw_type), 0);
        metadata_.push_back(entry);
    }

    tensors_.reserve(static_cast<std::size_t>(tensor_count_));
    for (std::uint64_t i = 0; i < tensor_count_; ++i) {
        GgufTensor tensor;
        tensor.name = reader.read_string();
        tensor.n_dims = reader.read_u32();
        if (tensor.n_dims == 0 || tensor.n_dims > 4) {
            throw std::runtime_error("invalid gguf tensor dimension count");
        }
        for (std::uint32_t dim = 0; dim < tensor.n_dims; ++dim) {
            tensor.dims[dim] = reader.read_u64();
        }
        tensor.ggml_type = reader.read_u32();
        tensor.offset = reader.read_u64();
        tensors_.push_back(tensor);
    }

    const GgufValue* alignment_value = find_metadata("general.alignment");
    if (alignment_value != nullptr) {
        std::uint64_t parsed_alignment = 0;
        if (!alignment_value->as_u64(parsed_alignment) ||
            parsed_alignment > std::numeric_limits<std::uint32_t>::max()) {
            throw std::runtime_error("invalid gguf general.alignment value");
        }
        alignment_ = static_cast<std::uint32_t>(parsed_alignment);
    }
    data_offset_ = gguf_align_up(reader.position(), alignment_);
    if (data_offset_ > bytes.size()) {
        throw std::runtime_error("gguf tensor data section is outside input");
    }

    const GgufValue* architecture_value = find_metadata("general.architecture");
    if (architecture_value != nullptr) {
        const std::string* architecture = nullptr;
        if (architecture_value->as_string(architecture)) {
            hyperparameters_.architecture = *architecture;
        }
    }
    assign_unsigned(metadata_, ".embedding_length", hyperparameters_.n_embd);
    assign_unsigned(metadata_, ".block_count", hyperparameters_.n_layers);
    assign_unsigned(metadata_, ".attention.head_count", hyperparameters_.n_heads);
    assign_unsigned(metadata_, ".attention.head_count_kv", hyperparameters_.n_kv_heads);
    assign_unsigned(metadata_, ".feed_forward_length", hyperparameters_.n_ff);
    assign_unsigned(metadata_, ".context_length", hyperparameters_.max_seq_len);
    assign_float(metadata_, ".attention.layer_norm_rms_epsilon",
                 hyperparameters_.rms_eps);
    if (hyperparameters_.architecture == "qwen2") {
        hyperparameters_.rope_theta = 1000000.0f;
    }
    assign_float(metadata_, ".rope.freq_base", hyperparameters_.rope_theta);
}

std::uint32_t GgufFile::version() const noexcept {
    return version_;
}

std::uint64_t GgufFile::tensor_count() const noexcept {
    return tensor_count_;
}

std::uint64_t GgufFile::metadata_count() const noexcept {
    return metadata_count_;
}

std::uint32_t GgufFile::alignment() const noexcept {
    return alignment_;
}

std::size_t GgufFile::data_offset() const noexcept {
    return data_offset_;
}

const std::vector<GgufMetadata>& GgufFile::metadata() const noexcept {
    return metadata_;
}

const std::vector<GgufTensor>& GgufFile::tensors() const noexcept {
    return tensors_;
}

const ModelHyperparameters& GgufFile::hyperparameters() const noexcept {
    return hyperparameters_;
}

const GgufValue* GgufFile::find_metadata(const std::string& key) const noexcept {
    for (const GgufMetadata& entry : metadata_) {
        if (entry.key == key) {
            return &entry.value;
        }
    }
    return nullptr;
}

const GgufTensor* GgufFile::find_tensor(const std::string& name) const noexcept {
    for (const GgufTensor& tensor : tensors_) {
        if (tensor.name == name) {
            return &tensor;
        }
    }
    return nullptr;
}

const std::uint8_t* GgufFile::tensor_data(const std::uint8_t* mapped_base,
                                         std::size_t mapped_size,
                                         const GgufTensor& tensor) const {
    if (mapped_base == nullptr || tensor.offset > mapped_size ||
        data_offset_ > mapped_size - static_cast<std::size_t>(tensor.offset)) {
        throw std::out_of_range("gguf tensor offset is outside mapped file");
    }
    const std::size_t absolute_offset =
        data_offset_ + static_cast<std::size_t>(tensor.offset);
    if (absolute_offset > mapped_size) {
        throw std::out_of_range("gguf tensor offset is outside mapped file");
    }
    return mapped_base + absolute_offset;
}

}
