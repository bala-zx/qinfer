#include "arena.hpp"
#include "gguf.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void append_u8(std::vector<std::uint8_t>& bytes, std::uint8_t value) {
    bytes.push_back(value);
}

void append_u32(std::vector<std::uint8_t>& bytes, std::uint32_t value) {
    for (unsigned int i = 0; i < 4; ++i) {
        append_u8(bytes, static_cast<std::uint8_t>(value >> (i * 8U)));
    }
}

void append_u64(std::vector<std::uint8_t>& bytes, std::uint64_t value) {
    for (unsigned int i = 0; i < 8; ++i) {
        append_u8(bytes, static_cast<std::uint8_t>(value >> (i * 8U)));
    }
}

void append_f32(std::vector<std::uint8_t>& bytes, float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    append_u32(bytes, bits);
}

void append_string(std::vector<std::uint8_t>& bytes, const std::string& value) {
    append_u64(bytes, value.size());
    bytes.insert(bytes.end(), value.begin(), value.end());
}

void append_metadata_string(std::vector<std::uint8_t>& bytes,
                            const std::string& key, const std::string& value) {
    append_string(bytes, key);
    append_u32(bytes, static_cast<std::uint32_t>(qinfer::GgufValueType::String));
    append_string(bytes, value);
}

void append_metadata_u32(std::vector<std::uint8_t>& bytes,
                         const std::string& key, std::uint32_t value) {
    append_string(bytes, key);
    append_u32(bytes, static_cast<std::uint32_t>(qinfer::GgufValueType::UInt32));
    append_u32(bytes, value);
}

void append_metadata_array(std::vector<std::uint8_t>& bytes,
                           const std::string& key) {
    append_string(bytes, key);
    append_u32(bytes, static_cast<std::uint32_t>(qinfer::GgufValueType::Array));
    append_u32(bytes, static_cast<std::uint32_t>(qinfer::GgufValueType::Array));
    append_u64(bytes, 1);
    append_u32(bytes, static_cast<std::uint32_t>(qinfer::GgufValueType::UInt8));
    append_u64(bytes, 1);
    append_u8(bytes, 1);
}

std::vector<std::uint8_t> make_gguf() {
    std::vector<std::uint8_t> bytes;
    append_u32(bytes, qinfer::GgufFile::kMagic);
    append_u32(bytes, qinfer::GgufFile::kVersion);
    append_u64(bytes, 1);
    append_u64(bytes, 9);
    append_metadata_string(bytes, "general.architecture", "qwen2");
    append_metadata_u32(bytes, "general.alignment", 64);
    append_metadata_u32(bytes, "qwen2.embedding_length", 128);
    append_metadata_u32(bytes, "qwen2.block_count", 4);
    append_metadata_u32(bytes, "qwen2.attention.head_count", 8);
    append_metadata_u32(bytes, "qwen2.attention.head_count_kv", 2);
    append_metadata_u32(bytes, "qwen2.feed_forward_length", 512);
    append_metadata_u32(bytes, "qwen2.context_length", 4096);
    append_metadata_array(bytes, "test.nested_array");

    append_string(bytes, "token_embd.weight");
    append_u32(bytes, 2);
    append_u64(bytes, 128);
    append_u64(bytes, 256);
    append_u32(bytes, 0);
    append_u64(bytes, 0);
    const std::size_t expected_data_offset = qinfer::gguf_align_up(bytes.size(), 64);
    bytes.resize(expected_data_offset + 16, 0);
    append_f32(bytes, 1.0f);
    return bytes;
}

bool expect(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "fail: %s\n", message);
        return false;
    }
    return true;
}

}

int main() {
    try {
        const std::vector<std::uint8_t> bytes = make_gguf();
        const qinfer::GgufFile file(
            std::span<const std::uint8_t>(bytes.data(), bytes.size()));
        const qinfer::ModelHyperparameters& hp = file.hyperparameters();
        const qinfer::GgufTensor* tensor = file.find_tensor("token_embd.weight");
        const qinfer::GgufValue* nested_array =
            file.find_metadata("test.nested_array");

        bool passed = true;
        passed &= expect(file.version() == 3, "version should be gguf v3");
        passed &= expect(file.tensor_count() == 1, "tensor count should be one");
        passed &= expect(file.metadata_count() == 9, "metadata count should be nine");
        passed &= expect(file.alignment() == 64, "alignment metadata should be honored");
        passed &= expect(file.data_offset() % 64 == 0,
                         "data section offset should satisfy alignment");
        passed &= expect(file.data_offset() < bytes.size(),
                         "data section should be inside input buffer");
        passed &= expect(hp.architecture == "qwen2", "architecture should be parsed");
        passed &= expect(hp.n_embd == 128 && hp.n_layers == 4,
                         "embedding and layer counts should be parsed");
        passed &= expect(hp.n_heads == 8 && hp.n_kv_heads == 2,
                         "gqa head counts should be parsed");
        passed &= expect(hp.n_ff == 512 && hp.max_seq_len == 4096,
                         "feed-forward and context lengths should be parsed");
        passed &= expect(hp.rope_theta == 1000000.0f,
                         "qwen2 rope default should be applied");
        passed &= expect(tensor != nullptr && tensor->dims[1] == 256,
                         "tensor descriptor dimensions should be parsed");
        passed &= expect(nested_array != nullptr &&
                             nested_array->array_values.size() == 1 &&
                             nested_array->array_values[0].type ==
                                 qinfer::GgufValueType::Array &&
                             nested_array->array_values[0].array_values.size() == 1 &&
                             nested_array->array_values[0].array_values[0]
                                     .unsigned_value == 1,
                         "nested metadata arrays should be parsed recursively");
        if (tensor != nullptr) {
            const std::uint8_t* data =
                file.tensor_data(bytes.data(), bytes.size(), *tensor);
            passed &= expect(data == bytes.data() + file.data_offset(),
                             "tensor data pointer should use aligned data section");
        }

        bool invalid_alignment_rejected = false;
        try {
            qinfer::gguf_align_up(3, 3);
        } catch (const std::invalid_argument&) {
            invalid_alignment_rejected = true;
        }
        passed &= expect(invalid_alignment_rejected,
                         "non-power-of-two alignment should be rejected");

        qinfer::Arena arena(256);
        void* cache_line_allocation = arena.allocate_bytes(24, 64);
        float* activation = arena.allocate<float>(8);
        passed &= expect(reinterpret_cast<std::uintptr_t>(cache_line_allocation) % 64 == 0,
                         "arena allocation should honor 64-byte alignment");
        passed &= expect(reinterpret_cast<std::uintptr_t>(activation) %
                             alignof(float) == 0,
                         "typed arena allocation should honor type alignment");
        arena.reset();
        passed &= expect(arena.used() == 0, "arena reset should clear used capacity");

        if (!passed) {
            return 1;
        }
        std::puts("pass: gguf v3 parsing, metadata, tensor descriptors, and alignment");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "fail: unexpected exception: %s\n", error.what());
        return 1;
    }
}
