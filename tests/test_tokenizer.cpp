#include "tokenizer.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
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

void append_string(std::vector<std::uint8_t>& bytes, const std::string& value) {
    append_u64(bytes, value.size());
    bytes.insert(bytes.end(), value.begin(), value.end());
}

void append_string_array(std::vector<std::uint8_t>& bytes, const char* key,
                         const std::vector<std::string>& values) {
    append_string(bytes, key);
    append_u32(bytes, static_cast<std::uint32_t>(qinfer::GgufValueType::Array));
    append_u32(bytes, static_cast<std::uint32_t>(qinfer::GgufValueType::String));
    append_u64(bytes, values.size());
    for (const std::string& value : values) {
        append_string(bytes, value);
    }
}

void append_float_array(std::vector<std::uint8_t>& bytes, const char* key,
                        const std::vector<float>& values) {
    append_string(bytes, key);
    append_u32(bytes, static_cast<std::uint32_t>(qinfer::GgufValueType::Array));
    append_u32(bytes, static_cast<std::uint32_t>(qinfer::GgufValueType::Float32));
    append_u64(bytes, values.size());
    for (float value : values) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        append_u32(bytes, bits);
    }
}

void append_u32_value(std::vector<std::uint8_t>& bytes, const char* key,
                      std::uint32_t value) {
    append_string(bytes, key);
    append_u32(bytes, static_cast<std::uint32_t>(qinfer::GgufValueType::UInt32));
    append_u32(bytes, value);
}

void append_bool_value(std::vector<std::uint8_t>& bytes, const char* key,
                       bool value) {
    append_string(bytes, key);
    append_u32(bytes, static_cast<std::uint32_t>(qinfer::GgufValueType::Bool));
    append_u8(bytes, value ? 1 : 0);
}

std::vector<std::uint8_t> make_bpe_file() {
    const std::vector<std::string> tokens = {
        "<|begin_of_text|>", "<|im_start|>", "<|im_end|>", "h", "i", "hi",
        "\xc4\xa0", "\xc4\x8a", "<s>", "</s>", "<0x21>"};
    std::vector<std::uint8_t> bytes;
    append_u32(bytes, qinfer::GgufFile::kMagic);
    append_u32(bytes, qinfer::GgufFile::kVersion);
    append_u64(bytes, 0);
    append_u64(bytes, 5);
    append_string_array(bytes, "tokenizer.ggml.tokens", tokens);
    append_string_array(bytes, "tokenizer.ggml.merges", {"h i"});
    append_u32_value(bytes, "tokenizer.ggml.bos_token_id", 0);
    append_u32_value(bytes, "tokenizer.ggml.eos_token_id", 2);
    append_bool_value(bytes, "tokenizer.ggml.add_bos_token", true);
    bytes.resize(qinfer::gguf_align_up(bytes.size(), 32));
    return bytes;
}

std::vector<std::uint8_t> make_sentencepiece_file() {
    const std::vector<std::string> tokens = {
        "<s>", "</s>", "\xe2\x96\x81", "a", "b", "\xe2\x96\x81" "a",
        "\xe2\x96\x81" "b", "<0x21>"};
    const std::vector<float> scores = {0.0f, 0.0f, -1.0f, -1.0f,
                                       -1.0f, 2.0f, 2.0f, -2.0f};
    std::vector<std::uint8_t> bytes;
    append_u32(bytes, qinfer::GgufFile::kMagic);
    append_u32(bytes, qinfer::GgufFile::kVersion);
    append_u64(bytes, 0);
    append_u64(bytes, 4);
    append_string_array(bytes, "tokenizer.ggml.tokens", tokens);
    append_float_array(bytes, "tokenizer.ggml.scores", scores);
    append_u32_value(bytes, "tokenizer.ggml.bos_token_id", 0);
    append_u32_value(bytes, "tokenizer.ggml.eos_token_id", 1);
    bytes.resize(qinfer::gguf_align_up(bytes.size(), 32));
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
        const std::vector<std::uint8_t> bpe_bytes = make_bpe_file();
        const qinfer::GgufFile bpe_file(
            std::span<const std::uint8_t>(bpe_bytes.data(), bpe_bytes.size()));
        const qinfer::Tokenizer bpe(bpe_file);
        const std::vector<std::int32_t> bpe_tokens =
            bpe.encode("hi \n<|im_start|>", true);
        bool passed = true;
        passed &= expect(bpe.add_bos_token() && bpe.supports_chatml(),
                         "bpe metadata should expose bos and chatml tokens");
        passed &= expect(bpe_tokens ==
                             std::vector<std::int32_t>({0, 5, 6, 7, 1}),
                         "byte bpe should merge text and preserve special tokens");
        passed &= expect(bpe.decode_token(5) + bpe.decode_token(6) +
                             bpe.decode_token(7) + bpe.decode_token(1) ==
                             "hi \n<|im_start|>",
                         "byte bpe decoding should restore readable bytes");

        const std::vector<std::uint8_t> sentencepiece_bytes =
            make_sentencepiece_file();
        const qinfer::GgufFile sentencepiece_file(
            std::span<const std::uint8_t>(sentencepiece_bytes.data(),
                                          sentencepiece_bytes.size()));
        const qinfer::Tokenizer sentencepiece(sentencepiece_file);
        const std::vector<std::int32_t> sentencepiece_tokens =
            sentencepiece.encode("a b", false);
        passed &= expect(sentencepiece_tokens ==
                             std::vector<std::int32_t>({5, 6}),
                         "sentencepiece scores should select the best pieces");
        passed &= expect(sentencepiece.decode_token(5) +
                             sentencepiece.decode_token(6) == " a b",
                         "sentencepiece decoding should restore spaces");
        const std::vector<std::int32_t> fallback =
            sentencepiece.encode("!", false);
        passed &= expect(fallback ==
                             std::vector<std::int32_t>({2, 7}) &&
                             sentencepiece.decode_token(7) == "!",
                         "sentencepiece byte fallback should preserve unknown bytes");

        if (!passed) {
            return 1;
        }
        std::puts("pass: byte bpe, sentencepiece scores, special tokens, and byte fallback");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "fail: unexpected exception: %s\n", error.what());
        return 1;
    }
}
