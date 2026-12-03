#pragma once

#include "gguf.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace qinfer {

class Tokenizer {
public:
    explicit Tokenizer(const GgufFile& file);

    std::vector<std::int32_t> encode(std::string_view text, bool add_bos) const;
    std::string decode_token(std::int32_t token_id) const;

    std::int32_t bos_token_id() const noexcept;
    std::int32_t eos_token_id() const noexcept;
    bool add_bos_token() const noexcept;
    bool supports_chatml() const noexcept;
    std::size_t vocab_size() const noexcept;

private:
    struct TokenLookup {
        const std::string* text;
        std::int32_t id;
    };

    struct MergeRule {
        std::int32_t left;
        std::int32_t right;
        std::int32_t result;
        std::int32_t rank;
    };

    std::int32_t find_token(std::string_view text) const noexcept;
    const MergeRule* find_merge(std::int32_t left,
                                std::int32_t right) const noexcept;
    bool is_special(std::string_view token) const noexcept;
    void encode_segment(std::string_view text,
                        std::vector<std::int32_t>& output) const;
    void encode_byte_bpe(std::string_view text,
                         std::vector<std::int32_t>& output) const;
    void encode_sentencepiece(std::string_view text,
                              std::vector<std::int32_t>& output) const;

    std::vector<std::string> tokens_;
    std::vector<float> scores_;
    std::vector<TokenLookup> lookup_;
    std::vector<MergeRule> merges_;
    std::vector<std::int32_t> special_ids_;
    std::array<std::string, 256> byte_strings_;
    std::array<std::int16_t, 512> reverse_bytes_{};
    std::int32_t bos_token_id_ = -1;
    std::int32_t eos_token_id_ = -1;
    std::int32_t unknown_token_id_ = -1;
    bool add_bos_token_ = false;
    bool byte_bpe_ = false;
    std::size_t max_token_bytes_ = 1;
};

}
