#include "tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace qinfer {
namespace {

constexpr std::string_view kSentencepieceSpace = "\xe2\x96\x81";

void append_utf8(std::uint32_t codepoint, std::string& output) {
    if (codepoint <= 0x7fU) {
        output.push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7ffU) {
        output.push_back(static_cast<char>(0xc0U | (codepoint >> 6U)));
        output.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    } else if (codepoint <= 0xffffU) {
        output.push_back(static_cast<char>(0xe0U | (codepoint >> 12U)));
        output.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3fU)));
        output.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    } else {
        output.push_back(static_cast<char>(0xf0U | (codepoint >> 18U)));
        output.push_back(static_cast<char>(0x80U | ((codepoint >> 12U) & 0x3fU)));
        output.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3fU)));
        output.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    }
}

bool read_codepoint(std::string_view text, std::size_t position,
                    std::uint32_t& codepoint, std::size_t& width) {
    const std::uint8_t first = static_cast<std::uint8_t>(text[position]);
    if (first < 0x80U) {
        codepoint = first;
        width = 1;
        return true;
    }
    if ((first & 0xe0U) == 0xc0U) {
        codepoint = first & 0x1fU;
        width = 2;
    } else if ((first & 0xf0U) == 0xe0U) {
        codepoint = first & 0x0fU;
        width = 3;
    } else if ((first & 0xf8U) == 0xf0U) {
        codepoint = first & 0x07U;
        width = 4;
    } else {
        return false;
    }
    if (position + width > text.size()) {
        return false;
    }
    for (std::size_t i = 1; i < width; ++i) {
        const std::uint8_t next =
            static_cast<std::uint8_t>(text[position + i]);
        if ((next & 0xc0U) != 0x80U) {
            return false;
        }
        codepoint = (codepoint << 6U) | (next & 0x3fU);
    }
    return true;
}

int hex_value(char value) {
    if (value >= '0' && value <= '9') {
        return value - '0';
    }
    if (value >= 'a' && value <= 'f') {
        return value - 'a' + 10;
    }
    if (value >= 'A' && value <= 'F') {
        return value - 'A' + 10;
    }
    return -1;
}

bool byte_fallback(std::string_view token, std::uint8_t& value) {
    if (token.size() != 6 || token.substr(0, 3) != "<0x" || token[5] != '>') {
        return false;
    }
    const int high = hex_value(token[3]);
    const int low = hex_value(token[4]);
    if (high < 0 || low < 0) {
        return false;
    }
    value = static_cast<std::uint8_t>((high << 4) | low);
    return true;
}

std::string byte_fallback_token(std::uint8_t value) {
    static constexpr char digits[] = "0123456789ABCDEF";
    std::string token = "<0x00>";
    token[3] = digits[value >> 4U];
    token[4] = digits[value & 0x0fU];
    return token;
}

std::int32_t read_token_id(const GgufFile& file, const char* key) {
    const GgufValue* value = file.find_metadata(key);
    if (value == nullptr) {
        return -1;
    }
    std::uint64_t id = 0;
    if (!value->as_u64(id) ||
        id > static_cast<std::uint64_t>(
                 std::numeric_limits<std::int32_t>::max())) {
        throw std::runtime_error("invalid tokenizer token id");
    }
    return static_cast<std::int32_t>(id);
}

}

Tokenizer::Tokenizer(const GgufFile& file) {
    const GgufValue* token_value = file.find_metadata("tokenizer.ggml.tokens");
    if (token_value == nullptr || token_value->type != GgufValueType::Array ||
        token_value->array_type != GgufValueType::String ||
        token_value->array_values.empty() ||
        token_value->array_values.size() >
            static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::runtime_error("gguf tokenizer tokens are missing or invalid");
    }

    tokens_.reserve(token_value->array_values.size());
    for (const GgufValue& value : token_value->array_values) {
        if (value.type != GgufValueType::String) {
            throw std::runtime_error("gguf tokenizer token is not a string");
        }
        tokens_.push_back(value.string_value);
    }

    scores_.assign(tokens_.size(), 0.0f);
    const GgufValue* score_value = file.find_metadata("tokenizer.ggml.scores");
    if (score_value != nullptr) {
        if (score_value->type != GgufValueType::Array ||
            score_value->array_values.size() != tokens_.size()) {
            throw std::runtime_error("gguf tokenizer scores do not match vocabulary");
        }
        for (std::size_t i = 0; i < scores_.size(); ++i) {
            double score = 0.0;
            if (!score_value->array_values[i].as_f64(score) ||
                !std::isfinite(score)) {
                throw std::runtime_error("gguf tokenizer score is invalid");
            }
            scores_[i] = static_cast<float>(score);
        }
    }

    bos_token_id_ = read_token_id(file, "tokenizer.ggml.bos_token_id");
    eos_token_id_ = read_token_id(file, "tokenizer.ggml.eos_token_id");
    unknown_token_id_ = read_token_id(file, "tokenizer.ggml.unknown_token_id");
    if (bos_token_id_ >= static_cast<std::int32_t>(tokens_.size()) ||
        eos_token_id_ >= static_cast<std::int32_t>(tokens_.size()) ||
        unknown_token_id_ >= static_cast<std::int32_t>(tokens_.size())) {
        throw std::runtime_error("tokenizer special token id is outside vocabulary");
    }
    const GgufValue* add_bos_value =
        file.find_metadata("tokenizer.ggml.add_bos_token");
    if (add_bos_value != nullptr) {
        if (add_bos_value->type == GgufValueType::Bool) {
            add_bos_token_ = add_bos_value->bool_value;
        } else {
            std::uint64_t flag = 0;
            if (!add_bos_value->as_u64(flag) || flag > 1) {
                throw std::runtime_error("invalid tokenizer add_bos_token value");
            }
            add_bos_token_ = flag != 0;
        }
    }

    lookup_.reserve(tokens_.size());
    for (std::size_t i = 0; i < tokens_.size(); ++i) {
        lookup_.push_back(
            {&tokens_[i], static_cast<std::int32_t>(i)});
        if (tokens_[i].size() > max_token_bytes_) {
            max_token_bytes_ = tokens_[i].size();
        }
        if (is_special(tokens_[i])) {
            special_ids_.push_back(static_cast<std::int32_t>(i));
        }
    }
    std::sort(lookup_.begin(), lookup_.end(),
              [](const TokenLookup& left, const TokenLookup& right) {
                  if (*left.text != *right.text) {
                      return *left.text < *right.text;
                  }
                  return left.id < right.id;
              });
    std::sort(special_ids_.begin(), special_ids_.end(),
              [this](std::int32_t left, std::int32_t right) {
                  if (tokens_[static_cast<std::size_t>(left)].size() !=
                      tokens_[static_cast<std::size_t>(right)].size()) {
                      return tokens_[static_cast<std::size_t>(left)].size() >
                             tokens_[static_cast<std::size_t>(right)].size();
                  }
                  return left < right;
              });

    reverse_bytes_.fill(-1);
    std::array<bool, 256> mapped{};
    for (int byte = 33; byte <= 126; ++byte) {
        mapped[static_cast<std::size_t>(byte)] = true;
    }
    for (int byte = 161; byte <= 172; ++byte) {
        mapped[static_cast<std::size_t>(byte)] = true;
    }
    for (int byte = 174; byte <= 255; ++byte) {
        mapped[static_cast<std::size_t>(byte)] = true;
    }
    std::uint32_t extra_codepoint = 256;
    for (std::size_t byte = 0; byte < mapped.size(); ++byte) {
        const std::uint32_t codepoint =
            mapped[byte] ? static_cast<std::uint32_t>(byte) : extra_codepoint++;
        reverse_bytes_[codepoint] = static_cast<std::int16_t>(byte);
        append_utf8(codepoint, byte_strings_[byte]);
    }

    const GgufValue* merge_value = file.find_metadata("tokenizer.ggml.merges");
    if (merge_value != nullptr) {
        if (merge_value->type != GgufValueType::Array ||
            merge_value->array_type != GgufValueType::String) {
            throw std::runtime_error("gguf tokenizer merges are not a string array");
        }
        merges_.reserve(merge_value->array_values.size());
        for (std::size_t rank = 0; rank < merge_value->array_values.size(); ++rank) {
            const std::string& merge = merge_value->array_values[rank].string_value;
            const std::size_t separator = merge.find(' ');
            if (separator == std::string::npos || separator == 0 ||
                separator + 1 >= merge.size()) {
                throw std::runtime_error("invalid tokenizer merge rule");
            }
            const std::string_view left(merge.data(), separator);
            const std::string_view right(merge.data() + separator + 1,
                                         merge.size() - separator - 1);
            const std::int32_t left_id = find_token(left);
            const std::int32_t right_id = find_token(right);
            std::string combined(left);
            combined.append(right);
            const std::int32_t result_id = find_token(combined);
            if (left_id >= 0 && right_id >= 0 && result_id >= 0) {
                merges_.push_back(
                    {left_id, right_id, result_id, static_cast<std::int32_t>(rank)});
            }
        }
        std::sort(merges_.begin(), merges_.end(),
                  [](const MergeRule& left, const MergeRule& right) {
                      if (left.left != right.left) {
                          return left.left < right.left;
                      }
                      if (left.right != right.right) {
                          return left.right < right.right;
                      }
                      return left.rank < right.rank;
                  });
    }
    byte_bpe_ = merge_value != nullptr;
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text,
                                            bool add_bos) const {
    std::vector<std::int32_t> output;
    if (add_bos && bos_token_id_ >= 0) {
        output.push_back(bos_token_id_);
    }

    std::size_t segment_start = 0;
    std::size_t position = 0;
    while (position < text.size()) {
        std::int32_t special_id = -1;
        std::size_t special_size = 0;
        for (std::int32_t candidate : special_ids_) {
            const std::string& special =
                tokens_[static_cast<std::size_t>(candidate)];
            if (special.size() > special_size &&
                special.size() <= text.size() - position &&
                text.substr(position, special.size()) == special) {
                special_id = candidate;
                special_size = special.size();
            }
        }
        if (special_id < 0) {
            ++position;
            continue;
        }
        encode_segment(text.substr(segment_start, position - segment_start), output);
        output.push_back(special_id);
        position += special_size;
        segment_start = position;
    }
    encode_segment(text.substr(segment_start), output);
    return output;
}

std::string Tokenizer::decode_token(std::int32_t token_id) const {
    if (token_id < 0 || static_cast<std::size_t>(token_id) >= tokens_.size()) {
        throw std::out_of_range("token id is outside vocabulary");
    }
    const std::string& token = tokens_[static_cast<std::size_t>(token_id)];
    std::uint8_t byte = 0;
    if (byte_fallback(token, byte)) {
        return std::string(1, static_cast<char>(byte));
    }

    std::string decoded;
    decoded.reserve(token.size());
    if (!byte_bpe_) {
        for (std::size_t position = 0; position < token.size();) {
            if (token.compare(position, kSentencepieceSpace.size(),
                              kSentencepieceSpace) == 0) {
                decoded.push_back(' ');
                position += kSentencepieceSpace.size();
            } else {
                decoded.push_back(token[position++]);
            }
        }
        return decoded;
    }

    for (std::size_t position = 0; position < token.size();) {
        std::uint32_t codepoint = 0;
        std::size_t width = 0;
        if (!read_codepoint(token, position, codepoint, width)) {
            decoded.push_back(token[position++]);
            continue;
        }
        if (codepoint < reverse_bytes_.size() &&
            reverse_bytes_[codepoint] >= 0) {
            decoded.push_back(static_cast<char>(reverse_bytes_[codepoint]));
        } else {
            decoded.append(token.data() + position, width);
        }
        position += width;
    }
    return decoded;
}

std::int32_t Tokenizer::bos_token_id() const noexcept {
    return bos_token_id_;
}

std::int32_t Tokenizer::eos_token_id() const noexcept {
    return eos_token_id_;
}

bool Tokenizer::add_bos_token() const noexcept {
    return add_bos_token_;
}

bool Tokenizer::supports_chatml() const noexcept {
    return find_token("<|im_start|>") >= 0 && find_token("<|im_end|>") >= 0;
}

std::size_t Tokenizer::vocab_size() const noexcept {
    return tokens_.size();
}

std::int32_t Tokenizer::find_token(std::string_view text) const noexcept {
    std::size_t first = 0;
    std::size_t count = lookup_.size();
    while (count > 0) {
        const std::size_t step = count / 2;
        const std::size_t current = first + step;
        const std::string_view candidate = *lookup_[current].text;
        if (candidate < text) {
            first = current + 1;
            count -= step + 1;
        } else {
            count = step;
        }
    }
    if (first < lookup_.size() &&
        std::string_view(*lookup_[first].text) == text) {
        return lookup_[first].id;
    }
    return -1;
}

const Tokenizer::MergeRule* Tokenizer::find_merge(
    std::int32_t left, std::int32_t right) const noexcept {
    std::size_t first = 0;
    std::size_t count = merges_.size();
    while (count > 0) {
        const std::size_t step = count / 2;
        const MergeRule& candidate = merges_[first + step];
        if (candidate.left < left ||
            (candidate.left == left && candidate.right < right)) {
            first += step + 1;
            count -= step + 1;
        } else {
            count = step;
        }
    }
    if (first < merges_.size() && merges_[first].left == left &&
        merges_[first].right == right) {
        return &merges_[first];
    }
    return nullptr;
}

bool Tokenizer::is_special(std::string_view token) const noexcept {
    if (token.size() >= 4 && token.substr(0, 2) == "<|" &&
        token.substr(token.size() - 2) == "|>") {
        return true;
    }
    return token == "<s>" || token == "</s>";
}

void Tokenizer::encode_segment(std::string_view text,
                               std::vector<std::int32_t>& output) const {
    if (text.empty()) {
        return;
    }
    if (byte_bpe_) {
        encode_byte_bpe(text, output);
    } else {
        encode_sentencepiece(text, output);
    }
}

void Tokenizer::encode_byte_bpe(std::string_view text,
                                std::vector<std::int32_t>& output) const {
    std::vector<std::int32_t> pieces;
    pieces.reserve(text.size());
    for (unsigned char byte : text) {
        std::int32_t token_id = find_token(byte_strings_[byte]);
        if (token_id < 0) {
            const std::string fallback = byte_fallback_token(byte);
            token_id = find_token(fallback);
        }
        if (token_id < 0) {
            token_id = unknown_token_id_;
        }
        if (token_id < 0) {
            throw std::runtime_error("tokenizer vocabulary cannot encode an input byte");
        }
        pieces.push_back(token_id);
    }

    for (;;) {
        std::size_t best_index = pieces.size();
        std::int32_t best_rank = std::numeric_limits<std::int32_t>::max();
        for (std::size_t i = 0; i + 1 < pieces.size(); ++i) {
            const MergeRule* rule = find_merge(pieces[i], pieces[i + 1]);
            if (rule != nullptr && rule->rank < best_rank) {
                best_index = i;
                best_rank = rule->rank;
            }
        }
        if (best_index == pieces.size()) {
            break;
        }
        const MergeRule* rule = find_merge(pieces[best_index], pieces[best_index + 1]);
        pieces[best_index] = rule->result;
        pieces.erase(pieces.begin() + static_cast<std::ptrdiff_t>(best_index + 1));
    }
    output.insert(output.end(), pieces.begin(), pieces.end());
}

void Tokenizer::encode_sentencepiece(
    std::string_view text, std::vector<std::int32_t>& output) const {
    std::string normalized;
    normalized.reserve(text.size() + kSentencepieceSpace.size());
    normalized.append(kSentencepieceSpace);
    for (char byte : text) {
        if (byte == ' ') {
            normalized.append(kSentencepieceSpace);
        } else {
            normalized.push_back(byte);
        }
    }

    const float unreachable = -std::numeric_limits<float>::infinity();
    std::vector<float> best_score(normalized.size() + 1, unreachable);
    std::vector<std::size_t> previous_position(normalized.size() + 1, 0);
    std::vector<std::int32_t> previous_token(normalized.size() + 1, -1);
    best_score[0] = 0.0f;
    for (std::size_t position = 0; position < normalized.size(); ++position) {
        if (!std::isfinite(best_score[position])) {
            continue;
        }
        const std::size_t end_limit =
            std::min(normalized.size(), position + max_token_bytes_);
        for (std::size_t end = position + 1; end <= end_limit; ++end) {
            const std::int32_t token_id = find_token(
                std::string_view(normalized.data() + position, end - position));
            if (token_id < 0) {
                continue;
            }
            const float candidate =
                best_score[position] + scores_[static_cast<std::size_t>(token_id)];
            const std::size_t old_length =
                end - previous_position[end];
            if (candidate > best_score[end] ||
                (candidate == best_score[end] && end - position > old_length)) {
                best_score[end] = candidate;
                previous_position[end] = position;
                previous_token[end] = token_id;
            }
        }

        const std::uint8_t byte =
            static_cast<std::uint8_t>(normalized[position]);
        std::int32_t fallback_id = find_token(byte_fallback_token(byte));
        std::size_t fallback_end = position + 1;
        if (fallback_id < 0 && unknown_token_id_ >= 0) {
            std::uint32_t codepoint = 0;
            std::size_t width = 0;
            if (read_codepoint(normalized, position, codepoint, width)) {
                fallback_end = position + width;
            }
            fallback_id = unknown_token_id_;
        }
        if (fallback_id >= 0) {
            const float candidate =
                best_score[position] + scores_[static_cast<std::size_t>(fallback_id)];
            if (candidate > best_score[fallback_end]) {
                best_score[fallback_end] = candidate;
                previous_position[fallback_end] = position;
                previous_token[fallback_end] = fallback_id;
            }
        }
    }

    if (previous_token.back() < 0) {
        if (unknown_token_id_ < 0) {
            throw std::runtime_error("sentencepiece vocabulary cannot encode the input");
        }
        output.push_back(unknown_token_id_);
        return;
    }
    std::vector<std::int32_t> reversed;
    for (std::size_t position = normalized.size(); position > 0;
         position = previous_position[position]) {
        reversed.push_back(previous_token[position]);
    }
    output.insert(output.end(), reversed.rbegin(), reversed.rend());
}

}
