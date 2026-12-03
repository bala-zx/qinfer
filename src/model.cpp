#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace qinfer {
namespace {

constexpr std::uint32_t kF32 = 0;
constexpr std::uint32_t kF16 = 1;
constexpr std::uint32_t kQ4_0 = 2;
constexpr std::uint32_t kQ8_0 = 8;

int checked_dimension(std::uint64_t value, const char* name) {
    if (value == 0 ||
        value > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error(std::string("invalid model dimension: ") + name);
    }
    return static_cast<int>(value);
}

}

Model::Model(const std::string& model_path, int requested_context,
             std::size_t thread_count)
    : mapped_file_(model_path),
      gguf_(std::span<const std::uint8_t>(mapped_file_.data(), mapped_file_.size())),
      thread_pool_(thread_count),
      random_engine_(std::random_device{}()),
      requested_context_(requested_context) {
    if (requested_context_ <= 0) {
        throw std::invalid_argument("context length must be positive");
    }
}

void Model::init() {
    if (initialized_) {
        throw std::logic_error("model is already initialized");
    }

    const ModelHyperparameters& hyperparameters = gguf_.hyperparameters();
    embedding_size_ = checked_dimension(hyperparameters.n_embd, "embedding length");
    layer_count_ = checked_dimension(hyperparameters.n_layers, "layer count");
    head_count_ = checked_dimension(hyperparameters.n_heads, "head count");
    kv_head_count_ =
        hyperparameters.n_kv_heads == 0
            ? head_count_
            : checked_dimension(hyperparameters.n_kv_heads, "kv head count");
    ff_size_ = checked_dimension(hyperparameters.n_ff, "feed-forward length");
    if (embedding_size_ % head_count_ != 0 ||
        head_count_ % kv_head_count_ != 0) {
        throw std::runtime_error("model attention dimensions are inconsistent");
    }
    head_dim_ = embedding_size_ / head_count_;
    if (head_dim_ % 2 != 0) {
        throw std::runtime_error("model attention head width must be even");
    }
    kv_dim_ = checked_dimension(
        static_cast<std::uint64_t>(head_dim_) *
            static_cast<std::uint64_t>(kv_head_count_),
        "kv width");
    kv_multiplier_ = head_count_ / kv_head_count_;
    context_length_ = requested_context_;
    if (hyperparameters.max_seq_len > 0 &&
        hyperparameters.max_seq_len <
            static_cast<std::uint64_t>(context_length_)) {
        context_length_ =
            static_cast<int>(hyperparameters.max_seq_len);
    }
    rms_epsilon_ = hyperparameters.rms_eps;
    rope_theta_ = hyperparameters.rope_theta;
    if (rms_epsilon_ <= 0.0f || !std::isfinite(rms_epsilon_) ||
        rope_theta_ <= 0.0f || !std::isfinite(rope_theta_)) {
        throw std::runtime_error("model normalization or rope metadata is invalid");
    }
    if (hyperparameters.architecture == "qwen2") {
        rope_layout_ = RopeLayout::SplitHalf;
    }

    const GgufValue* token_value =
        gguf_.find_metadata("tokenizer.ggml.tokens");
    if (token_value == nullptr || token_value->type != GgufValueType::Array ||
        token_value->array_type != GgufValueType::String) {
        throw std::runtime_error("model vocabulary metadata is missing");
    }
    vocab_size_ = checked_dimension(token_value->array_values.size(), "vocabulary size");

    embedding_ = map_matrix("token_embd.weight", embedding_size_, vocab_size_);
    output_norm_ = map_vector("output_norm.weight", embedding_size_, false);
    const GgufTensor* output_tensor = gguf_.find_tensor("output.weight");
    output_ = output_tensor == nullptr
                  ? embedding_
                  : map_matrix("output.weight", embedding_size_, vocab_size_);

    layers_.reserve(static_cast<std::size_t>(layer_count_));
    for (int layer_index = 0; layer_index < layer_count_; ++layer_index) {
        const std::string prefix = "blk." + std::to_string(layer_index) + ".";
        LayerWeights layer;
        layer.attention_norm =
            map_vector(prefix + "attn_norm.weight", embedding_size_, false);
        layer.query = map_matrix(prefix + "attn_q.weight", embedding_size_,
                                 embedding_size_);
        layer.key = map_matrix(prefix + "attn_k.weight", embedding_size_, kv_dim_);
        layer.value =
            map_matrix(prefix + "attn_v.weight", embedding_size_, kv_dim_);
        layer.attention_output =
            map_matrix(prefix + "attn_output.weight", embedding_size_,
                       embedding_size_);
        layer.ffn_norm =
            map_vector(prefix + "ffn_norm.weight", embedding_size_, false);
        layer.ffn_gate =
            map_matrix(prefix + "ffn_gate.weight", embedding_size_, ff_size_);
        layer.ffn_up =
            map_matrix(prefix + "ffn_up.weight", embedding_size_, ff_size_);
        layer.ffn_down =
            map_matrix(prefix + "ffn_down.weight", ff_size_, embedding_size_);
        layer.query_bias = map_vector(prefix + "attn_q.bias", embedding_size_, true);
        layer.key_bias = map_vector(prefix + "attn_k.bias", kv_dim_, true);
        layer.value_bias = map_vector(prefix + "attn_v.bias", kv_dim_, true);
        layers_.push_back(layer);
    }

    std::size_t capacity = 0;
    add_capacity(capacity, static_cast<std::size_t>(embedding_size_) * 4,
                 sizeof(float));
    add_capacity(capacity, static_cast<std::size_t>(kv_dim_) * 2, sizeof(float));
    add_capacity(capacity,
                 checked_product(static_cast<std::size_t>(head_count_),
                                 static_cast<std::size_t>(context_length_)),
                 sizeof(float));
    add_capacity(capacity, static_cast<std::size_t>(ff_size_) * 2,
                 sizeof(float));
    add_capacity(capacity, static_cast<std::size_t>(vocab_size_), sizeof(float));
    add_capacity(capacity, static_cast<std::size_t>(embedding_size_),
                 sizeof(float));
    const std::size_t cache_values = checked_product(
        checked_product(static_cast<std::size_t>(layer_count_),
                        static_cast<std::size_t>(context_length_)),
        static_cast<std::size_t>(kv_dim_));
    add_capacity(capacity, cache_values, sizeof(float));
    add_capacity(capacity, cache_values, sizeof(float));
    const int max_input = std::max(embedding_size_, ff_size_);
    const std::size_t quantized_blocks =
        static_cast<std::size_t>((max_input + 31) / 32);
    add_capacity(capacity, quantized_blocks, sizeof(block_q8_0));
    if (capacity > std::numeric_limits<std::size_t>::max() - 2048) {
        throw std::overflow_error("runtime arena size overflow");
    }
    arena_ = std::make_unique<Arena>(capacity + 2048);

    const auto allocate_floats = [this](std::size_t count) {
        return static_cast<float*>(
            arena_->allocate_bytes(count * sizeof(float), 64));
    };
    x_ = allocate_floats(static_cast<std::size_t>(embedding_size_));
    xb_ = allocate_floats(static_cast<std::size_t>(embedding_size_));
    xb2_ = allocate_floats(static_cast<std::size_t>(embedding_size_));
    q_ = allocate_floats(static_cast<std::size_t>(embedding_size_));
    k_ = allocate_floats(static_cast<std::size_t>(kv_dim_));
    v_ = allocate_floats(static_cast<std::size_t>(kv_dim_));
    attention_ = allocate_floats(
        static_cast<std::size_t>(head_count_) * context_length_);
    hb_ = allocate_floats(static_cast<std::size_t>(ff_size_));
    hb2_ = allocate_floats(static_cast<std::size_t>(ff_size_));
    logits_ = allocate_floats(static_cast<std::size_t>(vocab_size_));
    norm_scratch_ = allocate_floats(static_cast<std::size_t>(embedding_size_));
    key_cache_ = allocate_floats(cache_values);
    value_cache_ = allocate_floats(cache_values);
    q8_scratch_ = static_cast<block_q8_0*>(arena_->allocate_bytes(
        quantized_blocks * sizeof(block_q8_0), 64));

    sampling_order_.resize(static_cast<std::size_t>(vocab_size_));
    for (int token = 0; token < vocab_size_; ++token) {
        sampling_order_[static_cast<std::size_t>(token)] = token;
    }
    initialized_ = true;
}

const float* Model::forward_token(std::int32_t token, int pos) {
    if (!initialized_) {
        throw std::logic_error("model is not initialized");
    }
    if (token < 0 || token >= vocab_size_ || pos < 0 ||
        pos >= context_length_) {
        throw std::out_of_range("token or position is outside model limits");
    }

    for (int i = 0; i < embedding_size_; ++i) {
        x_[i] = read_weight_value(embedding_, token, i);
    }

    const float attention_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
    for (int layer_index = 0; layer_index < layer_count_; ++layer_index) {
        const LayerWeights& layer = layers_[static_cast<std::size_t>(layer_index)];
        normalize(layer.attention_norm, x_, xb_, embedding_size_);
        matvec(layer.query, xb_, q_);
        matvec(layer.key, xb_, k_);
        matvec(layer.value, xb_, v_);
        add_bias(layer.query_bias, q_, embedding_size_);
        add_bias(layer.key_bias, k_, kv_dim_);
        add_bias(layer.value_bias, v_, kv_dim_);
        rope_inplace(q_, k_, pos, head_count_, kv_head_count_, head_dim_,
                     rope_theta_, rope_layout_);

        const std::size_t cache_layer_offset =
            static_cast<std::size_t>(layer_index) * context_length_ * kv_dim_;
        const std::size_t cache_position_offset =
            static_cast<std::size_t>(pos) * kv_dim_;
        float* key_position =
            key_cache_ + cache_layer_offset + cache_position_offset;
        float* value_position =
            value_cache_ + cache_layer_offset + cache_position_offset;
        std::memcpy(key_position, k_,
                    static_cast<std::size_t>(kv_dim_) * sizeof(float));
        std::memcpy(value_position, v_,
                    static_cast<std::size_t>(kv_dim_) * sizeof(float));

        std::fill_n(xb2_, embedding_size_, 0.0f);
        const float* layer_keys = key_cache_ + cache_layer_offset;
        const float* layer_values = value_cache_ + cache_layer_offset;
        for (int head = 0; head < head_count_; ++head) {
            const int kv_head = head / kv_multiplier_;
            const float* query_head =
                q_ + static_cast<std::ptrdiff_t>(head) * head_dim_;
            float* scores =
                attention_ + static_cast<std::ptrdiff_t>(head) * context_length_;
            for (int cached_pos = 0; cached_pos <= pos; ++cached_pos) {
                const float* key_head =
                    layer_keys + static_cast<std::ptrdiff_t>(cached_pos) * kv_dim_ +
                    static_cast<std::ptrdiff_t>(kv_head) * head_dim_;
                scores[cached_pos] =
                    vec_dot_f32(query_head, key_head, head_dim_) * attention_scale;
            }
            softmax_inplace(scores, pos + 1);

            float* attention_head =
                xb2_ + static_cast<std::ptrdiff_t>(head) * head_dim_;
            for (int cached_pos = 0; cached_pos <= pos; ++cached_pos) {
                const float probability = scores[cached_pos];
                const float* value_head =
                    layer_values +
                    static_cast<std::ptrdiff_t>(cached_pos) * kv_dim_ +
                    static_cast<std::ptrdiff_t>(kv_head) * head_dim_;
                for (int dim = 0; dim < head_dim_; ++dim) {
                    attention_head[dim] += probability * value_head[dim];
                }
            }
        }

        matvec(layer.attention_output, xb2_, xb_);
        for (int i = 0; i < embedding_size_; ++i) {
            x_[i] += xb_[i];
        }

        normalize(layer.ffn_norm, x_, xb_, embedding_size_);
        matvec(layer.ffn_gate, xb_, hb_);
        matvec(layer.ffn_up, xb_, hb2_);
        swiglu(hb_, hb2_, ff_size_);
        matvec(layer.ffn_down, hb_, xb_);
        for (int i = 0; i < embedding_size_; ++i) {
            x_[i] += xb_[i];
        }
    }

    normalize(output_norm_, x_, xb_, embedding_size_);
    matvec(output_, xb_, logits_);
    return logits_;
}

std::int32_t Model::sample_token(float temperature, float top_p) {
    if (!initialized_) {
        throw std::logic_error("model is not initialized");
    }
    if (!std::isfinite(temperature) || !std::isfinite(top_p) ||
        top_p <= 0.0f || top_p > 1.0f) {
        throw std::invalid_argument("invalid sampling temperature or top-p value");
    }
    if (temperature <= 0.0f) {
        int best = 0;
        for (int token = 1; token < vocab_size_; ++token) {
            if (logits_[token] > logits_[best]) {
                best = token;
            }
        }
        return best;
    }

    float maximum = logits_[0];
    for (int token = 1; token < vocab_size_; ++token) {
        if (logits_[token] > maximum) {
            maximum = logits_[token];
        }
    }
    float total = 0.0f;
    for (int token = 0; token < vocab_size_; ++token) {
        logits_[token] = std::exp((logits_[token] - maximum) / temperature);
        total += logits_[token];
        sampling_order_[static_cast<std::size_t>(token)] = token;
    }
    std::sort(sampling_order_.begin(), sampling_order_.end(),
              [this](std::int32_t left, std::int32_t right) {
                  return logits_[left] > logits_[right];
              });

    std::size_t candidate_count = 0;
    float cumulative = 0.0f;
    const float threshold = total * top_p;
    while (candidate_count < sampling_order_.size() && cumulative < threshold) {
        cumulative += logits_[sampling_order_[candidate_count]];
        ++candidate_count;
    }
    std::uniform_real_distribution<float> distribution(0.0f, cumulative);
    const float choice = distribution(random_engine_);
    cumulative = 0.0f;
    for (std::size_t i = 0; i < candidate_count; ++i) {
        const std::int32_t token = sampling_order_[i];
        cumulative += logits_[token];
        if (choice <= cumulative) {
            return token;
        }
    }
    return sampling_order_[candidate_count - 1];
}

const GgufFile& Model::gguf() const noexcept {
    return gguf_;
}

int Model::context_length() const noexcept {
    return context_length_;
}

std::size_t Model::vocab_size() const noexcept {
    return static_cast<std::size_t>(vocab_size_);
}

Model::TensorView Model::map_matrix(const std::string& name, int input_size,
                                    int output_size) const {
    const GgufTensor* descriptor = gguf_.find_tensor(name);
    if (descriptor == nullptr || descriptor->n_dims < 2 ||
        descriptor->dims[0] != static_cast<std::uint64_t>(input_size) ||
        descriptor->dims[1] != static_cast<std::uint64_t>(output_size)) {
        throw std::runtime_error("missing or mismatched model tensor: " + name);
    }
    for (std::uint32_t dim = 2; dim < descriptor->n_dims; ++dim) {
        if (descriptor->dims[dim] != 1) {
            throw std::runtime_error("unsupported model tensor shape: " + name);
        }
    }

    const std::size_t storage_size =
        tensor_storage_size(descriptor->ggml_type, input_size, output_size);
    const std::uint8_t* data =
        gguf_.tensor_data(mapped_file_.data(), mapped_file_.size(), *descriptor);
    const std::size_t file_offset =
        static_cast<std::size_t>(data - mapped_file_.data());
    if (storage_size > mapped_file_.size() - file_offset) {
        throw std::runtime_error("model tensor extends beyond mapped file: " + name);
    }
    return {data, descriptor->ggml_type, input_size, output_size,
            storage_size / static_cast<std::size_t>(output_size)};
}

Model::TensorView Model::map_vector(const std::string& name, int size,
                                    bool optional) const {
    const GgufTensor* descriptor = gguf_.find_tensor(name);
    if (descriptor == nullptr) {
        if (optional) {
            return {};
        }
        throw std::runtime_error("missing model tensor: " + name);
    }
    if (descriptor->dims[0] != static_cast<std::uint64_t>(size) ||
        descriptor->n_dims > 2 ||
        (descriptor->n_dims == 2 && descriptor->dims[1] != 1)) {
        throw std::runtime_error("mismatched model vector: " + name);
    }
    if (descriptor->ggml_type != kF32 && descriptor->ggml_type != kF16) {
        throw std::runtime_error("model vector must use f16 or f32: " + name);
    }
    const std::size_t element_size =
        descriptor->ggml_type == kF32 ? sizeof(float) : sizeof(std::uint16_t);
    const std::size_t storage_size =
        checked_product(static_cast<std::size_t>(size), element_size);
    const std::uint8_t* data =
        gguf_.tensor_data(mapped_file_.data(), mapped_file_.size(), *descriptor);
    const std::size_t file_offset =
        static_cast<std::size_t>(data - mapped_file_.data());
    if (storage_size > mapped_file_.size() - file_offset) {
        throw std::runtime_error("model vector extends beyond mapped file: " + name);
    }
    return {data, descriptor->ggml_type, size, 1, storage_size};
}

std::size_t Model::tensor_storage_size(std::uint32_t type, int input_size,
                                       int output_size) const {
    if (input_size <= 0 || output_size <= 0) {
        throw std::invalid_argument("model tensor dimensions must be positive");
    }
    std::size_t row_size = 0;
    switch (type) {
    case kF32:
        row_size = checked_product(static_cast<std::size_t>(input_size),
                                   sizeof(float));
        break;
    case kF16:
        row_size = checked_product(static_cast<std::size_t>(input_size),
                                   sizeof(std::uint16_t));
        break;
    case kQ4_0:
        if (input_size % 32 != 0) {
            throw std::runtime_error("q4_0 tensor width must be divisible by 32");
        }
        row_size = checked_product(static_cast<std::size_t>(input_size / 32),
                                   sizeof(block_q4_0));
        break;
    case kQ8_0:
        if (input_size % 32 != 0) {
            throw std::runtime_error("q8_0 tensor width must be divisible by 32");
        }
        row_size = checked_product(static_cast<std::size_t>(input_size / 32),
                                   sizeof(block_q8_0));
        break;
    default:
        throw std::runtime_error("unsupported model tensor quantization type");
    }
    return checked_product(row_size, static_cast<std::size_t>(output_size));
}

float Model::read_weight_value(const TensorView& tensor, int row,
                               int column) const {
    const std::uint8_t* row_data =
        tensor.data + static_cast<std::size_t>(row) * tensor.row_bytes;
    switch (tensor.type) {
    case kF32:
        return reinterpret_cast<const float*>(row_data)[column];
    case kF16:
        return fp16_to_fp32(reinterpret_cast<const std::uint16_t*>(row_data)[column]);
    case kQ4_0: {
        const auto* blocks = reinterpret_cast<const block_q4_0*>(row_data);
        const int block = column / 32;
        const int within_block = column % 32;
        const block_q4_0& quantized = blocks[block];
        const int packed_index = within_block < 16 ? within_block : within_block - 16;
        const std::uint8_t packed = quantized.qs[packed_index];
        const int value =
            within_block < 16 ? static_cast<int>(packed & 0x0fU) - 8
                              : static_cast<int>(packed >> 4U) - 8;
        return fp16_to_fp32(quantized.d) * static_cast<float>(value);
    }
    case kQ8_0: {
        const auto* blocks = reinterpret_cast<const block_q8_0*>(row_data);
        const int block = column / 32;
        const int within_block = column % 32;
        return fp16_to_fp32(blocks[block].d) *
               static_cast<float>(blocks[block].qs[within_block]);
    }
    default:
        throw std::runtime_error("unsupported model tensor value type");
    }
}

void Model::normalize(const TensorView& weights, const float* input, float* output,
                      int size) {
    for (int i = 0; i < size; ++i) {
        norm_scratch_[i] = read_weight_value(weights, 0, i);
    }
    rmsnorm(output, input, norm_scratch_, size, rms_epsilon_);
}

void Model::matvec(const TensorView& weights, const float* input, float* output) {
    const block_q8_0* quantized_input = nullptr;
    if (weights.type == kQ4_0 || weights.type == kQ8_0) {
        quantize_row_q8_0(input, q8_scratch_, weights.input_size);
        quantized_input = q8_scratch_;
    }
    MatvecJob job{&weights, input, output, quantized_input};
    thread_pool_.dispatch(weights.output_size, matvec_row, &job);
}

void Model::add_bias(const TensorView& bias, float* values, int size) const {
    if (bias.data == nullptr) {
        return;
    }
    for (int i = 0; i < size; ++i) {
        values[i] += read_weight_value(bias, 0, i);
    }
}

void Model::matvec_row(int row, void* opaque) {
    const auto* job = static_cast<const MatvecJob*>(opaque);
    const TensorView& weights = *job->weights;
    const std::uint8_t* row_data =
        weights.data + static_cast<std::size_t>(row) * weights.row_bytes;
    switch (weights.type) {
    case kF32:
        job->output[row] = vec_dot_f32(
            reinterpret_cast<const float*>(row_data), job->input,
            weights.input_size);
        break;
    case kF16:
        job->output[row] = vec_dot_f16_f32(
            reinterpret_cast<const std::uint16_t*>(row_data), job->input,
            weights.input_size);
        break;
    case kQ4_0:
        job->output[row] = vec_dot_q4_0_q8_0_avx2(
            reinterpret_cast<const block_q4_0*>(row_data), job->quantized_input,
            weights.input_size);
        break;
    case kQ8_0: {
        const auto* row_blocks =
            reinterpret_cast<const block_q8_0*>(row_data);
        float result = 0.0f;
        for (int block = 0; block < weights.input_size / 32; ++block) {
            std::int32_t block_sum = 0;
            for (int i = 0; i < 32; ++i) {
                block_sum += static_cast<std::int32_t>(row_blocks[block].qs[i]) *
                             job->quantized_input[block].qs[i];
            }
            const float scale = fp16_to_fp32(row_blocks[block].d) *
                                fp16_to_fp32(job->quantized_input[block].d);
            result += static_cast<float>(block_sum) * scale;
        }
        job->output[row] = result;
        break;
    }
    default:
        break;
    }
}

std::size_t Model::checked_product(std::size_t left, std::size_t right) {
    if (right != 0 &&
        left > std::numeric_limits<std::size_t>::max() / right) {
        throw std::overflow_error("runtime size calculation overflow");
    }
    return left * right;
}

void Model::add_capacity(std::size_t& total, std::size_t count,
                         std::size_t element_size) {
    const std::size_t bytes = checked_product(count, element_size);
    if (total > std::numeric_limits<std::size_t>::max() - bytes) {
        throw std::overflow_error("runtime arena size overflow");
    }
    total += bytes;
}

}
