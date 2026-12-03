#pragma once

#include "arena.hpp"
#include "gguf.hpp"
#include "kernels.hpp"
#include "platform.hpp"
#include "threadpool.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace qinfer {

class Model {
public:
    Model(const std::string& model_path, int requested_context,
          std::size_t thread_count);

    void init();
    const float* forward_token(std::int32_t token, int pos);
    std::int32_t sample_token(float temperature, float top_p);

    const GgufFile& gguf() const noexcept;
    int context_length() const noexcept;
    std::size_t vocab_size() const noexcept;

private:
    struct TensorView {
        const std::uint8_t* data = nullptr;
        std::uint32_t type = 0;
        int input_size = 0;
        int output_size = 0;
        std::size_t row_bytes = 0;
    };

    struct LayerWeights {
        TensorView attention_norm;
        TensorView query;
        TensorView key;
        TensorView value;
        TensorView attention_output;
        TensorView ffn_norm;
        TensorView ffn_gate;
        TensorView ffn_up;
        TensorView ffn_down;
        TensorView query_bias;
        TensorView key_bias;
        TensorView value_bias;
    };

    struct MatvecJob {
        const TensorView* weights;
        const float* input;
        float* output;
        const block_q8_0* quantized_input;
    };

    TensorView map_matrix(const std::string& name, int input_size,
                          int output_size) const;
    TensorView map_vector(const std::string& name, int size,
                          bool optional) const;
    std::size_t tensor_storage_size(std::uint32_t type, int input_size,
                                    int output_size) const;
    float read_weight_value(const TensorView& tensor, int row, int column) const;
    void normalize(const TensorView& weights, const float* input, float* output,
                   int size);
    void matvec(const TensorView& weights, const float* input, float* output);
    void add_bias(const TensorView& bias, float* values, int size) const;
    static void matvec_row(int row, void* opaque);
    static std::size_t checked_product(std::size_t left, std::size_t right);
    static void add_capacity(std::size_t& total, std::size_t count,
                             std::size_t element_size);

    MappedFile mapped_file_;
    GgufFile gguf_;
    ThreadPool thread_pool_;
    std::unique_ptr<Arena> arena_;
    std::vector<LayerWeights> layers_;
    std::vector<std::int32_t> sampling_order_;
    std::mt19937 random_engine_;

    TensorView embedding_;
    TensorView output_norm_;
    TensorView output_;

    float* x_ = nullptr;
    float* xb_ = nullptr;
    float* xb2_ = nullptr;
    float* q_ = nullptr;
    float* k_ = nullptr;
    float* v_ = nullptr;
    float* attention_ = nullptr;
    float* hb_ = nullptr;
    float* hb2_ = nullptr;
    float* logits_ = nullptr;
    float* norm_scratch_ = nullptr;
    float* key_cache_ = nullptr;
    float* value_cache_ = nullptr;
    block_q8_0* q8_scratch_ = nullptr;

    int embedding_size_ = 0;
    int layer_count_ = 0;
    int head_count_ = 0;
    int kv_head_count_ = 0;
    int head_dim_ = 0;
    int kv_dim_ = 0;
    int ff_size_ = 0;
    int vocab_size_ = 0;
    int context_length_ = 0;
    int requested_context_ = 0;
    int kv_multiplier_ = 0;
    float rms_epsilon_ = 1.0e-5f;
    float rope_theta_ = 10000.0f;
    RopeLayout rope_layout_ = RopeLayout::Interleaved;
    bool initialized_ = false;
};

}
