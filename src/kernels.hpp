#pragma once

#include <cstdint>

#pragma pack(push, 1)
struct block_q4_0 {
    std::uint16_t d;
    std::uint8_t qs[16];
};

struct block_q8_0 {
    std::uint16_t d;
    std::int8_t qs[32];
};
#pragma pack(pop)

static_assert(sizeof(block_q4_0) == 18);
static_assert(sizeof(block_q8_0) == 34);

namespace qinfer {

enum class RopeLayout {
    Interleaved,
    SplitHalf
};

float fp16_to_fp32(std::uint16_t value) noexcept;
std::uint16_t fp32_to_fp16(float value) noexcept;

void quantize_row_q8_0(const float* x, block_q8_0* y, int k);
float vec_dot_q4_0_q8_0_scalar(const block_q4_0* x, const block_q8_0* y, int k);
float vec_dot_q4_0_q8_0_avx2(const block_q4_0* x, const block_q8_0* y, int k);
float vec_dot_f16_f32(const std::uint16_t* x, const float* y, int k);
float vec_dot_f32(const float* x, const float* y, int k);

void rmsnorm(float* out, const float* x, const float* weight, int size, float eps);
void rope_inplace(float* q, float* k, int pos, int n_heads, int n_kv_heads,
                  int head_dim, float theta,
                  RopeLayout layout = RopeLayout::Interleaved);
void softmax_inplace(float* x, int size);
void swiglu(float* gate, const float* up, int size);

bool avx2_available() noexcept;

}
