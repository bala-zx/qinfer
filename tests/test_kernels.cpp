#include "kernels.hpp"
#include "threadpool.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

bool expect(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "fail: %s\n", message);
        return false;
    }
    return condition;
}

bool close_to(float actual, float expected, float tolerance = 1.0e-5f) {
    return std::fabs(actual - expected) <=
           tolerance * (1.0f + std::fabs(expected));
}

std::uint32_t next_random(std::uint32_t& state) {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

float random_float(std::uint32_t& state) {
    const int value = static_cast<int>(next_random(state) % 2001U) - 1000;
    return static_cast<float>(value) / 1000.0f;
}

struct DispatchState {
    std::vector<int>* counts;
};

void count_task(int index, void* opaque) {
    auto* state = static_cast<DispatchState*>(opaque);
    ++(*state->counts)[static_cast<std::size_t>(index)];
}

bool test_fp16() {
    bool passed = true;
    passed &= expect(qinfer::fp16_to_fp32(0x0000U) == 0.0f,
                     "positive zero should decode exactly");
    passed &= expect(std::signbit(qinfer::fp16_to_fp32(0x8000U)),
                     "negative zero should preserve its sign");
    passed &= expect(qinfer::fp16_to_fp32(0x3c00U) == 1.0f,
                     "one should decode exactly");
    passed &= expect(qinfer::fp16_to_fp32(0xc000U) == -2.0f,
                     "negative two should decode exactly");
    passed &= expect(qinfer::fp16_to_fp32(0x3800U) == 0.5f,
                     "one half should decode exactly");
    passed &= expect(qinfer::fp16_to_fp32(0x0001U) == std::ldexp(1.0f, -24),
                     "smallest half subnormal should decode exactly");
    passed &= expect(qinfer::fp16_to_fp32(0x03ffU) ==
                         std::ldexp(1023.0f, -24),
                     "largest half subnormal should decode exactly");
    passed &= expect(qinfer::fp32_to_fp16(-2.0f) == 0xc000U &&
                         qinfer::fp32_to_fp16(0.5f) == 0x3800U,
                     "exact values should encode as expected");
    return passed;
}

bool test_quantized_dots() {
    bool passed = true;
    constexpr int sizes[] = {32, 256, 1024, 4096};
    std::uint32_t random_state = 0x91e10da5U;
    float max_relative_error = 0.0f;

    for (int size : sizes) {
        const int block_count = size / 32;
        std::vector<block_q4_0> weights(static_cast<std::size_t>(block_count));
        std::vector<block_q8_0> activations(static_cast<std::size_t>(block_count));
        std::vector<float> input(static_cast<std::size_t>(size));
        for (int trial = 0; trial < 12; ++trial) {
            for (int i = 0; i < size; ++i) {
                input[static_cast<std::size_t>(i)] = random_float(random_state);
            }
            for (int b = 0; b < block_count; ++b) {
                block_q4_0& weight = weights[static_cast<std::size_t>(b)];
                weight.d = 0x2e66U;
                for (std::uint8_t& packed : weight.qs) {
                    const std::uint8_t low =
                        static_cast<std::uint8_t>(next_random(random_state) & 0x0fU);
                    const std::uint8_t high =
                        static_cast<std::uint8_t>(next_random(random_state) & 0x0fU);
                    packed = static_cast<std::uint8_t>(low | (high << 4U));
                }
            }

            qinfer::quantize_row_q8_0(input.data(), activations.data(), size);
            const float scalar = qinfer::vec_dot_q4_0_q8_0_scalar(
                weights.data(), activations.data(), size);
            const float vectorized = qinfer::vec_dot_q4_0_q8_0_avx2(
                weights.data(), activations.data(), size);
            const float error = std::fabs(vectorized - scalar);
            const float relative_error =
                error / (std::fabs(scalar) > 1.0f ? std::fabs(scalar) : 1.0f);
            if (relative_error > max_relative_error) {
                max_relative_error = relative_error;
            }
        }
    }
    passed &= expect(max_relative_error < 1.0e-4f,
                     "avx2 q4_0 and q8_0 dot products should match scalar");

    const std::uint16_t half_row[] = {0x3c00U, 0xc000U, 0x3800U};
    const float float_row[] = {2.0f, 3.0f, -4.0f};
    passed &= expect(close_to(qinfer::vec_dot_f16_f32(half_row, float_row, 3),
                              -6.0f),
                     "f16 and f32 dot product should match its reference");
    const float left[] = {1.0f, -2.0f, 0.5f};
    const float right[] = {3.0f, 4.0f, -8.0f};
    passed &= expect(close_to(qinfer::vec_dot_f32(left, right, 3), -9.0f),
                     "f32 dot product should match its reference");
    return passed;
}

bool test_math() {
    bool passed = true;
    const float input[] = {1.0f, 2.0f};
    const float norm_weight[] = {1.0f, 2.0f};
    float normalized[2] = {};
    const float norm_scale = 1.0f / std::sqrt(2.5f);
    qinfer::rmsnorm(normalized, input, norm_weight, 2, 0.0f);
    passed &= expect(close_to(normalized[0], norm_scale) &&
                         close_to(normalized[1], 4.0f * norm_scale),
                     "rmsnorm should match the analytical result");

    float interleaved_q[] = {1.0f, 2.0f, 3.0f, 4.0f};
    float interleaved_k[] = {2.0f, 1.0f, 4.0f, 3.0f};
    const float angle0 = 1.0f;
    const float angle1 = 0.01f;
    qinfer::rope_inplace(interleaved_q, interleaved_k, 1, 1, 1, 4, 10000.0f,
                         qinfer::RopeLayout::Interleaved);
    passed &= expect(close_to(interleaved_q[0],
                              std::cos(angle0) - 2.0f * std::sin(angle0)) &&
                         close_to(interleaved_q[1],
                                  std::sin(angle0) + 2.0f * std::cos(angle0)) &&
                         close_to(interleaved_q[2],
                                  3.0f * std::cos(angle1) -
                                      4.0f * std::sin(angle1)),
                     "interleaved rope should rotate adjacent pairs");
    passed &= expect(close_to(interleaved_k[0],
                              2.0f * std::cos(angle0) - std::sin(angle0)),
                     "rope should rotate kv heads as well as query heads");

    float split_q[] = {1.0f, 2.0f, 3.0f, 4.0f};
    float split_k[] = {1.0f, 2.0f, 3.0f, 4.0f};
    qinfer::rope_inplace(split_q, split_k, 1, 1, 1, 4, 10000.0f,
                         qinfer::RopeLayout::SplitHalf);
    passed &= expect(close_to(split_q[0],
                              std::cos(angle0) - 3.0f * std::sin(angle0)) &&
                         close_to(split_q[2],
                                  std::sin(angle0) + 3.0f * std::cos(angle0)) &&
                         close_to(split_q[1],
                                  2.0f * std::cos(angle1) -
                                      4.0f * std::sin(angle1)),
                     "split-half rope should pair opposite halves");

    float probabilities[] = {0.0f, std::log(2.0f)};
    qinfer::softmax_inplace(probabilities, 2);
    passed &= expect(close_to(probabilities[0], 1.0f / 3.0f) &&
                         close_to(probabilities[1], 2.0f / 3.0f),
                     "softmax should normalize exponentials");
    float stable_probabilities[] = {1000.0f, 1001.0f};
    qinfer::softmax_inplace(stable_probabilities, 2);
    passed &= expect(close_to(stable_probabilities[0], 1.0f / (1.0f + std::exp(1.0f))) &&
                         close_to(stable_probabilities[1],
                                  std::exp(1.0f) / (1.0f + std::exp(1.0f))),
                     "softmax should remain stable for large logits");

    float gate[] = {0.0f, std::log(3.0f)};
    const float up[] = {2.0f, 4.0f};
    qinfer::swiglu(gate, up, 2);
    passed &= expect(close_to(gate[0], 0.0f) &&
                         close_to(gate[1], 3.0f * std::log(3.0f)),
                     "swiglu should match its analytical result");
    return passed;
}

bool test_thread_pool() {
    std::vector<int> counts(257, 0);
    DispatchState state{&counts};
    qinfer::ThreadPool pool(4);
    pool.dispatch(static_cast<int>(counts.size()), count_task, &state);
    pool.dispatch(static_cast<int>(counts.size()), count_task, &state);
    for (int count : counts) {
        if (count != 2) {
            return expect(false, "thread pool should dispatch each task exactly once");
        }
    }
    return true;
}

}

int main() {
    bool passed = true;
    passed &= expect(sizeof(block_q4_0) == 18, "q4_0 block should be 18 bytes");
    passed &= expect(sizeof(block_q8_0) == 34, "q8_0 block should be 34 bytes");
    passed &= test_fp16();
    passed &= test_quantized_dots();
    passed &= test_math();
    passed &= test_thread_pool();

    if (!passed) {
        return 1;
    }
    std::puts("pass: quantized kernels, fp16 conversion, transformer math, and thread pool");
    return 0;
}
