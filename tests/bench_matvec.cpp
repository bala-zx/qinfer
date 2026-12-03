#include "kernels.hpp"
#include "threadpool.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr int kRows = 4096;
constexpr int kColumns = 4096;
constexpr int kIterations = 32;

enum class Mode {
    Scalar,
    Avx2,
    Threaded
};

struct BenchState {
    const block_q4_0* matrix;
    const block_q8_0* input;
    float* output;
    qinfer::ThreadPool* pool;
    Mode mode;
};

void compute_row(int row, void* opaque) {
    auto* state = static_cast<BenchState*>(opaque);
    const int blocks_per_row = kColumns / 32;
    const block_q4_0* weights =
        state->matrix + static_cast<std::ptrdiff_t>(row) * blocks_per_row;
    state->output[row] =
        state->mode == Mode::Scalar
            ? qinfer::vec_dot_q4_0_q8_0_scalar(weights, state->input, kColumns)
            : qinfer::vec_dot_q4_0_q8_0_avx2(weights, state->input, kColumns);
}

void run_once(BenchState& state) {
    if (state.mode == Mode::Threaded) {
        state.pool->dispatch(kRows, compute_row, &state);
        return;
    }
    for (int row = 0; row < kRows; ++row) {
        compute_row(row, &state);
    }
}

void benchmark(const char* name, BenchState& state, std::size_t matrix_bytes) {
    run_once(state);
    const auto start = std::chrono::steady_clock::now();
    for (int iteration = 0; iteration < kIterations; ++iteration) {
        run_once(state);
    }
    const auto finish = std::chrono::steady_clock::now();
    const double seconds =
        std::chrono::duration<double>(finish - start).count();
    const double average_ms = seconds * 1000.0 / kIterations;
    const double bandwidth =
        static_cast<double>(matrix_bytes) * kIterations / seconds / 1.0e9;
    double checksum = 0.0;
    for (int row = 0; row < kRows; ++row) {
        checksum += state.output[row];
    }
    std::printf("%s: latency %.3f ms | effective bandwidth %.2f gb/s | checksum %.3f\n",
                name, average_ms, bandwidth, checksum);
}

}

int main() {
    constexpr int blocks_per_row = kColumns / 32;
    constexpr std::size_t matrix_block_count =
        static_cast<std::size_t>(kRows) * blocks_per_row;
    std::vector<block_q4_0> matrix(matrix_block_count);
    std::vector<float> input(static_cast<std::size_t>(kColumns));
    std::vector<block_q8_0> quantized_input(blocks_per_row);
    std::vector<float> output(static_cast<std::size_t>(kRows), 0.0f);

    std::uint32_t random_state = 0x6d2b79f5U;
    for (block_q4_0& block : matrix) {
        block.d = 0x2e66U;
        for (std::uint8_t& packed : block.qs) {
            random_state ^= random_state << 13U;
            random_state ^= random_state >> 17U;
            random_state ^= random_state << 5U;
            const std::uint8_t low =
                static_cast<std::uint8_t>(random_state & 0x0fU);
            random_state ^= random_state << 13U;
            random_state ^= random_state >> 17U;
            random_state ^= random_state << 5U;
            const std::uint8_t high =
                static_cast<std::uint8_t>(random_state & 0x0fU);
            packed = static_cast<std::uint8_t>(low | (high << 4U));
        }
    }
    for (float& value : input) {
        random_state ^= random_state << 13U;
        random_state ^= random_state >> 17U;
        random_state ^= random_state << 5U;
        value = static_cast<float>(static_cast<int>(random_state % 2001U) - 1000) /
                1000.0f;
    }
    qinfer::quantize_row_q8_0(input.data(), quantized_input.data(), kColumns);

    qinfer::ThreadPool pool(4);
    BenchState state{matrix.data(), quantized_input.data(), output.data(), &pool,
                     Mode::Scalar};
    const std::size_t matrix_bytes =
        matrix_block_count * sizeof(block_q4_0);

    state.mode = Mode::Scalar;
    benchmark("scalar", state, matrix_bytes);
    state.mode = Mode::Avx2;
    benchmark("avx2 (1 thread)", state, matrix_bytes);
    state.mode = Mode::Threaded;
    benchmark("avx2 + threadpool", state, matrix_bytes);
    return 0;
}
