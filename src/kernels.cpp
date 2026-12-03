#include "kernels.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

#if defined(__AVX2__) && defined(__FMA__)
#define QINFER_HAS_AVX2_KERNEL 1
#include <immintrin.h>
#elif defined(_M_AVX2)
#define QINFER_HAS_AVX2_KERNEL 1
#include <immintrin.h>
#include <intrin.h>
#else
#define QINFER_HAS_AVX2_KERNEL 0
#endif

#if defined(__F16C__) || defined(_M_AVX2)
#include <immintrin.h>
#endif

namespace qinfer {
namespace {

void validate_block_count(int k) {
    if (k < 0 || k % 32 != 0) {
        throw std::invalid_argument("quantized row size must be a nonnegative multiple of 32");
    }
}

void validate_pointer(const void* pointer, int k) {
    if (k > 0 && pointer == nullptr) {
        throw std::invalid_argument("kernel input pointer is null");
    }
}

void rotate_heads(float* values, int head_count, int head_dim, int pos,
                  float theta, RopeLayout layout) {
    if (head_count == 0) {
        return;
    }
    if (values == nullptr) {
        throw std::invalid_argument("rope input pointer is null");
    }

    const int half_dim = head_dim / 2;
    for (int head = 0; head < head_count; ++head) {
        float* current = values + static_cast<std::ptrdiff_t>(head) * head_dim;
        for (int pair = 0; pair < half_dim; ++pair) {
            const float exponent = static_cast<float>(2 * pair) /
                                   static_cast<float>(head_dim);
            const float angle = static_cast<float>(pos) /
                                std::pow(theta, exponent);
            const float cosine = std::cos(angle);
            const float sine = std::sin(angle);
            const int first = layout == RopeLayout::Interleaved ? 2 * pair : pair;
            const int second =
                layout == RopeLayout::Interleaved ? first + 1 : pair + half_dim;
            const float a = current[first];
            const float b = current[second];
            current[first] = a * cosine - b * sine;
            current[second] = a * sine + b * cosine;
        }
    }
}

}

float fp16_to_fp32(std::uint16_t value) noexcept {
#if defined(__F16C__)
    return _cvtsh_ss(value);
#else
    const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000U) << 16U;
    std::uint32_t exponent = (value >> 10U) & 0x1fU;
    std::uint32_t mantissa = value & 0x03ffU;
    std::uint32_t bits = sign;

    if (exponent == 0) {
        if (mantissa != 0) {
            // subnormals need a normalized mantissa before the exponent is rebased
            int unbiased_exponent = -14;
            while ((mantissa & 0x0400U) == 0) {
                mantissa <<= 1U;
                --unbiased_exponent;
            }
            mantissa &= 0x03ffU;
            exponent = static_cast<std::uint32_t>(unbiased_exponent + 127);
            bits |= exponent << 23U;
            bits |= mantissa << 13U;
        }
    } else if (exponent == 0x1fU) {
        bits |= 0x7f800000U | (mantissa << 13U);
    } else {
        exponent = exponent - 15U + 127U;
        bits |= (exponent << 23U) | (mantissa << 13U);
    }

    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
#endif
}

std::uint16_t fp32_to_fp16(float value) noexcept {
#if defined(__F16C__)
    return static_cast<std::uint16_t>(
        _cvtss_sh(value, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16U) & 0x8000U);
    const std::uint32_t exponent = (bits >> 23U) & 0xffU;
    const std::uint32_t mantissa = bits & 0x007fffffU;

    if (exponent == 0xffU) {
        const std::uint16_t payload =
            static_cast<std::uint16_t>(mantissa >> 13U);
        return static_cast<std::uint16_t>(
            sign | 0x7c00U | (payload == 0 && mantissa != 0 ? 1U : payload));
    }

    const int half_exponent = static_cast<int>(exponent) - 127 + 15;
    if (half_exponent >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7c00U);
    }
    if (half_exponent <= 0) {
        if (half_exponent < -10) {
            return sign;
        }
        const std::uint32_t significand = mantissa | 0x00800000U;
        const int shift = 14 - half_exponent;
        std::uint32_t rounded = significand >> shift;
        const std::uint32_t remainder =
            significand & ((static_cast<std::uint32_t>(1) << shift) - 1U);
        const std::uint32_t halfway = static_cast<std::uint32_t>(1) << (shift - 1);
        if (remainder > halfway || (remainder == halfway && (rounded & 1U) != 0)) {
            ++rounded;
        }
        return static_cast<std::uint16_t>(sign | rounded);
    }

    std::uint32_t rounded_mantissa = mantissa >> 13U;
    const std::uint32_t remainder = mantissa & 0x1fffU;
    if (remainder > 0x1000U ||
        (remainder == 0x1000U && (rounded_mantissa & 1U) != 0)) {
        ++rounded_mantissa;
    }
    std::uint32_t adjusted_exponent = static_cast<std::uint32_t>(half_exponent);
    if (rounded_mantissa == 0x0400U) {
        rounded_mantissa = 0;
        ++adjusted_exponent;
        if (adjusted_exponent >= 31U) {
            return static_cast<std::uint16_t>(sign | 0x7c00U);
        }
    }
    return static_cast<std::uint16_t>(
        sign | (adjusted_exponent << 10U) | rounded_mantissa);
#endif
}

void quantize_row_q8_0(const float* x, block_q8_0* y, int k) {
    validate_block_count(k);
    validate_pointer(x, k);
    validate_pointer(y, k);

    for (int block_index = 0; block_index < k / 32; ++block_index) {
        const float* block = x + static_cast<std::ptrdiff_t>(block_index) * 32;
        float absolute_max = 0.0f;
        for (int i = 0; i < 32; ++i) {
            if (!std::isfinite(block[i])) {
                throw std::invalid_argument("activation contains a non-finite value");
            }
            const float magnitude = std::fabs(block[i]);
            if (magnitude > absolute_max) {
                absolute_max = magnitude;
            }
        }

        const float scale = absolute_max / 127.0f;
        const float inverse_scale = scale == 0.0f ? 0.0f : 1.0f / scale;
        block_q8_0& output = y[block_index];
        output.d = fp32_to_fp16(scale);
        for (int i = 0; i < 32; ++i) {
            int quantized = static_cast<int>(std::round(block[i] * inverse_scale));
            if (quantized > 127) {
                quantized = 127;
            } else if (quantized < -127) {
                quantized = -127;
            }
            output.qs[i] = static_cast<std::int8_t>(quantized);
        }
    }
}

float vec_dot_q4_0_q8_0_scalar(const block_q4_0* x, const block_q8_0* y, int k) {
    validate_block_count(k);
    validate_pointer(x, k);
    validate_pointer(y, k);

    float result = 0.0f;
    for (int block_index = 0; block_index < k / 32; ++block_index) {
        const block_q4_0& weight = x[block_index];
        const block_q8_0& activation = y[block_index];
        std::int32_t block_sum = 0;
        for (int i = 0; i < 16; ++i) {
            const int low = static_cast<int>(weight.qs[i] & 0x0fU) - 8;
            const int high = static_cast<int>(weight.qs[i] >> 4U) - 8;
            block_sum += low * activation.qs[i];
            block_sum += high * activation.qs[i + 16];
        }
        const float scale =
            fp16_to_fp32(weight.d) * fp16_to_fp32(activation.d);
        result += static_cast<float>(block_sum) * scale;
    }
    return result;
}

float vec_dot_q4_0_q8_0_avx2(const block_q4_0* x, const block_q8_0* y, int k) {
    validate_block_count(k);
    validate_pointer(x, k);
    validate_pointer(y, k);
#if QINFER_HAS_AVX2_KERNEL
    if (!avx2_available()) {
        return vec_dot_q4_0_q8_0_scalar(x, y, k);
    }

    __m256 accumulator = _mm256_setzero_ps();
    const __m128i nibble_mask = _mm_set1_epi8(0x0f);
    const __m256i eight = _mm256_set1_epi8(8);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int block_index = 0; block_index < k / 32; ++block_index) {
        const __m128i packed = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(x[block_index].qs));
        const __m128i low = _mm_and_si128(packed, nibble_mask);
        const __m128i high = _mm_and_si128(_mm_srli_epi16(packed, 4), nibble_mask);

        // the halves must match q8 indices 0..15 and 16..31 before pairing.
        const __m256i unsigned_q4 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(low), high, 1);
        const __m256i signed_q4 = _mm256_sub_epi8(unsigned_q4, eight);
        const __m256i absolute_q4 = _mm256_abs_epi8(signed_q4);
        const __m256i q8 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(y[block_index].qs));
        const __m256i signed_q8 = _mm256_sign_epi8(q8, signed_q4);
        const __m256i pairs = _mm256_maddubs_epi16(absolute_q4, signed_q8);
        const __m256i groups = _mm256_madd_epi16(pairs, ones);
        const __m256 scale = _mm256_set1_ps(
            fp16_to_fp32(x[block_index].d) * fp16_to_fp32(y[block_index].d));
        accumulator = _mm256_fmadd_ps(_mm256_cvtepi32_ps(groups), scale,
                                      accumulator);
    }

    float lanes[8];
    _mm256_storeu_ps(lanes, accumulator);
    float result = 0.0f;
    for (float lane : lanes) {
        result += lane;
    }
    return result;
#else
    return vec_dot_q4_0_q8_0_scalar(x, y, k);
#endif
}

float vec_dot_f16_f32(const std::uint16_t* x, const float* y, int k) {
    if (k < 0) {
        throw std::invalid_argument("row size must be nonnegative");
    }
    validate_pointer(x, k);
    validate_pointer(y, k);
    float result = 0.0f;
    for (int i = 0; i < k; ++i) {
        result += fp16_to_fp32(x[i]) * y[i];
    }
    return result;
}

float vec_dot_f32(const float* x, const float* y, int k) {
    if (k < 0) {
        throw std::invalid_argument("row size must be nonnegative");
    }
    validate_pointer(x, k);
    validate_pointer(y, k);
    float result = 0.0f;
    for (int i = 0; i < k; ++i) {
        result += x[i] * y[i];
    }
    return result;
}

void rmsnorm(float* out, const float* x, const float* weight, int size, float eps) {
    if (size <= 0) {
        throw std::invalid_argument("rmsnorm size must be positive");
    }
    validate_pointer(out, size);
    validate_pointer(x, size);
    validate_pointer(weight, size);
    if (eps < 0.0f || !std::isfinite(eps)) {
        throw std::invalid_argument("rmsnorm epsilon must be finite and nonnegative");
    }

    float square_sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        square_sum += x[i] * x[i];
    }
    const float inverse_rms =
        1.0f / std::sqrt(square_sum / static_cast<float>(size) + eps);
    for (int i = 0; i < size; ++i) {
        out[i] = x[i] * inverse_rms * weight[i];
    }
}

void rope_inplace(float* q, float* k, int pos, int n_heads, int n_kv_heads,
                  int head_dim, float theta, RopeLayout layout) {
    if (pos < 0 || n_heads < 0 || n_kv_heads < 0 || head_dim <= 0 ||
        head_dim % 2 != 0 || theta <= 0.0f || !std::isfinite(theta)) {
        throw std::invalid_argument("invalid rope dimensions or frequency base");
    }
    rotate_heads(q, n_heads, head_dim, pos, theta, layout);
    rotate_heads(k, n_kv_heads, head_dim, pos, theta, layout);
}

void softmax_inplace(float* x, int size) {
    if (size <= 0) {
        throw std::invalid_argument("softmax size must be positive");
    }
    validate_pointer(x, size);
    float maximum = x[0];
    for (int i = 1; i < size; ++i) {
        if (x[i] > maximum) {
            maximum = x[i];
        }
    }

    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        x[i] = std::exp(x[i] - maximum);
        sum += x[i];
    }
    const float inverse_sum = 1.0f / sum;
    for (int i = 0; i < size; ++i) {
        x[i] *= inverse_sum;
    }
}

void swiglu(float* gate, const float* up, int size) {
    if (size < 0) {
        throw std::invalid_argument("swiglu size must be nonnegative");
    }
    validate_pointer(gate, size);
    validate_pointer(up, size);
    for (int i = 0; i < size; ++i) {
        gate[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
    }
}

bool avx2_available() noexcept {
#if QINFER_HAS_AVX2_KERNEL && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#elif QINFER_HAS_AVX2_KERNEL && defined(_MSC_VER)
    int registers[4] = {0, 0, 0, 0};
    __cpuid(registers, 1);
    const bool osxsave = (registers[2] & (1 << 27)) != 0;
    const bool avx = (registers[2] & (1 << 28)) != 0;
    const bool fma = (registers[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !fma || (_xgetbv(0) & 0x6) != 0x6) {
        return false;
    }
    __cpuidex(registers, 7, 0);
    return (registers[1] & (1 << 5)) != 0;
#else
    return false;
#endif
}

}
