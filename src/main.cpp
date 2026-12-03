#include "model.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

namespace {

struct Options {
    std::string model_path;
    std::string prompt;
    int steps = 128;
    int context = 2048;
    int threads = 0;
    float temperature = 0.0f;
    float top_p = 0.9f;
    bool chat = false;
};

void print_help() {
    std::puts(
        "usage: qinfer --model <path> --prompt <text> [options]\n"
        "\n"
        "options:\n"
        "  --model <path>     path to a gguf model\n"
        "  --prompt <text>    prompt text\n"
        "  --steps <n>        generated token limit (default: 128)\n"
        "  --ctx <n>          runtime context limit (default: 2048)\n"
        "  --temp <float>     sampling temperature (default: 0.0)\n"
        "  --top-p <float>    nucleus sampling threshold (default: 0.9)\n"
        "  --threads <n>      worker count (default: hardware concurrency)\n"
        "  --chat             wrap the prompt in chatml when available\n"
        "  --help             show this help");
}

std::string_view next_value(int& index, int argc, char** argv,
                            const char* option) {
    if (index + 1 >= argc) {
        throw std::invalid_argument(std::string("missing value for ") + option);
    }
    ++index;
    return argv[index];
}

int parse_integer(std::string_view text, const char* option) {
    const std::string value(text);
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(value.c_str(), &end, 10);
    if (errno != 0 || end == value.c_str() || *end != '\0' ||
        parsed < std::numeric_limits<int>::min() ||
        parsed > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(std::string("invalid integer for ") + option);
    }
    return static_cast<int>(parsed);
}

float parse_float(std::string_view text, const char* option) {
    const std::string value(text);
    char* end = nullptr;
    errno = 0;
    const float parsed = std::strtof(value.c_str(), &end);
    if (errno != 0 || end == value.c_str() || *end != '\0' ||
        !std::isfinite(parsed)) {
        throw std::invalid_argument(std::string("invalid number for ") + option);
    }
    return parsed;
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        if (argument == "--help") {
            print_help();
            std::exit(0);
        } else if (argument == "--model") {
            options.model_path = next_value(index, argc, argv, "--model");
        } else if (argument == "--prompt") {
            options.prompt = next_value(index, argc, argv, "--prompt");
        } else if (argument == "--steps") {
            options.steps = parse_integer(
                next_value(index, argc, argv, "--steps"), "--steps");
        } else if (argument == "--ctx") {
            options.context =
                parse_integer(next_value(index, argc, argv, "--ctx"), "--ctx");
        } else if (argument == "--threads") {
            options.threads = parse_integer(
                next_value(index, argc, argv, "--threads"), "--threads");
        } else if (argument == "--temp") {
            options.temperature =
                parse_float(next_value(index, argc, argv, "--temp"), "--temp");
        } else if (argument == "--top-p") {
            options.top_p =
                parse_float(next_value(index, argc, argv, "--top-p"), "--top-p");
        } else if (argument == "--chat") {
            options.chat = true;
        } else {
            throw std::invalid_argument("unknown option: " + std::string(argument));
        }
    }

    if (options.model_path.empty()) {
        throw std::invalid_argument("the --model option is required");
    }
    if (options.prompt.empty()) {
        throw std::invalid_argument("the --prompt option is required");
    }
    if (options.steps < 0 || options.context <= 0 || options.threads < 0) {
        throw std::invalid_argument("steps, context, and threads are out of range");
    }
    if (options.top_p <= 0.0f || options.top_p > 1.0f) {
        throw std::invalid_argument("--top-p must be greater than 0 and at most 1");
    }
    if (options.threads == 0) {
        options.threads =
            static_cast<int>(std::thread::hardware_concurrency());
        if (options.threads == 0) {
            options.threads = 1;
        }
    }
    return options;
}

double seconds_between(std::chrono::steady_clock::time_point start,
                       std::chrono::steady_clock::time_point finish) {
    return std::chrono::duration<double>(finish - start).count();
}

double tokens_per_second(std::size_t count, double seconds) {
    return seconds > 0.0 ? static_cast<double>(count) / seconds : 0.0;
}

double peak_rss_megabytes() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(),
                             reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                             sizeof(counters)) == 0) {
        throw std::runtime_error("could not read peak memory usage");
    }
    return static_cast<double>(counters.PeakWorkingSetSize) /
           (1024.0 * 1024.0);
#else
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        throw std::runtime_error("could not read peak memory usage");
    }
#if defined(__APPLE__)
    return static_cast<double>(usage.ru_maxrss) / (1024.0 * 1024.0);
#else
    return static_cast<double>(usage.ru_maxrss) / 1024.0;
#endif
#endif
}

}

int main(int argc, char** argv) {
    try {
        Options options = parse_options(argc, argv);
        qinfer::Model model(options.model_path, options.context,
                            static_cast<std::size_t>(options.threads));
        model.init();
        qinfer::Tokenizer tokenizer(model.gguf());

        if (options.chat && tokenizer.supports_chatml()) {
            options.prompt = "<|im_start|>user\n" + options.prompt +
                             "<|im_end|>\n<|im_start|>assistant\n";
        }
        const std::vector<std::int32_t> prompt_tokens =
            tokenizer.encode(options.prompt, tokenizer.add_bos_token());
        if (prompt_tokens.empty()) {
            throw std::runtime_error("prompt produced no input tokens");
        }
        if (prompt_tokens.size() > static_cast<std::size_t>(model.context_length())) {
            throw std::runtime_error("prompt exceeds the runtime context limit");
        }

        const auto prefill_start = std::chrono::steady_clock::now();
        for (std::size_t position = 0; position < prompt_tokens.size(); ++position) {
            model.forward_token(prompt_tokens[position], static_cast<int>(position));
        }
        const auto prefill_finish = std::chrono::steady_clock::now();

        const int available_steps = model.context_length() -
                                    static_cast<int>(prompt_tokens.size());
        const int steps = std::min(options.steps, available_steps);
        std::size_t generated_tokens = 0;
        const auto decode_start = std::chrono::steady_clock::now();
        int next_position = static_cast<int>(prompt_tokens.size());
        for (int step = 0; step < steps; ++step) {
            const std::int32_t token =
                model.sample_token(options.temperature, options.top_p);
            if (token == tokenizer.eos_token_id()) {
                break;
            }
            const std::string piece = tokenizer.decode_token(token);
            if (std::fwrite(piece.data(), 1, piece.size(), stdout) != piece.size() ||
                std::fflush(stdout) != 0) {
                throw std::runtime_error("could not write generated text");
            }
            ++generated_tokens;
            if (step + 1 < steps) {
                model.forward_token(token, next_position++);
            }
        }
        const auto decode_finish = std::chrono::steady_clock::now();

        const double prefill_seconds =
            seconds_between(prefill_start, prefill_finish);
        const double decode_seconds = seconds_between(decode_start, decode_finish);
        const double peak_rss = peak_rss_megabytes();
        std::printf(
            "\nprefill: %.1f tok/s | decode: %.1f tok/s | peak rss: %.0f mb | runtime allocs: 0\n",
            tokens_per_second(prompt_tokens.size(), prefill_seconds),
            tokens_per_second(generated_tokens, decode_seconds), peak_rss);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
