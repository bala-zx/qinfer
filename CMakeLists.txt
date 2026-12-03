cmake_minimum_required(VERSION 3.16)
project(qinfer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/O2 /arch:AVX2 /W4)
else()
    add_compile_options(-O3 -march=native -Wall -Wextra -Wpedantic)
endif()

find_package(Threads REQUIRED)

add_library(qinfer_gguf src/gguf.cpp)
target_include_directories(qinfer_gguf PUBLIC src)

add_library(qinfer_kernels src/kernels.cpp)
target_include_directories(qinfer_kernels PUBLIC src)
target_link_libraries(qinfer_kernels PUBLIC Threads::Threads)

add_library(qinfer_tokenizer src/tokenizer.cpp)
target_include_directories(qinfer_tokenizer PUBLIC src)
target_link_libraries(qinfer_tokenizer PUBLIC qinfer_gguf)

add_executable(test_gguf tests/test_gguf.cpp)
target_link_libraries(test_gguf PRIVATE qinfer_gguf)

add_executable(test_kernels tests/test_kernels.cpp)
target_link_libraries(test_kernels PRIVATE qinfer_kernels)

add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE qinfer_tokenizer)

add_executable(bench_matvec tests/bench_matvec.cpp)
target_link_libraries(bench_matvec PRIVATE qinfer_kernels)

add_executable(qinfer src/main.cpp src/model.cpp)
target_link_libraries(qinfer PRIVATE qinfer_tokenizer qinfer_kernels Threads::Threads)
if(WIN32)
    target_link_libraries(qinfer PRIVATE psapi)
endif()

enable_testing()
add_test(NAME gguf_parser COMMAND test_gguf)
add_test(NAME quantized_kernels COMMAND test_kernels)
add_test(NAME tokenizer COMMAND test_tokenizer)
