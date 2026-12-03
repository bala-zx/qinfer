CXXFLAGS ?= -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic
CPPFLAGS ?= -Isrc -pthread
BUILD_DIR ?= build
ifeq ($(OS),Windows_NT)
CXX = C:/msys64/ucrt64/bin/g++.exe
SHELL := C:/msys64/usr/bin/sh.exe
EXEEXT := .exe
LDFLAGS += -lpsapi
else
CXX = g++
EXEEXT :=
endif
TEST_GGUF := $(BUILD_DIR)/test_gguf$(EXEEXT)
TEST_KERNELS := $(BUILD_DIR)/test_kernels$(EXEEXT)
TEST_TOKENIZER := $(BUILD_DIR)/test_tokenizer$(EXEEXT)
BENCH_MATVEC := $(BUILD_DIR)/bench_matvec$(EXEEXT)
QINFER := $(BUILD_DIR)/qinfer$(EXEEXT)

.PHONY: all test bench clean

all: $(QINFER) $(TEST_GGUF) $(TEST_KERNELS) $(TEST_TOKENIZER) $(BENCH_MATVEC)

$(TEST_GGUF): tests/test_gguf.cpp src/gguf.cpp src/gguf.hpp
	mkdir -p $(BUILD_DIR);
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) tests/test_gguf.cpp src/gguf.cpp -o $(TEST_GGUF)

$(TEST_KERNELS): tests/test_kernels.cpp src/kernels.cpp src/kernels.hpp
	mkdir -p $(BUILD_DIR);
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) tests/test_kernels.cpp src/kernels.cpp -o $(TEST_KERNELS)

$(TEST_TOKENIZER): tests/test_tokenizer.cpp src/tokenizer.cpp src/tokenizer.hpp src/gguf.cpp
	mkdir -p $(BUILD_DIR);
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) tests/test_tokenizer.cpp src/tokenizer.cpp src/gguf.cpp -o $(TEST_TOKENIZER)

$(BENCH_MATVEC): tests/bench_matvec.cpp src/kernels.cpp src/kernels.hpp src/threadpool.hpp
	mkdir -p $(BUILD_DIR);
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) tests/bench_matvec.cpp src/kernels.cpp -o $(BENCH_MATVEC)

$(QINFER): src/main.cpp src/model.cpp src/model.hpp src/tokenizer.cpp src/gguf.cpp src/kernels.cpp
	mkdir -p $(BUILD_DIR);
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/main.cpp src/model.cpp src/tokenizer.cpp src/gguf.cpp src/kernels.cpp $(LDFLAGS) -o $(QINFER)

test: $(TEST_GGUF) $(TEST_KERNELS) $(TEST_TOKENIZER)
	./$(TEST_GGUF)
	./$(TEST_KERNELS)
	./$(TEST_TOKENIZER)

bench: $(BENCH_MATVEC)
	./$(BENCH_MATVEC)

clean:
	rm -rf $(BUILD_DIR);
