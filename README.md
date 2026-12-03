# qinfer

a zero-dependency, single-binary gguf inference engine in c++20.

`c++20 // avx2 // mmap // zero dependencies`

## architecture

the loader maps a gguf v3 file read-only, parses its metadata and tensor table,
and keeps model weights in place. supported row formats are f32, f16, q4_0,
and q8_0. quantized matrix-vector products use avx2/fma when available and
fall back to scalar code otherwise.

the tokenizer reads tokens, scores, merge rules, and special-token ids from
gguf metadata. it handles byte-level bpe and sentencepiece-style vocabularies,
including their respective byte and space encodings.

model initialization validates the expected llama- and qwen2-style tensor
shapes, creates worker threads, and allocates activations and kv caches in a
64-byte-aligned arena. the kv cache is laid out as
`[layer][position][kv head * head width]` for keys and values. decode reuses
these buffers and dispatches row work without allocating from the heap inside
`forward_token`.

## build

on windows powershell with msys2 installed at `c:\msys64`:

```powershell
.\build.ps1
```

the script invokes msys2 `g++` directly, builds the cli, tests, and benchmark,
then runs them. to build only the executable:

```powershell
g++ -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -Isrc -pthread `
  src\main.cpp src\model.cpp src\tokenizer.cpp src\gguf.cpp src\kernels.cpp `
  -lpsapi -o build\qinfer.exe
```

on linux or macos:

```sh
make
make test
make bench
```

the makefile builds `build/qinfer`. cmake is also supported:

```sh
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build --output-on-failure
```

## run

```sh
./build/qinfer --model model.gguf --prompt "hello" --steps 128
./build/qinfer --model model.gguf --prompt "hello" --temp 0.7 --top-p 0.9 --chat
```

`--ctx` caps the runtime context and `--threads` sets the worker count. `--chat`
adds chatml markers only when the vocabulary contains the required special
tokens. generated text streams to stdout; the final line reports prefill and
decode rates, peak resident memory, and runtime allocation count.

## benchmark

phase 2 measured a 4096x4096 q4_0 matrix-vector product on this machine. the
benchmark runs 32 iterations after a warmup.

| mode | latency | effective bandwidth |
| --- | ---: | ---: |
| scalar | 20.719 ms | 0.46 gb/s |
| avx2 (1 thread) | 2.479 ms | 3.81 gb/s |
| avx2 + threadpool | 0.822 ms | 11.48 gb/s |

measured on `qwen2.5-0.5b-instruct-q4_0.gguf` (408.8 mb):

```text
prefill: 10.8 tok/s | decode: 15.4 tok/s | peak rss: 397 mb | runtime allocs: 0
```
