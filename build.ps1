param(
    [string]$buildDirectory = "build"
)

$ErrorActionPreference = "stop"
$compiler = "C:\msys64\ucrt64\bin\g++.exe"

New-Item -ItemType Directory -Force $buildDirectory | Out-Null
$absoluteBuildDirectory = (Resolve-Path $buildDirectory).Path
if (-not (Test-Path $compiler)) {
    throw "msys2 g++ was not found at the configured path"
}

& $compiler -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -Isrc -pthread `
    tests\test_gguf.cpp src\gguf.cpp -o (Join-Path $absoluteBuildDirectory "test_gguf.exe")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $compiler -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -Isrc -pthread `
    tests\test_kernels.cpp src\kernels.cpp -o (Join-Path $absoluteBuildDirectory "test_kernels.exe")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $compiler -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -Isrc -pthread `
    tests\test_tokenizer.cpp src\tokenizer.cpp src\gguf.cpp `
    -o (Join-Path $absoluteBuildDirectory "test_tokenizer.exe")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $compiler -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -Isrc -pthread `
    tests\bench_matvec.cpp src\kernels.cpp -o (Join-Path $absoluteBuildDirectory "bench_matvec.exe")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $compiler -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -Isrc -pthread `
    src\main.cpp src\model.cpp src\tokenizer.cpp src\gguf.cpp src\kernels.cpp `
    -lpsapi -o (Join-Path $absoluteBuildDirectory "qinfer.exe")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& (Join-Path $absoluteBuildDirectory "test_gguf.exe")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& (Join-Path $absoluteBuildDirectory "test_kernels.exe")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& (Join-Path $absoluteBuildDirectory "test_tokenizer.exe")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& (Join-Path $absoluteBuildDirectory "bench_matvec.exe")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& (Join-Path $absoluteBuildDirectory "qinfer.exe") --help
exit $LASTEXITCODE
