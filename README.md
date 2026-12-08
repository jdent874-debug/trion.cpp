# Trion.cpp

**Less memory. More intelligence.**

Trion.cpp is an inference runtime for extreme low-bit ternary models. It is a
fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) focused on
running large mixture-of-experts models on consumer hardware, with native
ternary weight support on both CPU and CUDA. The upstream runtime is kept
intact.

|                     |                                  |
| ------------------- | -------------------------------- |
| Runtime             | Trion.cpp                        |
| Quantization format | TG128                            |
| Upstream base       | ggml-org/llama.cpp `230c2d5`     |

## Features

### TG128 quantization format

- Group-128 ternary weights {-1, 0, +1} with one FP16 scale per group.
- 28 bytes per 128 weights: 26 packed trit bytes (5 base-3 trits per byte) +
  FP16 scale. Effective **1.75 bits per weight** including scales and padding.
- Signed normalized Hadamard rotation supported end to end (block sizes
  128/256/512/1024), with the exact matching transform applied to activations.
- CPU reference implementation (`ggml-quants.c`, `ggml-cpu/quants.c`) validated
  against an independent numpy reference: dequantization exact, matrix
  multiplication within Q8_0 rounding error (max_rel 0.75%).

### Native TQ1_0 CUDA execution

- TQ1_0 dequantization, fused TQ1_0 x Q8_1 vector dot, MMVQ and routed
  MUL_MAT_ID dispatch for MoE decode.
- Validated against the CPU backend on real expert tensors: MUL_MAT and
  MUL_MAT_ID match within fp accumulation error, and a one-hot sweep over all
  256 element positions shows zero mismatches.
- On an RTX 3060 12 GB this removes the TQ1_0 CPU fallback (graph splits
  58 -> 2) and raises sustained generation to about 23.6 t/s at ngl 37 versus
  21.4 t/s for the CPU-fallback runtime.

## Build

Requires CMake 3.14+, a C++17 compiler, and (for GPU builds) the CUDA Toolkit.

### Linux / macOS (CPU)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
```

### Linux (CUDA)

```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
```

### Windows (MSVC x64 + CUDA)

Run from an x64 Native Tools command prompt:

```powershell
cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j 6
```

Binaries are written to `build/bin/`.

## Usage

Run a model interactively or serve it over HTTP. Pass `-ngl` to offload layers
to the GPU on CUDA builds.

```bash
# interactive chat
./build/bin/llama-cli -m path/to/model.gguf -ngl 37

# OpenAI-compatible HTTP server with web UI
./build/bin/llama-server -m path/to/model.gguf -ngl 37 --port 8080

# throughput benchmark
./build/bin/llama-bench -m path/to/model.gguf -ngl 37
```

## Repository layout

Trion.cpp keeps upstream llama.cpp's directory structure on purpose, so merging
new upstream commits stays painless.

| Path | What it is |
| ---- | ---------- |
| `include/` | Public C API (`llama.h`, `llama-cpp.h`) |
| `src/` | The `libllama` core: model loading, graphs, KV cache, vocab, sampling |
| `ggml/` | Tensor library and backends (`ggml-cpu`, `ggml-cuda`, ...) |
| `common/` | Shared helpers for the tools: arg parsing, chat templates, sampling, grammar |
| `app/` | The unified `llama` executable |
| `tools/` | User-facing programs: `cli`, `server`, `llama-bench`, `perplexity`, `quantize`, ... |
| `tests/` | Unit and integration tests |
| `ui/` | Web UI used by the server |
| `vendor/` | Third-party single-header libraries |
| `cmake/` | CMake modules and toolchain files |

### Where the Trion changes live

The ternary work touches a small set of files:

- `ggml/include/ggml.h`, `ggml/src/ggml.c`: type registration
- `ggml/src/ggml-quants.{c,h}`: TG128 / TQ1_0 quantize and dequantize
- `ggml/src/ggml-cpu/` (`quants.c`, `quants.h`, `ggml-cpu.c`, `ops.cpp`): CPU vector dot and dispatch
- `ggml/src/ggml-cuda/` (`convert.cu`, `mmvq.cu`, `vecdotq.cuh`, `common.cuh`, `ggml-cuda.cu`): TQ1_0 CUDA path

## Status and limitations

- TG128 CUDA kernels (dequant, vecdot, MMVQ, MMQ, routed MUL_MAT_ID) are not
  implemented yet; TG128 currently runs on the CPU reference path.
- CPU MUL_MAT_ID for TG128 is incorrect for the second used-expert slot.
- GET_ROWS with TQ1_0 stays on the CPU fallback by design.

## License

MIT, following upstream llama.cpp. See [LICENSE](LICENSE) and [AUTHORS](AUTHORS).
All upstream code is the work of the llama.cpp authors.
