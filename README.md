# Trion.cpp

**Less memory. More intelligence.**

Runtime: Trion.cpp
Quantization format: TG128

Trion.cpp is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT)
focused on extreme low-bit ternary inference for large mixture-of-experts models.
It keeps the upstream runtime intact and adds native support for ternary
weights on both CPU and CUDA.

Base commit: `230c2d5` from ggml-org/llama.cpp.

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

## Build (Windows, MSVC x64 + CUDA)

```powershell
cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j 6
```

## Status and limitations

- TG128 CUDA kernels (dequant, vecdot, MMVQ, MMQ, routed MUL_MAT_ID) are not
  implemented yet; TG128 currently runs on the CPU reference path.
- CPU MUL_MAT_ID for TG128 is incorrect for the second used-expert slot.
- GET_ROWS with TQ1_0 stays on the CPU fallback by design.

## License

MIT, following upstream llama.cpp. See [LICENSE](LICENSE). All upstream code
is the work of the llama.cpp authors.
