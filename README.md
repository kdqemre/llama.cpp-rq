# RQ — Rotated Quantization for llama.cpp

<img width="2160" height="864" alt="RQ banner" src="https://github.com/user-attachments/assets/7020be39-08c7-467e-9772-dfb4822ceeb2" />

[![License: MITNCS-1.0](https://img.shields.io/badge/license-MITNCS--1.0-orange.svg)](LICENSE)

**Latest tag:** [`rq-v1.7.0`](https://github.com/kdqemre/llama.cpp-rq/tree/rq-v1.7.0) · **Upstream llama.cpp base:** `055a5ff6d`

Rotated quantization for `llama.cpp`: every 32-weight sub-block is rotated by a signed Walsh–Hadamard transform before quantization, spreading outlier energy and reducing block error. The fork ships `RQ2`, `RQ3`, `RQ4`, **`RQ6`**, `RQFP4`, native `RQ8`, and the `RQ3P16_K_L` / `RQFP4_K_XL` presets.

## Formats and presets

| Format / preset | Enum / ftype | Block / layout | Nominal BPW | Recommended use |
|---|---:|---|---:|---|
| `RQ2` | `49` | `80 B / 256` | 2.50 | Fast, smallest RQ files |
| `RQ3` | `48` | `112 B / 256` | 3.50 | Size/quality middle tier |
| `RQ3P16_K_L` | `148` | `RQ3P16` `124 B / 256` + `RQ4`/`Q6_K` | 3.875 (≈4.40 measured on 27B) | Higher-quality 3-bit tier |
| `RQ4` | `47` | `144 B / 256` | 4.50 | Fidelity-first RQ tier |
| `RQ6` | `154` (`ftype 151`) | `210 B / 256` | 6.5625 | Higher-fidelity 6-bit RQ tier |
| `RQFP4` | `50` | `40 B / 64` | 5.00 | Fast 4-bit-class decode |
| `RQFP4_K_XL` | `150` | `RQFP4` + `Q6_K` + `Q8_0` | ≈5.68–5.93 measured | 24 GB quality-first flagship |
| `RQ8` | `153` (`ftype 149`) | `34 B / 32` | 8.50 | Native rotated Q8 (`Q8_0` blocks in RQ4 H32/sign basis); per-tensor or mixed use; hybrid FP16-shadow/int8 CUDA dispatch |

Exact block layouts, routing tables, and compatibility rules: [`docs/rq-formats-and-recipes.md`](docs/rq-formats-and-recipes.md).

## Build

### CUDA (recommended)

```bash
git clone https://github.com/kdqemre/llama.cpp-rq.git
cd llama.cpp-rq
cmake -B build \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_GRAPHS=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j \
  --target llama-server llama-cli llama-completion llama-quantize llama-bench
```

### CPU-only

```bash
cmake -B build-cpu -DGGML_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu --config Release -j \
  --target llama-server llama-cli llama-completion llama-quantize llama-bench
```

- Pre-built archives are not currently attached to the `rq-v*` tags; build from source using the instructions above. Check the fork version with:

```bash
./build/bin/llama-server --version
# rq-version: rq-v1.7.0 (upstream base 055a5ff6d)
```

## Quantize and run

```bash
# One-command 24 GB flagship
./build/bin/llama-quantize model-bf16.gguf model-rqfp4_k_xl.gguf RQFP4_K_XL

# Other presets
./build/bin/llama-quantize model-bf16.gguf model-rq3p16.gguf RQ3P16_K_L
./build/bin/llama-quantize model-bf16.gguf model-rq4.gguf RQ4_K_L
./build/bin/llama-quantize model-bf16.gguf model-rqfp4.gguf RQFP4

# Native RQ8 (optional covariance-aware rounding)
python3 tools/convert_q8_rot.py model.gguf model-rq8.gguf --cov cov.rqcov
./build/bin/llama-quantize model-bf16.gguf model-rq8-rtn.gguf RQ8

# Serve
./build/bin/llama-server -m model-rqfp4_k_xl.gguf -ngl 99 -c 8192 -fa on
```

Custom per-tensor recipes use `--tensor-type` before the model paths. See [`docs/rq-formats-and-recipes.md`](docs/rq-formats-and-recipes.md).

## Pre-quantized models

- [`kdqemre/Bilge-gemma3-27b-translate-RQFP4_K_XL-GGUF`](https://huggingface.co/kdqemre/Bilge-gemma3-27b-translate-RQFP4_K_XL-GGUF) — 19.189 GB text-only EN↔TR translation model, `file_type = 150`.

- [`kdqemre/Qwen3.8-27B-RQ2_K_L-GGUF`](https://huggingface.co/kdqemre/Qwen3.8-27B-RQ2_K_L-GGUF) 12.5 GB for < 16 GB VRAMs


## Offline Col-1 Full-K LDLQ quality optimization (`tools/rq-ldlq`)

The optional offline optimizer improves quantization quality **without changing the GGUF format, tensor types, or runtime kernels**. It collects exact full-`K` input Hessians with `llama-imatrix --rq-fullk-out` and runs a GPU-accelerated (CPU fallback supported) column-1 LDLQ re-encoder for all seven native RQ formats (`RQ2`, `RQ3`, `RQ3P16`, `RQ4`, `RQFP4`, `RQ6`, `RQ8`; all eight presets including mixed `RQFP4_K_XL`).

- **Format-preserving:** headers, metadata, tensor types, non-target tensors, file size, and speed paths stay unchanged; only targeted RQ payloads change.
- **Verified quality gains (RTX 4090, held-out corpora, zero-imatrix RTN base):**
  - `Qwen3.5-0.8B`: `RQ2_K_L` mean KLD **-68.8%**, `RQ3_K_L` **-47.1%**, `RQ4_K_L` **-38.3%**, `RQ3P16_K_L` **-43.2%**, `RQFP4` **-45.2%**, `RQFP4_K_XL` **-31.2%**, `RQ6_K_L` **-47.4%**, `RQ8` **-38.7%**.
  - `SmolLM3-3B`: `RQ2_K_L` **-27.1%** mean KLD; `RQ3_K_L` **-16.7%** (score/tail gates pass).
  - `Bilge-gemma3-27B` `RQ3_K_L` (310 targets, shared `K=5376` Hessians + `auto-aliases`): **-51.2%** main mean KLD, **-56.9%** held-out mean KLD, **0** lost prompts, **~0%** GPU/hybrid speed parity.
- **Workflow, recipes, unit test, and 27B two-pass notes:** [`tools/rq-ldlq/README.md`](tools/rq-ldlq/README.md).

## Headline benchmarks

All numbers are from an RTX 4090 24 GB. Speeds are **not comparable across power caps**; see the full provenance in [`docs/rq-benchmarks.md`](docs/rq-benchmarks.md).

| Model / recipe | Size | BPW | Mean KLD | Decode | Power |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B `RQ3P16_K_L` | 15.051 GB | 4.4039 | .073922 | 48.02 t/s | 233 W |
| Qwen3.8-27B `RQ4_K_L` | 17.948 GB | 5.2523 | .042148 | 41.17 t/s | 223 W |
| Qwen3.8-27B `RQFP4` | 17.892 GB | 5.2358 | .054580 | 45.57 t/s | 223 W |
| Qwen3.8-27B `RQFP4_K_XL` | 20.243 GB | 5.928 | .035323 | 38.90 t/s | 223 W |
| Bilge Gemma3-27B Translate `RQFP4_K_XL` | 19.189 GB | 5.6792 | EN .005335 / TR .012297 | 38.51 t/s | 226 W |

## Compatibility

Standard upstream `llama.cpp` cannot load RQ tensor/file types (`47–50`, `148`, `149`, `150`, `153`): `RQ8` uses `GGML_TYPE_RQ8 = 153` and `LLAMA_FTYPE_MOSTLY_RQ8 = 149`. The legacy Q8R profile (`Q8_0` tensors plus `rq.q8_rot=true`) remains supported. Use this fork or a binary built from it. The runtime emits both the upstream version line and the fork line:

```text
version: 1.2.0-dev (build ..., commit ...)
rq-version: rq-v1.7.0 (upstream base 055a5ff6d)
```

Existing enum IDs are immutable across minor/patch releases. `GGML_TYPE_*` and `LLAMA_FTYPE_MOSTLY_*` are separate namespaces; do not renumber either. See [`CHANGELOG.md`](CHANGELOG.md) for the compatibility policy.

## Validation status

- CUDA kernels validated on RTX 4090 (`sm_89`); CPU build and RQ tests are exercised in CI-style local builds.
- `rq-v1.0.0` was the first fork release line; Git tags use `rq-vMAJOR.MINOR.PATCH` (current release: `rq-v1.7.0`).
- Pre-built binaries are not committed to Git. Release tags mark source snapshots; build from source unless a binary is attached to a release.

## Reporting issues

Include the model, quant preset, exact command, GPU/compute capability, and the full `--version` output. For load failures, include the GGUF enum/file type and whether the binary was built from this fork.

## Documentation

- [`docs/rq-formats-and-recipes.md`](docs/rq-formats-and-recipes.md) — WHT theory, block layouts, enum/file-type compatibility, preset routing, `--tensor-type`, imatrix and CUDA notes
- [`docs/rq-benchmarks.md`](docs/rq-benchmarks.md) — full KLD, tails, speed, VRAM, GSM8K, and provenance
- [`CHANGELOG.md`](CHANGELOG.md) — release history and compatibility policy

## License and upstream

The RQ fork contributions are licensed under the **MIT + No Closed Source License (MITNCS-1.0)** — see [`LICENSE`](LICENSE). It is a source-available license (not OSI-approved): it grants MIT-style permissions to everyone except Anthropic and OpenAI, their Affiliates, and their models, products, and automated systems. It also reserves text and data mining rights against those parties.

Built on [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp); upstream llama.cpp/ggml files remain under the MIT License, whose copyright and permission notice is reproduced in Part B of [`LICENSE`](LICENSE) and remains in the source tree. Third-party components remain under their respective licenses. RQ fork changes are maintained at [`kdqemre/llama.cpp-rq`](https://github.com/kdqemre/llama.cpp-rq).
