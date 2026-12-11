# RQ formats and recipes

This document describes the shipped RQ tensor formats and the recommended preset maps. Runtime version: **`rq-v1.0.0`**; latest merged upstream base: **`4066b9d40`** (upstream `llama.cpp`, 2026-12-05).

## Why rotation

LLM weight blocks contain outliers. A min/max block quantizer sets its step from the block range, so one large value inflates the step for every ordinary value. RQ applies a signed Walsh–Hadamard transform (WHT) per 32-weight sub-block before quantization:

```text
x' = (1/sqrt(32)) H32 D x
```

`D` is a per-lane ±1 diagonal; `H32` is the Sylvester Hadamard matrix. The transform is orthogonal up to scale, preserves the L2 norm, and spreads outlier energy across the sub-block. The inverse is applied during dequantization. The sign vector is persisted in GGUF metadata (`rq.signs.rq2`, `rq.signs.rq3`, `rq.signs.rq4`).

RQFP4 stores two 32-element WHT sub-blocks per 64-weight block and uses the RQ4 sign slot.

## Formats

| Format | Enum | Block | Nominal BPW | Notes |
|---|---:|---|---:|---|
| `RQ2` | `49` | `80 B / 256` | 2.50 | 2-bit payload; per-32 affine metadata |
| `RQ3` | `48` | `112 B / 256` | 3.50 | 3-bit payload; per-32 6-bit scale/min |
| `RQ3P16` | `148` | `124 B / 256` | 3.875 | 3-bit payload; 16 × 6-bit `(sc, m)` per 256 |
| `RQ4` | `47` | `144 B / 256` | 4.50 | Byte-identical layout to `block_q4_K` |
| `RQFP4` | `50` | `40 B / 64` | 5.00 | Uniform 4-bit codes; per-32 FP16 `d`/`dmin` |

`GGML_TYPE_*` and `LLAMA_FTYPE_MOSTLY_*` are separate namespaces. The small numeric overlaps are historical; do not treat them as interchangeable. Existing enum IDs are immutable for minor/patch releases.

## Presets

| Preset | ftype | Base routing |
|---|---:|---|
| `RQ2_K_L` | `49` | RQ2 bulk; RQ3 embd; Q5_K qkv/v/down; RQ4 `attn_output`; Q6_K `output.weight` |
| `RQ3_K_L` | `48` | RQ3 bulk and ffn_up; RQ4 embd/qkv/v/`attn_output`/gate/down; Q6_K `output.weight` |
| `RQ3P16_K_L` | `148` | Same as `RQ3_K_L`, except every RQ3 tensor becomes RQ3P16 |
| `RQ4_K_L` | `47` | RQ4 bulk; Q6_K qkv/v/down/`output.weight`; Q5_K `attn_output` |
| `RQFP4` | `50` | RQFP4 allowed 2D/3D weights; Q6_K embd/output/ssm |
| `RQFP4_K_XL` | `150` | RQFP4 ffn; Q6_K tails/MTP/ssm; Q8_0 embd/output; RQ4 q/k |

### `RQFP4_K_XL` role map

- `token_embd.weight`, `output.weight` → `Q8_0`
- `ffn_gate`, `ffn_up`, `attn_gate` → `RQFP4`
- `ffn_down`, `attn_qkv`, `attn_v`, `attn_output`, `.ssm_*` → `Q6_K`
- `attn_q`, `attn_k` → `RQ4`
- `nextn.*` / MTP layers → `Q6_K`
- norms / 1D → `F32`

`RQFP4_K_XL` is a mixed-precision 24 GB recipe, not a uniform RQFP4 application. The preset protects tail-sensitive roles with Q6_K and keeps the large FFN gate/up matrices on fast RQFP4.

## Custom recipes

Use `--tensor-type` before the model paths. Patterns are regexes on tensor names; type tokens are case-insensitive. Manual overrides take precedence over preset routing.

```bash
# RQ2_K_L-rqmod: 98/100 GSM8K on Qwen3.8-27B at 3.70 bpw
llama-quantize --tensor-type 'token_embd\.weight=rq3' \
               --tensor-type 'blk\.[0-9]+\.attn_output\.weight=rq4' \
               model-f16.gguf model-rq2rqmod.gguf RQ2_K_L 8

# RQ3_K_L-rqmod: 98/100 at 4.33 bpw
llama-quantize --tensor-type 'token_embd\.weight=rq4' \
               --tensor-type 'blk\.[0-9]+\.attn_output\.weight=rq4' \
               model-f16.gguf model-rq3rqmod.gguf RQ3_K_L 8

# Custom RQ4 map; overrides win over the preset
llama-quantize --tensor-type 'blk\.[0-9]+\.(attn_qkv|attn_v|ffn_down)\.weight=q5_K' \
               --tensor-type 'blk\.[0-9]+\.attn_output\.weight=rq4' \
               model-f16.gguf model-rq4rqmod.gguf RQ4_K_L 8
```

> **Option order:** `--tensor-type` must appear before the input/output paths. The argument parser stops consuming options at the first positional argument.

## imatrix and calibration

RQ2/RQ3/RQ4/RQFP4 ignore the importance matrix: no rotated-domain weighting is implemented. `--imatrix` prints a warning and leaves RQ tensor payloads unchanged; non-RQ tensors in a mixed recipe still honor it. WHT-space imatrix was evaluated and rejected because it did not produce a zero-regression win.

## Build and CUDA notes

Recommended CUDA build:

```bash
cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_GRAPHS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j \
  --target llama-server llama-cli llama-completion llama-quantize llama-bench
```

For a multi-architecture build, pass the target architectures explicitly, for example:

```bash
-DCMAKE_CUDA_ARCHITECTURES="75;80;86;89"
```

RTX 4090 validation used `sm_89`. Published CUDA binaries are architecture-specific; build for your GPU's compute capability.

## MoE note

For `Qwen4-35B-A3B`, `RQFP4_K_XL` does not fit a 32K context with MTP and the external CPU PLE on a 24 GB RTX 4090: promoting all 41 `ffn_down_exps` to Q6_K pushes the core past the VRAM budget. The verified 35B recipe is the `RQ4_K_L`-style **M1** core (21.519 GB, 4.7958 bpw) with PLE in RAM. `RQ3P16` and `RQFP4_K_XL` MoE paths were not used for the 35B promotion.
