# RQ — Rotated Quantization for llama.cpp

A fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (ggml 0.19.0 base, commit `885c5bbe`) adding a family of **WHT-rotated K-quants** — RQ2, RQ3, RQ4 at 2/3/4 bits — as universal tensor types you can apply via fixed recipes or per-tensor mixes:

| type | ggml ftype | block layout | nominal | measured @ Qwen3.8-27B |
|---|---:|---|---:|---:|
| `RQ2_K_L` | 49 | 80 B / 256 weights | 2.50 bpw | **3.70 bpw, 12.6 GB** |
| `RQ3_K_L` | 48 | 112 B / 256 weights | 3.50 bpw | **4.33 bpw, 14.8 GB** |
| `RQ4_K_L` | 47 | 144 B / 256 weights (byte-identical to `block_q4_K`) | 4.50 bpw | **5.25 bpw, 17.9 GB** |

One idea powers all three: **before quantizing, every 32-weight sub-block is rotated by a signed Walsh–Hadamard transform.** The rotation spreads outlier energy evenly across the sub-block, so the quantizer's error stays uniform instead of being crushed by a few extreme values.

---

## Why does this repository exist?

LLM weight matrices contain **outliers** — a few weights 10–100× larger than the rest. Block quantization divides its codebook by the block's range, so one outlier inflates the step size for everyone, and the ordinary values collapse onto the lowest codes. At 2 bits (4 levels) this destroys the block's information entirely.

### Standard block quantization (any bit width $b$)

For a block $\mathbf{w} \in \mathbb{R}^B$:

$$s = \frac{w_{\max} - w_{\min}}{2^b - 1}$$

$$q_i = \text{round}\left(\frac{w_i - w_{\min}}{s}\right)$$

$$\hat{w}_i = w_{\min} + q_i s$$

The step $s$ is set by the **range**, not by where the values actually live.

**Toy example ($b=4$, block of 8),** one massive outlier in an otherwise ordinary block:
$\mathbf{w} = [0.5, 1.0, 1.5, 2.0, 1.0, 3.0, 2.0, 40.0]$

$$s = \frac{40.0 - 0.5}{15} = 2.63 \implies \mathbf{q} = [0, 0, 0, 1, 0, 1, 1, 15]$$

| element | 0.5 | 1.0 | 1.5 | 2.0 | 1.0 | 3.0 | 2.0 | 40.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| quantized | 0.50 | **0.50** | **0.50** | **3.13** | **0.50** | 3.13 | **3.13** | 40.00 |
| relative error | 0% | **−50%** | **−67%** | **+57%** | **−50%** | +4% | **+57%** | 0% |

The ordinary values collapse: 1.0s and 1.5 are crushed into 0.5, the 2.0s are distorted into 3.13 — 13 of the 16 codes are wasted on the empty space leading up to the outlier. At $b=2$ the same block is worse still: $s = 13.17$, and everything but the outlier maps to a single level.

### Rotated quantization (this repo)

The Walsh–Hadamard matrix (Sylvester construction) is orthogonal up to scale:

$$H_2 = \begin{pmatrix} 1 & 1 \\\\ 1 & -1 \end{pmatrix}$$

$$H_{2n} = H_n \otimes H_2$$

$$H_n H_n^\top = nI$$

RQ rotates every 32-weight sub-block with a **signed** WHT — a per-lane sign diagonal $D = \text{diag}(\pm 1)$ followed by the fast butterfly:

$$\mathbf{x}' = \frac{1}{\sqrt{32}} H_{32} D \mathbf{x}$$

$$\|\mathbf{x}'\| = \|\mathbf{x}\|$$

The transform preserves the L2 norm and **dilutes spikes**. Apply it to the exact same block ($H_8$ shown for readability):

$$\frac{1}{\sqrt{8}} H_8 \mathbf{w} = [18.0, -14.5, -14.1, 12.7, -14.5, 13.8, 12.7, -12.7]$$

The outlier's energy is now spread across **all eight** coordinates — no single value dominates, and the same min-max quantizer no longer has its range held hostage:

| element | 0.5 | 1.0 | 1.5 | 2.0 | 1.0 | 3.0 | 2.0 | 40.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| quantized | 1.17 | **0.77** | 0.77 | **2.30** | **0.77** | 2.30 | **2.30** | 40.63 |
| relative error | +134% | **−23%** | −49% | **+15%** | **−23%** | −23% | **+15%** | +2% |

The mid-range values stop being systematically crushed — the 2.0s land at 2.30 (+15%) instead of 3.13 (+57%), the 1.0s at 0.77 (−23%) instead of 0.50 (−50%), and the outlier survives intact (40.0 -> 40.63). The cost concentrates on the single smallest value (0.5 -> 1.17) and the 1.5 (−49%). Errors become **proportional to magnitude** instead of a collapse pattern, and the block's L2 error drops 2.02 -> 1.47 (−27%) with the same 4-bit budget.

The full pipeline, per sub-block at any bit width:

$$\hat{\mathbf{w}} = \frac{1}{\sqrt{32}} D H_{32} \mathcal{Q}^{-1}\left(\mathcal{Q}_b\left(\frac{1}{\sqrt{32}} H_{32} D \mathbf{w}\right)\right)$$

At inference the standard K-quant scale/index machinery applies unchanged; the rotation itself is paid **once per activation token** (fused into the activation quantizer), not once per weight — that is what keeps RQ at Q4_K-class kernel speed.

A toy block can't show the whole picture — the payoff is statistical. Across a real matrix, outlier coordinates are sparse; rotation guarantees every sub-block absorbs an equal slice of every outlier, so no block's step is blown and the error is isotropic instead of a systematic bias on common values. Measured at 27B scale (GSM8K-100, one harness for all rows):

> **Qwen3.6-27B, 0-shot, MTP:** RQ2_K_L **92** vs Q2_K **64** (+28) · RQ3_K_L-rqmod **97** vs Q3_K_M 93 · RQ4_K_L-rqmod 88 vs Q4_K_M 89
 
> **Qwen3.8-27B, 8-shot, MTP-off:** RQ2_K_L 93 vs Q2_K 91 · RQ2_K_L-rqmod **98** · 3-bit tier: RQ3_K_L 97 = Q3_K_M 97 · 4-bit tier: RQ4_K_L 97 = Q4_K_M 97

**Honest scoping:** rotation helps where bits are scarce (2/3/4). At 5 bits the error-spreading that makes rotation great at low bits starts hurting exact multi-step arithmetic (a few natural-domain weights absorb a large aggregated error) — we built RQ5, measured it winning PPL but losing GSM8K, and stopped there. That is why this repo ships RQ2/RQ3/RQ4.

---
## What can you do with this repo?

### Quantize — standard recipes

```bash
llama-quantize model-f16.gguf model-rq2.gguf RQ2_K_L 8
llama-quantize model-f16.gguf model-rq3.gguf RQ3_K_L 8
llama-quantize model-f16.gguf model-rq4.gguf RQ4_K_L 8
```

Each `_K_L` recipe mirrors the matching K-quant Large mixture — the bulk (FFN gate/up, SSM paths, small projections) gets the rotated low-bit type; sensitive tensors (attention projections, FFN-down) are elevated to Q5_K/Q6_K, while token embeddings and `attn_output` use the next rotated width (RQ3 from RQ2, RQ4 from RQ3) rather than switching domains.

> **imatrix:** RQ2/RQ3/RQ4/RQFP4 ignore the importance matrix (no rotated-domain weighting exists yet); `--imatrix` prints a warning and leaves the RQ tensor payloads unchanged. Non-RQ tensors in the same recipe still honor it.

### Quantize — modular recipes (`--tensor-type`)

RQ types are **universal tensor types**: mix them per tensor group with regex overrides. Keep a 2-bit bulk, elevate only what matters:

```bash
# RQ2_K_L-rqmod — 98/100 GSM8K on Qwen3.8-27B at 3.70 bpw
llama-quantize --tensor-type 'token_embd\.weight=rq3' \
               --tensor-type 'blk\.[0-9]+\.attn_output\.weight=rq4' \
               model-f16.gguf model-rq2rqmod.gguf RQ2_K_L 8

# RQ3_K_L-rqmod — 98/100 at 4.28 bpw
llama-quantize --tensor-type 'token_embd\.weight=rq4' \
               --tensor-type 'blk\.[0-9]+\.attn_output\.weight=rq4' \
               model-f16.gguf model-rq3rqmod.gguf RQ3_K_L 8

# RQ4_K_L-rqmod — bulk RQ4, elevate QKV/V/FFN-down to Q5_K
llama-quantize --tensor-type 'blk\.[0-9]+\.(attn_qkv|attn_v|ffn_down)\.weight=q5_K' \
               --tensor-type 'blk\.[0-9]+\.attn_output\.weight=rq4' \
               model-f16.gguf model-rq4rqmod.gguf RQ4_K_L 8
```

> **Gotcha:** `--tensor-type` options must appear **before** the model path — the arg parser stops consuming options at the first positional, and overrides placed after the paths are now rejected with an error. Patterns are regexes on tensor names; type tokens are case-insensitive.

### Run it

```bash
# server
llama-server -m model-rq3.gguf -ngl 99 -c 8192 -t 8 -fa on \
  --jinja --reasoning off --temp 0.0 \
  --cache-type-k q8_0 --cache-type-v q8_0

# MTP (models with blk.64.nextn heads — Qwen3.6/3.8 hybrids): verified 1.95× decode
llama-server -m model-rq4.gguf ... --spec-type draft-mtp --spec-draft-n-max 3

# one-shot CLI (non-interactive)
llama-cli -m model-rq3.gguf -ngl 99 -t 8 -n 80 --temp 0.0 \
  -p "Q: ...\nA:" -no-cnv --single-turn
```

### NVFP4 (NVIDIA FP4 — E2M1 + E4M3 block scales)

NVFP4 is a first-class type (`NVFP4`, ggml type 40, ftype 39): 64-element blocks of
4-bit E2M1 codes (16 values: 0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6) with one FP8 E4M3
scale per 16-element sub-block, 4.5 bpw. On non-Blackwell GPUs (RTX 4090 etc.) it runs
through the software-emulated int8 dp4a path; Blackwell (sm_100+) uses the native FP4
tensor-core path.

```bash
# standard recipe — every 2d/3d weight tensor -> NVFP4 (1d tensors stay f32)
llama-quantize model-f16.gguf model-nvfp4.gguf NVFP4 8

# modular — mix NVFP4 with the RQ types per tensor group (same regex mechanism as the RQ formats)
llama-quantize --tensor-type 'blk\.[0-9]+\.ffn_(gate|up)\.weight=nvfp4' \
               --tensor-type 'blk\.[0-9]+\.attn_qkv\.weight=rq3' \
               model-f16.gguf model-mixed.gguf RQ4_K_L 8
```

Server — same flags as any other type; MTP works on the NVFP4 tensors too:

```bash
# plain greedy
llama-server -m model-nvfp4.gguf -ngl 99 -c 8192 -t 8 -fa on \
  --jinja --reasoning off --temp 0.0 \
  --cache-type-k q8_0 --cache-type-v q8_0

# MTP (models with blk.64.nextn heads): verified at Q4_K_M-MTP parity
llama-server -m model-nvfp4.gguf ... --spec-type draft-mtp --spec-draft-n-max 3
```

Measured on Qwen3.8-27B (RTX 4090, same-session A/B): 14.33 GiB, GSM8K-100
94/100, decode 38.9 t/s vs Q4_K_M 34.2 (+13.7%) and RQ4-rqmod 32.7 (+19.0%);
MTP decode 68.9 t/s (tied with Q4_K_M-MTP), 74.5% draft acceptance.

### What's inside (speed & quality work)

- **Optimized rotation-sign search** — the $D$ diagonal is not random: offline sweeps over sign patterns (70+ candidates) move wikitext PPL by up to **1.4 points**; per-category diagonals add up to another −0.85. The winning patterns are baked in as defaults, so quantization is deterministic and fast.
- **Fused CUDA kernels for all three types** — the WHT is fused into the activation quantizer (`prep_act`, once per token); the matmuls are plain dp4a/DP4A MMA over K-quant-layout blocks (RQ4's block is byte-identical to block_q4_K, so it rides the same MMQ tiles). MMVQ/MMQ/get_rows paths verified bit-exact vs CPU (NMSE suites: CPU ~1e-6, CUDA ~1e-4).
- **MoE verified**, MTP draft heads quantize cleanly (84.9% acceptance on RQ4_K_L), fused GLU (gate+up+SwigLU) supported, plain-greedy decode 26–35 t/s at 27B on a single RTX 4090.

### Evidence (Qwen3.8-27B, 8-shot GSM8K-100, MTP-off, one harness)

| scheme | bpw | size | GSM8K-100 | decode t/s |
|---|---:|---:|---:|---:|
| RQ2_K_L | 3.70 | 12.0 GB | 93 | 34.7 |
| **RQ2_K_L-rqmod** | 3.70 | 12.0 GB | **98** | 32.3 |
| Q2_K | 3.18 | 10.1 GB | 91 | 28.2 |
| Q5_K_M | 5.72 | 18.2 GB | 98 | 29.2 |

Harness: canonical 8-shot CoT primer, plain greedy (temp 0, seed 0), ctx 8192, n_predict 4096, KV q8_0, `stop=["####"]`, RTX 4090.

### Build & tests

```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \\
      -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA_FA=ON \\
      -DGGML_CUDA_GRAPHS=ON -DLLAMA_BUILD_SERVER=ON
cmake --build build -j 8
ctest --test-dir build -R 'rq2|rq3|rq4'   # NMSE + kernel parity suites
```

---

Fork base: `ggml-org/llama.cpp` @ `885c5bbe` (ggml 0.19.0). RQ types are **fork-only** — stock llama.cpp refuses these GGUFs; always serve them with a build from this repository.
