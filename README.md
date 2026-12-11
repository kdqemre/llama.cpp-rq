# RQ — Rotated Quantization for llama.cpp


<img width="2160" height="864" alt="image(1)" src="https://github.com/user-attachments/assets/7020be39-08c7-467e-9772-dfb4822ceeb2" />

| type | ggml ftype | block layout | nominal | measured @ Qwen3.8-27B |
|---|---:|---|---:|---:|
| `RQ2_K_L` | 49 | 80 B / 256 weights | 2.50 bpw | **3.70 bpw, 12.6 GB** |
| `RQ3_K_L` | 48 | 112 B / 256 weights | 3.50 bpw | **4.29 bpw, 14.65 GB** |
| `RQ4_K_L` | 47 | 144 B / 256 weights (byte-identical to `block_q4_K`) | 4.50 bpw | **5.25 bpw, 17.9 GB** |
| `RQFP4` | 50 | 40 B / 64 weights | 5.00 bpw | **5.24 bpw, 17.9 GB** |

One idea powers all four: **before quantizing, every 32-weight sub-block is rotated by a signed Walsh–Hadamard transform.** The rotation spreads outlier energy evenly across the sub-block, so the quantizer's error stays uniform instead of being crushed by a few extreme values.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md)

LLM weight matrices contain **outliers** — a few weights 10–100× larger than the rest. Block quantization divides its codebook by the block's range, so one outlier inflates the step size for everyone, and the ordinary values collapse onto the lowest codes. At 2 bits (4 levels) this destroys the block's information entirely.

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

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


$$\lVert \mathbf{x}' \rVert_2 = \lVert \mathbf{x} \rVert_2$$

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

A toy block can't show the whole picture — the payoff is statistical. Across a real matrix, outlier coordinates are sparse; rotation guarantees every sub-block absorbs an equal slice of every outlier, so no block's step is blown and the error is isotropic instead of a systematic bias on common values.

**Historical GSM8K-100 (different models/harnesses; not directly comparable):**

> **Qwen3.6-27B, 0-shot, MTP:** RQ2_K_L **92** vs Q2_K **64** (+28) · RQ3_K_L-rqmod **97** vs Q3_K_M 93 · RQ4_K_L-rqmod 88 vs Q4_K_M 89
>
> **Qwen3.8-27B, 8-shot, MTP-off:** RQ2_K_L 93 vs Q2_K 91 · RQ2_K_L-rqmod **98** · 3-bit tier: RQ3_K_L 97 = Q3_K_M 97 · 4-bit tier: RQ4_K_L 97 = Q4_K_M 97

These rows mix model revisions and harnesses; they are not a controlled comparison. The chart and table below use one tree (6505e490c), one corpus, one BF16 reference, no imatrix, and matched tensor maps to isolate pure WHT rotation effects.

### Q_K vs RQ — single-harness 27B KLD & speed (iso-size + standard recipes)

<img width="2752" height="1536" alt="KLD" src="https://github.com/user-attachments/assets/5eb7311e-1bfa-44c4-b5bd-fde88d5fc219" />

On identical tensor maps, WHT cuts Mean KLD by **−7.9% to −38.0%** and `p99` tail error by **−8.7% to −51.0%**:

- **`RQ4 @ Q4_K_M`** (`16.81 GB` — byte-identical size to `Q4_K_M`) lowers Mean KLD by **`−38.0%`** (`0.0454` vs `0.0732`) and `p99` by **`−51.0%`** (`0.719` vs `1.466`) with only **`−2.2%`** decode difference (`44.71` vs `45.70 t/s`).
- **`RQFP4`** (`17.89 GB`) beats its exact-size `17.95 GB` peer **`Q4_K @ RQ4_K_L`** in both quality (`−5.1%` Mean KLD, `−8.7%` `p99`) and decode speed (**`+2.1%`**, `43.50` vs `42.61 t/s`).
- **`RQ2 @ Q2_K`** (`10.65 GB`, 220 MB smaller than `Q2_K`) lowers Mean KLD by **`−7.9%`** while accelerating prefill by **`+19.4%`** (`2119` vs `1775 t/s`).

<details>
<summary>Full 12-variant table (iso-size maps + default RQ recipes + Q5_K_M)</summary>

KLD from `kld_mix_27b.txt` (`-c 512 -b 512 --chunks 4 -fa off`, ref `sha256 8ebd93e…`, no `--imatrix`). Prefill/Decode are 2-prompt means on 2 fixed 8-shot GSM8K prompts (`--ignore-eos -n 512 -c 4096 -fa on --fit off -ngl 99 -t 8`) measured on RTX 4090 at a uniform **230 W** power limit (`66/66` layers GPU, CUDA Graphs active).

| Format | Size (GB) | BPW | Mean KLD | p99 | SameTop % | PPL | Prefill (t/s) | Decode (t/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q2_K | 10.865 | 3.1781 | .409878 | 4.52418 | 80.392 | 3.4639 | 1774.67 | 64.31 |
| RQ2 @ Q2_K | 10.647 | 3.1143 | .377594 | 4.03052 | 81.569 | 3.2808 | 2118.54 | 57.45 |
| RQ2_K_L | 12.646 | 3.6999 | .351795 | 3.67609 | 82.451 | 3.1842 | 2137.49 | 53.50 |
| Q3_K_M | 13.501 | 3.9500 | .144594 | 2.78454 | 89.706 | 2.6622 | 2051.10 | 52.03 |
| RQ3 @ Q3_K_M | 13.634 | 3.9892 | .129355 | 1.73352 | 90.392 | 2.7682 | 2059.59 | 46.94 |
| RQ3_K_L | 14.652 | 4.2870 | .104960 | 1.73016 | 92.059 | 2.6435 | 1938.90¹ | 44.09¹ |
| Q4_K_M | 16.811 | 4.9193 | .073202 | 1.46626 | 93.627 | 2.5899 | 2149.60 | 45.70 |
| RQ4 @ Q4_K_M | 16.811 | 4.9193 | .045422 | .71881 | 95.196 | 2.4103 | 2085.57 | 44.71 |
| Q4_K @ RQ4_K_L | 17.948 | 5.2523 | .057536 | 1.12935 | 94.510 | 2.5672 | 2103.87 | 42.61 |
| RQ4_K_L | 17.948 | 5.2523 | .042148 | .70125 | 94.902 | 2.4035 | 1953.16 | 39.94 |
| RQFP4 | 17.892 | 5.2358 | .054580 | 1.03084 | 93.922 | 2.4508 | 2077.30 | 43.50 |
| Q5_K_M | 19.536 | 5.7172 | .014177 | .24908 | 96.275 | 2.4655 | 2017.32 | 39.72 |

¹ Updated `RQ3_K_L` (`R2-RQ4`) speed was measured under the identical `2×512` GSM8K harness at `223 W` (`+4.0%` prefill and `+9.5%` decode over the previous `RQ3_K_L` baseline `1864.2 / 40.28 t/s` measured in the same `223 W` window; `10/10` uncapped GSM8K). The other 11 rows were measured at `230 W`.

</details>

**Honest scoping:** rotation helps where bits are scarce (2/3/4). At 5 bits, blanket RQ5 won PPL but lost GSM8K and was rejected. The shipped 5-bit-class format is **RQFP4** (`block_rqfp4`, QK=64; 5.00 nominal / 5.24 measured bpw): 40 B per 64 weights, two 32-element WHT sub-blocks, per-32 FP16 `d`/`dmin`, uniform 4-bit codes `0..15`, and the shared `rq.signs.rq4` sign slot. It is **not** E2M1 and **not** 4.5 bpw. This repo ships `RQ2`, `RQ3`, `RQ4`, and `RQFP4`, plus the optional tensor-level `RQ3P16` described below.

`RQ3P16` (`GGML_TYPE_RQ3P16 = 148 = RQ3 + 100`) keeps the 3-bit H32 payload but uses 16 six-bit `(sc, m)` pairs per 256 weights: **124 B / 256 = 3.875 bpw**. Existing enum IDs `RQ4=47`, `RQ3=48`, `RQ2=49`, `RQFP4=50` are unchanged. It is available as the one-command ftype `RQ3P16_K_L` (`148`, same routing as `RQ3_K_L` except RQ3→RQ3P16), or as a manual `--tensor-type '...=rq3p16'` override. It has native CUDA `MMVQ` (`n=1..3`), fused `mmq-few` (`n=4..8`) and native `MMQ` (`n>=9`), with no dequant+cuBLAS fallback.

### Provenance and validation

- Base tree: upstream `4066b9d40`; ggml 1.2.0; the shipped RQ tree is `6505e490c`.
- E2: `mmvq_two_rows_ncols1` now covers **RQ2, RQ3, RQ4, and RQFP4**. At the verified **223 W** interleaved A-B-A-B audit, same-file 27B decode gains are RQ3_K_L **+4.38%** (`44.92 → 46.89 t/s`), RQ4_K_L **+2.08%** (`40.36 → 41.20 t/s`), and RQFP4 **+2.22%** (`43.12 → 44.08 t/s`, effective weight bandwidth `771.4 → 788.6 GB/s`), all with bit-identical outputs, `0.8B` neutral for RQ3/RQ4, and 0 register spills on `sm_89` (RQFP4 E2: `72` regs, `0` spills). The earlier **+6.61% / +6.18%** figures were measured under a **150 W** power cap (RQ2: **+6.7% median / +5.4% aggregate**).
- Few-row int8 MMA (`mmq-few.cu`, dense `MUL_MAT`, `n = 4..8`): single-pass fused `H32 + q8_1` activation prep in `quantize_mmq_few_q8_1_cuda` (`REG 26, STACK 0, LOCAL 0` on `sm_89`; no temporary F32 VRAM roundtrip) covers `RQ4`/`RQFP4` (RQ4 sign slot) and `RQ3` (RQ3 sign slot). RQ4 reuses the byte-identical `Q4_K` decoder (`REG 244, 0 spills`); dedicated RQ3 (`min_ncols=4`, `REG 244, 0 spills`) and RQFP4 (`min_ncols=6`, `REG 254, 0 spills`) decoders are included. At locked **223 W**, RQ4_K_L gains **pp4 +8.8%** (`133.8 → 145.5 t/s`) and **pp8 +1.2%** (`284.2 → 287.5 t/s`), bit-identical to the prior staged RQ4 path; RQ3_K_L gains **pp4 +5.0%** (`163.1 → 171.2 t/s`) and **pp8 +17.9%** (`279.5 → 329.5 t/s`); RQFP4 gains **pp6 +1.6%** (`218.5 → 221.9 t/s`) and **pp8 +20.1%** (`244.4 → 293.5 t/s`). `n = 1` decode and `2×512` prefill remain neutral; 216-case CPU-vs-CUDA parity has zero NaN/Inf and max NMSE `6.3e-5` on the new few-row paths (`n≥2`); n=1 stays the unchanged MMVQ path and is bit-identical to base. Dense `MUL_MAT` only (`MUL_MAT_ID` untouched). RQ2 is also enabled (`min_ncols=4`, `REG 222–249, STACK 0, LOCAL 0, SHARED 0` on `sm_89`) with a dedicated flat `rq2_lane4` decoder + `mmq_few_vec_dot_rq2` and fused `H32 + q8_1` prep with the RQ2 sign mask; dense `MUL_MAT` only (`MUL_MAT_ID` untouched). 216 CPU-vs-CUDA evaluations: 0 NaN/Inf, n=4..8 max NMSE 3.39e-5, n=1..3 and n=9..64 bit-identical. Matched 233 W 27B RQ2_K_L: pp4 +10.8% (164.6→182.4 t/s), pp5 +17.7% (193.0→227.2), pp6 +22.4% (212.5→259.9), pp7 +27.0% (229.9→291.9), pp8 +38.7% (246.6→342.0); 2×512 prefill +0.30% and n=1 decode +0.10% (greedy SHA identical) neutral; -b512 KLD bit-identical .351795 and -b8 .352044→.352080, PPL 3.1847→3.1836.
- RQ3P16 (`124 B`, enum `148`): 27B `RQ3_K_L` with only its 148 RQ3 tensors promoted is **15.051 GB / 4.4039 bpw**, Mean KLD **.073922** (`−29.57%` vs `RQ3_K_L`), p99 **1.271719**, p99.9 **2.322735**, max **2.736972**, SameTop **93.039%**, PPL **2.582018**, `10/10` GSM8K. Its `-b 8` `mmq-few` result is equal-or-better than MMVQ on every tail (`.073522` vs `.074420` Mean). Native kernels are `STACK 0 / LOCAL 0`; 216-case parity max NMSE **4.04e-5**. At `233 W`: decode **48.02 t/s**, `pp4` **173.02**, `pp8` **341.32**, `pp512` **2049.99**.
- Build: `cmake -S . -B build_cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA_FA=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_CURL=OFF`; `ctest -R 'test-rq|test-quantize-fns|test-gguf'` **9/9**.
- KLD harness: `llama-perplexity` (`-c 512 -b 512 --chunks 4 -fa off`, `kld_mix_27b.txt`, no `--imatrix`) against frozen `ref_27b_bf16.kld` (`sha256 8ebd93e…`).
- Speed harness: `llama-completion` on 2 fixed 8-shot GSM8K prompts (`--ignore-eos -n 512 -c 4096 -fa on --fit off -ngl 99 -t 8 --temp 0`), uniform RTX 4090 @ 230 W (`66/66` GPU layers, CUDA Graphs reused 509 / 0 reallocs).
- Uncapped GSM8K sanity (`-n -1 -r "\nQ:" -c 16384`): 11/12 variants scored `10/10` (only stock `Q2_K` scored `9/10`; max generation ≤ 759 tokens).
- KV-cache Hadamard rotation: upstream ggml 1.2.0 (PR #21038 / #23615) automatically enables CUDA FWHT KV-cache rotation alongside RQ weights when using `--cache-type-k/v q8_0` (or `q4_0`).

### Format selection

- **RQ2_K_L** — fastest RQ decode and smallest RQ file (12.6 GB); choose when speed/VRAM dominate.
- **RQ3_K_L** — 14.65 GB middle tier; best size/quality balance.
- **RQ3P16_K_L** — optional 15.05 GB quality tier (ftype `148`, `RQ3_K_L` routing with every RQ3 tensor promoted to `RQ3P16`): better Mean KLD and every tail than `RQ3_K_L`, `ffn_down→Q5_K` and `R2`, at a measured decode/small-batch cost. One-command: `llama-quantize in.gguf out.gguf RQ3P16_K_L`; manual `--tensor-type` also works.
- **RQ4_K_L** — lowest Mean KLD and p99 of the RQ family (17.9 GB); choose for fidelity.
- **RQFP4** — 17.9 GB, fastest 4-bit-class RQ decode; choose when speed matters more than Q5-class KLD.
- **RQFP4_K_XL** — 20.24 GB one-command 24 GB flagship (ftype `150`): Q6_K MTP/tail roles, Q8_0 embedding/output, fast RQFP4 ffn. Quantize with `llama-quantize in.gguf out.gguf RQFP4_K_XL`; manual `--tensor-type` still wins.

---
## What can you do with this repo?

### Quantize — standard recipes

```bash
llama-quantize model-f16.gguf model-rq2.gguf RQ2_K_L 8
llama-quantize model-f16.gguf model-rq3.gguf RQ3_K_L 8
llama-quantize model-f16.gguf model-rq4.gguf RQ4_K_L 8
llama-quantize model-f16.gguf model-rqfp4.gguf RQFP4 8
```

The actual tensor routing in `src/llama-quant.cpp` is:

| Recipe | token_embd | attn_v / attn_qkv | attn_output | ffn_down | output | bulk |
|---|---|---|---|---|---|---|
| RQ2_K_L | RQ3 | Q5_K | RQ4 | Q5_K | Q6_K | RQ2 |
| RQ3_K_L | RQ4 | RQ4 | RQ4 | RQ4 | Q6_K | RQ3 |
| RQ4_K_L | RQ4 | Q6_K | Q5_K | Q6_K | Q6_K | RQ4 |
| RQFP4 | Q6_K | RQFP4 | RQFP4 | RQFP4 | Q6_K | RQFP4 |

RQ3_K_L also routes ffn_gate and quantizable .ssm_* tensors to RQ4 (using zero Q5_K tensors); RQFP4 keeps every quantizable .ssm_* tensor at Q6_K.

> **imatrix:** RQ2/RQ3/RQ4/RQFP4 ignore the importance matrix (no rotated-domain weighting exists yet); `--imatrix` prints a warning and leaves the RQ tensor payloads unchanged. Non-RQ tensors in the same recipe still honor it. WHT-space imatrix CD was evaluated and rejected (no zero-regression win).

### Quantize — modular recipes (`--tensor-type`)

RQ types are **universal tensor types**: mix them per tensor group with regex overrides. Keep a 2-bit bulk, elevate only what matters:

```bash
# RQ2_K_L-rqmod — 98/100 GSM8K on Qwen3.8-27B at 3.70 bpw
llama-quantize --tensor-type 'token_embd\.weight=rq3' \
               --tensor-type 'blk\.[0-9]+\.attn_output\.weight=rq4' \
               model-f16.gguf model-rq2rqmod.gguf RQ2_K_L 8

# RQ3_K_L-rqmod — 98/100 at 4.33 bpw
llama-quantize --tensor-type 'token_embd\.weight=rq4' \
               --tensor-type 'blk\.[0-9]+\.attn_output\.weight=rq4' \
               model-f16.gguf model-rq3rqmod.gguf RQ3_K_L 8

# Illustrative custom rqmod — NOT the default RQ4_K_L map
# Default RQ4_K_L already sends QKV/V/FFN-down to Q6_K; this override demotes them to Q5_K.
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

# MTP (models with blk.64.nextn heads — Qwen3.6/3.8 hybrids)
llama-server -m model-rq4.gguf ... --spec-type draft-mtp --spec-draft-n-max 3

# one-shot completion (non-interactive)
llama-completion -m model-rq3.gguf -ngl 99 -t 8 -n 80 --temp 0.0 \
  -p "Q: ...\nA:" -no-cnv
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
</table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
