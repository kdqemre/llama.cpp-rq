
# RQ — Rotated Quantization for llama.cpp


<img width="2160" height="864" alt="image(1)" src="https://github.com/user-attachments/assets/7020be39-08c7-467e-9772-dfb4822ceeb2" />

| type | ggml ftype | block layout | nominal | measured @ Qwen3.8-27B |
|---|---:|---|---:|---:|
| `RQ2_K_L` | 49 | 80 B / 256 weights | 2.50 bpw | **3.70 bpw, 12.6 GB** |
| `RQ3_K_L` | 48 | 112 B / 256 weights | 3.50 bpw | **4.33 bpw, 14.8 GB** |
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

These rows mix model revisions and harnesses; they are not a controlled comparison. The table below uses one tree, one corpus, one BF16 reference, and no imatrix.

### Q_K vs RQ — single-harness 27B KLD

All rows: `Qwen3.8-27B-BF16`, this tree at `6505e490c`, `kld_mix_27b.txt`, `-c 512 -b 512 --chunks 4 -fa off`, no `--imatrix`, same BF16 reference (`sha256 8ebd93e…`). `Size` is decimal GB; `Δ KLD` is RQ − Q_K (negative is better); decode is median/aggregate t/s.

| Pair | Size | bpw | Mean KLD | p99 | p99.9 | max | SameTop | PPL | GSM8K | decode | Δ KLD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q2_K | 10.85 GB | 3.18 | .4099 | 4.524 | 5.768 | 7.567 | 80.39 | 3.4639 | 9/10 | 40.86/40.68 | — |
| RQ2_K_L | 12.6 GB | 3.70 | .3518 | 3.676 | 5.438 | 6.335 | 82.45 | 3.1842 | 10/10 | 49.75/48.64 | −.0581 |
| Q3_K_M | 13.49 GB | 3.95 | .1446 | 2.785 | 3.716 | 4.578 | 89.71 | 2.6622 | 7/10 | 36.72/35.62 | — |
| RQ3_K_L | 14.8 GB | 4.33 | .1154 | 1.768 | 3.396 | 5.547 | 91.77 | 2.7779 | 10/10 | 40.55/39.48 | −.0292 |
| Q4_K_M | 16.80 GB | 4.92 | .0732 | 1.466 | 3.474 | 8.158 | 93.63 | 2.5899 | 8/10 | 35.29/34.45 | — |
| RQ4_K_L | 17.9 GB | 5.25 | .0421 | .701 | 1.678 | 5.276 | 94.90 | 2.4035 | 10/10 | 40.02/39.88 | −.0311 |
| Q5_K_M | 19.53 GB | 5.72 | .0142 | .249 | .544 | 1.060 | 96.28 | 2.4655 | 8/10 | 31.29/30.38 | — |
| RQFP4 | 17.9 GB | 5.24 | .0546 | 1.031 | 2.679 | 4.684 | 93.92 | 2.4508 | 10/10 | 42.34/41.48 | +.0404 |

<img width="399" height="84" alt="Ekran Görüntüsü - 2026-12-06 15-06-16" src="https://github.com/user-attachments/assets/8fcd5575-d196-4ac2-b025-1c8abdfc277c" />


Against `Q4_K_M` (16.80 GB), `RQFP4` (17.9 GB) lowers Mean KLD by `−0.0186` (`−25.4%`) and `p99` by `−29.7%` while decoding `+20.0%` faster (42.34 vs 35.29 t/s median); `Q5_K_M` (19.53 GB) achieves lower KLD at higher VRAM and lower decode speed.

**Honest scoping:** rotation helps where bits are scarce (2/3/4). At 5 bits, blanket RQ5 won PPL but lost GSM8K and was rejected. The shipped 5-bit-class format is **RQFP4** (`block_rqfp4`, QK=64; 5.00 nominal / 5.24 measured bpw): 40 B per 64 weights, two 32-element WHT sub-blocks, per-32 FP16 `d`/`dmin`, uniform 4-bit codes `0..15`, and the shared `rq.signs.rq4` sign slot. It is **not** E2M1 and **not** 4.5 bpw. This repo ships `RQ2`, `RQ3`, `RQ4`, and `RQFP4`.

### Provenance and validation

- Base tree: upstream `4066b9d40`; ggml 1.2.0; the shipped RQ tree is `6505e490c`.
- E2: `mmvq_two_rows_ncols1` for RQ2 only; 27B decode **+6.7% median / +5.4% aggregate** with bit-identical quality.
- Build: `cmake -S . -B build_cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA_FA=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_CURL=OFF`; `ctest -R 'test-rq|test-quantize-fns'` **7/7**.
- KLD/GSM harness: `llama-perplexity` with `-c 512 -b 512 --chunks 4 -fa off --fit off -ngl 99` against the frozen `ref_27b_bf16.kld`; 10 frozen GSM8K prompts via `llama-completion` (`--temp 0 -n 4096 --fit off -ngl 99`), 8-shot CoT.

### Format selection

- **RQ2_K_L** — fastest RQ decode and smallest RQ file (12.6 GB); choose when speed/VRAM dominate.
- **RQ3_K_L** — 14.8 GB middle tier; best size/quality balance.
- **RQ4_K_L** — lowest KLD and highest SameTop of the RQ family (17.9 GB); choose for fidelity.
- **RQFP4** — 17.9 GB, fastest 4-bit-class RQ decode; choose when speed matters more than Q5-class KLD.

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
| RQ3_K_L | RQ4 | Q5_K | RQ4 | Q5_K | Q6_K | RQ3 |
| RQ4_K_L | RQ4 | Q6_K | Q5_K | Q6_K | Q6_K | RQ4 |
| RQFP4 | Q6_K | RQFP4 | RQFP4 | RQFP4 | Q6_K | RQFP4 |

RQFP4 also keeps every quantizable `.ssm_*` tensor at Q6_K.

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
