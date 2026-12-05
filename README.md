
# RQ — Rotated Quantization for llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<img width="2160" height="864" alt="image(1)" src="https://github.com/user-attachments/assets/7020be39-08c7-467e-9772-dfb4822ceeb2" />

| type | ggml ftype | block layout | nominal | measured @ Qwen3.8-27B |
|---|---:|---|---:|---:|
| `RQ2_K_L` | 49 | 80 B / 256 weights | 2.50 bpw | **3.70 bpw, 12.6 GB** |
| `RQ3_K_L` | 48 | 112 B / 256 weights | 3.50 bpw | **4.33 bpw, 14.8 GB** |
| `RQ4_K_L` | 47 | 144 B / 256 weights (byte-identical to `block_q4_K`) | 4.50 bpw | **5.25 bpw, 17.9 GB** |

One idea powers all three: **before quantizing, every 32-weight sub-block is rotated by a signed Walsh–Hadamard transform.** The rotation spreads outlier energy evenly across the sub-block, so the quantizer's error stays uniform instead of being crushed by a few extreme values.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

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
<table>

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
