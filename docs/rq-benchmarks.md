# RQ benchmarks

All measurements are from a single **NVIDIA RTX 4090 24 GB**. Lower KLD is better. Speeds are **not comparable across different GPU power caps**: the tables state the cap for each run. Do not average or rank 150 W, 223 W, 226 W, and 233 W results as if they were one condition.

## Provenance

- **Qwen3.8-27B dense:** BF16-anchored KLD with `-c 512 -b 512 --chunks 4 -fa off`; reference SHA `8ebd93eb…dfeda2`. KLD rows measured at the stated 223 W / 233 W caps; decode from the same frozen harness. The 27B `RQ3P16_K_L` row is from the 233 W run; the `RQ4_K_L`, `RQFP4`, and `RQFP4_K_XL` rows are from the 223 W run.
- **0.8B screen:** Qwen3.5-0.8B, BF16-anchored `-b 8` / `-b 512`; reference SHA `556f4738…c46cba`.
- **Bilge Gemma3-27B Translate:** text-only GGUF, `RQFP4_K_XL`; `-b 8` / `-b 512` with compact BF16 references; speed/VRAM at 226 W, `q8_0` KV.
- **Qwen4-35B-A3B MoE:** 226 W, `-c 32768`, `q8_0` KV, MTP, external BF16 PLE pinned to CPU; KLD on EN and TR refs. M1 is the promoted recipe.

## Qwen3.8-27B dense

| Recipe | Size | BPW | b8 / b512 Mean KLD | b512 p99 / p99.9 / max | b8 p99 / p99.9 / max | SameTop-1 | PPL | Decode | pp512 | Cap |
|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|
| `RQ3P16_K_L` | 15.051 GB | 4.4039 | .073522 / **.073922** | 1.271719 / 2.322735 / 2.736972 | — | 93.039% | 2.582018 | 48.02 t/s | 2049.99 | 233 W |
| `RQ4_K_L` | 17.948 GB | 5.2523 | .041877 / **.042148** | .733 / 1.787 / 5.276 | .744 / 1.593 / 5.271 | 94.90% | 2.4035 | 41.17 t/s | 1924 | 223 W |
| `RQFP4` | 17.892 GB | 5.2358 | .054288 / **.054580** | 1.071 / 3.480 / 4.684 | 1.014 / 3.553 / 4.781 | 93.92% | 2.4508 | 45.57 t/s | 2026 | 223 W |
| `RQFP4_K_XL` | 20.243 GB | 5.928 | .036117 / **.035323** | .624 / 1.405 / 5.131 | .761 / 1.335 / 5.216 | 96.08% | 2.404 | 38.90 t/s | 1844 | 223 W |

**Note:** Phase 14B's strict RQ4_K_L gate did not clear for `RQFP4_K_XL` on `-b 8` p99 (+2.3%) and b8 PPL (+0.48%); b512 tails passed. The `RQFP4_K_XL` recipe was subsequently approved for the 24 GB quality/size tradeoff and is the one-command preset shipped here.

**0.8B pre-screen (same maps):**

| Recipe | Size | b8 / b512 Mean KLD |
|---|---:|---|
| `RQ3P16_K_L` | 423,854,240 B | .052659 / .052475 |
| `RQ4_K_L` | 490,184,800 B | .027146 / .027055 |
| `RQFP4` | 540,041,824 B | .023051 / .022959 |
| `RQFP4_K_XL-Q` | 642,249,312 B | .011471 / .011584 |

## Bilge Gemma3-27B Translate — `RQFP4_K_XL`

Text-only GGUF, **19,188,785,120 B / 19.189 GB / 17.871 GiB**, **5.6792 bpw**, `general.file_type = 150`, 808 tensors. Loaded with the embedded Gemma 3 chat template (`--jinja`); translation is EN↔TR only because the vision encoder was omitted.

| Context | Peak VRAM | Free VRAM |
|---|---:|---:|
| 4K | 19,164 MiB | 5,400 MiB |
| 8K | 19,844 MiB | 4,720 MiB |
| 16K | 20,752 MiB | 3,812 MiB |

| Test | Result |
|---|---:|
| pp8 | 224.77 t/s |
| pp512 | 1,807.53 t/s |
| tg128 | 38.51 t/s |
| Effective weight bandwidth | ~739 GB/s |
| Power median / max | 225.27 / 229.41 W |
| SM clock median / max | 1800 / 1995 MHz |
| Max temperature | 53 °C |

| Reference | Mean KLD | p99 | p99.9 | max | SameTop-1 | PPL quant / BF16 |
|---|---:|---:|---:|---:|---:|---:|
| English | **.005335** | .040173 | .096419 | .123375 | 97.255% | 4.069986 / 4.027973 |
| Turkish | **.012297** | .076657 | .275291 | .351021 | 94.706% | 4.060035 / 4.036768 |

Translation QA: **6/6** pass on EN→TR technical, TR→EN technical, EN→TR idiomatic, TR→EN formal/news, Markdown/code comments, and a long EN→TR passage. BF16 side-by-side was semantically near-identical; no loops or garbled tokens. The long output was capped at 256 generated tokens.

## Qwen4-35B-A3B MoE

Core-only GGUFs; external BF16 PLE reused in place and pinned to CPU. **M1 is promoted**; baseline `RQ4` is retained for comparison. M2/M3 were rejected: M2 improved KLD but failed anti-garbage (5/6) and MTP acceptance; M3 raised EN p99.9 and TR p99.

| Candidate | Core | BPW | Peak / free VRAM | RSS | EN Mean / p99 / p99.9 / max | TR Mean / p99 / p99.9 / max | GSM | AG | pp8 / pp512 / tg128 | MTP t/s / accept |
|---|---:|---:|---:|---:|---|---|---|---|---|---|
| Baseline `RQ4` | 21.015 GB | 4.6836 | 21,724 / 2,840 MiB | 19.31 GiB | .034051 / .519319 / 3.371978 / 6.358170 | .071183 / .712347 / 3.399701 / 3.540101 | 9/10 | 6/6 | 141.11 / 2567.95 / 130.52 | 156.33 / 77.89% |
| **M1 (`RQ4_K_L`-style)** | **21.519 GB** | **4.7958** | **22,108 / 2,456 MiB** | **20.37 GiB** | **.029152 / .373036 / 3.205181 / 6.590613** | **.063959 / .699542 / 2.256974 / 2.675089** | **9/10** | **6/6** | **145.94 / 2655.10 / 126.49** | **160.65 / 84.21%** |

SameTop-1: baseline EN 96.471%, TR 91.569%; M1 EN 97.451%, TR 91.373%. PPL: baseline EN 1.920767, TR 6.284695; M1 EN 1.921913, TR 6.156606.

## Reproducibility notes

- KLD is evaluated against frozen BF16 next-token logits; no calibration set was used for the RQ formats.
- `RQ2`/`RQ3`/`RQ4`/`RQFP4` ignore `--imatrix`; non-RQ tensors in a mixed recipe still honor it.
- Published binaries are architecture-specific. RTX 4090 measurements use `sm_89`; build for your GPU's compute capability.
- The `RQFP4_K_XL` preset is a dense-27B 24 GB recipe. It is not the Qwen4-35B-A3B recipe; the 35B MoE uses the M1/RQ4_K_L-style core with PLE in RAM for 32K + MTP.
