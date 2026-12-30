# RQ offline Col-1 Full-K LDLQ optimizer

`tools/rq-ldlq` is an optional, format-preserving post-quantization optimizer for all seven native RQ formats (`RQ2`, `RQ3`, `RQ3P16`, `RQ4`, `RQFP4`, `RQ6`, `RQ8`) and all eight presets (`RQ2_K_L`, `RQ3_K_L`, `RQ3P16_K_L`, `RQ4_K_L`, `RQFP4`, `RQFP4_K_XL`, `RQ6_K_L`, `RQ8`).

It re-encodes target RQ tensor payloads using exact full-`K` input Hessians (`H = X^T X`). It **never** changes the GGUF binary layout, metadata, tensor types, non-target tensor bytes, file size, runtime kernels, or decode/prefill paths. The runtime speed path is therefore structurally unchanged (`~0%` difference, within measurement noise).

## Requirements

- A built RQ fork (`llama-quantize`, `llama-imatrix`, and the shared `libggml-base.so`).
- `librq_blockfit.so` produced by this directory (`rq_blockfit` CMake target; normally in `build*/bin/`).
- Python 3 with `numpy`, `torch` (CUDA optional; CPU fallback works), and the repository's `gguf-py` package.

The scripts resolve repository-relative `gguf-py` and auto-discover `libggml-base.so` / `librq_blockfit.so` under `repo/build*/bin` and sibling `build*/bin` directories (so an out-of-tree build such as `<workspace>/build_cuda` works without flags). You can also pass explicit paths:

```bash
--ggml-lib   /path/to/libggml-base.so
--blockfit-lib /path/to/librq_blockfit.so
```

Environment overrides `TQ_GGML_BASE_SO`, `TQ_GGML_LIB`, and `RQ_BLOCKFIT_SO` are also accepted.

## Three-step workflow

### 1. Make the RTN base GGUF

```bash
./build/bin/llama-quantize model-bf16.gguf base-RQ3_K_L.gguf RQ3_K_L 8
```

### 2. Collect full-`K` Hessians with `llama-imatrix`

```bash
./build/bin/llama-imatrix \
  -m model-bf16.gguf \
  -f calibration.txt \
  -ngl 99 \
  -o /tmp/imatrix.gguf \
  --rq-fullk-out fullk_dir
```

Options:

- `--rq-fullk-out DIR` enables exact FP32 `H = X^T X` collection and writes `<sanitized-tensor-name>.f32` plus `metadata.tsv` into `DIR`. If omitted, `llama-imatrix` is unchanged and pays zero extra cost.
- `--rq-fullk-targets FILE` restricts collection to a newline-separated tensor-name list. This is useful for shared-input aliases (e.g. SmolLM3 `attn_k`/`attn_v` sharing `attn_q`, and `ffn_gate` sharing `ffn_up`) and for large-model two-pass collection.
- `RQ_FULLK_OUT` and `RQ_FULLK_TARGETS` are accepted as environment-variable equivalents.
- Backend-prefixed tensor names such as `CUDA0#blk.0.attn_k.weight#0` and `s3#CUDA0#blk.0.attn_q.weight#0` are normalized correctly.

> For `Bilge-gemma3-27B` (`hidden=5376`), use `GGML_CUDA_CONVERT_SCRATCH=0` for all imatrix, evaluation, and parity runs. The `rms_norm` Q8_1 `convert_scratch` fusion otherwise fails on this hidden size with `too many resources requested for launch`; model math and GGUF bytes are unaffected.

### 3. Re-encode target payloads with Col-1 LDLQ

```bash
python3 tools/rq-ldlq/col_ldlq_rq.py \
  --base base-RQ3_K_L.gguf \
  --source model-bf16.gguf \
  --out optimized-RQ3_K_L.gguf \
  --hess-dir fullk_dir \
  --hess-meta fullk_dir/metadata.tsv \
  --only-fmt all \
  --mode col_plain \
  --lam-rq3 0.05 --lam-rq4 0.15 \
  --lam-rel 0.02 --eta 1.0 \
  --fast-patch \
  --report report.json
```

The tool prints `DONE ... parity_ok True` and fails non-zero if payload parity fails. `--fast-patch` streams the original GGUF and rewrites only validated target payload ranges; `verify_fast_parity` (or full `verify_gguf_parity` without `--fast-patch`) is mandatory.

Important CLI options:

| Option | Meaning |
|---|---|
| `--mode col_plain \| col_intra_act \| col_global_act` | Column order: natural order, per-block diagonal-Hessian activation order, or global activation importance order. |
| `--lam`, `--lam-rq2/rq3/rq4/rq3p16/rqfp4/rq6/rq8` | Global/relative Hessian damping; per-format values override the global `--lam`. |
| `--lam-rel`, `--lam-rel-rq*` | Per-diagonal relative damping. |
| `--eta`, `--eta-rq*` | Quantization-error feedback strength (`1.0` full feedback, lower is smoother). |
| `--h-scale`, `--h-scale-rq*` | Scale-fit weighting by diagonal Hessian importance (`0.0` disables). |
| `--d-refit-sweeps N` | Global-Hessian 2x2 `(d, dmin)` (or 1x1 `d`) FP16 scale refit sweeps; only loss-decreasing rows are accepted. |
| `--lazy-block N` / `--pure-col` | Lazy-128 block fitting (bit-exact vs pure per-column mode; verified in the unit test). |
| `--identity` | Copy target payloads unchanged and verify parity (0 changed bytes). |
| `--proxy-stats` | Include full-`K` proxy loss statistics per tensor. |
| `--auto-aliases` | Reuse `attn_q` Hessian for `attn_k`/`attn_v` and `ffn_up` Hessian for `ffn_gate` when their own Hessian is absent. |
| `--only-fmt {all,rq2,rq3,rq3p16,rq4,rqfp4,rq6,rq8}` | Restrict which RQ tensor types are re-encoded. |
| `--expect-n-targets N` | Fail unless exactly `N` targets are selected. |
| `--max-targets N` | Debug/smoke limit. |

## Recommended recipes

Start with the general-purpose `col_plain, lam=0.05, lam_rel=0.02, eta=1.0` recipe, then use the per-preset starting points below. Always validate candidates with the full quality gate: 6-cell BF16 KLD/PPL + tails, 19-prompt capability, independent held-out KLD/PPL + 12-prompt set, and a real-prompt speed parity check.

| Preset | Starting recipe |
|---|---|
| `RQ2_K_L` | `--mode col_intra_act --h-scale 0.5 --d-refit-sweeps 2 --lam-rq2 0.05 --lam-rq4 0.15 --lam-rel 0.02 --eta 1.0` (include `--auto-aliases` on SmolLM3). |
| `RQ3_K_L` | `--mode col_intra_act --h-scale 0.5 --lam-rq3 0.05 --lam-rq4 0.15 --lam-rel 0 --eta 1.0` (Qwen 0.8B all-RQ). For SmolLM3 try `col_plain --eta 1.0 --lam-rel 0.02`. |
| `RQ3P16_K_L` | `--mode col_plain --only-fmt all --eta 0.75 --lam 0.05 --lam-rel 0.02`. |
| `RQ4_K_L` | `--mode col_plain --eta 0.85 --lam 0.05 --lam-rel 0 --d-refit-sweeps 0`. |
| `RQFP4` | `--mode col_plain --only-fmt rqfp4 --eta 0.9 --lam 0.05 --lam-rel 0.02`. |
| `RQFP4_K_XL` | `--mode col_plain --only-fmt all --eta 0.92 --lam 0.05 --lam-rel 0.02` (mixed RQFP4 + RQ4 targets). |
| `RQ6_K_L` | `--mode col_intra_act --only-fmt rq6 --eta 1.0 --lam 0.05 --lam-rel 0.02`. |
| `RQ8` | `--mode col_plain --only-fmt rq8 --eta 0.90 --lam 0.05 --lam-rel 0.02`. |
| 27B `RQ3_K_L` | `--mode col_plain --only-fmt all --eta 1.0 --lam-rq3 0.05 --lam-rq4 0.15 --lam-rel 0.02 --auto-aliases`. |

These recipes are starting points, not a promise of a universal zero-regression result: some presets improve all KLD/PPL metrics dramatically but still miss one prompt or one held-out tail gate. Keep only configurations that pass your own gates. In particular, `SmolLM3-3B RQ4_K_L` had no candidate passing every gate in the validated sweep.

## Unit test (all 7 RQ formats)

```bash
python3 tools/rq-ldlq/test_rq_ldlq_unit.py \
  --source model-bf16.gguf \
  --llama-quantize build/bin/llama-quantize \
  --ggml-lib build/bin/libggml-base.so \
  --blockfit-lib build/bin/librq_blockfit.so \
  --report /tmp/rq_ldlq_unit.json
```

For every format (`RQ2`, `RQ3`, `RQ3P16`, `RQ4`, `RQFP4`, `RQ6`, `RQ8`) the test checks:

1. Codec `unpack -> pack` round-trip: 0 changed bytes.
2. C `dequantize_row_rq*` vs Python dequant: `max_abs < 1e-5`.
3. `--identity` CLI: 0 changed bytes and parity PASS.
4. Lazy-128 vs pure per-column Col-1: 0 differing bytes.
5. `d_refit` row-level monotonicity: 0 rows with increased loss.

The script creates and cleans temporary quantized GGUFs automatically unless `--keep-work` is passed.

## Two-pass collection for 27B+ models

Large models can exceed host/disk headroom if all full-`K` matrices are kept live in one process. Collect in two groups using `--rq-fullk-targets`:

```bash
# Pass 0: first target list
./build/bin/llama-imatrix -m model-bf16.gguf -f calibration.txt -ngl 99 -o /tmp/i0.gguf \
  --rq-fullk-out fullk_dir/p0 --rq-fullk-targets targets_0.txt
# Pass 1: second target list
./build/bin/llama-imatrix -m model-bf16.gguf -f calibration.txt -ngl 99 -o /tmp/i1.gguf \
  --rq-fullk-out fullk_dir/p1 --rq-fullk-targets targets_1.txt
```

Then merge the two directories into one `fullk_dir`:

- copy all `.f32` files from `p0` and `p1` into `fullk_dir` (duplicate tensor entries should be unnecessary if target lists are disjoint),
- concatenate the non-header rows of `p0/metadata.tsv` and `p1/metadata.tsv` into `fullk_dir/metadata.tsv` (keep the 4-column tab-separated schema `name<K>T<K>T<count>T<file>` with no duplicate name).

For `Bilge-gemma3-27B`, shared-input tensors are covered by collecting the canonical `attn_q` / `ffn_up` / `ffn_down` Hessians and passing `--auto-aliases` to `col_ldlq_rq.py`. Run all commands with `GGML_CUDA_CONVERT_SCRATCH=0` on `hidden=5376`.

## Verified results

All quality deltas are relative to the zero-imatrix RTN base built from the same `llama-quantize` command; negative mean KLD is better. `*` marks a candidate that improves KLD markedly but still misses at least one strict prompt or tail gate in the full sweep; verify before promotion.

| Model | Preset | Targets | Best recipe / candidate | Main 6-cell KLD mean | Main 19-prompt | Held-out KLD mean | Held-out 12-prompt | Speed parity |
|---|---|---|---:|---:|---:|---:|---:|---|
| Qwen3.5-0.8B | `RQ2_K_L` | 138 | `col_intra_act`, `h_scale=0.5`, `lam_rq2=0.05`, `lam_rq4=0.15` | **-68.8%**, 0 red | 2->5, 0 lost | **-64.6%**, 0 red | 0->3, 0 lost | within ±1% |
| Qwen3.5-0.8B | `RQ3_K_L` | 186 | `col_intra_act`, `h_scale=0.5`, `lam_rq3=0.05`, `lam_rq4=0.15` | **-47.1%**, 0 red | 18->18, 0 lost | **-51.2%**, 0 red | 8->8 | within ±1% |
| Qwen3.5-0.8B | `RQ3P16_K_L` | 54 RQ3P16 + RQ4 (all) | `col_plain`, `eta=0.75`, `lam=0.05` | **-43.2%**, 0 red | 14->17 (1 lost)* | **-51.2%**, 0 red | 8->8* | within noise |
| Qwen3.5-0.8B | `RQ4_K_L` | 132 | `col_plain`, `eta=0.85`, `lam=0.05`, `lam_rel=0` | **-38.3%**, 0 red | 16->17, 0 lost | **-52.8%**, 0 red | 9/12 | within ±1% |
| Qwen3.5-0.8B | `RQFP4` | 132 | `col_plain`, `eta=0.9`, `lam=0.05` | **-45.2%**, 0 red | 17->16 (1 lost)* | **-41.7%**, 0 red | 11->11, 0 lost | within noise |
| Qwen3.5-0.8B | `RQFP4_K_XL` | 66 RQFP4 + 12 RQ4 | `col_plain`, `only=all`, `eta=0.92`, `lam=0.05` | **-31.2%**, 2 red* | 17->17, 0 lost | **-30.7%**, 0 red | 9->10, 0 lost | within noise |
| Qwen3.5-0.8B | `RQ6_K_L` | 187 | `col_intra_act`, `only=rq6`, `eta=1.0`, `lam=0.05` | **-47.4%**, 0 red | 17->17, 0 lost | **-51.1%**, 0 red | 11->10 (1 lost)* | within noise |
| Qwen3.5-0.8B | `RQ8` | 187 | `col_plain`, `only=rq8`, `eta=0.90`, `lam=0.05` | **-38.7%**, 1 red* | 16->17, 0 lost | **-38.2%**, 0 red | 10->10, 0 lost | within noise |
| SmolLM3-3B | `RQ2_K_L` | 180 | `col_intra_act`, `h_scale=0.5`, `d_refit=2`, `lam_rq2=0.05`, `lam_rq4=0.15` | **-27.1%**, 0 red | 14->15, 0 lost | **-31.3%**, 0 red | 5->5 (zero-lost caveat) | within ±1.5% |
| SmolLM3-3B | `RQ3_K_L` | 108 | `col_plain`, `eta=1.0`, `lam_rel=0.02` | **-16.7%**, 0 red | 15->16, 0 lost | **-12.8%**, 0 red | 8/12 (1 lost)* | within ±1.5% |
| SmolLM3-3B | `RQ4_K_L` | 144 | no full-gate candidate in sweep | - | - | - | - | - |
| Bilge-gemma3-27B | `RQ3_K_L` | 310 (186 RQ3 + 124 RQ4 `K=5376`) | `col_plain`, `eta=1.0`, `lam_rq3=0.05`, `lam_rq4=0.15`, `auto_aliases` | **-51.2%**, 0 red | 17->17, 0 lost | **-56.9% / -56.6%** (`b8/b512`), 0 red | 8->8 | within ±0.4% |

Notes:

- All runs keep the exact GGUF byte size and the exact runtime tensor layout. Reported `±` speed values come from interleaved GPU-only and hybrid (GPU+CPU) real-prompt tests on an RTX 4090 + i9-12900KS with P-core pinning and MTP off; occasional host/thermal stalls can make raw single runs noisy, so paired cycle medians are the primary parity indicator.
- `SmolLM3-3B RQ4_K_L` failed the strict gate for all swept candidates; its candidates are not recommended.
- The 0.8B results do not all pass a strict zero-loss gate; the table explicitly marks candidates with residual prompt/tail trade-offs (`*`). The strongest universally clean results are `Bilge-gemma3-27B RQ3_K_L` (zero losses, 0 red tails, `-51%/-57%` mean KLD) and the `Qwen3.5-0.8B RQ2_K_L` recipe.
