# Changelog

All notable changes to the RQ fork are documented here. This project uses independent fork SemVer tags (`rq-vMAJOR.MINOR.PATCH`); the upstream `LLAMA_VERSION` remains separate.

## [rq-v1.4.0] - 2026-12-19

### Changed

- Synced the fork with upstream `llama.cpp` `master` at `055a5ff6dc75d2d1bd8b98ea808ee3dac367a904` (2026-12-19), preserving the RQ format implementations, presets, hybrid CUDA dispatch, converter tooling, and tensor-selection paths.
- Updated the runtime fork identity to `rq-v1.4.0` (`RQ_UPSTREAM_BASE=055a5ff6d`).

### Compatibility

- Existing RQ tensor and file-type IDs are unchanged. Standard upstream `llama.cpp` still cannot load RQ tensor/file types.
- Validated on the merged tree: CPU `test-rq2-cpu`, `test-quantize-fns`, `test-quantize-target`, `test-mtmd-impl`, `test-backend-ops --check-groups`, and `test-llama-archs -a nemochonk` passed; CUDA `ctest -L rq` passed 10/10. End-to-end 0.8B RQ3P16_K_L CUDA PPL (`9.3178`) matched CPU (`9.3016`), and all shipped RQ presets loaded and ran in CUDA smoke tests.

## [rq-v1.3.0] - 2026-12-19

### Added

- Native `GGML_TYPE_RQ8 = 153` and `LLAMA_FTYPE_MOSTLY_RQ8 = 149`: `Q8_0` blocks (34 B / 32 weights) stored in the RQ4 H32/sign basis with per-tensor rotation semantics. Legacy Q8R (`Q8_0` + `rq.q8_rot=true`) remains supported.
- Shape-adaptive RQ8/Q8R hybrid CUDA dispatch: promoted FP16-shadow/CUTLASS path for small prefill matrices (bundled CUTLASS headers under `third_party/cutlass`) and native int8 `MMQ`/`MMVQ`/`MMQ_FEW` for large matrices and decode; CPU/CUDA quantize/dequantize, CPU/CUDA `GET_ROWS` inverse RHT, and mixed `Q8_0`+`RQ8` graphs.
- `tools/convert_q8_rot.py` (default native RQ8; `--cov`, `--include`/`--exclude`, `--legacy-q8r`), `tools/convert_mxint8.py`, RQ8 per-tensor recipe support in `llama-quantize`, and CUDA regression tests (`test-rq8-cuda`, `test-q8rot-cuda`, `test-mxfp8-cuda`, `test-mxint8-cuda`).
- Validation on Qwen3.5-0.8B and SmolLM3-3B: targeted `ctest` 6/6 passed; 19-prompt parity `17/19` and `16/19`; `320/320` and `326/326` tensor payload bytes matched legacy Q8R; controlled paired prefill/decode comparisons showed no statistically significant regression.

### Compatibility

- Existing RQ tensor/file-type IDs are unchanged. New IDs: `GGML_TYPE_RQ8 = 153`, `LLAMA_FTYPE_MOSTLY_RQ8 = 149`.
- Standard upstream `llama.cpp` cannot load RQ8 tensors; use this fork.
- Upstream base remains `4066b9d40`.

## [rq-v1.2.0] - 2026-12-18

### Added

- CPU MXFP4 MoE prefill optimization: batch routed `MUL_MAT_ID` rows through the existing repacked MXFP4 8x8 GEMM path, reusing decoded expert weights across four activation rows. This is a drop-in CPU performance improvement; GGUF formats and RQ tensor/file-type IDs are unchanged.
- Updated runtime version line to `rq-v1.2.0`.
- CPU-only validation on NemoChonk-Nano-95B-A7B: `test-backend-ops` MXFP4 `MUL_MAT_ID` 99/99 passed, deterministic output parity was identical, and `p512` improved from 39.93 to 43.17 tok/s (+8.09%).

### Compatibility

- Upstream base remains `4066b9d40`; existing RQ tensor and file-type IDs are unchanged.
- The optimization is confined to the CPU repacked MXFP4 `MUL_MAT_ID` path; GPU/hybrid behavior is unchanged.

## [rq-v1.1.0] - 2026-12-18

### Added

- NemoChonk (Mistral 5 Nano, 95B-A7B) model support, imported from upstream PR #35025, including conversion, architecture/runtime registration, chat template, and mtmd support.
- Updated runtime version line to `rq-v1.1.0`.

### Compatibility

- Upstream base remains `4066b9d40`; existing RQ tensor and file-type IDs are unchanged.

## [rq-v1.0.0] - Unreleased

### Added

- Rotated quantization formats: `RQ2`, `RQ3`, `RQ4`, `RQFP4`, and tensor-level `RQ3P16`.
- One-command presets: `RQ3P16_K_L` (`file_type = 148`) and `RQFP4_K_XL` (`file_type = 150`).
- Native CUDA paths for the shipped formats: MMVQ decode, `mmq-few` for small batches, and MMQ prefill; no dequant+cuBLAS fallback for the supported dense cases.
- `rq-version` line in the runtime build info:
  - `rq-version: rq-v1.0.0 (upstream base 4066b9d40)`
  - Upstream `version`, build number, commit, compiler, and target lines remain unchanged.
- Lean landing-page README plus focused `docs/rq-formats-and-recipes.md` and `docs/rq-benchmarks.md`.
- `CHANGELOG.md` and the `rq-v*` release/version policy.

### Compatibility

- Upstream base: **`4066b9d40`** (latest upstream `llama.cpp` commit merged into this tree).
- Existing enum IDs are immutable for minor/patch releases:
  - `GGML_TYPE_RQ4 = 47`
  - `GGML_TYPE_RQ3 = 48`
  - `GGML_TYPE_RQ2 = 49`
  - `GGML_TYPE_RQFP4 = 50`
  - `GGML_TYPE_RQ3P16 = 148`
  - `LLAMA_FTYPE_MOSTLY_RQFP4_K_XL = 150`
- `GGML_TYPE_*` and `LLAMA_FTYPE_MOSTLY_*` are separate namespaces; the small numeric overlaps are historical.
- GGUFs produced by `rq-v1.0.0` require an RQ-enabled build. Standard upstream `llama.cpp` cannot load these tensor/file types.

### Known issues and notes

- `RQ2`/`RQ3`/`RQ4`/`RQFP4` ignore `--imatrix`; the flag warns, and only non-RQ tensors in a mixed recipe honor it.
- `RQFP4_K_XL` is a dense-27B 24 GB recipe. It does not fit Qwen4-35B-A3B at 32K with MTP and CPU PLE; the verified 35B recipe is the `RQ4_K_L`-style M1 core with PLE in RAM.
- Published CUDA binaries are architecture-specific; the validated RTX 4090 build uses `sm_89`.
- The Phase 14B strict gate did not clear `RQFP4_K_XL` on `-b 8` p99 (+2.3% vs `RQ4_K_L`) or b8 PPL (+0.48%); b512 tails passed. The recipe was approved for the 24 GB quality/size tradeoff.
- Release binaries are attached to `rq-v*` GitHub Releases; no binaries are committed to the Git tree.
