# Changelog

All notable changes to the RQ fork are documented here. This project uses independent fork SemVer tags (`rq-vMAJOR.MINOR.PATCH`); the upstream `LLAMA_VERSION` remains separate.

## [rq-v1.7.0] - 2026-12-30

### Added

- **`llama-imatrix` full-`K` Hessian collector (`tools/imatrix/rq_fullk.h`, `imatrix.cpp`, `tools/imatrix/CMakeLists.txt`):**
  - Added `--rq-fullk-out DIR` and `--rq-fullk-targets FILE` (plus `RQ_FULLK_OUT` / `RQ_FULLK_TARGETS` environment fallbacks) to collect exact FP32 `H = X^T X` Gram matrices into `<tensor>.f32` and `metadata.tsv` using CUDA/cuBLAS (`cublasSgemm`, accumulated across chunks).
  - When `--rq-fullk-out` is not supplied, the existing imatrix path is byte-identical and pays no extra collection cost.
  - Fixed `filter_tensor_name()` to strip arbitrary backend/offload prefixes and suffixes (`CUDA0#blk...`, `s3#CUDA0#blk...#0`) instead of assuming a single prefix.
- **Unified offline Col-1 full-`K` LDLQ package (`tools/rq-ldlq/`):**
  - Added `rq_series_codec.py` (7/7 RQ formats: `RQ2`, `RQ3`, `RQ3P16`, `RQ4`, `RQFP4`, `RQ6`, `RQ8`), `rq_multi_codec.py` (legacy helpers and GGUF patch/parity), `blockfit_series.cpp` (`rq_blockfit` shared library reproducing reference `make_qkx2` / `make_qx` and series scale fitters), and `col_ldlq_rq.py` (GPU/CPU fallback, lazy-128 bit-exact Col-1 LDLQ, `col_plain` / `col_intra_act` / `col_global_act`, per-format damping, `--d-refit-sweeps`, `--fast-patch`, `--auto-aliases`, `--proxy-stats`, mandatory parity verification).
  - Added `test_rq_ldlq_unit.py` (codec round-trip, C/Python dequant parity, identity parity, lazy vs pure equality, `d_refit` monotonicity across all 7 formats) and `tools/rq-ldlq/README.md`.
  - Added `add_subdirectory(rq-ldlq)` to `tools/CMakeLists.txt` so `librq_blockfit.so` builds automatically into `build*/bin/`.
- **Release documentation:** README and `docs/rq-formats-and-recipes.md` now document the `tools/rq-ldlq` workflow; bumped the `rq-v1.7.0` version string in `common/rq-version.h` and version examples.

### Validation

- `ctest -R 'test-rq|test-quantize-fns'`: **10/10 PASS**; CUDA (`sm_89`) build of `llama-quantize`, `llama-imatrix`, `llama-perplexity`, `llama-completion`, `llama-server`, and `rq_blockfit` succeeded.
- `llama-server --version`: `rq-version: rq-v1.7.0 (upstream base 055a5ff6d)`.
- `tools/rq-ldlq/test_rq_ldlq_unit.py`: **7/7 PASS** on `Qwen3.5-0.8B-BF16.gguf` (all 7 RQ formats; 0 codec/identity/lazy-pure/d_refit failures).
- End-to-end `Qwen3.5-0.8B` `RQ3_K_L` smoke: `llama-quantize` -> 32-chunk `llama-imatrix --rq-fullk-out` -> `col_ldlq_rq.py --fast-patch` -> `llama-perplexity` confirmed parity PASS, ~30%+ mean KLD reduction, and unchanged no-flag imatrix behavior (no full-`K` files produced without `--rq-fullk-out`).
- Verified offline Col-1 Full-K LDLQ results vs zero-imatrix RTN bases (negative = better):
  - `Qwen3.5-0.8B` all 8 presets: mean KLD **-68.8%** (`RQ2_K_L`), **-47.1%** (`RQ3_K_L`), **-43.2%** (`RQ3P16_K_L`), **-38.3%** (`RQ4_K_L`), **-45.2%** (`RQFP4`), **-31.2%** (`RQFP4_K_XL`), **-47.4%** (`RQ6_K_L`), **-38.7%** (`RQ8`).
  - `SmolLM3-3B`: `RQ2_K_L` **-27.1%** main / **-31.3%** held-out; `RQ3_K_L` **-16.7%** main / **-12.8%** held-out (score/tail gates pass).
  - `Bilge-gemma3-27B` `RQ3_K_L` (310 targets, shared `K=5376` Hessians + `auto_aliases`): **-51.2%** main mean KLD, **-56.9% / -56.6%** held-out `b8/b512` mean KLD, 0 lost prompts, 0 red tails, **~0%** GPU/hybrid speed parity.
  - Format/layout/runtime kernels are unchanged; file size is byte-equal to the base GGUF.

## [rq-v1.6.5] - 2026-12-26

### Added & Changed

- **CPU-side MoE weighted-sum reduction & fused AVX2+FMA reduction (`src/llama-graph.cpp`, `ggml/src/ggml-cpu/ggml-cpu.c`):**
  - Pinned `ffn_moe_weighted` (`MUL`) and `(k-1)` `ADD` reduction nodes to CPU when routed `down_exps` executes on CPU without `op_offload`, reducing PCIe H2D transfer by **8×** (`Qwen4-35B-A3B m20` `n=512`: `640 MB → 80 MB`) with safe plain-CPU `buft->device == NULL` and GPU-bias guards.
  - Added single-pass 64 B-aligned parallel AVX2+FMA `ggml_compute_forward_moe_weighted_sum_fused` via `ggml_cpu_try_fuse_ops`, eliminating 7 barriers and intermediate DDR traffic with **0-ULP bit-exact parity** against GPU `moe-weighted-reduction.cu` (`fmaf`).
- **Fused CPU `CPU_REPACK` `MUL_MAT_ID(gate) + MUL_MAT_ID(up) + SWIGLU_SPLIT` (`traits.h/.cpp`, `repack.cpp`, `rq-repack.h`, `rq-repack-kernels.cpp`):**
  - Fused gate+up+SwiGLU for all 5 `act32` `CPU_REPACK` RQ types (`RQ2/RQ3/RQ4/RQ3P16/RQFP4`) with single `act32` quantization, single `ids` grouping, 5→2 barriers, zero intermediate DRAM traffic, single-pass `gemv_pair` (`rq_kernel_avx2_m1_pair`) for `M=1` decode, and `SUB_MAX=16` L1d-hot tiling for `M>=2` (**0-ULP bit-exact**).
- **Concurrent GPU `Shared Expert` ‖ CPU `Routed Experts` overlap (`ggml.h`, `ggml-backend.cpp`, `llama-graph.h/.cpp`, `qwen4exp.cpp`, `qwen35moe.cpp`, `qwen3next.cpp`, `qwen2moe.cpp`, `deepseek2.cpp`):**
  - Added `GGML_TENSOR_FLAG_SPLIT_BEFORE` and optional `build_shexp` scheduling inside `build_moe_ffn` so CPU-offloaded MoE layers launch GPU `shexp` asynchronously immediately after `router` while CPU runs routed experts in parallel. Full-GPU layers keep original ordering (**0 extra splits**).
- **`llama_moe_cache` host-buffer fix & fast pure-FP32 AVX2+FMA non-repack `RQ4` (`llama-model-loader.cpp`, `quants.h`, `rq-repack-pack.cpp`, `rq-repack-kernels.cpp`, `ggml-cpu.c`):**
  - Fixed `use_mmap && rq_keep_host` (`--moe-cache-mib` / `LLAMA_RQ_KEEP_HOST=1`) to select plain `CPU` instead of `CPU_REPACK` so `llama_moe_cache` activates cleanly on `RQ4` models without changing default `--repack` / `-lm auto` behavior.
  - Added register-only AVX2 WHT-32 FP32 activation rotation (`ggml_rq4_rotate_f32_row`) and AVX2+FMA raw `block_rq4` dot kernel (`ggml_vec_dot_rq4_rot_f32`) with 8-block zero-false-sharing parallelization (**5×–11×** speedup on `--no-repack` / `mmap` / host-miss paths with pure FP32 accuracy).
- **`--target-bpw` / `--target-size` / `--dkl-probe` full RQ integration & bug fixes (`src/llama-quant.cpp`):**
  - Added all 7 RQ types (`RQ2`, `RQ3`, `RQ3P16`, `RQ4`, `RQFP4`, `RQ6`, `RQ8`) to the `--target-bpw` selection pool, bumped `BPW_STATE_MAGIC` (`BPW-V3`) and `PROBE_STATE_MAGIC` (`DKL-V2`), added RQ to `family_rank`, and fixed `--dkl-probe` scale calibration when `Q2_K` is excluded via `--target-exclude` (enabling pure-RQ `--dkl-probe` + `--target-bpw`).
  - Moved `rq.signs.*` GGUF metadata writing after `target_bpw_type()` so `--target-bpw`/`--target-size` always bakes effective RQ sign masks into output GGUFs.
  - Fixed literal `0x00` NUL byte in `pattern[32] = '\0';`.

### Validation

- `ctest -R 'test-rq|test-quantize-fns'`: **10/10 PASS** (including new `test_step7_fusion_parity` 10/10 0-ULP bit-exact + `moe_weighted_sum` FMA parity; strict `test-rq4-cuda` PASS; `t=1 == t=16` deterministic).
- **Cumulative `Qwen4-35B-A3B RQ4_K_L` vs `rq-v1.6.4` (real-prompt A-B-B-A, 2 modes, MTP OFF):**
  - **Quality (`--n-cpu-moe 20`):** 9-cell KLD/PPL (`EN/TR/OOD × b8,b16,b512`) **`+0.000000` dKLD (0-ULP bit-exact)**, 19-prompt **`14/19`**, `ag_fail = 0`, 100% `exact_text_match = 1`.
  - **GPU-only (`--n-cpu-moe 0 -c 2048`):** long **`+2.29% pp` / `-0.27% tg`**, short **`+1.69% pp` / `+1.09% tg`**.
  - **Hybrid (`--n-cpu-moe 20`, 3×ABBA):** long **`+6.48% pp` / `+4.58% tg`** (med `+6.19% / +4.86%`), short **`+0.55% pp` / `+6.51% tg`**, `-b 16 -ub 16` **`+6.75% pp` / `+7.80% tg`** (med `+7.31% / +10.07%`).
  - **Non-repack `RQ4` (`--no-repack`):** `Qwen4 m20` **`7.34× pp / 5.81× tg`** (`9.2 → 53.6`, peak `62.4 tok/s`); `Qwen3.5-0.8B` **`7.70× / 3.01×`**; `SmolLM3-3B` **`11.17× / 6.90×`**.
  - **Optional `--moe-cache-mib 2048` (`Qwen4 m20`, `-lm auto`):** decode **`+8.95%`** long / **`+13.33%`** short (peak **`86.2 tok/s`**).
- **`--dkl-probe` + `--target-bpw` RQ (iso-BPW vs stock `RQ4_K_L`, held-out calibration):**
  - `Qwen3.5-0.8B` (`5.0955 BPW`): pure-RQ **`-40.1%` avgKLD**, mixed K+RQ **`-52.8%` avgKLD**, `16/19`, `ag_fail = 0`, `rq.signs.*` verified.
  - `SmolLM3-3B` (`5.1201 BPW`): pure-RQ **`-34.41%` avgKLD** (`19P 14→17`), mixed K+RQ **`-52.56%` avgKLD** (`19P 14→16`, hybrid `pp 5.2× / tg +13.3%`), `ag_fail = 0`.
  - `Qwen4-35B-A3B-BF16` (912 tensors): pure-RQ `--target-bpw 4.80 --dry-run` PASS (`4.8000 BPW`).

## [rq-v1.6.4] - 2026-12-26

### Changed

- **Compact per-type `CPU_REPACK` tile layouts (`rq-repack.h`, `rq-repack-pack.cpp`):**
  - Replaced the shared 1184 B `block_rq234x8` tile with 32 B-aligned compact per-type structs: `block_rq2x8` (**672 B, `-43.2%`**), `block_rq3x8` (**928 B, `-21.6%`**), `block_rq3p16x8` (**1056 B, `-19.5%`** vs 1312 B), `block_rq4x8` (1184 B dual-chunk `qnib32`), and `block_rqfp4x8` (320 B `qnib32`).
  - Precomputed `act32::bsum_half[2]` and `act32::bsum_full` in-place (preserving 88 B block size).
- **Zero-hot-spill AVX2/VNNI `CPU_REPACK` kernels & zero-copy MoE `gemm_ptrs` (`rq-repack-kernels.cpp`):**
  - Rewrote AVX2/AVX-VNNI kernels for all 5 compact layouts (`rq_kernel_avx2_tile<K, M>`) plus 16-row 2-tile `M=1` decode (`rq_kernel_avx2_m1_x2<K>`), moving `d`/`dmin` loads to epilogue (**`0` YMM spills inside all `vpdpbusd` hot loops** across `M=1..4`), with `Y_BLOCK=64` L1/L2 blocking, `_mm_prefetch`, and zero-copy pointer-array `gemm_ptrs` (eliminating `act4`/`out4` `memcpy` in MoE `MUL_MAT_ID`).
  - Preserved exact original FP32 `add/mul/sub` epilogue arithmetic for **0-ULP bit-exact parity** with `rq-v1.6.3`.
- **Fused register-only AVX2 WHT-32 & lock-free `act32` activation cache (`rq-repack-pack.cpp`, `repack.cpp`, `quants.c`, `ggml-cpu.cpp`):**
  - Added zero-stack-bounce AVX2 WHT-32 quantizers for `act32` (`quantize_act32_block_fused_avx2`), `RQ8` (`quantize_row_q8_0_rot`), and register-resident dynamic signs for `RQ6` (`quantize_row_q8_K_rq6_rot`, plus 3× `_mm_hadd_epi16` `bsums` reduction).
  - Added generation-keyed thread-local `g_rq_act32_cache` (4 MiB/thread cap; also bumped in `ggml_backend_cpu_graph_plan_compute`) and 8-block-aligned (`704 B = 11×64 B` cache lines, zero false-sharing, P-core-first) parallel decode activation quantization.
- **Hybrid P/E-core 2D dynamic work-stealing (`repack.cpp`, `tiled.cpp`, `tiled.h`, `ggml-cpu.c`):**
  - Enabled unconditional 2D dynamic `(cur_a, ir1, row_start, row_count, m_eff)` work-stealing for all `is_rq_repack` `MUL_MAT_ID` calls (including decode `ne12 == 1`), `min_chunk_size >= 16` (`2*NB_COLS`) on `MUL_MAT` so 2-tile decode fires on small matrices too, and per-expert atomic dynamic work-stealing in `RQ6` MoE prefill (`tiled.cpp`).
- **Bit-exact `Q8_0`/`RQ8` AVX2+VNNI `4×1` & `2×4` micro-kernels (`quants.h`, `arch/x86/quants.c`, `ggml-cpu.c`):**
  - Integrated zero-spill `ggml_vec_dot_q8_0_q8_0_4x1` and `2x4` into dynamic-chunk `mul_mat_one_chunk` and `mul_mat_id_one_chunk`.

### Validation

- `ctest -R 'test-rq|test-quantize-fns'`: **10/10 PASS** (including new `test_step6_cache_and_2d_dynamic` verifying 2-pass stale-cache protection and 16-thread 2D dynamic MoE `id=-1` handling).
- Verified with real-prompt A-B-B-A `llama-completion`, full KLD/PPL, and 19-prompt + anti-garbage (`ag_fail = 0`) across **15 models** (`Qwen3.5-0.8B` & `SmolLM3-3B` × all 7 RQ types + `Qwen4-35B-A3B` MoE `RQ4_K_L`, GPU-only & half-GPU/half-CPU+RAM, MTP OFF):
  - **Quality:** **15/15 models `+0.000000` dKLD (0-ULP bit-exact)**, `ag_fail = 0`, 100% `exact_text_match = 1`.
  - **`CPU_REPACK` RAM:** `RQ2` `-40%..-42%`, `RQ3`/`RQ3P16` `-6.4%..-7.7%` (`-21.6%/-19.5%` on RQ3 tensors), `RQ4`/`RQFP4` `0.0%`.
  - **Hybrid real-prompt speed:** `SmolLM3-3B` `RQ4 +34.2% pp / +4.0% tg`, `RQ2 +23.0% / +16.8%`, `RQ3P16 +22.1% / +11.9%`, `RQ3 +21.8% / +10.8%`, `RQFP4 +21.0% / +3.5%`; `Qwen3.5-0.8B` `RQ4 +16.6% / +7.0%`, `RQ3 +20.2% / +9.2%`, `RQ3P16 +7.9% / +34.3%`, `RQ2 +14.6% / +13.6%`; `Qwen4-35B-A3B` (`--n-cpu-moe 20`, 3×ABBA) long **`+17.50% pp / +9.98% tg`**, short med **`+3.01% pp / +8.55% tg`**, `-b 16` **`+15.41% pp / +9.18% tg`**, GPU-only **`+8.82% pp / +7.10% tg`**.

## [rq-v1.6.3] - 2026-12-25

### Fixed

- **`RQ8` `mmq-few` dispatch guard (`mmq-few.cu`):** Added missing `GGML_TYPE_RQ8` exemption in `ggml_cuda_should_use_mmq_few` (`min_ncols = 9`, preserving fused `n <= 8` MMVQ while enabling `n = 9..24` dense and MoE `MUL_MAT_ID` `mmq-few`).

### Changed

- **CUDA MMVQ & `mmq-few` micro-kernels (`vecdotq.cuh`, `mmq-few.cu`):**
  - Added zero-carry `IMAD/LOP3` 2/3-bit unpack helpers (`rq2_unpack4_u32`, `rq3_unpack4_i32`), 5-op `__byte_perm` `rqfp4_expand_nibbles`, and 16B-header `rq_unpack_scale_min_hdr`.
  - Optimized `vec_dot_nvfp4_q8_1<true>` (`RQFP4`: 8B-aligned `2×LDG.64`, single `int32 sumi`, single scale/activation load; `REG: 54→43` for `ncols=1`), `vec_dot_rq4_q8_1_rot` (Option A `LDG.128` + single `ds_act`; Option B dual-nibble rejected via ablation), `vec_dot_rq3_q8_1_rot`, `vec_dot_rq3p16_q8_1_rot`, and `vec_dot_rq2_q8_1_rot`.
- **MMQ tile loaders & Phase 2 double-buffered `cp.async` (`mmq-load-tiles.cuh`, `mmq.cuh`, `mmq-config.cuh`):**
  - Zero-stack-spill register bitwise scale unpack + FP16-magic `STS.128` for `Q4_K`/`RQ4`/`RQ3`/`RQ2` (`STACK: 16→0` across all 27 `type12` MMQ kernels; fused `J=128` `REG: 255→226`, `STACK: 72→0`).
  - Vectorized, bank-conflict-free MMA tile loaders: `Q4_K`/`RQ4` 4-row/warp `LDG.128 + 2×STS.128`; `RQ3`/`RQ2` linear 16-lane `STS.128`; `RQFP4` 32-lane `STS.64` + `Q8_1` SRAM layout (`-4 KiB` SMEM/CTA); `RQ3P16` bit-exact `__vminu4/__vmaxu4` `amax_s` + 8-entry `__byte_perm` LUT + `STS.128`.
  - Phase 2 double-buffered `tile_y[2]` `cp_async_cg_16` on Ampere+ MMA overlapping Half-0 with `load_tiles(x)` and Half-1 with `vec_dot(0)` (`4→3` `__syncthreads()` per K-step, 0 extra VRAM).
- **MoE `MUL_MAT_ID` `mmq-few` (`9 <= n <= 24`, `quantize.{cuh,cu}`, `mmq-few.cu`):**
  - Enabled MoE `MUL_MAT_ID` `mmq-few` (e.g., `ffn_down_exps`, `ksplit=false`, 64 rows/block) for all 7 native RQ types with warp-uniform WHT-32 + `inv_sqrt32` scale folding in both hash and bitmask quantizer kernels.

### Validation

- `ctest -R 'test-rq|test-quantize-fns'`: **10/10 PASS**; `test-rq-sync-cuda` expanded to **106/106 PASS** (both fusion ON and OFF, adding MoE `MUL_MAT_ID` `mmq-few` `k=512/2048`, `n=9/16/24`, `id=-1` skipped-slot zeroing, and `nentries=1280` non-hash bitmask coverage).
- Verified with real-prompt A-B-B-A `llama-completion`, full KLD/PPL, and 19-prompt + anti-garbage (`ag_fail = 0`) across 14 small models (`Qwen3.5-0.8B` & `SmolLM3-3B` × all 7 RQ types: 14/14 bit-exact `b512` KLD; `SmolLM3-3B` GPU decode `RQ2 +12.7%`, `RQ3 +11.4%`, `RQ3P16 +9.6%`, `RQFP4 +4.7%`, `RQ4 +3.4%`, prefill `RQ2 +10.4%`, `RQ3 +5.7%`, `RQ6 +3.5%`, `RQ4 +3.4%`) and `Qwen4-35B-A3B` MoE (`RQ4_K_L`, 0.00 MiB VRAM parity, bit-exact `b512` KLD, improved `b8/b16` KLD, GPU `-b 16` `+3.87%` pp / `+2.53%` tg, hybrid `m20` `-b 16` `+2.65%` pp, GPU long prompt `+7.40%` pp).

## [rq-v1.6.2] - 2026-12-25

### Fixed

- **Hybrid `RQ8` / `MXFP8` CUDA Graph use-after-free (`ggml-cuda.cu`):** Rejected `GGML_BACKEND_BUFFER_USAGE_COMPUTE` tensors in `ggml_cuda_mxfp8_f16_eligible`, preventing temporary `op_offload` compute copies from entering the FP16 shadow cache and crashing on `cuGraphLaunch` replay (`compute-sanitizer --tool memcheck`: 0 errors; `Qwen3.5-0.8B RQ8` hybrid `-ngl 12` fixed).

### Changed

- **Generalized CUDA activation prep & caches across all 7 native RQ types (Step 4):**
  - Unified `rq_prep_act_kernel<NEED_SUM>` with uniform `uint32_t sign_mask` XOR, `inv_sqrt32` folded into block scale `d`, single `127/amax` reciprocal, and SM80+ `__reduce_{max,add}_sync`; delegated `rq{4,3,2}-prep.cu` to the shared kernel and skipped redundant `cudaMemcpyToSymbol` when signs match compiled golden masks.
  - Extended generation-keyed `rq_prep_cache` (MMVQ) and `rq_mmq_cache` (dense MMQ, MoE `MUL_MAT_ID` MMQ, dense `mmq-few`) to `RQ2`, `RQ3`, `RQ3P16`, `RQ4`, `RQFP4`, `RQ6`, and `RQ8` (`curr_stream_no == 0`, `src_tensor + src_data` guarded).
- **MMQ Gate+Up+GLU fusion & producer `q8_1` scratch fusion for all RQ types:**
  - Enabled fused MMQ Gate+Up+GLU for all 7 native RQ types (dense + MoE `MUL_MAT_ID`).
  - Generalized `RMSNorm -> MUL` and `FlashAttn` (`combine_results` + `stream_k_fixup_uniform`) rotated `q8_1` scratch emission to all 7 RQ types with batch-independent scratch sizing.
- **Zero-register-overhead `MMVQ_FUSION_BIAS` (`mmvq.cu`):** Enabled lightweight `MUL_MAT + ADD` (`ncols_dst == 1`) epilog fusion for all RQ types while keeping full Gate+Up+GLU MMVQ fusion disabled and uncompiled for non-RQ6 RQ types (preserving Phase 6C register budgets).

### Validation

- `ctest -R 'test-rq|test-quantize-fns'`: **10/10 PASS** (`test-rq-sync-cuda` expanded to **77/77** CPU-vs-CUDA parity cases across all 7 RQ types covering dense GLU, Norm+QKV+Bias 2-pass stale-hit, and MoE `MUL_MAT_ID` Gate+Up+SwiGLU with fusion both ON and OFF, `NMSE 3.9e-15..2.7e-6`).
- Verified across 3 execution modes (GPU-only, CPU+RAM-only, half GPU + half CPU+RAM, MTP off) on `Qwen3.5-0.8B` & `SmolLM3-3B` (`RQ3_K_L / RQ4_K_L / RQ6_K_L / RQ8`, 8/8 gate PASS; GPU gains: `RQ8` +8%..+20% pp / +7.6%..+14.4% tg, `RQ4_K_L` +7%..+11% pp / +3.5%..+7.8% tg, `RQ3_K_L` +6.4%..+10.3% tg, `SmolLM3 RQ6_K_L` +4.5%..+12% pp / +3.6% tg; 0 anti-garbage failures) and `Qwen4-35B-A3B` MoE (`RQ4_K_L`, exact 0.00 MiB VRAM parity, lossless quality/speed parity across all 3 modes).

## [rq-v1.6.1] - 2026-12-25

### Fixed

- **CPU/CUDA safety & correctness (Step 1):** Fixed 32-byte alignment UB on `amax_l` in `quantize_row_q8_K_rq6_rot` and removed dead AVX2 branch; moved 24 MiB RQ6 CUDA activation caches to lazy allocation with `ctx.curr_stream_no == 0` guard; made `quantize_rq_sign_mask` per-slot lazy and avoided spurious RQ4 sign init on RQ6 MoE scatter; restored `b <= MMVQ_MAX_BATCH_SIZE` (`<= 8`) norm scratch path.
- **Hybrid MoE `--load-mode none` auto `CPU_REPACK` (Step 2):** Prevented `CUDA_Host` from preempting `CPU_REPACK` for `RQ2/RQ3/RQ3P16/RQ4/RQFP4` when `--no-host` is omitted (`7.35×` decode speedup and `3×` faster load on Qwen4-35B-A3B `m20` hybrid), while automatically preserving pinned `CUDA_Host` when `--moe-cache-mib` / `--moe-cache-fit` or `LLAMA_RQ_KEEP_HOST=1` is active.
- **`RQ3P16` MMA scale precision (Step 3):** Replaced power-of-two `d_q8` in `ggml_cuda_mmq_load_tiles_rq3p16` with full `[-127, 127]` range (`amax_b / 127`), reducing MMQ NMSE by ~5× (`8.00e-6 -> 1.67e-6`).

### Changed

- **Few-row MMQ `n <= 24` & `RQ6` (`n >= 9`) (Step 2):** Lifted stale `ncols > 8` restriction for dense RQ types (`+11.4%..+21.8%` `pp16/pp24` on SmolLM3-3B) and enabled `RQ6` `mmq-few` at `min_ncols = 9` (preserving fused `MMVQ + rq6_prep_cache` for `n <= 8`); unified `quantize_mmq_few_q8_1` sign application via bitmask XOR.
- **`RQ6` WHT-32 quantizer quality (Step 3):** Switched `quantize_row_rq6_ref` from `rmse_type = 1` (`w = x^2`) to `rmse_type = 4` (`w = sqrt(|x|)`) with safe `[-128, 127]` scale clamping and zero-subblock guard (`0` extra BPW, ~10% faster quantize). On Qwen4-35B-A3B `M1-RQ6` (`m20` hybrid), EN `b512` max KLD dropped `6.62 -> 1.04` (`-84.4%`), mean KLD `-36.6%`, TR `-8.2%..-11.2%`, and 19-prompt improved `14 -> 15/19`; SmolLM3-3B `RQ6_K_L` EN/TR/OOD max KLD dropped `-48.3% / -23.1% / -64.9%`.

### Validation

- `ctest -R 'test-rq|test-quantize-fns'`: **10/10 PASS** (`test-rq6-cuda` 21/21, `test-rq-sync-cuda` 28/28, `test-rq8-cuda` 12/12, `test-rq-repack-cpu` 0 failures).
- Verified across `Qwen3.5-0.8B`, `SmolLM3-3B`, and `Qwen4-35B-A3B` MoE (`--n-cpu-moe 20`, half GPU + half CPU+RAM, external BF16 PLE, MTP off) with 6-cell KLD, 19-prompt + anti-garbage (0 failures), and interleaved ABBA benchmarks.

## [rq-v1.6.0] - 2026-12-24

### Added

- Native RQ6 (`GGML_TYPE_RQ6 = 154`, `LLAMA_FTYPE_MOSTLY_RQ6_K_L = 151`): rotated WHT-32 signed-basis 6-bit quantization over Q6_K blocks (`210 B / 256`), with CPU/CUDA quantize/dequantize, MMVQ/MMQ, fused activation prep, GET_ROWS, and AVX-VNNI CPU repack support.
- README format table now documents RQ6.

### Changed

- RQ6 speed closure: compact 8-row raw Q6_K CPU repack, AVX2 SIMD activation rotation with vectorized amax/bsums, hybrid CPU_REPACK selection fix, decode-only norm/attention scratch fusion, and RQ6 MMQ activation cache plus fused gate/up+GLU prefill path.
- RQ6 validation: dense 0.8B/3B greedy outputs remain byte-identical to pre-fusion RQ6; paired CPU/GPU/hybrid prefill and decode speedups are positive across the measured modes.

### Validation

- `test-rq-repack-cpu`, `test-rq6-cuda`, and `test-quantize-fns`: 3/3 PASS; scalar fallback build remains valid.
- Qwen4-35B-A3B production M1 RQ6 vs matched Q6_K KLD (EN/TR/OOD, b512): RQ6 mean/p99/p99.9 KLD lower on all three corpora; OOD max is slightly higher; PPL is mixed (+0.09–1.37%).

### Compatibility

- Existing GGUF format and all existing RQ enum/file-type IDs are unchanged; new RQ6 IDs are isolated; upstream base remains `055a5ff6d`.

## [rq-v1.5.0] - 2026-12-23

### Added

- RQ-series CPU repack with AVX-VNNI kernels (`--repack` / `GGML_RQ_REPACK=1`), covering RQ2, RQ3, RQ4, RQ3P16, and RQFP4 with batched token paths and CPU/CUDA parity coverage.

### Changed

- RQ CPU_REPACK MoE prefill: flatten activation quantization across all token/slot rows, use dynamic threadpool work stealing for batched expert/token tasks, batch routed GEMM with M=1/2/3/4 tails, and reduce nibble-unpack instruction pressure.

### Fixed

- Match scalar `roundf()` half-away-from-zero semantics in AVX2 act32 quantization and keep FMA residual paths consistent between scalar and AVX2 implementations; add scalar/AVX2 parity coverage across all five RQ act32 formats.

### Validation

- CUDA RQ/quantize CTest suite: 8/8 passed; scalar x86-64 fallback: 2/2 passed with no `vpdpbusd`/FMA instructions emitted.
- Qwen4-35B-A3B RQ4_K_L CPU-MoE: 19-prompt suite preserves 16/19 with the same failed prompts; NemoChonk RQ8-MXFP4 hybrid greedy output is byte-identical to the previous patched release.
- Qwen4 KLD (6 cells): 5/6 unchanged; EN b8 changes only at two corrected activation half-boundaries (±0.49999997), with mean/max/PPL improving and p99.9 moving 2.913→3.125.

### Compatibility

- GGUF format, enum IDs, and file-type IDs are unchanged; upstream base remains `055a5ff6d`.

## [rq-v1.4.2] - 2026-12-20

### Fixed

- Merge preservation: restored the RQ auto-context clamp in `common/fit.cpp` and the eager `np.fromfile` local-tensor read in `gguf-py/gguf/utility.py` that the upstream merge had reverted; preserved tied-embedding `--output-tensor-type` precedence and legacy Q8R metadata/inverse-RHT handling in `llama-quantize` (`rq.q8_rot` is now removed for plain Q8_0 output, retained for copied legacy tensors, and mixed plain/legacy output is rejected).
- CUDA RQ/RQ8: reject Q8R/RQ fused-MMQ GLU/weight-scale paths instead of silently dropping fusion, harden the dense few-row MMQ guard for RQ8/legacy Q8R, apply inverse-RHT conversion for legacy Q8R cuBLAS fallbacks, make RQ `GET_ROWS` kernels grid-stride over all rows and remove non-uniform block barriers, and make per-TU RQ host sign initialization thread-safe. `test-rq-sync-cuda` now also covers native RQ8 gate/up+GLU graphs.
- CPU: accurate RQ `supports_op` classification for CPY/SET_ROWS/ADD/CLAMP, legacy Q8R inverse-RHT dequantization in generic dup/add/out-prod/token-embedding paths, and a CAS-safe legacy `ggml_rq_q8_rot_enabled()` initialization.
- Tooling: both converters cast reader alignment to Python `int` to avoid `uint32` overflow at 4 GiB; MXINT8 control output writes native F16 data and enum BF16 types so cross-endian GGUF inputs work. `--quant-stats` guards zero-signal rows and reports the true maximum absolute error.
- Tests: full CUDA CTest suite 87/87 and RQ label 10/10 re-run after fixes (including new native RQ8 GLU-sync coverage); fresh 0.8B EN/TR/OOD x b8/b512 KLD matrix matched the prior verified 24-cell matrix exactly; 19-prompt suite matched prior per-prompt results on all 76 runs; synthetic little/big-endian F16/BF16 converter control outputs passed.

### Compatibility

- Upstream base remains `055a5ff6d`; existing RQ tensor and file-type IDs are unchanged.

## [rq-v1.4.1] - 2026-12-20

### Fixed

- Thread-safe RQ sign-mask cache initialization and atomic access to the legacy `rq.q8_rot` flag; RQ3P16 now resolves the shared RQ3 sign slot through the sign API; RQFP4 validation checks both `d` and `dmin` FP16 fields.
- CUDA: RQ8/rotated-Q8_0 `MUL_MAT_ID` no longer takes a few-row MMQ path that bypasses activation rotation; the FP16-shadow path requires an FP32 destination; RQ/RQ8 matrices reject BF16 `src1` instead of asserting; RQ3P16 is now covered by the CPU/CUDA sync regression test.
- Quantizer: architecture precision floors now cover the RQ8/NVFP4/RQFP4/RQFP4_K_XL early returns; NVFP4 falls back to Q5_0 for non-block-64 shapes; legacy Q8R source tensors are dequantized with the inverse RHT during requantization; `--quant-stats` logs computed statistics.
- CPU backend: explicit unrotated Q8_0 activations are rejected for RQ8 weights; RQ `OUT_PROD` sources are supported; unsupported quantized-destination RQ copy/add combinations are rejected.
- Tooling: converters prefer in-tree `gguf-py`, preserve input rotation metadata and alignment/split rules, support F16 control output and CLI help for MXINT8, recognize all 149–152 fork tensor types (including endian byteswap), and validate tokenizer LFS fixtures. Qwen3MoE fused-tensor registration and the duplicate NemoChonk tensor entry from the merge were removed.
- Tests: full CUDA CTest suite passes 87/87 and the RQ label passes 10/10; targeted CPU tests and architecture checks pass. RQ3P16 sync coverage uses scale-aware max-error tolerance (1% of reference max) while keeping the NMSE bound.
- Documentation: corrected release-archive, upstream-version example, and `rq-v1.0.0` date wording.

### Compatibility

- Upstream base remains `055a5ff6d`; existing RQ tensor and file-type IDs are unchanged.

## [rq-v1.4.0] - 2026-12-19

### Changed

- Synced the fork with upstream `llama.cpp` `master` at `055a5ff6dc75d2d1bd8b98ea808ee3dac367a904` (2026-12-19), preserving the RQ format implementations, presets, hybrid CUDA dispatch, converter tooling, and tensor-selection paths.
- Updated the runtime fork identity to `rq-v1.4.0` (`RQ_UPSTREAM_BASE=055a5ff6d`).

### Compatibility

- Existing RQ tensor and file-type IDs are unchanged. Standard upstream `llama.cpp` still cannot load RQ tensor/file types.
- CUDA `ctest -L rq` passed 10/10 at release; end-to-end 0.8B RQ3P16_K_L CUDA PPL (`9.3178`) matched CPU (`9.3016`), and all shipped RQ presets loaded and ran in CUDA smoke tests. Full-suite and CPU validation plus follow-up fixes are recorded under `rq-v1.4.1`.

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

## [rq-v1.0.0] - 2026-12-12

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
- CUDA builds are architecture-specific; the validated RTX 4090 build uses `sm_89`.
- The Phase 14B strict gate did not clear `RQFP4_K_XL` on `-b 8` p99 (+2.3% vs `RQ4_K_L`) or b8 PPL (+0.48%); b512 tails passed. The recipe was approved for the 24 GB quality/size tradeoff.
- Release archives are not currently attached to `rq-v*` tags; build from source. No binaries are committed to the Git tree.
