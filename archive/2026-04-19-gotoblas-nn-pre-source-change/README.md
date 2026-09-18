# GotoBLAS NN Experiments Archive

This archive freezes the current GotoBLAS NN fast-path experiment bundle before further source changes.

Purpose:
- Preserve the experiment scripts, configs, and outputs that support the current tuning conclusions.
- Preserve a source snapshot of the implementation files that those experiments depended on.
- Preserve minimal repository metadata so the archive can be traced back to the original worktree state.

Contents:
- `experiment_bundle/`
  - `GOTOBLAS_NN_TEST_PLAN.md`
  - `scripts/ExperienceGEMM/gotoblas_nn_fast_path/`
    - `config/`
    - `bin/`
    - `output/`
  - `scripts/ExperienceGEMM/archive/2026-04-pre-micro-macro-refactor/`
    - earlier GotoBLAS experiment scripts and plots from the pre micro/macro refactor stage
- `source_snapshot/`
  - `src/gemm/GEMMGotoBLAS.cpp`
  - `src/gemm/matmul_dispatch.cpp`
  - `include/gemm/matmul_internal.hpp`
  - `src/layer.cpp`
  - `src/maths_ops.cpp`
  - `src/conv2d_layer.cpp`
  - `tests/test_gemm_gotoblas_driver.cpp`
  - `tests/test_gemm_microkernels.cpp`
- `metadata/`
  - `git_head.txt`
  - `git_status.txt`

Notes:
- This archive is a file snapshot, not a self-contained standalone build.
- `git_status.txt` records that the original worktree was dirty at archive time.
- If later source changes invalidate old experiment interpretations, use the files under `source_snapshot/` as the implementation reference for the archived outputs.
