# 2026-04 Pre Micro/Macro Refactor Archive

This archive keeps an earlier batch of exploratory kernel-shape experiments that were run before the GEMM study was reorganized around a clearer `micro-kernel -> macro-kernel -> real workload path` structure.

These experiments are retained because they remain useful in a paper or report as preliminary evidence for two points: first, parameter tuning is necessary; second, the tuning problem is structurally more complex than a single benchmark can reveal.

The archived scripts in this directory cover three related lines of work: pure micro-kernel shape comparisons, full AVX2 GEMM comparisons with a fixed KC sweep, and real-shape NN fast-path comparisons on the current AVX2 path.

Taken together, these exploratory results show that different kernel shapes and blocking choices can lead to materially different performance outcomes, and that conclusions drawn at one layer do not automatically transfer to another. In particular, behavior observed in isolated micro-kernel tests does not necessarily match behavior in the full GEMM path, and behavior observed in a fixed synthetic setup does not automatically extend to real workload shapes.

One of the main reasons to retain this archive is that it already makes the effect of several parameters visible, even if it does not yet characterize them in a complete or final way.

In the pure micro-kernel experiments, the role of kernel shape is already clearly exposed. Changing shapes such as `avx2_8x8`, `avx2_4x16`, or `avx512_8x16` changes not only raw throughput but also low-level diagnostic behavior such as cycles per FLOP and cache-related counters. This means the choice of micro-kernel shape is not cosmetic: it directly affects the efficiency of the innermost compute kernel and therefore deserves explicit tuning rather than being treated as an implementation detail.

In the full AVX2 GEMM experiments with a fixed `KC` sweep, the effect of blocking-related choices also becomes visible. Even though those experiments did not yet explore the full joint space of `kc`, `mc`, and `nc`, they already show that changing `KC` can alter both achieved performance and the relative standing of candidate kernels. This is important because it demonstrates that conclusions about a kernel cannot be separated cleanly from the surrounding blocked GEMM context. In other words, kernel quality and blocking quality are not independent in practice.

In the real-shape NN fast-path experiments, the archive further shows that conclusions reached in synthetic or controlled setups do not automatically survive contact with real workload structure. Real matrix shapes, call patterns, and path eligibility constraints all matter. The experiments therefore make visible another parameter-like dimension of the problem: not only numerical blocking parameters, but also the structure of the workload itself influences which kernel choices are meaningful.

For a paper, this is a useful methodological point. The archive already demonstrates that different classes of parameters act at different layers:

- micro-kernel shape affects the innermost compute behavior;
- blocking choices such as `KC` affect the behavior of the larger GEMM path;
- workload structure affects whether those lower-level conclusions remain relevant in practice.

What these archived results do not yet provide is a complete mapping from each parameter to its optimal value across all relevant scenarios. They show that the parameters matter and that their effects are observable, but they do not yet provide a final rule of the form "this shape is always best" or "this blocking choice is globally optimal."

This distinction matters. In a rigorous write-up, these experiments are best used to support claims about the necessity of tuning, the layered nature of the problem, and the complexity of transferring conclusions across levels. They should not be used as the sole basis for a final tuning prescription.

For that reason, these experiments should not be presented as the final basis for choosing the best micro-kernel shape or the final blocking parameters. Their role is narrower and more defensible: they motivate the need for a more systematic experimental structure and provide historical context for why the later study was reorganized.

In a paper, this archive is best cited as exploratory evidence or pilot experimentation. It can support claims such as:

- kernel-shape selection has a measurable performance impact;
- tuning cannot be reduced to a single local benchmark;
- the effects of important parameters are already observable in preliminary experiments;
- different parameters exert their influence at different layers of the implementation;
- evidence must be separated across micro-kernel, macro-kernel, and real workload layers.

It should not be used to claim that a given shape is universally optimal, or that the final tuning space has already been exhaustively characterized.

The corresponding outputs were moved to `output/ExperienceGEMM/archive/2026-04-pre-micro-macro-refactor/`.

This archive is therefore kept for traceability, historical reference, and methodological motivation, while the next round of experiments is expected to provide the main evidence base for kernel and blocking decisions.
