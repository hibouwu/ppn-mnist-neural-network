# GotoBLAS NN 快路径测试计划

## 范围与目标

本计划只针对当前 `omp_gotoblas_avx2` 的 `NN` 快路径。

它不是整个项目 GEMM 的完整测试计划，也不试图给出全项目默认值、端到端训练性能、或所有后端上的统一调优结论。

当前计划只服务于三个目标：

- 证明当前 `NN` 快路径的测试对象和真实工作负载是一致的
- 在真实可达的 shape 上形成受控的离线调优结论
- 为后续 driver 演进提供最小但有效的回归保护

本计划明确不包含：

- `NT` 和 `TN` GEMM 路径
- oneDNN 卷积后端
- 端到端训练性能结论
- 面向所有工作负载的全局调优结论

## 核心假设

当前代码约束下，只有 `NN` matmul 会被路由到 `omp_gotoblas_avx2`。

代码依据：

- [matmul_dispatch.cpp](/home/jianyeshi/Note/ppn-mnist-neural-network/src/gemm/matmul_dispatch.cpp:158)
- [GEMMGotoBLAS.cpp](/home/jianyeshi/Note/ppn-mnist-neural-network/src/gemm/GEMMGotoBLAS.cpp:404)

由此得到当前实验的核心假设：

- FC forward 属于当前调优范围，因为它是 `NN`
- 参考实现卷积 `dX` 属于当前调优范围，因为它是 `NN`
- FC backward、参考实现卷积 forward、参考实现卷积 `dW` 不属于当前调优范围，因为它们分别落在 `NT` 或 `TN`
- oneDNN 卷积后端不进入本计划

这组假设决定了本计划为什么不是“通用 GEMM 调优”，而是“NN 快路径的路径忠实实验”。

真实工作负载和默认 shape 的事实源保留在代码、family 配置和已有 benchmark 输入中，不再在本文正文重复展开：

- 代码路径：[layer.cpp](/home/jianyeshi/Note/ppn-mnist-neural-network/src/layer.cpp:13), [maths_ops.cpp](/home/jianyeshi/Note/ppn-mnist-neural-network/src/maths_ops.cpp:544), [conv2d_layer.cpp](/home/jianyeshi/Note/ppn-mnist-neural-network/src/conv2d_layer.cpp:1075)
- 默认模型 shape：[main.cpp](/home/jianyeshi/Note/ppn-mnist-neural-network/src/main.cpp:360), [main.cpp](/home/jianyeshi/Note/ppn-mnist-neural-network/src/main.cpp:879), [main.cpp](/home/jianyeshi/Note/ppn-mnist-neural-network/src/main.cpp:910)
- family 定义与代表 shape：[gotoblas_nn_families.yaml](/home/jianyeshi/Note/ppn-mnist-neural-network/scripts/ExperienceGEMM/gotoblas_nn_fast_path/config/gotoblas_nn_families.yaml:1)

## 四层实验逻辑

本计划按四层组织。四层的作用不是重复测同一件事，而是依次排除四种不同类型的错误结论。

### 1. 可达性测试

这一层回答“这个 case 到底是不是当前快路径的实验对象”。

它要排除的错误结论是：

- 数学上看起来像 GEMM，但实际不会进入 `omp_gotoblas_avx2`
- 逻辑上属于真实工作负载，但会被其他后端绕开
- 把不属于 `NN` 路径的问题混入当前调优结论

这一层只负责范围忠实性，不负责性能优劣。

### 2. 问题族覆盖测试

这一层回答“当前第一版 family 划分是否足够代表真实可达 case”。

它要排除的错误结论是：

- 只在少数形状上调优，却把结果当作整个 family 的结论
- family 内 batch 点过窄，无法覆盖 `M` 增长带来的 block 数变化
- 把样本不足误写成“family 已稳定”

这一层的重点不是枚举所有 shape，而是确认每个 family 是否具备最低限度的代表性，并为后续 holdout 留出空间。

family 的详细定义、代表 shape 和归类规则保留在配置文件中，不再在正文逐项重写：

- [gotoblas_nn_families.yaml](/home/jianyeshi/Note/ppn-mnist-neural-network/scripts/ExperienceGEMM/gotoblas_nn_fast_path/config/gotoblas_nn_families.yaml:1)

### 3. 参数敏感性测试

这一层回答“哪些参数真的值得进入当前阶段的搜索空间，哪些不值得”。

它要排除的错误结论是：

- 看到局部最优点就误判为存在通用全局最优配置
- 在还没证明参数敏感性的情况下，直接进入高维全因子搜索
- family 内 shape 行为已经明显分裂，却继续扩大搜索维度而不是先修正分类

这一层的重点是建立一个分阶段、可收缩的搜索系统。搜索空间、预算、阶段参数冻结规则应以配置文件为事实源，而不是以正文为事实源：

- [gotoblas_nn_search_space.yaml](/home/jianyeshi/Note/ppn-mnist-neural-network/scripts/ExperienceGEMM/gotoblas_nn_fast_path/config/gotoblas_nn_search_space.yaml:1)

### 4. 回归测试

这一层回答“已有候选配置和当前 driver 行为，是否已经具备最小回归保护条件”。

它分成两部分：

- 语义回归：确认 `pack_Bc` 复用、barrier 依赖、完整 tile / partial tile 正确性、以及 `NN` driver 数值路径没有退化
- 性能回归：确认代表性 case 上相对固定基线没有明显回退

这一层要排除的错误结论是：

- 因为有离线推荐表，就误以为已经具备默认值升级条件
- 因为单个 case 很快，就忽略了代表 case 上的回退风险
- 因为脚本链已落地，就误判真实回归执行已经完成

## 默认值升级标准 / 拒绝标准

默认值是否可以升级，不取决于“某个 shape 的冠军配置”，而取决于是否形成了足够完整的证据链。

推动默认值变更，至少需要同时满足：

- 可达性范围清楚，没有把非 `NN` 或非当前后端对象混入结论
- family 覆盖足够，且没有被样本不足掩盖
- 参数敏感性已经证明候选配置在 family 级别有稳定收益，而不是零散 shape 的偶然最优
- family 内若存在明显 split，已经被显式记录并处理，而不是静默吞掉
- 至少有可解释的 holdout 证据，不能只看 tuning set
- 语义回归与性能回归都已接入并通过
- 若目标是改默认值，还需要补上与默认实现切换相关的端到端或准端到端证据，而不是只依赖离线 micro-benchmark

进一步地，当前计划中的裁决边界应按以下规则理解：

- 离线推荐结果的用途是筛选 candidate，并不自动证明默认值应立即切换
- 若 holdout 证据仍停留在 `leave_one_batch_out`，而没有更干净的 family 外或主表外验证证据，则最多维持 `candidate_limited`，不能直接升级为统一默认值
- 若 `kernel_split` 仍存在，则不能宣称该 family 已具备统一默认值
- 若第 4 层仍处于 `planned`、状态归档或占位阶段，则不能声称“已完成回归验证”

出现以下任一情况时，默认值升级应被拒绝或推迟：

- `kernel_split`、`shape_split_risk` 或 `unclassified_reachable_case` 仍然明显
- `missing_holdout`
- `missing_e2e`
- 回归链尚未真正执行，只停留在计划或占位状态
- 候选配置只在少数 shape 上获益，无法形成 family 级稳定排序

## 当前状态

当前阶段判断如下：

- 第 1 层可达性测试已完成
- 第 2 层问题族覆盖测试已完成
- 第 3 层参数敏感性测试已完成
- 第 4 层回归测试的输入链与状态归档链已落地
- 第 4 层 round-1 全量实测已完成，当前已经形成第一轮真实执行结果
- 第 4 层 round-2 已完成，family 已获得 round-1 regression set 之外的补充验证支持，subgroup 既有 holdout 已推进到 measured / 执行级
- 但这仍不等于默认值升级已经获批，也不等于真正的 clean holdout、端到端与后续回归轮次证据已经补齐

这里的第 4 层产物现在已经同时包含两类对象：

- planned / 状态级产物，用于表达候选、holdout 与回归计划
- measured / 执行级产物，用于表达 round-1 固定 regression set 和 round-2 validation 上的真实 benchmark 结果

因此，当前最合理的结论是：

- 已经形成第一版离线推荐结果
- 已经形成第 4 层 round-1 的真实执行结果
- 已经形成第 4 层 round-2 的 validation 结果，其中 family 获得了 round-1 regression set 之外的补充验证，subgroup 既有 holdout 获得了 measured 支撑
- 已经识别出哪些 family 或 subgroup 在固定 regression set 与 round-2 validation 上继续表现为可推进候选、哪些结果主要说明 fixed baseline 不适配
- 当前还不具备直接推动默认值切换的完整证据链

下一步不是扩大实验范围，而是把第 4 层真正跑通：

- 在 round-1 与 round-2 实测基础上继续补齐真正的 clean holdout、后续回归轮次与更完整的执行证据
- 用这些执行结果判断哪些候选配置可以继续推进，哪些必须维持 `candidate_limited` 或 `not_defaultable`

## Round-1 结果摘要

第 4 层 round-1 全量实测结果已归档在以下文件中：

- measured 结果：[gotoblas_nn_family_regression_measured_round1.csv](/home/jianyeshi/Note/ppn-mnist-neural-network/scripts/ExperienceGEMM/gotoblas_nn_fast_path/output/regression/gotoblas_nn_family_regression_measured_round1.csv:1)
- 聚合摘要：[gotoblas_nn_regression_round1_summary.csv](/home/jianyeshi/Note/ppn-mnist-neural-network/scripts/ExperienceGEMM/gotoblas_nn_fast_path/output/regression/gotoblas_nn_regression_round1_summary.csv:1)

- `fc_forward_mainstream_nn` 在 2 个固定 regression cases 上全部 `pass`，`uplift_pct` 区间为 `23.38%` 到 `41.80%`；当前更合理的解释是：candidate 相对固定 baseline 呈现稳定正收益，支持继续作为 family 级候选推进。
- `fc_wide_output_nn` 在 2 个固定 regression cases 上全部 `pass`，`uplift_pct` 区间为 `24.30%` 到 `36.43%`；当前更合理的解释是：candidate 相对固定 baseline 呈现稳定且幅度接近的正收益，支持继续作为 family 级候选保留。
- `conv1_dX` 在 2 个固定 regression cases 上全部 `pass`，`uplift_pct` 区间为 `49.01%` 到 `61.02%`；这说明它也显示稳定正收益，但量级低于 `conv2_dX`，进一步说明二者不应被粗糙视为同一统一默认值单元。
- `conv2_dX` 在 2 个固定 regression cases 上全部 `pass`，`uplift_pct` 区间为 `66.09%` 到 `81.06%`；真实执行已支持其独立 subgroup 候选地位，并进一步支持先前的 `kernel split` 判断。
- `cnn_smallk32` 在 2 个固定 regression cases 上全部 `pass`，`uplift_pct` 区间为 `419.82%` 到 `455.17%`；这里更合理的解释是 fixed baseline 对该 subgroup 明显不适配，当前结果支持其继续作为独立 subgroup 候选保留，而不是直接宣称统一默认值切换收益。
- 以上 round-1 结果已经显著强于“只看离线推荐表”的证据，但仍不能被写成“默认值已经可以切换”，因为它们还没有替代 holdout、端到端和后续回归轮次所需的完整证据链。

## Round-2 结果摘要

第 4 层 round-2 结果已归档在以下文件中：

- measured 结果：[gotoblas_nn_family_holdout_measured_round2.csv](/home/jianyeshi/Note/ppn-mnist-neural-network/scripts/ExperienceGEMM/gotoblas_nn_fast_path/output/regression/gotoblas_nn_family_holdout_measured_round2.csv:1)
- 聚合摘要：[gotoblas_nn_validation_round2_summary.csv](/home/jianyeshi/Note/ppn-mnist-neural-network/scripts/ExperienceGEMM/gotoblas_nn_fast_path/output/regression/gotoblas_nn_validation_round2_summary.csv:1)

- `fc_forward_mainstream_nn` 与 `fc_wide_output_nn` 的 `validation_role=out_of_regression_set_validation`，且各自全部 `pass`；这说明当前 family candidate 不仅在 round-1 固定 regression set 上成立，也在 round-1 regression set 之外的补充验证 case 上继续成立，但这仍不是 clean holdout 证据，也不意味着 family 级证据链已经闭合。
- `conv1_dX`、`conv2_dX` 与 `cnn_smallk32` 的 `validation_role=measured_holdout`，且全部 `pass`；这说明既有 holdout 已从 planned / 状态级推进到 measured / 执行级，subgroup 候选判断现在有了更强的真实执行支撑。
- `conv2_dX` 的 measured holdout 继续支持其独立 subgroup 候选地位，并进一步支持先前的 `kernel split` 判断。
- `cnn_smallk32` 在 measured holdout 上出现 `673.31%` uplift，更合理的解释仍然是 fixed baseline 对该 subgroup 明显不适配；当前结果支持其继续作为独立 subgroup 候选保留，而不是默认值切换收益承诺。
- 以上 round-2 结果强化了第 4 层证据，但仍不能被写成“默认值已经获批”“clean holdout 已补齐”或“证据链已经完全闭合”。

## 事实源与入口脚本

本文只解释实验为什么这样设计，以及当前结论需要什么证据。以下文件才是具体事实源和执行入口：

- 事实源：
  - family 定义与代表 shape：[gotoblas_nn_families.yaml](/home/jianyeshi/Note/ppn-mnist-neural-network/scripts/ExperienceGEMM/gotoblas_nn_fast_path/config/gotoblas_nn_families.yaml:1)
  - 搜索空间与预算冻结：[gotoblas_nn_search_space.yaml](/home/jianyeshi/Note/ppn-mnist-neural-network/scripts/ExperienceGEMM/gotoblas_nn_fast_path/config/gotoblas_nn_search_space.yaml:1)

- 执行入口：
  - 可达性审计入口：[eligibility_audit.py](/home/jianyeshi/Note/ppn-mnist-neural-network/scripts/ExperienceGEMM/gotoblas_nn_fast_path/bin/audit/eligibility_audit.py:1)
  - sweep 与敏感性分析入口：[sweep_nn_families.sh](/home/jianyeshi/Note/ppn-mnist-neural-network/scripts/ExperienceGEMM/gotoblas_nn_fast_path/bin/sweep/sweep_nn_families.sh:1), [audit_sensitivity.py](/home/jianyeshi/Note/ppn-mnist-neural-network/scripts/ExperienceGEMM/gotoblas_nn_fast_path/bin/sweep/audit_sensitivity.py:1), [generate_unified_recommendations.py](/home/jianyeshi/Note/ppn-mnist-neural-network/scripts/ExperienceGEMM/gotoblas_nn_fast_path/bin/sweep/generate_unified_recommendations.py:1)
  - 第 4 层回归计划链入口：[build_candidate_manifest.py](/home/jianyeshi/Note/ppn-mnist-neural-network/scripts/ExperienceGEMM/gotoblas_nn_fast_path/bin/regression/build_candidate_manifest.py:1), [build_holdout_cases.py](/home/jianyeshi/Note/ppn-mnist-neural-network/scripts/ExperienceGEMM/gotoblas_nn_fast_path/bin/regression/build_holdout_cases.py:1), [build_regression_cases.py](/home/jianyeshi/Note/ppn-mnist-neural-network/scripts/ExperienceGEMM/gotoblas_nn_fast_path/bin/regression/build_regression_cases.py:1), [run_regression.py](/home/jianyeshi/Note/ppn-mnist-neural-network/scripts/ExperienceGEMM/gotoblas_nn_fast_path/bin/regression/run_regression.py:1)

中间 CSV、历史导出表和长命令 SOP 不再在本文正文展开；需要时直接以 `output/` 目录和对应脚本为准。
