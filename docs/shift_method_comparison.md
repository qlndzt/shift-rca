# Distribution Shift 方法与结果总览

更新时间：2026-08-18

## 1. 文档目的

本文统一整理当前 distribution shift 工作中的算法思想、代码入口、训练要求和实验
结果。它回答四个问题：

1. 当前有哪些算法实现；
2. 哪些方法可以直接运行，哪些需要 original labels 或 shifted labels；
3. 在同一个 shift 协议下，各方法表现有什么差异；
4. 哪些方法进入当前 baseline，哪些只保留为对照或负向结果。

本文只使用 exact metric localization。正式指标为：

```text
Avg@5 = (Top@1 + Top@2 + Top@3 + Top@4 + Top@5) / 5
```

`Avg(1,3,5)` 只作为旧实验中的辅助统计，不等同于 Avg@5，也不用于本文排序。

机器可读的统一结果表：`../results/official_avg5_summary.csv`。

## 2. Shift 与评估协议

当前主场景为 fault-aware `load_dependent_propagation`：保持 root metric label 不变，
但随着环境负载变化，增强故障向相关服务传播后的 latency、socket 或 error 等观测
症状。它测试模型能否在“相同故障、不同传播强度和 baseline”下继续定位原根因。

主要实验批次如下：

| 协议 | 数据 | 用途 | 可比范围 |
|---|---|---|---|
| Full-90 severity sweep | RE2-OB 90 cases | 验证 frozen / direct 方法随 shift 掉点 | 同一 severity 内比较 |
| Broad online screen | RE2-OB shifted 25；RE2-TT strict 65 pool | 筛选在线更新逻辑 | 同一数据集、同一批 10 seeds |
| Replay independent | RE2-OB / RE2-TT full-90 pool，seeds 5-9 | 验证 Replay60 | 只比较该批次内方法 |
| Encoder independent | full-90 pool，seeds 10-14 | 验证 Set Transformer | 只比较该批次内方法 |
| Graph independent | full-90 pool，seeds 20-24 | 验证 graph edge / service hierarchy | 只比较该批次内方法 |
| Gated graph independent | full-90 pool，seeds 35-39 | 验证 scalar topology gate | 只比较该批次内方法 |
| Component ablation | full-90 pool，seeds 40-44 | 判断当前模型组件必要性 | 只比较 full 与逐项删除 |
| Topology branch independent | full-90 pool，seeds 45-49 | 验证 metric-level topology branch | 只比较 full 与 topology branch |

在线实验统一采用 `15 adapt / 10 shifted holdout`，在累计观察
`0 / 5 / 10 / 15` 个 shifted labels 后评估。每次更新只使用已揭示标签，不使用
holdout labels。不同 seed 批次的 holdout case 不同，因此不能把所有表合并成一个
无条件总榜单。

## 3. 代码结构

### 3.1 数据与评估

| 功能 | 代码 | 说明 |
|---|---|---|
| Shift 构造 | `src/shift_rca/data/shifts.py` | 生成 traffic / propagation shift 和 paired frames |
| 16 个统计特征 | `src/shift_rca/features/schema.py`、`metrics.py` | metric、service-local、fault-family 特征 |
| Case 切分与 Top@K | `src/shift_rca/evaluation/ranking.py`、`adaptation/residual.py` | `TOP_K_VALUES=(1,2,3,4,5)` |
| RCAEval baseline runner | `src/shift_rca/integrations/rcaeval_baselines.py` | original / shifted paired execution |
| 当前状态 | `docs/STATUS.md` | 主场景、推荐方法和后续计划 |

### 3.2 模型与实验入口

| 方法族 | 核心实现 | 实验入口 | 是否训练 |
|---|---|---|---|
| Metric heuristic | `models/heuristic.py` | severity / method sweep | 否 |
| BARO、N-sigma、CIRCA、PC 等 | RCAEval external | `integrations/rcaeval_baselines.py` | 直接运行 |
| Pairwise MLP selector | `models/pairwise.py` | severity sweep | original labels |
| Residual adapter | `adaptation/residual.py` | `experiments/residual_architectures.py` | shifted labels；base frozen |
| Full fine-tune + Replay | `models/pairwise.py` | `experiments/replay_sweep.py` | shifted labels；全模型更新 |
| Listwise / distillation | `models/listwise.py` | `experiments/online_methods.py` | shifted labels |
| Passive-Aggressive / DeepSets | `adaptation/lightweight.py` | `experiments/online_methods.py` | shifted labels |
| Hard negative / score fusion | `adaptation/advanced.py` | `experiments/advanced_online.py` | shifted labels |
| Bottleneck / gated / Set Transformer | `models/encoders.py` | `experiments/encoder_structures.py` | original + shifted labels |
| Propagation features | `features/propagation.py` | `experiments/propagation_features.py` | label-free feature，ranker 需训练 |
| Directed GraphSAGE / hierarchy | `models/hierarchical.py` | `experiments/graph_structures.py` | original + shifted labels |
| 当前组件消融 | `models/hierarchical.py` | `experiments/hierarchical_ablation.py` | original + shifted labels |
| Candidate/service topology branch | `models/hierarchical.py` | `experiments/hierarchical_ablation.py` | original + shifted labels |

## 4. 算法思想

### 4.1 直接运行方法

- **Metric heuristic**：直接按异常强度、持续性、service-local evidence 等规则排序。
- **BARO / N-sigma**：只消费 metric time series，不需要 benchmark labels。
- **CIRCA / PC / MicroCause**：从 metric 关系构造因果图再排序，计算成本较高。
- **MicroRank / TraceRCA**：只消费 trace；当前 shift 没有同步修改 trace，因此不能
  用于证明 metric-level shift adaptation。
- **`rca_stat_statistical`**：本地统计 RCA 对照，不更新参数。

这些方法用于证明 shift 的影响不依赖我们的 selector，不属于在线适应方法。

### 4.2 Original-trained selector

Pairwise selector 使用 16 个特征，通过 margin ranking 学习：

```text
score(root metric) >= score(negative metric) + margin
```

negative 分为 same-service、propagated-latency 和 other。模型参数量为 577。Frozen
评估直接把 original-trained selector 应用于 shifted data，用于测量 distribution
shift 本身造成的下降。

### 4.3 Frozen-base residual adaptation

Residual adapter 保留 base selector：

```text
score_online(x,c) = score_base(x,c) + correction_adapter(x,c)
```

| Adapter | 结构 | 参数量 | 特点 |
|---|---|---:|---|
| Linear | `16 -> 1` | 17 | 最小修正 |
| MLP residual | `16 -> 16 -> 1` | 289 | 当前 residual 默认 |
| Bottleneck | `16 -> 8 -> 1` | 145 | 低维 encoder |
| Autoencoder ranker | `16 -> 8 -> {16,1}` | 289 | ranking + reconstruction |

优点是 base 不会被直接覆盖；限制是 correction 始终受 frozen base 约束，不适合需要
长期改变主排序边界的环境。

### 4.4 Full fine-tune 与 Replay

- **Fine-tune**：用已揭示 shifted labels 更新整个 577 参数 selector。
- **Random Replay**：每个更新 batch 混入 original cases，保持原环境排序能力。
- **Hard Replay**：只回放 base margin 最小的 original cases。
- **Replay coverage sweep**：比较 0、10、20、30、40、50、60、90 个 replay cases。

当前结果支持扩大 replay coverage，而不是单纯提高 replay loss weight。Replay60 是
当前默认在线更新策略。

### 4.5 其他 loss 与轻量在线方法

| 方法 | 核心逻辑 | 参数量 |
|---|---|---:|
| Listwise | case 内 softmax cross-entropy | 577 |
| Weighted listwise | 对负例分区加权 | 577 |
| Listwise + distillation | replay 上保持 base score distribution | 577 |
| Passive-Aggressive | 对违反 margin 的 pair 做闭式线性更新 | 16 |
| Case-context DeepSets | candidate encoder + case mean/max context | 353 |
| Hard-negative ranker | 只更新当前高分错误候选 | 577 |
| Score fusion | residual / fine-tune 分数做 rank、z-score 或 RRF 融合 | 无新增或少量选择参数 |

### 4.6 Candidate-set 与 service hierarchy

- **Set Transformer**：用 inducing tokens 在一个 case 的全部 candidates 之间传递
  context，参数量 3,761。
- **Directed GraphSAGE**：先将同一 service 的 metric candidates 做 mean/max
  pooling，再聚合 incoming / outgoing edge message，最后输出 exact metric score。
- **Hierarchical no-edge**：保留 candidate encoder、service pooling、service-local
  context 和 case context，但删除 trace edge message。参数量 3,475。
- **Gated topology**：每层增加一个从 0 初始化的 scalar gate，参数量 3,477。
- **Topology branch**：将每个 service 的 8 维方向性 topology/propagation 特征编码为
  8 维，分别注入 candidate fusion 和 service projection；不做 graph message
  passing，最终仍输出 exact metric score。参数量 4,075，比 no-edge hierarchy 增加
  600。

当前模型最终定位的是 metric，不是 service。Service node 只是中间 representation。

## 5. Shift 是否普遍影响算法

### 5.1 RE2-OB full-90，severity=1.0

| 方法 | Top@1 original -> shifted | Avg@5 original -> shifted | Delta Avg@5 |
|---|---:|---:|---:|
| Frozen pairwise selector | 0.744 -> 0.478 | 0.916 -> 0.771 | -0.144 |
| Metric heuristic | 0.656 -> 0.400 | 0.900 -> 0.724 | -0.176 |
| BARO | 0.089 -> 0.056 | 0.391 -> 0.304 | -0.087 |
| N-sigma | 0.322 -> 0.178 | 0.529 -> 0.436 | -0.093 |
| CIRCA | 0.378 -> 0.244 | 0.553 -> 0.420 | -0.133 |

PC PageRank / RandomWalk 的 exact-metric Avg@5 约为 `0.04 / 0.07`，本身接近无效，
其 shift delta 不具有解释价值。Trace-only 方法没有消费 shifted metrics，也不纳入
该结论。

### 5.2 RE2-TT strict-65，severity=0.8

| 方法 | Top@1 original -> shifted | Avg@5 original -> shifted | Delta Avg@5 |
|---|---:|---:|---:|
| Frozen pairwise selector | 0.754 -> 0.508 | 0.929 -> 0.769 | -0.160 |
| Metric heuristic | 0.554 -> 0.385 | 0.714 -> 0.529 | -0.185 |
| BARO | 0.446 -> 0.400 | 0.618 -> 0.542 | -0.077 |
| N-sigma | 0.492 -> 0.369 | 0.683 -> 0.594 | -0.089 |
| `rca_stat`, no graph | 0.523 -> 0.108 | 0.711 -> 0.400 | -0.311 |

两个数据集上的多类方法均下降，因此当前 shift 不只针对 trainable selector。

## 6. 在线更新逻辑比较

以下是 broad screen 在 15 labels 后的官方 Avg@5。括号内为相对 0-label frozen
base 的增量。

| 方法 | RE2-OB shifted-25 | RE2-TT strict-65 | 判断 |
|---|---:|---:|---|
| MLP residual | **0.778 (+0.092)** | 0.898 (+0.076) | 保守、Top@5 稳定 |
| Pairwise fine-tune + random replay | 0.776 (+0.090) | **0.920 (+0.098)** | 综合最稳定 |
| Pairwise fine-tune + hard replay | 0.772 (+0.086) | 0.880 (+0.058) | fault-family 偏置风险 |
| Passive-Aggressive | 0.742 (+0.056) | 0.736 (-0.086) | 轻量但不稳定 |
| Case-context DeepSets | 0.686 (+0.000) | 0.820 (-0.002) | 未学到稳定增益 |
| Listwise + distillation | 0.658 (-0.028) | 0.840 (+0.018) | 数据集依赖 |
| Weighted listwise | 0.644 (-0.042) | 0.836 (+0.014) | 数据集依赖 |
| Listwise | 0.640 (-0.046) | 0.826 (+0.004) | 不适合当前小标签预算 |

结论：MLP residual 和 pairwise fine-tune + replay 是仅有的跨数据集稳定恢复方法。
Residual 更偏向保护深排名；full fine-tune + replay 更偏向 Top@1 / Top@3 和持续
适应。

## 7. Residual adapter 结构

RE2-OB shifted-25，10 seeds，15 labels：

| Adapter | Top@1 | Top@3 | Top@5 | Avg@5 |
|---|---:|---:|---:|---:|
| MLP residual | 0.50 | **0.83** | **0.96** | **0.778** |
| Bottleneck encoder | 0.53 | 0.82 | 0.89 | 0.770 |
| Autoencoder ranker | **0.54** | 0.80 | 0.88 | 0.768 |

Encoder / decoder 只提高少量 Top@1，却明显损失 Top@5 和 Avg@5。Autoencoder 的
reconstruction 还可能强化传播症状，因此不替换 MLP residual。

## 8. Independent full-90 结果

### 8.1 Replay coverage，seeds 5-9

| Dataset | Replay20 Avg@5 | Replay60 Avg@5 | Delta | Replay60 Top@1/3/5 |
|---|---:|---:|---:|---:|
| RE2-OB | 0.796 | **0.876** | +0.080 | 0.74 / 0.90 / 0.96 |
| RE2-TT | 0.916 | **0.948** | +0.032 | 0.82 / 0.96 / 1.00 |

Replay60 在两个数据集均提高官方 Avg@5，是目前最稳定的训练逻辑改动。

### 8.2 Encoder，seeds 10-14

| Dataset | Pairwise MLP Avg@5 | Set Transformer Avg@5 | Delta |
|---|---:|---:|---:|
| RE2-OB | 0.864 | **0.940** | +0.076 |
| RE2-TT | **0.952** | 0.948 | -0.004 |

Set Transformer 明显改善 RE2-OB，但没有在 RE2-TT 同向提高，因此保留为候选
encoder，不替换跨数据集默认模型。

### 8.3 Graph / hierarchy，seeds 20-24

| Dataset | MLP | Set Transformer | Observed graph | Shuffled graph | No-edge hierarchy |
|---|---:|---:|---:|---:|---:|
| RE2-OB | 0.904 | 0.924 | 0.908 | 0.932 | **0.952** |
| RE2-TT | 0.876 | 0.900 | **0.980** | 0.956 | 0.952 |
| Macro | 0.890 | 0.912 | 0.944 | 0.944 | **0.952** |

Observed trace edge 在 RE2-TT 有收益，但在 RE2-OB 没有。跨数据集最稳定的是
no-edge hierarchy，说明主要收益来自“先按 service 聚合，再排 exact metric”，而
不是当前截断 `top_edge_changes` 的 message passing。

Gated graph 在独立 seeds 35-39 中没有形成稳定的 paired 改善，且 Top@1 仍有回退，
因此未进入默认模型。

### 8.4 Topology branch，seeds 45-49

该实验比较相同的 no-edge hierarchy control 与 topology branch。拓扑输入只由当前
call graph 的方向、latency excess、call-rate change 和 propagation severity 构成，
不读取 `root_service`、`fault_type` 或根因标签。

| 已学习 shifted labels | Control Avg@5 | Topology branch Avg@5 | Macro delta |
|---:|---:|---:|---:|
| 0 | 0.764 | **0.770** | +0.006 |
| 5 | 0.858 | **0.892** | +0.034 |
| 10 | **0.934** | 0.906 | -0.028 |
| 15 | **0.962** | 0.932 | -0.030 |

15 labels 后，RE2-OB 为 `0.932 -> 0.916`，RE2-TT 为
`0.992 -> 0.948`。拓扑分支在低标签阶段可提供先验，但继续全量 fine-tune 后会被
过度使用，不能替换当前 control。后续应测试冻结/门控 topology encoder，或只在前
5 个 labels 阶段启用。当前 synthetic shift 只修改 metrics，没有同步生成 shifted
traces，因此 original/shifted 使用同一份观测调用图；该实验验证的是固定 topology
prior，而不是动态 `G_t` adaptation。RE2-TT 当前只有 79/90 cases 具有可用拓扑，
也限制了结论。

## 9. 当前模型组件消融

Strict trace-free、seeds 40-44、15 labels 后，完整 hierarchical model 的跨数据集
Top@1/3/5/Avg@5 为 `0.88 / 0.98 / 0.99 / 0.958`。

| 删除组件 | Delta Avg@5 | Paired W/T/L | 判断 |
|---|---:|---:|---|
| Original replay | **-0.126** | 0/0/10 | 必要 |
| Candidate embedding shortcut | **-0.120** | 1/0/9 | 必要 |
| Complete service hierarchy | **-0.094** | 0/1/9 | 必要 |
| Candidate-local service context | **-0.078** | 1/1/8 | 必要 |
| Service mean pooling | -0.012 | 1/5/4 | 小幅正贡献 |
| Service residual layers | -0.004 | 1/6/3 | 证据弱 |
| Presence indicator | -0.008 | 3/2/5 | 表达上冗余 |
| Pair category weights -> uniform | -0.004 | 2/5/3 | 未证明必要 |
| Pairwise -> listwise | -0.002 | 2/4/4 | 方向不稳定 |
| Remove global context | +0.002 | 3/5/2 | 未证明必要 |
| Remove max pooling | +0.004 | 3/4/3 | 未证明必要 |

不是所有现有组件都有意义。核心是 candidate 直连、service-local hierarchy/context 和
Replay。Max/global/presence、pair weights 和 loss 类型仍应做联合简化实验，不能仅凭
单项消融直接全部删除。

## 10. 探索性方法与负向结果

- **Manual propagation features**：RE2-TT 部分配置最多提高约 `0.008` Avg@5，
  但 RE2-OB 明显下降，不进入默认 feature set。
- **Advanced score fusion / snapshots**：开发 seeds 上不同数据集由不同配置获胜，
  尚无独立验证；只保留为探索代码。
- **Hard-negative online ranking**：没有稳定超过标准 pairwise replay。
- **Autoencoder reconstruction**：重构 shifted symptoms 不等于学习 root-cause
  representation，Top@5 下降。
- **Direct topology columns**：直接拼接 topology feature 会扰动同服务内 metric
  calibration；不再作为默认输入。
- **Observed GraphSAGE edges**：收益不跨数据集稳定；需要完整、稳定的 deployment
  call graph 后再验证。
- **Candidate/service topology branch**：5-label macro Avg@5 提高 `0.034`，但
  15-label 下降 `0.030`；保留为 gated/frozen topology 的后续起点。

## 11. 当前推荐配置

### 默认持续适应 baseline

```text
16 metric features
  -> candidate encoder
  -> service mean/max pooling
  -> service-local hierarchical context (no trace edges)
  -> exact metric score
  -> pairwise fine-tune with 60-case original replay
```

- 输出：exact root metric；
- original 预训练：需要；
- online label：每批 5 个，累计到 15 个；
- replay：60 original cases，weight `0.5`；
- trace graph：默认不需要；
- 当前证据最强的组件：candidate shortcut、service context、Replay。

### 保守更新 baseline

使用 frozen pairwise selector + MLP residual。适合限制参数漂移、优先保护 Top@5 的
场景，但长期适应能力弱于 full fine-tune + replay。

### 外部对照

使用 BARO、N-sigma、CIRCA 和 metric heuristic 证明 shift 对不同 RCA 思路均有
影响。Trace-only 方法必须等 trace-level shift 构造完成后再纳入。

## 12. 结果与复现路径

| 内容 | 路径 |
|---|---|
| 统一官方 Avg@5 表 | `results/official_avg5_summary.csv` |
| Full-90 severity sweep | `tmp/shift_verification/severity_sweep_load_propagation_fault_aware_90/` |
| Benchmark direct methods | `tmp/shift_verification/benchmark_shift_baselines_fault_aware_90_s1p0_all_runnable_summary.csv` |
| Broad online methods, RE2-OB | `tmp/shift_verification/online_learning/online_method_comparison_fault_aware_s0p8_v2/` |
| Broad online methods, RE2-TT | `tmp/shift_verification/re2-tt/online_method_comparison_strict65_s0p8/` |
| Replay60 independent | `tmp/shift_verification/pairwise_online_sweep/final_*_seeds5_9/` |
| Encoder independent | `tmp/shift_verification/encoder_structure/final_*_seeds10_14/` |
| Graph independent | `tmp/shift_verification/graph_structure/final_*_seeds20_24/` |
| Gated graph independent | `tmp/shift_verification/graph_structure/gated_final_*_seeds35_39/` |
| Component ablation | `tmp/shift_verification/hierarchical_ablation/final_*_seeds40_44/` |
| Topology branch independent | `tmp/shift_verification/topology_branch/final_*_seeds45_49/` |

常用入口：

```bash
python -m shift_rca.integrations.rcaeval_baselines --help
python -m shift_rca.experiments.online_methods --help
python -m shift_rca.experiments.replay_sweep --help
python -m shift_rca.experiments.encoder_structures --help
python -m shift_rca.experiments.graph_structures --help
python -m shift_rca.experiments.hierarchical_ablation --help
```
