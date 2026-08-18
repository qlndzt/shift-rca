# Fine-tune + Replay 复现说明

日期：2026-07-08

本文说明当前 `Fine-tune + Replay` 在线适应实验的实现细节，目标是让其他环境只要能导出同样 schema 的 exact-label feature frame，就可以复现训练、更新和评估流程。

相关实现：

- 实验入口：`shift_rca/src/shift_rca/experiments/finetune_replay.py`
- Pairwise ranker 和 fine-tune 核心：`shift_rca/src/shift_rca/models/pairwise.py`
- Exact-label frame 构造：`shift_rca/src/shift_rca/data/cases.py`
- 当前特征集定义：`shift_rca/src/shift_rca/features/schema.py::CURATED_RERANKER_FEATURE_COLUMNS`

## 1. 方法定义

当前方法不是 residual adapter，也不是只训练最后一层。它的定义是：

1. 在 original feature frame 上训练一个 base pairwise selector。
2. 新业务场景出现后，从 shifted cases 中拿少量有标注 cases。
3. 从当前模型继续训练整个 selector 的所有参数。
4. 每次更新时混入 original replay cases，降低对原场景的遗忘。
5. 每个 learn step 后同时评估 shifted holdout 和 original counterpart。

关键约束：

- Fine-tune 初始化自当前模型；`10 labels` 是在 `5 labels` 更新后的模型上继续训练，不是每次从 base model 重来。
- Feature 标准化统计固定使用 base model 在 original frame 上得到的 mean/std。
- Shifted pairs 使用正常 pairwise loss 权重。
- Original replay pairs 使用 `replay_weight * pair_type_weight`，当前默认 `replay_weight=0.5`。
- `0 labels` 不做任何更新，结果等于 base selector 在 holdout 上的表现。

## 2. 输入数据要求

实验入口需要两份 CSV：

- `--original-frame`：原业务场景的 exact-label metric candidate frame。
- `--shifted-frame`：新业务场景或模拟 shift 后的 exact-label metric candidate frame。

RCAEval 当前导出的 exact-label frame 本身就是 candidate-level 数据。每行表示一个 case 中的一个候选 metric，而不是一个 case 一行或一个 service 一行。最小必要列：

| 列名 | 作用 |
|---|---|
| `case_key` | case 唯一键，用于 split、groupby 和 original counterpart 对齐 |
| `metric` | 候选 metric 名称，例如 `recommendationservice_latency` |
| `service` | 候选 metric 所属 service |
| `metric_family` | 候选 metric 类型，例如 `latency`、`cpu`、`mem`、`diskio`、`socket` |
| `root_service` | 当前 case 的真实 root service |
| `fault_type` | 当前 case 的故障类型，例如 `delay`、`loss`、`disk` |
| `target_metric` | 当前 case 的真实 root metric |
| `exact_label_binary` | 候选 metric 是否为真实 root metric，正例为 1 |

另外必须包含当前 curated feature set 的 16 个特征列：

```text
service_score_norm
service_earlyness
within_service_rank_norm
within_service_log_zscore_share
persistence_ratio
log_abs_rel_change_score
is_cpu_metric
is_mem_metric
is_socket_metric
is_diskio_metric
mem_log_zscore_feature
mem_within_service_feature
cpu_slope_feature
socket_persistence_feature
disk_variance_feature
latency_local_support_feature
```

实现里的 `score_frame()` 对缺失特征会补 0，但为了复现，不建议依赖这个 fallback。换环境时应显式导出全部特征列。

特征契约：

- 这些特征都是 candidate-level 特征，即每一行候选 metric 都要有一组特征值。
- 特征值应在 original 和 shifted frame 中使用同一套计算逻辑，不能因为换环境而改变归一化方向或取值含义。
- `service_score_norm`、`service_earlyness`、`within_service_rank_norm`、`within_service_log_zscore_share` 是 case 内或 service 内的相对排序/归一化信号。
- `persistence_ratio`、`log_abs_rel_change_score` 是 metric 自身异常强度和持续性信号。
- `is_cpu_metric`、`is_mem_metric`、`is_socket_metric`、`is_diskio_metric` 是 metric family one-hot，不包含 root label 信息。
- `mem_log_zscore_feature`、`mem_within_service_feature`、`cpu_slope_feature`、`socket_persistence_feature`、`disk_variance_feature`、`latency_local_support_feature` 是 family-aware interaction features，由基础异常特征和 metric family flag 相乘得到。
- Fine-tune 阶段不会重新选择特征，也不会改变 feature columns；base training 和 fine-tune 必须使用完全相同的列顺序。
- 不应加入直接泄露答案的特征，例如 `root_service_candidate`、`target_metric_family_candidate` 或任何从 exact label 派生的列。

数据一致性要求：

- 每个 `case_key` 至少应有一个 `exact_label_binary=1` 的正例；当前训练逻辑每个 case 使用第一个正例构造 pair。
- `original_frame` 和 `shifted_frame` 的 `case_key` 应能对齐。这样才能评估 `original_counterpart`，即同一批 holdout case 在 original 分布下的表现。
- 不要把 shifted holdout case 的 label 混入 fine-tune 的 labeled frame。
- 如果其他环境没有 original counterpart，可以保留 shifted holdout 评估，同时另设 original validation set 监控 forgetting。

## 3. Exact-label frame 构造

RCAEval 的 selector pipeline 先为每个 case 生成候选 metric 列表，然后给每个候选 metric 附加特征和 exact label。因此 `export_exact_metric_training_dataset()` 的输出已经是 candidate-level training frame，可以直接作为 Fine-tune + Replay 的输入。

本 repo 中 exact label 来自 case 路径：

```text
<root_service>_<fault_type>/<case_id>
```

`shift_rca/src/shift_rca/data/cases.py::parse_case_label` 会解析：

- `root_service`：`case_group` 中最后一个 `_` 前面的部分。
- `fault_type`：`case_group` 中最后一个 `_` 后面的部分。
- `target_metric_family`：
  - `delay -> latency`
  - `loss -> latency`
  - `disk -> diskio`
  - 其他 fault type 使用自身名称。
- `target_metric = <root_service>_<target_metric_family>`。
- `case_key = <case_group>/<case_id>`。

如果要从一个 RCAEval dataset root 导出 exact-label frame，可以调用：

```python
from shift_rca.data.cases import export_exact_metric_training_dataset

export_exact_metric_training_dataset(
    dataset_root="data/<dataset_root>",
    output_path="tmp/<name>_exact_frame.csv",
    dataset="re2-ob",
)
```

当前 fault-aware shift 实验中已经物化好的 25-case frame 路径是：

```text
tmp/shift_verification/method_sweep/load_propagation_fault_aware_25_pairwise_cv_frames/re2-ob_original_exact_frame.csv
tmp/shift_verification/method_sweep/load_propagation_fault_aware_25_pairwise_cv_frames/re2-ob_shifted_exact_frame.csv
```

## 4. Base Pairwise Selector

Base selector 是一个两层 MLP ranker：

```text
Linear(n_features, 32) -> ReLU -> Dropout(0.1) -> Linear(32, 1)
```

训练目标是 pairwise margin loss。每个 case 中：

- 正例：`exact_label_binary=1` 的 root metric。
- 负例：同 case 内所有非 root metric。

负例分三类：

| Pair type | 定义 | 默认权重 |
|---|---|---:|
| `same_service` | 负例在 root service 上，但不是 target metric | 2.0 |
| `propagated_latency` | 负例是其他 service 的 latency metric | 1.5 |
| `other` | 其他负例 | 1.0 |

Loss 形式：

```text
max(margin - score(pos) + score(neg), 0) * pair_weight
```

当前 base training 配置：

| 参数 | 当前值 |
|---|---:|
| Feature set | curated 16 features |
| Hidden dim | 32 |
| Epochs | 5 |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| Batch size | 256 |
| Margin | 1.0 |
| Dropout | 0.1 |
| Seed | 17 |
| Device | cpu |

注意：`PairwiseRankerConfig` 的类默认 `epochs=40, seed=7`，但 `online_finetune_replay.py` 的 CLI 默认会覆盖成 `base_epochs=5, base_seed=17`。

## 5. Online Split 协议

每个 split seed 都会独立打乱 shifted cases：

```text
rng = numpy.random.default_rng(split_seed_offset + split_seed)
shuffled = rng.permutation(all_shifted_case_keys)
adapt_keys = shuffled[:adapt_cases]
holdout_keys = shuffled[adapt_cases : adapt_cases + heldout_cases]
```

当前默认：

| 参数 | 当前值 |
|---|---:|
| `split_seeds` | `0,1,2,3,4,5,6,7,8,9` |
| `split_seed_offset` | 2000 |
| `adapt_cases` | 15 |
| `heldout_cases` | 10 |
| `learn_steps` | `0,5,10,15` |

因此 25-case 实验中，每个 seed 使用 15 个 shifted cases 作为可学习池，另外 10 个 shifted cases 作为 holdout。

## 6. Fine-tune + Replay 更新逻辑

对每个 split seed，模型更新流程是：

```text
current_model = base_model

for learned_cases in [0, 5, 10, 15]:
    if learned_cases == 0:
        不更新
    else:
        shifted_labeled_frame = shifted_frame[adapt_keys[:learned_cases]]
        original_replay_frame = sample_original_replay(
            original_frame,
            case_count=20,
            seed=split_seed_offset + split_seed * 1000 + learned_cases,
        )
        current_model = fine_tune_pairwise_reranker(
            current_model,
            shifted_labeled_frame,
            original_replay_frame=original_replay_frame,
            replay_weight=0.5,
        )

    evaluate current_model on shifted_holdout
    evaluate current_model on original_counterpart
```

Fine-tune 的当前配置：

| 参数 | 当前值 |
|---|---:|
| Epochs per update | 20 |
| Learning rate | 5e-4 |
| Weight decay | 1e-4 |
| Batch size | 256 |
| Margin | 1.0 |
| Dropout | 0.1 |
| Replay cases per update | 20 |
| Replay weight | 0.5 |

`fine_tune_pairwise_reranker()` 的关键实现点：

- 从 `base_model._build_net()` 或上一轮 `current_model._build_net()` 加载已有权重。
- 所有 MLP 参数都参与 optimizer 更新。
- Shifted labeled frame 和 original replay frame 合并后一起构造 pair。
- 使用 base model 保存的 `feature_means` 和 `feature_stds` 标准化所有 rows。
- 训练结束后返回新的 `PairwiseRankerModel`，但 feature mean/std 仍保持 base model 的 original 统计。

## 7. 标准复现命令

在 repo 根目录执行：

```bash
.venv/bin/python -u -m shift_rca.experiments.finetune_replay \
  --original-frame tmp/shift_verification/method_sweep/load_propagation_fault_aware_25_pairwise_cv_frames/re2-ob_original_exact_frame.csv \
  --shifted-frame tmp/shift_verification/method_sweep/load_propagation_fault_aware_25_pairwise_cv_frames/re2-ob_shifted_exact_frame.csv \
  --output-dir tmp/shift_verification/online_learning/finetune_replay_load_propagation_fault_aware_s0p8 \
  --split-seeds 0,1,2,3,4,5,6,7,8,9 \
  --split-seed-offset 2000 \
  --adapt-cases 15 \
  --heldout-cases 10 \
  --learn-steps 0,5,10,15 \
  --base-epochs 5 \
  --base-seed 17 \
  --fine-tune-epochs 20 \
  --fine-tune-learning-rate 5e-4 \
  --replay-cases 20 \
  --replay-weight 0.5
```

如果不使用 repo 内置 `.venv`，环境需要至少包含：

- Python 3
- `numpy`
- `pandas`
- `torch`
- repo 本身可被 Python import，例如在 repo 根目录运行，或执行 `pip install -e .`

## 8. 输出文件

输出目录中会生成：

| 文件 | 内容 |
|---|---|
| `finetune_replay_runs.csv` | 每个 seed、learn step、evaluation split 的聚合指标 |
| `finetune_replay_aggregate.csv` | 对 10 个 seeds 再聚合后的 mean/std |
| `finetune_replay_case_records.csv` | 每个 case 的 top1 metric 和 hit@k 记录 |
| `finetune_replay_update_meta.csv` | 每次 fine-tune 更新的 pair 数量和 final loss |
| `finetune_replay_summary.json` | 参数、路径、base train 信息和 split case keys |

核心评估 split：

- `shifted_holdout`：新业务场景的未见 cases，用来衡量 adaptation。
- `original_counterpart`：同一批 holdout case 在 original frame 中的版本，用来衡量 forgetting。

当前指标列：

- `metric_top1`
- `metric_top3`
- `metric_top5`
- `service_top5`

## 9. 当前 Fault-aware 25-case 结果

标准命令复现的 aggregate sanity check：

| Learned shifted labels | Shifted holdout Top@1/3/5 | Original counterpart Top@1/3/5 |
|---:|---:|---:|
| 0 | 0.38 / 0.74 / 0.89 | 0.59 / 1.00 / 1.00 |
| 5 | 0.41 / 0.71 / 0.85 | 0.66 / 0.91 / 0.99 |
| 10 | 0.39 / 0.79 / 0.92 | 0.71 / 0.92 / 0.99 |
| 15 | 0.56 / 0.78 / 0.92 | 0.71 / 0.92 / 0.97 |

结果文件路径：

```text
tmp/shift_verification/online_learning/finetune_replay_load_propagation_fault_aware_s0p8/finetune_replay_aggregate.csv
tmp/shift_verification/online_learning/finetune_replay_load_propagation_fault_aware_s0p8/finetune_replay_summary.json
```

## 10. 换环境复现 Checklist

迁移到其他环境时，按下面顺序检查：

1. 能导出 original 和 shifted 两份 candidate-level exact-label CSV。
2. 每个 case 有稳定的 `case_key`，且 original/shifted 中同一 case 的 `case_key` 一致。
3. 每个 case 有且只有预期 root metric 被标为 `exact_label_binary=1`。
4. `root_service`、`fault_type`、`target_metric` 和 `metric_family` 语义与本实现一致。
5. 16 个 curated feature columns 全部存在，数值含义没有被重新缩放或反向。
6. Base model 只在 original frame 上训练。
7. Fine-tune 时标准化统计不重新在 shifted frame 上估计。
8. Replay 使用带 exact labels 的 original cases，而不是无标签原始 rows。
9. Split seed、replay seed、learn steps 记录到 summary，方便复查。
10. 同时报告 shifted holdout 和 original validation/counterpart，不能只看 shifted。

## 11. 常见问题

**问题：Fine-tune 后 shifted Top@1 上升，但 original Top@3/5 明显下降。**

优先调大 `replay_cases` 或 `replay_weight`，再降低 `fine-tune-learning-rate`。裸 fine-tune 更容易遗忘，当前主方法必须保留 replay。

**问题：5 labels 阶段不稳定。**

这是当前实验也观察到的现象。极低标注量下更新全模型风险较高，真实环境可设置最小更新门槛，例如积累到 10 或 15 个 labeled shifted cases 后再更新。

**问题：换环境后无法复现表格结果。**

优先检查三件事：`case_key` 是否一致、exact positive label 是否正确、feature columns 是否和当前 curated 16 features 完全一致。其次检查是否误用了 shifted frame 的 mean/std 进行标准化。

**问题：没有 original counterpart 怎么办。**

实验上最好构造 paired original/shifted frame；如果真实环境做不到，就使用固定 original validation set 或 replay holdout set 作为 forgetting monitor。

**问题：能否换特征集。**

可以，但这等价于新实验。Fine-tune config 的 `feature_columns` 必须和 base model 一致；如果要换特征集，需要从 base training 开始整体重训，并单独记录结果。
